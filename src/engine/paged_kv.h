#pragma once
// Dynamic Paged KV Cache Block Pool + Zero-Copy COW Radix Prefix Tree Sharing (`PagedKvManager`)
// with Per-Slot `[dirty_lo, dirty_hi)` Incremental Block-Table Diff & 2D Block-Table Collapse
// for AmpereXceed-Dense Continuous Batching (`axd serve` / `axd bench-serve`) (Wave 3B Pillars 3B & 5D).
//
// Design:
//   - Fixed block size `kKvBlockSize = 16` tokens per physical block.
//   - Any concurrent slot can dynamically allocate blocks from the unified physical pool (short requests
//     consume only ceil(len / 16) blocks, freeing remaining VRAM for long-context concurrent requests).
//   - Completed 16-token blocks are keyed by a chained 64-bit prefix hash `(parent_hash, tokens[0..15])`
//     AND verified with exact 16-token equality (zero hash-collision risk!).
//   - Identical system prompts / tool schemas / multi-turn prefixes are ZERO-COPY shared across ALL active
//     slots (`ref_count > 1`) with automatic LRU eviction of unreferenced (`ref_count == 0`) cached blocks,
//     plus exception-safe COW cloning (`ensure_writable_page`) on mutation.
//   - Active `[dirty_lo, dirty_hi)` per-slot diff tracking eliminates redundant full-table H2D uploads,
//     and 2D collapsed block_table (`[max_slots][max_blocks]`) shares identical page IDs across layers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace axd::engine {

inline constexpr int kKvBlockSize = 16;

struct SlotDirtyRange {
  int lo = 0;  // Inclusive logical block index
  int hi = 0;  // Exclusive logical block index

  bool empty() const noexcept { return lo >= hi; }
  int count() const noexcept { return (hi > lo) ? (hi - lo) : 0; }
};

struct PagedKvStats {
  int blocks_total = 0;
  int blocks_active = 0;   // blocks with ref_count > 0
  int blocks_cached = 0;   // blocks with ref_count == 0 still holding valid radix prefix entries
  int blocks_free = 0;     // empty free blocks
  uint64_t prefix_hit_blocks = 0;
  uint64_t prefix_hit_tokens = 0;
  uint64_t block_allocs = 0;
  uint64_t block_evictions = 0;

  double hit_rate() const {
    const uint64_t denom = prefix_hit_blocks + block_allocs;
    return denom > 0 ? (static_cast<double>(prefix_hit_blocks) / static_cast<double>(denom)) : 0.0;
  }
};

class PagedKvManager {
 public:
  PagedKvManager() = default;

  void init(int num_blocks, int max_slots, int max_blocks_per_slot = 0,
            int n_layers = 1, bool collapse_2d = true) {
    num_blocks_ = std::max(0, num_blocks);
    max_slots_ = std::max(1, max_slots);
    max_blocks_per_slot_ = (max_blocks_per_slot > 0) ? max_blocks_per_slot : std::max(1, num_blocks_);
    n_layers_ = std::max(1, n_layers);
    collapse_2d_ = collapse_2d;
    blocks_.assign(static_cast<size_t>(num_blocks_), Block{});
    free_list_.clear();
    free_list_.reserve(static_cast<size_t>(num_blocks_));
    for (int i = num_blocks_ - 1; i >= 0; --i) {
      free_list_.push_back(i);
    }
    cache_index_.clear();
    slots_.assign(static_cast<size_t>(max_slots_), SlotState{});
    for (auto& s : slots_) {
      s.dirty = SlotDirtyRange{0, 0};
    }
    tick_ = 1;
    stats_ = PagedKvStats{};
    stats_.blocks_total = num_blocks_;
    stats_.blocks_free = num_blocks_;
  }

  void configure_bt_layout(int max_blocks_per_slot, int n_layers, bool collapse_2d = true) noexcept {
    if (max_blocks_per_slot > 0) max_blocks_per_slot_ = max_blocks_per_slot;
    n_layers_ = std::max(1, n_layers);
    collapse_2d_ = collapse_2d;
  }

  bool initialized() const { return num_blocks_ > 0; }
  int num_blocks() const { return num_blocks_; }
  int max_slots() const { return max_slots_; }
  int max_blocks_per_slot() const noexcept { return max_blocks_per_slot_; }
  int capacity_tokens() const { return num_blocks_ * kKvBlockSize; }
  bool bt_is_collapsed_2d() const noexcept { return collapse_2d_; }
  int bt_layers_stored() const noexcept { return collapse_2d_ ? 1 : n_layers_; }
  size_t bt_total_elems() const noexcept {
    return static_cast<size_t>(max_slots_) *
           static_cast<size_t>(bt_layers_stored()) *
           static_cast<size_t>(max_blocks_per_slot_);
  }

  bool collapse_2d_invariant_ok() const noexcept {
    for (const auto& st : slots_) {
      for (int32_t bid : st.blocks) {
        if (bid < 0) continue;  // trimmed SWA slot entry
        if (bid >= num_blocks_ || blocks_[static_cast<size_t>(bid)].ref_count <= 0) return false;
      }
    }
    return true;
  }

  SlotDirtyRange slot_dirty_range(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return SlotDirtyRange{0, 0};
    return slots_[static_cast<size_t>(slot_id)].dirty;
  }

  bool has_dirty_pages() const noexcept {
    for (const auto& st : slots_) {
      if (!st.dirty.empty()) return true;
    }
    return false;
  }

  void clear_dirty_slot(int slot_id) noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    slots_[static_cast<size_t>(slot_id)].dirty = SlotDirtyRange{0, 0};
  }

  void clear_all_dirty() noexcept {
    for (auto& st : slots_) st.dirty = SlotDirtyRange{0, 0};
  }

  static uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

  static uint64_t hash_block(uint64_t parent_hash, const int32_t* toks, int count) {
    uint64_t h = mix64(parent_hash ^ 0xA0761D6478BD642FULL);
    for (int i = 0; i < count; ++i) {
      h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) ^ (static_cast<uint64_t>(i) << 32));
    }
    return (h == 0ULL) ? 1ULL : h;
  }

  // Explicit Zero-Copy Radix Prefix refcount helpers & COW page mutation.
  void retain_pages(std::span<const int32_t> pages) {
    for (int32_t bid : pages) {
      if (bid < 0 || bid >= num_blocks_) continue;
      auto& b = blocks_[static_cast<size_t>(bid)];
      b.valid = true;
      ++b.ref_count;
      b.last_used = ++tick_;
    }
  }

  void release_pages(std::span<const int32_t> pages) {
    for (int32_t bid : pages) {
      dec_ref_block(bid);
    }
  }

  int page_refcount(int32_t bid) const noexcept {
    if (bid < 0 || bid >= num_blocks_) return 0;
    return blocks_[static_cast<size_t>(bid)].ref_count;
  }

  int unique_live_page_count() const noexcept {
    int n = 0;
    for (const auto& b : blocks_) {
      if (b.ref_count > 0) ++n;
    }
    return n;
  }

  std::vector<int32_t> get_slot_pages(int slot_id, int count = -1) const {
    if (slot_id < 0 || slot_id >= max_slots_) return {};
    const auto& sb = slots_[static_cast<size_t>(slot_id)].blocks;
    const size_t n = (count < 0) ? sb.size() : std::min<size_t>(sb.size(), static_cast<size_t>(count));
    return std::vector<int32_t>(sb.begin(), sb.begin() + static_cast<std::ptrdiff_t>(n));
  }

  bool is_valid_block_id(int32_t bid) const noexcept {
    return bid >= 0 && bid < num_blocks_;
  }

  // Zero-copy attach shared prefix pages directly to `slot_id`:
  //   - Validates all incoming pages and Radix parent-hash chain BEFORE mutating state.
  //   - Acquires new references FIRST, then releases `slot_id`'s previous pages (self-reattach safe;
  //     never leaves an in-use page on `free_list_`).
  //   - Restores `st.tokens` and `st.block_hashes` so subsequent `commit_tokens()` seals exact blocks.
  //   - Unsealed live trailing pages are accepted ONLY as the final partial page (`prefix_tokens`
  //     length strictly in `((n_pages - 1) * kKvBlockSize, n_pages * kKvBlockSize)`) so full pages
  //     always carry a verified Radix parent hash chain (never sealing subsequent blocks with parent_h=0).
  bool attach_shared_prefix_pages(int slot_id,
                                  std::span<const int32_t> phys_pages,
                                  std::span<const int32_t> prefix_tokens = {}) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (static_cast<int>(phys_pages.size()) > max_blocks_per_slot_) return false;

    const size_t n_pages = phys_pages.size();
    std::vector<int32_t> new_tokens;
    std::vector<uint64_t> new_hashes;
    new_hashes.reserve(n_pages);
    new_tokens.reserve(prefix_tokens.empty() ? (n_pages * kKvBlockSize) : prefix_tokens.size());

    uint64_t prev_h = 0;
    bool saw_unsealed = false;
    for (size_t i = 0; i < n_pages; ++i) {
      const int32_t bid = phys_pages[i];
      if (!is_valid_block_id(bid)) return false;
      const auto& b = blocks_[static_cast<size_t>(bid)];
      if (!b.valid || (!b.sealed && b.ref_count <= 0)) return false;
      if (b.sealed) {
        if (saw_unsealed || b.parent_hash != prev_h || b.hash == 0ULL) return false;
        if (!prefix_tokens.empty()) {
          if (prefix_tokens.size() < (i + 1) * kKvBlockSize) return false;
          if (!std::equal(b.toks.begin(), b.toks.end(), prefix_tokens.data() + i * kKvBlockSize)) {
            return false;
          }
        }
        new_tokens.insert(new_tokens.end(), b.toks.begin(), b.toks.end());
        new_hashes.push_back(b.hash);
        prev_h = b.hash;
      } else {
        if (b.ref_count <= 0) return false;
        if (i + 1 != n_pages) return false;  // Unsealed page allowed ONLY as final partial page!
        if (prefix_tokens.empty()) return false;
        saw_unsealed = true;
        new_hashes.push_back(0);
      }
    }
    if (saw_unsealed) {
      const size_t min_toks = (n_pages > 0) ? ((n_pages - 1) * kKvBlockSize + 1) : 0;
      const size_t max_toks = (n_pages > 0) ? (n_pages * kKvBlockSize - 1) : 0;
      if (prefix_tokens.size() < min_toks || prefix_tokens.size() > max_toks) return false;
      if (new_tokens.size() < prefix_tokens.size()) {
        new_tokens.insert(new_tokens.end(),
                          prefix_tokens.begin() + static_cast<std::ptrdiff_t>(new_tokens.size()),
                          prefix_tokens.end());
      }
    } else if (!prefix_tokens.empty() && prefix_tokens.size() != n_pages * kKvBlockSize) {
      return false;
    }

    // Acquire new references BEFORE releasing `slot_id`'s old pages (P1-6: self-reattach safe!).
    for (int32_t bid : phys_pages) {
      auto& b = blocks_[static_cast<size_t>(bid)];
      ++b.ref_count;
      b.last_used = ++tick_;
    }

    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int prev_sz = static_cast<int>(st.blocks.size());
    std::vector<int32_t> old_blocks = std::move(st.blocks);
    for (int32_t old_bid : old_blocks) {
      dec_ref_block(old_bid);
    }

    st.blocks.assign(phys_pages.begin(), phys_pages.end());
    st.block_hashes = std::move(new_hashes);
    st.tokens = std::move(new_tokens);
    st.swa_active_start_block = 0;
    const int hi = std::max(prev_sz, static_cast<int>(n_pages));
    if (hi > 0) mark_dirty(slot_id, 0, hi);
    return true;
  }

  // Ensures logical page `lb` of `slot_id` is privately writable (`ref_count == 1 && !sealed`).
  // Performs Copy-on-Write if shared/sealed, returning new physical block ID and setting `*cow_src_out`.
  int32_t ensure_writable_page(int slot_id, int lb, int32_t* cow_src_out = nullptr) {
    if (cow_src_out) *cow_src_out = -1;
    if (slot_id < 0 || slot_id >= max_slots_ || lb < 0) return -1;
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(st.blocks.size());
    while (static_cast<int>(st.blocks.size()) <= lb) {
      const int bid = alloc_block();
      if (bid < 0) return -1;
      st.blocks.push_back(bid);
      st.block_hashes.push_back(0);
    }
    if (static_cast<int>(st.blocks.size()) > old_sz) {
      mark_dirty(slot_id, old_sz, static_cast<int>(st.blocks.size()));
    }
    const int32_t cur_bid = st.blocks[static_cast<size_t>(lb)];
    if (!is_valid_block_id(cur_bid)) return -1;
    auto& b = blocks_[static_cast<size_t>(cur_bid)];
    if (b.ref_count == 1 && !b.sealed) {
      b.last_used = ++tick_;
      return cur_bid;
    }
    const int32_t new_bid = alloc_block();
    if (new_bid < 0) return -1;
    dec_ref_block(cur_bid);
    st.blocks[static_cast<size_t>(lb)] = new_bid;
    for (size_t k = static_cast<size_t>(lb); k < st.block_hashes.size(); ++k) {
      st.block_hashes[k] = 0;
    }
    mark_dirty(slot_id, lb, lb + 1);
    if (cow_src_out) *cow_src_out = cur_bid;
    return new_bid;
  }

  // Exception-safe Zero-Copy COW page mutation with rollback on callback failure.
  template <class CopyPageFn, class UploadBtFn>
  int32_t ensure_writable_page(int slot_id, int lb, CopyPageFn&& copy_page_fn, UploadBtFn&& upload_bt_fn) {
    if (slot_id < 0 || slot_id >= max_slots_ || lb < 0) {
      throw std::runtime_error("PagedKvManager::ensure_writable_page: slot or logical block out of range");
    }
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(st.blocks.size());
    const SlotDirtyRange prev_dirty = st.dirty;
    try {
      while (static_cast<int>(st.blocks.size()) <= lb) {
        const int bid = alloc_block();
        if (bid < 0) throw std::runtime_error("PagedKvManager: out of physical blocks");
        st.blocks.push_back(bid);
        st.block_hashes.push_back(0);
      }
      if (static_cast<int>(st.blocks.size()) > old_sz) {
        mark_dirty(slot_id, old_sz, static_cast<int>(st.blocks.size()));
      }
      const int32_t cur_bid = st.blocks[static_cast<size_t>(lb)];
      if (!is_valid_block_id(cur_bid)) {
        throw std::runtime_error("PagedKvManager::ensure_writable_page: logical block trimmed or invalid");
      }
      auto& b = blocks_[static_cast<size_t>(cur_bid)];
      if (b.ref_count == 1 && !b.sealed) {
        b.last_used = ++tick_;
        if (static_cast<int>(st.blocks.size()) > old_sz) upload_bt_fn(slot_id);
        return cur_bid;
      }
      const int32_t new_bid = alloc_block();
      if (new_bid < 0) throw std::runtime_error("PagedKvManager: out of physical blocks for COW");
      std::vector<uint64_t> prev_hashes(st.block_hashes.begin() + static_cast<std::ptrdiff_t>(lb),
                                        st.block_hashes.end());
      try {
        copy_page_fn(new_bid, cur_bid);
        st.blocks[static_cast<size_t>(lb)] = new_bid;
        for (size_t k = static_cast<size_t>(lb); k < st.block_hashes.size(); ++k) {
          st.block_hashes[k] = 0;
        }
        if (b.ref_count > 0) --b.ref_count;
        b.last_used = ++tick_;
        mark_dirty(slot_id, lb, lb + 1);
        upload_bt_fn(slot_id);
        return new_bid;
      } catch (...) {
        if (st.blocks[static_cast<size_t>(lb)] == new_bid) {
          st.blocks[static_cast<size_t>(lb)] = cur_bid;
          std::copy(prev_hashes.begin(), prev_hashes.end(),
                    st.block_hashes.begin() + static_cast<std::ptrdiff_t>(lb));
          ++b.ref_count;
        }
        dec_ref_block(new_bid);
        throw;
      }
    } catch (...) {
      while (static_cast<int>(st.blocks.size()) > old_sz) {
        const int32_t bid = st.blocks.back();
        st.blocks.pop_back();
        st.block_hashes.pop_back();
        dec_ref_block(bid);
      }
      st.dirty = prev_dirty;
      throw;
    }
  }

  // Frees all blocks held by `slot_id` (retaining sealed blocks in the Radix Cache with `ref_count == 0`).
  void release_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(st.blocks.size());
    for (int bid : st.blocks) {
      dec_ref_block(bid);
    }
    st.blocks.clear();
    st.tokens.clear();
    st.block_hashes.clear();
    st.swa_active_start_block = 0;
    if (old_sz > 0) mark_dirty(slot_id, 0, old_sz);
  }

  // Releases old SWA blocks strictly before `keep_from_pos` (aligned down to block boundary) for `slot_id`
  // so long-context SWA slots recycle old window blocks back to the global pool!
  void trim_swa_prefix(int slot_id, int keep_from_pos) {
    if (slot_id < 0 || slot_id >= max_slots_ || keep_from_pos <= 0) return;
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int keep_blk = keep_from_pos / kKvBlockSize;
    const int dirty_lo = st.swa_active_start_block;
    while (st.swa_active_start_block < keep_blk &&
           st.swa_active_start_block < static_cast<int>(st.blocks.size())) {
      const int bid = st.blocks[static_cast<size_t>(st.swa_active_start_block)];
      dec_ref_block(bid);
      st.blocks[static_cast<size_t>(st.swa_active_start_block)] = -1;
      ++st.swa_active_start_block;
    }
    if (st.swa_active_start_block > dirty_lo) {
      mark_dirty(slot_id, dirty_lo, st.swa_active_start_block);
    }
  }

  // Matches longest zero-copy shared prefix (in full 16-token blocks, leaving at least 1 token to prefill)
  // for `prompt_tokens`, assigns shared physical blocks to `slot_id`, and returns `shared_tokens`.
  // Returns `false` if not enough physical blocks exist to cover the prompt (even after LRU eviction).
  bool prepare_slot_for_prompt(int slot_id,
                               std::span<const int32_t> prompt_tokens,
                               int& out_shared_tokens,
                               bool allow_prefix_share = true) {
    out_shared_tokens = 0;
    if (slot_id < 0 || slot_id >= max_slots_ || prompt_tokens.empty()) return false;
    release_slot(slot_id);

    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int prompt_len = static_cast<int>(prompt_tokens.size());
    const int max_shareable_blocks = allow_prefix_share ? ((prompt_len - 1) / kKvBlockSize) : 0;

    uint64_t parent_h = 0;
    int shared_blocks = 0;
    for (int b_idx = 0; b_idx < max_shareable_blocks; ++b_idx) {
      const int32_t* blk_toks = prompt_tokens.data() + static_cast<size_t>(b_idx) * kKvBlockSize;
      const uint64_t h = hash_block(parent_h, blk_toks, kKvBlockSize);
      int matched_bid = -1;
      auto range = cache_index_.equal_range(h);
      for (auto it = range.first; it != range.second; ++it) {
        const int cand_id = it->second;
        const auto& cb = blocks_[static_cast<size_t>(cand_id)];
        if (cb.valid && cb.sealed && cb.parent_hash == parent_h &&
            std::equal(cb.toks.begin(), cb.toks.end(), blk_toks)) {
          matched_bid = cand_id;
          break;
        }
      }
      if (matched_bid < 0) break;
      auto& mb = blocks_[static_cast<size_t>(matched_bid)];
      ++mb.ref_count;
      mb.last_used = ++tick_;
      st.blocks.push_back(matched_bid);
      st.block_hashes.push_back(h);
      parent_h = h;
      ++shared_blocks;
    }

    out_shared_tokens = shared_blocks * kKvBlockSize;
    if (shared_blocks > 0) {
      st.tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + out_shared_tokens);
      stats_.prefix_hit_blocks += static_cast<uint64_t>(shared_blocks);
      stats_.prefix_hit_tokens += static_cast<uint64_t>(out_shared_tokens);
    }

    const int total_needed_blocks = (prompt_len + kKvBlockSize - 1) / kKvBlockSize;
    const int new_blocks_needed = total_needed_blocks - shared_blocks;
    if (available_blocks() < new_blocks_needed) {
      release_slot(slot_id);
      out_shared_tokens = 0;
      return false;
    }

    for (int i = 0; i < new_blocks_needed; ++i) {
      const int bid = alloc_block();
      if (bid < 0) {
        release_slot(slot_id);
        out_shared_tokens = 0;
        return false;
      }
      st.blocks.push_back(bid);
      st.block_hashes.push_back(0);
    }
    if (!st.blocks.empty()) {
      mark_dirty(slot_id, 0, static_cast<int>(st.blocks.size()));
    }
    return true;
  }

  // Ensures `slot_id` has physical blocks allocated up to logical length `target_len`.
  bool ensure_capacity(int slot_id, int target_len) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int old_sz = static_cast<int>(st.blocks.size());
    const int need_blks = (target_len + kKvBlockSize - 1) / kKvBlockSize;
    while (static_cast<int>(st.blocks.size()) < need_blks) {
      const int bid = alloc_block();
      if (bid < 0) return false;
      st.blocks.push_back(bid);
      st.block_hashes.push_back(0);
    }
    if (static_cast<int>(st.blocks.size()) > old_sz) {
      mark_dirty(slot_id, old_sz, static_cast<int>(st.blocks.size()));
    }
    return true;
  }

  // Records committed tokens `[old_len .. old_len + count)` for `slot_id` and seals any newly completed
  // 16-token blocks into the Radix Prefix Cache (allowing immediate zero-copy sharing with future requests!).
  void commit_tokens(int slot_id, std::span<const int32_t> new_tokens, bool cacheable = true) {
    if (slot_id < 0 || slot_id >= max_slots_ || new_tokens.empty()) return;
    auto& st = slots_[static_cast<size_t>(slot_id)];
    const int old_len = static_cast<int>(st.tokens.size());
    st.tokens.insert(st.tokens.end(), new_tokens.begin(), new_tokens.end());
    const int new_len = static_cast<int>(st.tokens.size());
    if (!cacheable) return;

    const int first_unsealed_blk = old_len / kKvBlockSize;
    const int completed_blks = new_len / kKvBlockSize;
    for (int b_idx = first_unsealed_blk; b_idx < completed_blks; ++b_idx) {
      if (b_idx >= static_cast<int>(st.blocks.size())) break;
      const int bid = st.blocks[static_cast<size_t>(b_idx)];
      if (bid < 0 || bid >= num_blocks_) break;
      auto& blk = blocks_[static_cast<size_t>(bid)];
      if (blk.sealed) continue;
      const uint64_t parent_h = (b_idx > 0) ? st.block_hashes[static_cast<size_t>(b_idx - 1)] : 0ULL;
      if (b_idx > 0 && parent_h == 0ULL) break;  // Never seal downstream block with broken/unsealed parent!
      const int32_t* ptr = st.tokens.data() + static_cast<size_t>(b_idx) * kKvBlockSize;
      const uint64_t h = hash_block(parent_h, ptr, kKvBlockSize);
      blk.valid = true;
      blk.sealed = true;
      blk.hash = h;
      blk.parent_hash = parent_h;
      blk.last_used = ++tick_;
      std::copy_n(ptr, kKvBlockSize, blk.toks.begin());
      st.block_hashes[static_cast<size_t>(b_idx)] = h;
      cache_index_.emplace(h, bid);
    }
  }

  // Returns physical KV row index for `(slot_id, logical_pos)`.
  int physical_row(int slot_id, int logical_pos) const {
    if (slot_id < 0 || slot_id >= max_slots_ || logical_pos < 0) return -1;
    const auto& st = slots_[static_cast<size_t>(slot_id)];
    const int b_idx = logical_pos / kKvBlockSize;
    if (b_idx < 0 || b_idx >= static_cast<int>(st.blocks.size())) return -1;
    const int bid = st.blocks[static_cast<size_t>(b_idx)];
    if (bid < 0) return -1;
    return bid * kKvBlockSize + (logical_pos % kKvBlockSize);
  }

  const std::vector<int32_t>& slot_block_table(int slot_id) const {
    return slots_[static_cast<size_t>(slot_id)].blocks;
  }

  int available_blocks() const {
    int avail = static_cast<int>(free_list_.size());
    for (const auto& b : blocks_) {
      if (b.valid && b.ref_count == 0) ++avail;
    }
    return avail;
  }

  PagedKvStats stats() const {
    PagedKvStats s = stats_;
    s.blocks_total = num_blocks_;
    s.blocks_active = 0;
    s.blocks_cached = 0;
    s.blocks_free = static_cast<int>(free_list_.size());
    for (const auto& b : blocks_) {
      if (b.ref_count > 0) ++s.blocks_active;
      else if (b.valid && b.sealed) ++s.blocks_cached;
    }
    return s;
  }

 private:
  struct Block {
    bool valid = false;
    bool sealed = false;
    int ref_count = 0;
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint64_t last_used = 0;
    std::array<int32_t, kKvBlockSize> toks{};
  };

  struct SlotState {
    std::vector<int32_t> blocks;
    std::vector<int32_t> tokens;
    std::vector<uint64_t> block_hashes;
    int swa_active_start_block = 0;
    SlotDirtyRange dirty{};
  };

  void mark_dirty(int slot_id, int lo, int hi) noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    lo = std::max(0, lo);
    hi = std::max(lo, hi);
    if (lo >= hi) return;
    auto& dr = slots_[static_cast<size_t>(slot_id)].dirty;
    if (dr.empty()) {
      dr.lo = lo;
      dr.hi = hi;
    } else {
      dr.lo = std::min(dr.lo, lo);
      dr.hi = std::max(dr.hi, hi);
    }
  }

  void dec_ref_block(int32_t bid) {
    if (bid < 0 || bid >= num_blocks_) return;
    auto& b = blocks_[static_cast<size_t>(bid)];
    if (b.ref_count > 0) {
      --b.ref_count;
      b.last_used = ++tick_;
      if (b.ref_count == 0 && !b.sealed) {
        b.valid = false;
        free_list_.push_back(bid);
      }
    }
  }

  void remove_from_cache_index(int bid, uint64_t h) {
    auto range = cache_index_.equal_range(h);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second == bid) {
        cache_index_.erase(it);
        return;
      }
    }
  }

  int alloc_block() {
    if (!free_list_.empty()) {
      const int bid = free_list_.back();
      free_list_.pop_back();
      auto& b = blocks_[static_cast<size_t>(bid)];
      b = Block{};
      b.valid = true;
      b.ref_count = 1;
      b.last_used = ++tick_;
      ++stats_.block_allocs;
      return bid;
    }
    // Evict LRU unreferenced cached block (`ref_count == 0`).
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < num_blocks_; ++i) {
      const auto& b = blocks_[static_cast<size_t>(i)];
      if (b.valid && b.ref_count == 0 && b.last_used < best_tick) {
        best_tick = b.last_used;
        victim = i;
      }
    }
    if (victim < 0) return -1;
    auto& vb = blocks_[static_cast<size_t>(victim)];
    if (vb.sealed) remove_from_cache_index(victim, vb.hash);
    vb = Block{};
    vb.valid = true;
    vb.ref_count = 1;
    vb.last_used = ++tick_;
    ++stats_.block_evictions;
    ++stats_.block_allocs;
    return victim;
  }

  int num_blocks_ = 0;
  int max_slots_ = 1;
  int max_blocks_per_slot_ = 1;
  int n_layers_ = 1;
  bool collapse_2d_ = true;
  uint64_t tick_ = 1;
  std::vector<Block> blocks_;
  std::vector<int32_t> free_list_;
  std::unordered_multimap<uint64_t, int> cache_index_;
  std::vector<SlotState> slots_;
  PagedKvStats stats_{};
};

}  // namespace axd::engine
