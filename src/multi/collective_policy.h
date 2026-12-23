#pragma once
// Variable-Topology Collective Dispatch Policy for AmpereXceed-Dense (`sm_80` / `sm_86`).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under AXD_CUDA=OFF).
//
// Dispatches multi-GPU decode/verify collectives across:
//   - SingleGpu / UnifiedMemory : local bypass (0 P2P alloc, 0 sync)
//   - PipelineHop               : PP stage handoff
//   - HostMailbox               : Block-Scaled Coalesced 128-bit `LL128-F16` (or exact `LL128-F32`) Host-Ring
//                                 (1 KB coalesced PCIe bursts + 1 cacheline flag/512 elems: 4x less PCIe traffic
//                                 & 64x fewer polling threads than LL8-FP32!)
//   - PcieP2P                   : Block-Scaled Coalesced 128-bit `LL128-F16` Direct-Push to Peer VRAM
//                                 (0 host RAM bounce, local VRAM polling, 0 PCIe read-polling traffic!)
//   - NvLinkMesh                : High-CTA Direct-Push `LL128-F16` / `LL16-F16` NVLink collective
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "multi/exec_topology.h"

namespace axd::multi {

enum class CollectivePath : uint8_t {
  BypassLocal = 0,
  PipelineLink,
  HostRingLl128,
  PcieP2pLl128,
  NvLinkLl128Push,
  BulkRowScaledF16
};

struct CollectivePlan {
  CollectivePath path = CollectivePath::BypassLocal;
  bool use_low_precision_wire = false;  // block-scaled symmetric F16 wire (2x less bandwidth) vs exact FP32
  bool use_direct_push = false;         // direct peer VRAM push (P2P / NVLink) vs mapped host ring
  int cta_cap = 0;
  int peer_count = 0;
};

inline bool allow_symmetric_wire_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_f16_on = true) noexcept {
  return env_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

inline constexpr int64_t kHostMailboxLl128MaxElems = 28672;  // Tier-1 1-CTA LL128 crossover (M=1..4 @ D=6656); above uses Host-DMA
inline constexpr int64_t kP2p1CtaMaxElems = 16384;           // Tier-1 1-CTA single-flag Direct-Push P2P (M=1..2 @ D=6656, M=1..8 @ D=2048)
inline constexpr int64_t kPcieP2pBoundedMaxElems = 131072;   // Tier-2 <=16-CTA Direct-Push PCIe P2P; above uses Tier-3 P2P Hardware DMA
inline constexpr int64_t kNvLinkP2pBoundedMaxElems = 524288; // Tier-2 <=32-CTA Direct-Push NVLink P2P; above uses Tier-3 P2P Hardware DMA
inline constexpr int64_t kPcieP2pBoundedF32MaxElems = 65536;
inline constexpr int64_t kNvLinkP2pBoundedF32MaxElems = 262144;
inline constexpr int kPcieP2pCtaCap = 16;
inline constexpr int kNvLinkP2pCtaCap = 32;
inline constexpr int64_t kP2pLl128F16MaxElems = kNvLinkP2pBoundedMaxElems;
inline constexpr int64_t kP2pLl128F32MaxElems = kNvLinkP2pBoundedF32MaxElems;

inline int collective_cta_cap_for_topology(const ExecTopologyDesc& topo,
                                           int total_blks,
                                           int max_nvlink_ctas = kNvLinkP2pCtaCap) noexcept {
  if (topo.world < 2 || total_blks <= 0) return 0;
  const int sms = std::max(1, topo.effective_collective_sm_count());
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    const int cap = std::max(1, std::min({kPcieP2pCtaCap, topo.recommended_p2p_cta_cap(), sms}));
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    const int cap = std::max(1, std::min({kNvLinkP2pCtaCap, max_nvlink_ctas, sms}));
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::HostMailbox) {
    return std::min(total_blks, std::min(sms, 32));
  }
  return 0;
}

inline CollectivePlan plan_dense_collective(const ExecTopologyDesc& topo,
                                            int M,
                                            int D,
                                            bool exact_fp32,
                                            bool require_batch_invariance,
                                            bool verify,
                                            bool env_f16_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu ||
      topo.link_kind == CommLinkKind::UnifiedMemory) {
    plan.path = CollectivePath::BypassLocal;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    return plan;
  }

  const bool low_prec_ok = allow_symmetric_wire_f16(!exact_fp32, require_batch_invariance, verify, env_f16_on);
  const int64_t total_elems = static_cast<int64_t>(std::max(0, M)) * static_cast<int64_t>(std::max(0, D));
  const int total_blks = static_cast<int>((total_elems + 8191) / 8192);
  int64_t ll128_cap = kHostMailboxLl128MaxElems;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    ll128_cap = low_prec_ok ? kPcieP2pBoundedMaxElems : kPcieP2pBoundedF32MaxElems;
  } else if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    ll128_cap = low_prec_ok ? kNvLinkP2pBoundedMaxElems : kNvLinkP2pBoundedF32MaxElems;
  }

  plan.use_low_precision_wire = low_prec_ok;
  if (total_elems <= 0 || total_elems > ll128_cap) {
    plan.path = CollectivePath::BulkRowScaledF16;
    plan.use_direct_push = (topo.link_kind == CommLinkKind::PcieP2P || topo.link_kind == CommLinkKind::NvLinkMesh);
    plan.cta_cap = std::max(1, M);
    return plan;
  }

  if (topo.link_kind == CommLinkKind::HostMailbox) {
    plan.path = CollectivePath::HostRingLl128;
    plan.use_direct_push = false;
    plan.cta_cap = 1;  // Tier-1 single-CTA single-flag LL128 matching Fitq1Tp2Backend
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    plan.path = CollectivePath::PcieP2pLl128;
    plan.use_direct_push = true;
    plan.cta_cap = (total_elems <= kP2p1CtaMaxElems)
                       ? 1
                       : collective_cta_cap_for_topology(topo, std::max(2, total_blks), kPcieP2pCtaCap);
    return plan;
  }

  plan.path = CollectivePath::NvLinkLl128Push;
  plan.use_direct_push = true;
  plan.cta_cap = (total_elems <= kP2p1CtaMaxElems)
                     ? 1
                     : collective_cta_cap_for_topology(topo, std::max(2, total_blks), kNvLinkP2pCtaCap);
  return plan;
}

// Process-wide directed-pair `(src_dev, peer_dev)` CUDA Peer Access reference counter.
// Prevents Engine A teardown or topology probes from disabling Peer Access still held by Engine B,
// and never disables Peer Access that was already enabled externally before `ref_count` went `0 -> 1`.
enum class PeerEnableOutcome : uint8_t {
  EnabledNow = 0,
  AlreadyEnabled = 1,
  Failed = 2
};

class PeerAccessLedger {
 public:
  template <class EnableFn>
  bool acquire(int src_dev, int peer_dev, EnableFn&& enable_fn) {
    if (src_dev == peer_dev) return false;
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second.ref_count > 0) {
      ++it->second.ref_count;
      return true;
    }
    const PeerEnableOutcome rc = enable_fn(src_dev, peer_dev);
    if (rc == PeerEnableOutcome::Failed) return false;
    entries_[key] = Entry{1, rc == PeerEnableOutcome::EnabledNow};
    return true;
  }

  template <class DisableFn>
  void release(int src_dev, int peer_dev, DisableFn&& disable_fn) noexcept {
    if (src_dev == peer_dev) return;
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.ref_count <= 0) return;
    --it->second.ref_count;
    if (it->second.ref_count == 0) {
      const bool should_disable = it->second.owned_by_pool;
      entries_.erase(it);
      if (should_disable) {
        try {
          disable_fn(src_dev, peer_dev);
        } catch (...) {
        }
      }
    }
  }

  int ref_count(int src_dev, int peer_dev) const {
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    return (it == entries_.end()) ? 0 : it->second.ref_count;
  }

 private:
  struct Entry {
    int ref_count = 0;
    bool owned_by_pool = false;
  };
  static constexpr uint64_t pair_key(int a, int b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
  }
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Entry> entries_;
};

}  // namespace axd::multi
