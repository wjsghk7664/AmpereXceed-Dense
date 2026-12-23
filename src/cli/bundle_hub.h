#pragma once
// Zero-friction CLI Model Bundle Auto-Discovery, HuggingFace Hub Pull/Cache,
// Config File (.json / .toml) Loader, and Strict Flag Parsing for AmpereXceed-Dense (`axd`).
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace axd::cli {

enum class GgufRole : uint8_t {
  Unknown = 0,
  MainModel = 1,
  DFlashDrafter = 2,
  VisionMmproj = 3,
  LoraAdapter = 4,
};

struct DiscoveredBundle {
  std::string id;                   // Clean model ID (alias / stem / repo name)
  std::string display_name;         // Human-friendly label
  std::filesystem::path main_path;  // Primary GGUF (shard 1 for split GGUF) or official FITQ 1.0 `.fitq`
  std::vector<std::filesystem::path> shard_paths;  // Exact verified shard paths (`1..num_shards`), or `{main_path}`
  std::filesystem::path drafter_path;
  std::vector<std::filesystem::path> drafter_shard_paths;
  std::filesystem::path mmproj_path;
  std::vector<std::filesystem::path> mmproj_shard_paths;
  uint64_t main_bytes = 0;
  uint64_t drafter_bytes = 0;
  uint64_t mmproj_bytes = 0;
  int num_shards = 1;
  std::string family;
  std::string quant_hint;
  std::string source_dir;
};

struct HfRepoSpec {
  bool valid = false;
  std::string org;
  std::string repo;
  std::string revision;  // Optional `@revision` / `@tag` / `@sha` (empty -> default branch)
  std::string filter;    // Optional `:tag` / quant / filename filter (e.g. `FITQ` or `Q4_K_M`)

  std::string repo_id() const { return org + "/" + repo; }
  std::string cache_slug() const { return org + "__" + repo; }
};

struct PullOptions {
  bool verify_sha256 = true;
  bool quiet = false;
  bool auto_drafter = true;
  bool auto_vision = true;
  std::filesystem::path cache_dir;  // Empty -> `default_axd_cache_dir()`
  std::string hf_token;             // Empty -> reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`
};

// Default local model cache directory: `$AXD_CACHE_DIR`, else `%LOCALAPPDATA%\axd\models` (Windows)
// or `$XDG_CACHE_HOME/axd/models` / `$HOME/.cache/axd/models` (POSIX).
std::filesystem::path default_axd_cache_dir();

// Parses `hf:org/repo[:filter]`, `hf://org/repo[:filter]`, `https://huggingface.co/org/repo`,
// or bare `org/repo[:filter]` (when `allow_bare == true` and not an existing local path).
// Validates strict character sets and rejects path traversal (`..`, slashes, leading `-`).
HfRepoSpec parse_hf_spec(std::string_view raw, bool allow_bare = true);

// Classifies a GGUF or FITQ 1.0 (`.fitq`) file into MainModel / DFlashDrafter / VisionMmproj / LoraAdapter
// using lightweight container header metadata + filename heuristics.
GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch = nullptr,
                            std::string* out_quant_hint = nullptr);

// Pure header-only GGUF role classification from a (possibly truncated, e.g. HTTP Range) header prefix buffer.
// Never falls back to filename-only guessing; returns `GgufRole::Unknown` if header metadata is absent/truncated
// before role-determining keys appear.
GgufRole classify_gguf_role_from_header_bytes(const uint8_t* data,
                                              size_t len,
                                              std::string_view filename,
                                              std::string* out_arch = nullptr);

// Header-only GGUF role classification reading only the leading header bytes of a local file (returns
// `GgufRole::Unknown` on non-GGUF / unreadable files instead of trusting filename heuristics).
GgufRole classify_gguf_role_from_file_header(const std::filesystem::path& path,
                                             std::string* out_arch = nullptr);

// Discovers a runnable model bundle from either:
//   - a single `.gguf` or `.fitq` file (auto-finding sibling DFlash drafter & Vision mmproj in its folder), OR
//   - a directory (grouping split GGUFs, recognizing `.fitq` / `model.fitq`, and picking the best-fitting MainModel + DFlash + Vision).
// When `avail_vram_bytes > 0`, prefers quants/drafters that fit VRAM cleanly.
DiscoveredBundle discover_model_bundle(const std::filesystem::path& path_or_dir,
                                       uint64_t avail_vram_bytes = 0,
                                       std::string_view preferred_filter = "",
                                       bool auto_drafter = true,
                                       bool auto_vision = true);

// Scans one or more directories (including 1-level subdirectories) and returns all runnable model bundles
// (used by `axd list` and Router Mode `axd serve --models-dir`).
std::vector<DiscoveredBundle> discover_all_models_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          uint64_t avail_vram_bytes = 0);

// Downloads (or resumes from cache) a HuggingFace GGUF/FITQ repo/bundle using zero-dependency argv-safe `curl`
// with optional SHA-256 verification against `SHA256SUMS.txt`, returning the discovered runnable bundle.
DiscoveredBundle pull_hf_model(const HfRepoSpec& spec, const PullOptions& opts = {});

// Lists all cached bundles in `cache_dir` (defaults to `default_axd_cache_dir()`).
std::vector<DiscoveredBundle> list_cached_bundles(const std::filesystem::path& cache_dir = {});

// Removes a cached bundle matching `query` (slug, `org/repo`, or model ID). Returns true if removed.
bool remove_cached_bundle(std::string_view query, const std::filesystem::path& cache_dir = {});

// Computes lowercase hex SHA-256 of a file (pure C++20 FIPS 180-4, zero external dependencies).
std::string sha256_file_hex(const std::filesystem::path& path);

// Transactionally commits staged temp files `{tmp_path, dst_path}` into place (and optionally
// invalidates/removes obsolete sidecar paths in `removals`) with backup + rollback:
// never deletes live targets before replacement, and restores all prior targets & sidecars if any step fails.
void commit_staged_files_atomic(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& swaps,
    const std::vector<std::filesystem::path>& removals = {});

// Expands any selected split GGUF shard filename (`*-NNNNN-of-MMMMM.gguf`) to the full `1..MMMMM`
// shard group from `all_repo_files`, validating shard completeness (`1..MMMMM` all present) and
// rejecting duplicate shard indices (e.g. `.gguf` + `.GGUF`).
std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected);

struct SplitAuditResult {
  bool has_duplicate_shard = false;
  bool has_incomplete_group = false;
  std::vector<std::string> duplicate_groups;
  std::vector<std::string> incomplete_groups;
};

// Audits split GGUF filenames for duplicate shard indices (e.g. `m-00002-of-00002.gguf` + `.GGUF`)
// and missing/out-of-range shard indices.
SplitAuditResult audit_split_filenames(const std::vector<std::string>& filenames);

// For HuggingFace repos where a `.fitq` weight file is selected, ensures `tokenizer.json` exists in
// the same pinned revision tree and returns all companion metadata filenames to download atomically.
// Throws if `has_selected_fitq` is true and `tokenizer.json` is absent.
std::vector<std::string> select_fitq_required_companions(
    const std::vector<std::string>& all_repo_files,
    bool has_selected_fitq,
    std::string_view repo_id,
    std::string_view revision = "");

// Builds the HuggingFace model metadata API URL honoring an optional `@revision` / `@tag` / `@sha`.
std::string build_hf_metadata_url(const HfRepoSpec& spec);

// Returns the effective revision identifier to verify during offline cache fallback:
// when metadata lookup already resolved an immutable commit SHA (`has_immutable_rev == true`),
// enforces that exact resolved commit SHA instead of the mutable tag/branch name.
std::string effective_offline_revision(std::string_view requested_rev,
                                       std::string_view resolved_commit_sha,
                                       bool has_immutable_rev);

// Returns true if an existing `.axd_rev` sidecar needs to be updated atomically under the repo lock:
// checks BOTH first-field commit SHA against `resolved_commit_sha` (when immutable) AND explicit tag match.
bool sidecar_needs_provenance_refresh(std::string_view existing_sidecar,
                                      uint64_t expected_file_size,
                                      std::string_view resolved_commit_sha,
                                      bool has_immutable_rev,
                                      std::string_view requested_rev);

// R4 P1-7: Atomically commits refreshed `.axd_rev` sidecars under `RepoPullLock` ONLY AFTER
// re-validating every live cached file under the lock! Returns `StaleAfterLock` if any file was
// replaced by a concurrent pull before the lock was acquired so the caller falls through to download.
enum class SidecarRefreshStatus : uint8_t {
  Committed = 0,
  StaleAfterLock = 1,
  ReadOnlySkipped = 2,
};

SidecarRefreshStatus refresh_cached_sidecars_under_lock(
    const std::filesystem::path& repo_dir,
    const std::function<bool()>& recheck_all_valid_under_lock,
    const std::function<std::vector<std::pair<std::string, std::string>>()>& collect_sidecar_updates,
    const std::function<void()>& before_lock_hook = {});

// Validates offline cached bundle provenance against an explicitly requested `@revision` / `@tag` / `@sha`
// (or resolved commit SHA), and verifies intra-bundle commit consistency across main weights, FITQ
// `tokenizer.json` + present loader configs (`config.json`, `tokenizer_config.json`, `generation_config.json`),
// and enabled companions (drafter & mmproj + their shards) even when `requested_rev` is empty.
void validate_offline_cached_revision(const std::filesystem::path& repo_dir,
                                      const DiscoveredBundle& bundle,
                                      std::string_view requested_rev);

// Shared offline discovery + revision validation used by `pull_hf_model()` offline fallback (honoring
// `auto_drafter` / `auto_vision` so disabled companions like `--no-vision` / `--no-drafter` are not selected
// or checked for revision consistency).
DiscoveredBundle discover_and_validate_offline_bundle(const std::filesystem::path& repo_dir,
                                                      std::string_view preferred_filter,
                                                      std::string_view requested_rev,
                                                      bool auto_drafter = true,
                                                      bool auto_vision = true);

// Validates intra-bundle revision consistency for a bundle loaded from a local path or Router Mode catalog.
// Plain unmanaged local directories (no `.axd_rev`/`.vx_rev` provenance sidecars on active bundle files) pass
// untouched; managed HF cache directories require every active loaded file in that same directory (main
// weights/shards, FITQ `tokenizer.json` + present `config.json`/`tokenizer_config.json`/`generation_config.json`,
// and enabled same-directory companions + their shards) to share one identical commit SHA.
void validate_managed_cache_bundle_consistency(const DiscoveredBundle& bundle,
                                               bool require_fitq_tokenizer = true);

// Single source of truth for whether CLI flags disable companion drafter discovery/validation/loading.
inline bool is_drafter_disabled_by_cli(bool no_drafter, int spec_m) noexcept {
  return no_drafter || (spec_m == 1);
}

// Audits local FITQ loader config JSON files (`config.json`, `tokenizer_config.json`, `generation_config.json`)
// present in `repo_dir` that are absent from `selected_remote_names`:
// - `managed_stale`: files confirmed via `.axd_rev`/`.vx_rev` sidecar (valid commit SHA + matching size/hash)
//   to be unmodified artifacts of an earlier pull, safe to remove atomically on revision transition.
// - `unmanaged_conflicts`: user-authored (no sidecar) or locally modified config JSONs — NEVER auto-deleted!
struct FitqStaleConfigAudit {
  std::vector<std::filesystem::path> managed_stale;
  std::vector<std::filesystem::path> unmanaged_conflicts;
};

FitqStaleConfigAudit audit_stale_fitq_configs(const std::filesystem::path& repo_dir,
                                              const std::vector<std::string>& selected_remote_names,
                                              std::string_view target_commit_sha = "");

// Selects remote GGUF/FITQ filenames for online `pull_hf_model`, honoring `:filter` as well as
// `auto_drafter` / `auto_vision` so disabled companions (`--no-drafter`, `--spec-m 1`, `--no-vision`)
// are not pulled unnecessarily. When `out_ambiguous_vision_cands` is non-null, records any
// non-filter-matched files included solely via the ambiguous `"vision"` filename heuristic (requiring
// GGUF header confirmation before downloading or refreshing `.axd_rev`!).
std::vector<std::string> select_remote_weight_filenames(
    const std::vector<std::string>& all_weight_names,
    std::string_view filter,
    bool auto_drafter,
    bool auto_vision,
    std::string_view repo_id = "",
    std::vector<std::string>* out_filter_matched = nullptr,
    std::vector<std::string>* out_ambiguous_vision_cands = nullptr);

// Header-verifies ambiguous heuristic `vision` candidates (both cached locally and via optional remote
// Range header probe) BEFORE downloading or refreshing `.axd_rev`, dropping any non-filter-matched
// `MainModel` (or non-vision file) — including full split GGUF groups probed via shard 1!
std::vector<std::string> filter_ambiguous_vision_candidates(
    const std::vector<std::string>& expanded_names,
    const std::vector<std::string>& filter_matched_names,
    const std::vector<std::string>& ambiguous_vision_cands,
    const std::filesystem::path& repo_dir,
    const std::function<GgufRole(std::string_view filename)>& remote_role_probe = {},
    const std::unordered_map<std::string, uint64_t>* remote_sizes = nullptr);

// Unified online weight selection + direct split-group expansion + ambiguous vision header filtering +
// split completeness validation used directly by `pull_hf_model()`.
// Expands direct `:filter` split groups BEFORE filtering and before constructing `remaining_ambig_names`
// so sibling shards of a partially matched split GGUF (e.g. `:Q4_K_M-00001`) are ALWAYS protected as
// direct matches and NEVER pruned; also filters unselected ambiguous quantizations BEFORE checking
// split completeness so an incomplete unselected remote quantization cannot block a healthy `:filter` pull.
struct RemoteWeightPullPlan {
  std::vector<std::string> selected_names;         // Final split-validated weight filenames to pull/verify
  std::vector<std::string> direct_matched_names;   // Direct `:filter` matches expanded to full split groups
  std::vector<std::string> remaining_ambig_names;  // Non-direct ambiguous `vision` candidates for post-stage check
};

RemoteWeightPullPlan plan_remote_weight_pull(
    const std::vector<std::string>& all_weight_names,
    std::string_view filter,
    bool auto_drafter,
    bool auto_vision,
    std::string_view repo_id,
    const std::filesystem::path& repo_dir,
    const std::function<GgufRole(std::string_view filename)>& remote_role_probe = {},
    const std::unordered_map<std::string, uint64_t>* remote_sizes = nullptr);

// Defense-in-depth post-stage filter: removes any non-filter-matched ambiguous heuristic `vision`
// candidate whose staged/live GGUF header does NOT classify as `VisionMmproj`, deleting its staged
// temp files so a non-selected `MainModel` can NEVER be committed or overwrite its `.axd_rev`.
void prune_non_vision_ambiguous_staged(
    const std::filesystem::path& repo_dir,
    const std::vector<std::string>& ambiguous_remaining_names,
    const std::unordered_map<std::string, std::filesystem::path>& staged_or_live_path,
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& staged_swaps,
    std::vector<std::filesystem::path>& staged_removals,
    std::vector<std::filesystem::path>& temp_meta_files,
    std::vector<std::filesystem::path>& verified_selected_paths);

// Resolves the startup default model's catalog ID in Router Mode (`--models-dir`):
// 1) Matches `primary_bundle.main_path` against `catalog` by OS canonical path FIRST, reusing its
//    existing catalog ID (unless `explicit_alias` is provided and does not collide with another file).
// 2) If outside `catalog`, rejects collisions against a different canonical file in `catalog` instead
//    of silently overwriting that catalog entry.
std::string resolve_router_primary_model_id(const std::vector<DiscoveredBundle>& catalog,
                                            const DiscoveredBundle& primary_bundle,
                                            std::string_view explicit_alias,
                                            bool* out_already_in_catalog = nullptr);

// Resolves the expected 64-hex SHA-256 from `SHA256SUMS.txt` and HuggingFace Git LFS `lfs.oid`.
// Throws immediately if both sources are present and disagree (preventing mixed-revision reuse).
std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename);

// Validates that a file to be downloaded/installed has EITHER a 64-hex cryptographic SHA-256
// checksum OR an immutable provenance token (`rev|oid|size`), throwing if both are absent.
void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename);

// Loads flat/sectioned `.json` or `.toml` config file into normalized lowercase snake_case keys
// (e.g., `ctx`, `max_slots`, `kv_mode`, `host`, `port`, `api_key`, `model`, `drafter`, `mmproj`, ...).
// Accepts `[serve]`, `[server]`, and `[axd]` sections.
std::unordered_map<std::string, std::string> load_axd_config_file(const std::filesystem::path& path);

// Strict numeric CLI parsers that always name the offending flag on error.
inline constexpr int kMaxBenchServeConcurrency = 4096;

int parse_int_flag(std::string_view raw, std::string_view flag_name, int min_v, int max_v);
std::vector<int> parse_int_csv_flag(std::string_view csv, std::string_view flag_name, int min_v, int max_v);
float parse_float_flag(std::string_view raw, std::string_view flag_name, float min_v, float max_v);
uint64_t parse_u64_flag(std::string_view raw, std::string_view flag_name, uint64_t min_v, uint64_t max_v);

// Parses `--ctx` value: `"auto"` sets `out_auto = true` (returning 32768 fallback), otherwise validates `[128, 4194304]`.
int parse_ctx_flag(std::string_view raw, std::string_view flag_name, bool& out_auto);

// Parses `--tensor-split` / `--gpu-share` value: `"auto"` returns empty vector (auto VRAM proportional),
// otherwise parses positive comma- or colon-separated weights (e.g. `"75,25"` or `"75:25"`).
std::vector<float> parse_tensor_split_flag(std::string_view raw, bool& out_auto);

// Returns the closest known flag within edit distance <= 3 (empty if none close).
std::string suggest_closest_flag(std::string_view unknown_flag,
                                 const std::vector<std::string_view>& known_flags);

}  // namespace axd::cli
