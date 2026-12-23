#pragma once
// 3-Way + VRAM-Gated GeGLU Sparse Hybrid Split Planner for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Major v0.2 Speed Upgrades:
//   1. Memory-Controller NUMA Node Discovery: automatically sums ONLY local-DRAM NUMA nodes (e.g. Nodes 0 + 2 = 52.0 GB/s
//      on Threadripper 2970WX, avoiding IO-less Compute Dies 1 & 3 Infinity Fabric contention!) + `vpmaddubsw` INT8 AVX2 rate.
//   2. Tight AmpereXceed-proven 512 MiB WDDM safety margin + default INT8 KV cache + exact 2-layer DMA ping-pong sizing
//      -> rescues +1.85 GiB of extra weight VRAM on a 12 GB RTX 3060!
//   3. Sensitivity-Aware Mixed-Tier Placement: pins 100% of Global full-attention layers' FFNs in VRAM first before placing
//      Local SWA FFNs, minimizing spill bytes.
//   4. Optional VRAM-Gated GeGLU Dynamic Sparsity ("Runtime MoEification"): keeps `W_gate_cpu` (`1/3` of CPU FFN) in VRAM
//      so GPU filters active GeGLU channels and CPU only reads `up + down^T` slabs for active neurons (`~30-45%`)!
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "model/dense_model.h"
#include "probe/probe.h"

namespace axd::plan {

enum class ParallelPref : uint8_t {
  Auto = 0,
  TensorParallel = 1,
  Pipeline = 2,
};

enum class TpLinkMode : uint8_t {
  Auto = 0,
  P2P = 1,
  Host = 2,
};

inline ParallelPref parse_parallel_pref(std::string_view s) {
  if (s == "auto" || s.empty()) return ParallelPref::Auto;
  if (s == "tp" || s == "tp2" || s == "tensor") return ParallelPref::TensorParallel;
  if (s == "pp" || s == "pipeline") return ParallelPref::Pipeline;
  vx::fail("Unknown --parallel '{}' (expected auto, tp, or pp)", s);
}

inline TpLinkMode parse_tp_link_mode(std::string_view s) {
  if (s == "auto" || s.empty()) return TpLinkMode::Auto;
  if (s == "p2p" || s == "nvlink") return TpLinkMode::P2P;
  if (s == "host" || s == "ring") return TpLinkMode::Host;
  vx::fail("Unknown --tp-link '{}' (expected auto, p2p, or host)", s);
}

inline void validate_parallel_devices(ParallelPref parallel_pref,
                                      std::span<const int> devices,
                                      std::string_view context) {
  if (parallel_pref == ParallelPref::TensorParallel) {
    if (devices.size() != 2 || devices[0] == devices[1]) {
      vx::fail("{}: --parallel tp requires exactly 2 distinct GPUs (e.g. --devices 0,1), got {} device(s)",
               context, devices.size());
    }
  }
}

inline bool model_heads_tp2_compatible(const model::DenseModelSpec& m) noexcept {
  if (m.layers.empty()) return false;
  for (const auto& ls : m.layers) {
    if (ls.n_head < 2 || (ls.n_head % 2) != 0) return false;
    // TP=2 shards Q heads 50/50 across ranks; replicating KV heads is exact only when n_head_kv == 1 (MQA).
    if (ls.n_head_kv > 1 && (ls.n_head_kv % 2) != 0) return false;
  }
  return true;
}

struct HardwareEnvelope {
  std::string gpu_name = "NVIDIA GeForce RTX 3060 (sm_86)";
  int cc_major = 8;
  int cc_minor = 6;
  bool is_wddm = true;
  uint64_t vram_total_bytes = 12ull * 1024 * 1024 * 1024;
  uint64_t vram_free_bytes = 11500ull * 1024 * 1024;
  uint64_t host_ram_avail_bytes = 46ull * 1024 * 1024 * 1024;
  double gddr_bw_gbs = 328.0;
  double pcie_h2d_bw_gbs = 13.0;
  double cpu_avx2_bw_gbs = 50.0;   // Effective Dual-Memory-Die NUMA + vpmaddubsw INT8 AVX2 BW
  int cpu_workers = 12;            // DRAM-local physical cores (e.g. 12 on 2970WX Nodes {0, 2})
  int cpu_total_phys_cores = 12;   // ALL physical cores (e.g. 24 on 2970WX for M >= 3 compute-bound AVX2!)
  std::vector<int> active_numa_nodes;  // Memory-controller NUMA nodes selected for striping (e.g. {0, 2} on 2970WX)
};

struct PlanOptions {
  int max_context = 8192;
  int max_slots = 1;                     // Number of concurrent KV cache slots (1..32; >1 enables Continuous Batching)
  int paged_kv_pool_tokens = 0;          // 0 = auto dynamic paged KV pool when max_slots > 1; >0 = explicit total pool tokens
  int spec_window_m = 16;
  bool kv_fp8_or_q8 = true;              // v0.2 default ON: INT8 KV (+fp16 head scale) rescues ~650+ MiB VRAM!
  bool kv_fp4 = false;                   // NVFP4-E2M1 + FWHT-32 4-bit KV cache (-44.6% VRAM vs INT8, -72% vs FP16!)
  bool unified_global_kv = true;
  std::vector<int> devices;              // Multi-GPU CUDA ordinals (empty/1 = single GPU, 2 = TP=2 or PP, >2 = PP)
  std::vector<uint64_t> device_vram_free_bytes; // Optional per-device usable VRAM for multi-GPU sharding
  std::vector<float> tensor_split;       // Optional manual multi-GPU PP layer split weights (e.g. {75, 25}; empty = auto)
  ParallelPref parallel_pref = ParallelPref::Auto;
  TpLinkMode tp_link_mode = TpLinkMode::Auto;
  int tp_world = 1;                      // 1 = single GPU or PP, 2 = 2-GPU Tensor Parallelism (`TP=2`)
  bool tp_p2p = false;                   // True when TP=2 peers report direct bidirectional P2P (PCIe P2P or NVLink)
  bool tp_nvlink = false;                // True when TP=2 peers communicate over fast NVLink (>= 50 GB/s)
  bool tp_keep_full_head_on_rank0 = false;  // True when Rank 0 retains full [0, n_vocab) LM head for TP=1 DFlash sharing
  uint64_t drafter_vram_bytes = 160ull * 1024 * 1024;  // Compact 1-2L DFlash2/MTP head or 0 for Suffix/Self-Spec
  uint64_t vision_vram_bytes = 0;                      // Optional VRAM reserve for VisionEncoder (--mmproj)
  uint64_t wddm_margin_bytes = 640ull * 1024 * 1024;   // Single physical GDDR6 guard above NVML free VRAM (no double-count!)
  bool enable_pcie_dma_overlap = true;
  bool enable_cpu_avx2_overlap = true;
  // Optional manual override for overflow split fraction sent to PCIe DMA (`[0.0, 1.0]`, `< 0` = auto roofline):
  double dma_share_override = -1.0;
  // Runtime GeGLU Gate-Driven Sparsity on CPU-spilled FFN neurons (`0.0` = 100% dense lossless; e.g. `0.60` = skip 60% near-zero GeGLU channels -> keep top 40% active!):
  double cpu_geglu_skip_ratio = 0.0;
};

struct LayerSlicePlan {
  int layer_idx = 0;
  bool attn_in_vram = true;
  bool cpu_gate_in_vram = false;  // When true, GPU computes `GELU(W_gate_cpu * x)` and sends active channel indices to CPU!
  int total_ffn_blocks128 = 0;
  int vram_ffn_blocks128 = 0;
  int dma_ffn_blocks128 = 0;
  int cpu_ffn_blocks128 = 0;
  int vram_neurons_override = -1;  // Used for unsplit non-128-multiple or K-quant odd n_ff layers
  int dma_neurons_override = -1;
  int cpu_neurons_override = -1;

  int vram_neurons() const { return (vram_neurons_override >= 0) ? vram_neurons_override : (vram_ffn_blocks128 * 128); }
  int dma_neurons() const { return (dma_neurons_override >= 0) ? dma_neurons_override : (dma_ffn_blocks128 * 128); }
  int cpu_neurons() const { return (cpu_neurons_override >= 0) ? cpu_neurons_override : (cpu_ffn_blocks128 * 128); }
};

struct SplitPlan {
  HardwareEnvelope hw;
  PlanOptions opts;

  uint64_t usable_vram_budget = 0;
  uint64_t kv_cache_vram_bytes = 0;
  uint64_t naive_kv_cache_bytes = 0;
  uint64_t workspace_vram_bytes = 0;
  uint64_t dma_pingpong_vram_bytes = 0;
  uint64_t drafter_vram_bytes = 0;

  uint64_t pinned_attn_vram_bytes = 0;
  uint64_t pinned_head_vram_bytes = 0;
  uint64_t static_ffn_vram_bytes = 0;
  uint64_t vram_cpu_gate_router_bytes = 0;  // VRAM used to hold `W_gate` of CPU-spilled channels for GeGLU routing
  uint64_t total_vram_used_bytes = 0;

  uint64_t host_pinned_dma_bytes = 0;
  uint64_t host_avx2_ram_bytes = 0;         // Total stored CPU FFN bytes
  uint64_t host_avx2_active_bytes = 0;      // Active CPU bytes actually read per step after GeGLU cold-neuron skip!
  uint64_t host_embd_ple_bytes = 0;

  int attn_layers_in_vram = 0;
  double ffn_vram_ratio = 0.0;
  double ffn_dma_ratio = 0.0;
  double ffn_cpu_ratio = 0.0;

  double est_gpu_compute_ms = 0.0;
  double est_pcie_dma_ms = 0.0;
  double est_cpu_avx2_ms = 0.0;
  double est_draft_ms = 0.0;
  double est_ar_step_ms = 0.0;
  double est_verify_step_ms = 0.0;
  double est_ar_tok_s = 0.0;
  double est_spec_prose_tok_s = 0.0;
  double est_spec_code_tok_s = 0.0;
  double est_prefill_tok_s = 0.0;

  std::vector<LayerSlicePlan> layers;
  std::vector<int> layer_device;         // Pipeline-parallel CUDA device ordinal per layer (size == n_layer)
  std::vector<uint64_t> per_gpu_vram_used_bytes;       // Actual planned VRAM usage per GPU (size == max(1, devices))
  std::vector<uint64_t> per_gpu_vram_budget_bytes;     // Usable VRAM budget per GPU (size == max(1, devices))
  std::vector<uint64_t> per_gpu_mandatory_vram_bytes;  // KV + workspace + drafter + pinned head/attn per GPU
  int tp_world = 1;                      // 1 = single GPU or PP, 2 = 2-GPU Tensor Parallelism (`TP=2`)
  bool tp_p2p = false;
  bool tp_nvlink = false;
  std::string tp_link_label = "single-gpu";
  int paged_kv_global_blocks = 0;        // Dynamic paged block pool count for global layers (16 tok/block)
  int paged_kv_swa_blocks = 0;           // Dynamic paged block pool count for SWA layers (16 tok/block)
};

struct GpuCandidate {
  int device_id = 0;
  std::string name;
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  uint64_t vram_total_bytes = 0;
  uint64_t vram_free_bytes = 0;
  double hbm_bw_gbs = 0.0;
  bool is_wddm = false;
};

struct GpuPairLink {
  int dev_a = 0;
  int dev_b = 0;
  bool p2p_supported = false;
  bool p2p_atomic = false;
  bool nvlink_active = false;
  int nvlink_lanes = 0;
  double p2p_bi_gbs = 0.0;
  vx::probe::PairTopo topo = vx::probe::PairTopo::Sys;
};

struct TopologySelection {
  std::vector<int> devices;
  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  std::string link_label = "single-gpu";
  std::string reason;
};

enum class DrafterTopologyKind {
  AutoLegacy = 0,
  None = 1,
  Companion = 2,
  DFlashTp1 = 3,
  DFlashTp2 = 4,
};

TopologySelection select_optimal_gpu_topology(const model::DenseModelSpec& model,
                                              const std::vector<GpuCandidate>& gpus,
                                              const std::vector<GpuPairLink>& links,
                                              const PlanOptions& base_opts,
                                              uint64_t drafter_vram_tp1 = 0,
                                              uint64_t drafter_vram_tp2 = 0,
                                              bool allow_tp2 = true,
                                              DrafterTopologyKind drafter_kind = DrafterTopologyKind::AutoLegacy,
                                              bool tp_link_force_p2p = false);

struct AutoTopologyContextResult {
  TopologySelection topology;
  int max_context = 4096;
};

// Jointly resolves `--devices auto` GPU topology AND `--ctx auto` context length so `--devices auto --parallel tp --ctx auto`
// evaluates valid 2-GPU TP=2 pairs FIRST before running auto-context selection (preventing empty-device TP failures).
AutoTopologyContextResult resolve_auto_topology_and_context(
    const model::DenseModelSpec& model,
    const std::vector<GpuCandidate>& gpus,
    const std::vector<GpuPairLink>& links,
    const PlanOptions& base_opts,
    const std::function<uint64_t(int)>& drafter_vram_for_ctx = {},
    bool allow_tp2 = true,
    DrafterTopologyKind drafter_kind = DrafterTopologyKind::AutoLegacy,
    bool tp_link_force_p2p = false,
    int preferred_cap = 32768,
    const std::function<bool(int)>& extra_fit_check = {});

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx = 0);
uint64_t query_physical_free_vram_bytes(int gpu_idx = 0, std::string_view pci_bus_id = {});
HardwareEnvelope make_preset_card(std::string_view card_slug);
SplitPlan build_split_plan(const model::DenseModelSpec& model, const HardwareEnvelope& hw, const PlanOptions& opts);
int recommend_auto_context_length(const model::DenseModelSpec& model,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx = {},
                                  int preferred_cap = 65536,
                                  const std::function<bool(int)>& extra_fit_check = {});
std::string format_split_plan(const model::DenseModelSpec& model, const SplitPlan& plan);

}  // namespace axd::plan
