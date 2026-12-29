#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_policy.h
// Pure host + device hardware policy, WGMMA descriptor / swizzle math, 50 MiB L2 persistence,
// NVLink 4.0 (900 GB/s) collective policy, and MoE / FA3 / MLA / FITQ 2.0 planners for
// NVIDIA Hopper (sm_90a: H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200).
//
// Core Design Principles:
//   1. Zero GPU model-name string matching: all tile, L2, and interconnect decisions derive from
//      runtime CUDA telemetry (SM count, 50 MiB L2, 228 KiB SMEM/SM, HBM3/HBM3e BW, NVLink 4.0).
//   2. Pure host-verifiable math for PTX ISA 8.x WGMMA 64-bit SMEM descriptors, 128B/64B/32B
//      XOR swizzle bijections, TMA 2D alignment checks, and 228 KiB SMEM staging budgets.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "arch/execution_tier.h"

#if defined(__CUDACC__)
#define VX_HOPPER_HD __host__ __device__
#define VX_HOPPER_FI __forceinline__
#else
#define VX_HOPPER_HD
#define VX_HOPPER_FI inline
#endif

// Compile-time Hopper sm_90a feature guards:
//   - VX_ARCH_HAS_HOPPER_WGMMA : Requires sm_90a architecture-accelerated ISA (`wgmma.mma_async`).
//   - VX_ARCH_HAS_HOPPER_TMA   : Supported on sm_90+ (`cp.async.bulk.tensor.2d`, `mbarrier`, `elect.sync`).
//   - VX_ARCH_HAS_HOPPER_PDL   : Supported on sm_90+ (`griddepcontrol.launch_dependents`, `griddepcontrol.wait`).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && ( \
    defined(__CUDA_ARCH_FEAT_SM90_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 900))
#define VX_ARCH_HAS_HOPPER_WGMMA 1
#else
#define VX_ARCH_HAS_HOPPER_WGMMA 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define VX_ARCH_HAS_HOPPER_TMA 1
#define VX_ARCH_HAS_HOPPER_PDL 1
#else
#define VX_ARCH_HAS_HOPPER_TMA 0
#define VX_ARCH_HAS_HOPPER_PDL 0
#endif

// CX_PDL_RESTRICT:
//   - On sm_70+ builds, drops `__restrict__` on active buffers consumed after `pdl_wait()` so
//     `ptxas` cannot hoist global loads ahead of `griddepcontrol.wait` (keeping host and device
//     `__global__` template signatures identical across nvcc stub generation).
//   - On sm_61-only builds (`CX_PDL_SM61_RESTRICT=1`), preserves `__restrict__` so Pascal retains
//     read-only `LDG.CI` texture-cache loads.
#if defined(CX_PDL_SM61_RESTRICT)
#define CX_PDL_RESTRICT __restrict__
#else
#define CX_PDL_RESTRICT
#endif

namespace vx::arch::hopper {

// Hopper hardware architectural constants (GH100 / H100 / H200).
inline constexpr int kHopperMaxSmemBytes = 233472;         // 228 KiB opt-in SMEM per SM
inline constexpr int kHopperUsableSmemBytes = 232448;      // 227 KiB safe CTA SMEM budget (1 KiB driver reserve)
inline constexpr size_t kHopperL2CacheBytes = 50ull * 1024 * 1024;  // 50 MiB L2 cache on GH100
inline constexpr double kHopperHbm3SxmGbs = 3350.0;        // H100 SXM5 HBM3 (3.35 TB/s)
inline constexpr double kHopperHbm3eSxmGbs = 4800.0;       // H200 SXM5 HBM3e (4.80 TB/s)
inline constexpr double kHopperNvlink4BidiGbs = 900.0;     // NVLink 4.0 (18 links x 50 GB/s bidirectional)
inline constexpr double kHopperPcieGen5UniGbs = 64.0;      // PCIe Gen5 x16 unidirectional theoretical
inline constexpr int kHopperWarpgroupThreads = 128;        // 4 warps = 1 warp-group

inline constexpr bool is_hopper_sm90(int cc) {
  return cc == 90 || cc == 900;
}

// =================================================================================================
// 1. PTX ISA 8.x WGMMA 64-bit Shared Memory Matrix Descriptor & XOR Swizzle Math
// =================================================================================================
enum class GmmaSwizzleMode : uint32_t {
  None = 0u,         // 0b00: Unswizzled
  Swizzle128B = 1u,  // 0b01: 128-byte swizzle (1024 B repeating boundary, Swizzle<3,4,3>)
  Swizzle64B = 2u,   // 0b10: 64-byte swizzle  (512 B repeating boundary,  Swizzle<2,4,3>)
  Swizzle32B = 3u,   // 0b11: 32-byte swizzle  (256 B repeating boundary,  Swizzle<1,4,3>)
};

struct GmmaDescriptorFields {
  uint32_t start_addr_bytes = 0;  // 16B-aligned SMEM byte address (18-bit masked)
  uint32_t lbo_bytes = 16;        // Leading dimension byte offset (16B-aligned)
  uint32_t sbo_bytes = 1024;      // Stride dimension byte offset (16B-aligned)
  uint32_t base_offset = 0;       // 3-bit swizzle alignment base offset [0..7]
  GmmaSwizzleMode swizzle = GmmaSwizzleMode::Swizzle128B;
};

// Encodes a 64-bit Hopper WGMMA shared memory matrix descriptor (PTX ISA 8.x §9.7.15.5.1):
//   [ 0:13] start_address  = (addr & 0x3FFFF) >> 4
//   [16:29] leading_offset = (lbo  & 0x3FFFF) >> 4
//   [32:45] stride_offset  = (sbo  & 0x3FFFF) >> 4
//   [49:51] base_offset    = mbo & 0x7
//   [62:63] layout_type    = swizzle & 0x3
VX_HOPPER_HD VX_HOPPER_FI constexpr uint64_t encode_gmma_descriptor(
    uint32_t smem_addr_bytes,
    uint32_t lbo_bytes,
    uint32_t sbo_bytes,
    GmmaSwizzleMode swizzle,
    uint32_t base_offset = 0u) {
  const uint64_t addr14 = static_cast<uint64_t>((smem_addr_bytes & 0x3FFFFu) >> 4);
  const uint64_t lbo14 = static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4);
  const uint64_t sbo14 = static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4);
  const uint64_t mbo3 = static_cast<uint64_t>(base_offset & 0x7u);
  const uint64_t swz2 = static_cast<uint64_t>(static_cast<uint32_t>(swizzle) & 0x3u);
  return addr14 | (lbo14 << 16) | (sbo14 << 32) | (mbo3 << 49) | (swz2 << 62);
}

VX_HOPPER_HD VX_HOPPER_FI constexpr GmmaDescriptorFields decode_gmma_descriptor(uint64_t desc) {
  GmmaDescriptorFields f{};
  f.start_addr_bytes = static_cast<uint32_t>(desc & 0x3FFFull) << 4;
  f.lbo_bytes = static_cast<uint32_t>((desc >> 16) & 0x3FFFull) << 4;
  f.sbo_bytes = static_cast<uint32_t>((desc >> 32) & 0x3FFFull) << 4;
  f.base_offset = static_cast<uint32_t>((desc >> 49) & 0x7ull);
  f.swizzle = static_cast<GmmaSwizzleMode>(static_cast<uint32_t>((desc >> 62) & 0x3ull));
  return f;
}

// Computes the PTX-mandated 3-bit matrix_base_offset for a given swizzle mode and SMEM base address.
VX_HOPPER_HD VX_HOPPER_FI constexpr uint32_t gmma_swizzle_base_offset(
    uint32_t smem_addr_bytes, GmmaSwizzleMode swizzle) {
  switch (swizzle) {
    case GmmaSwizzleMode::Swizzle128B: return (smem_addr_bytes >> 7) & 0x7u;
    case GmmaSwizzleMode::Swizzle64B:  return (smem_addr_bytes >> 7) & 0x3u;
    case GmmaSwizzleMode::Swizzle32B:  return (smem_addr_bytes >> 7) & 0x1u;
    case GmmaSwizzleMode::None:        return 0u;
  }
  return 0u;
}

// Encodes a standard K-major or MN-major 128B-swizzled descriptor (8 rows x 128 B = 1024 B atom).
VX_HOPPER_HD VX_HOPPER_FI constexpr uint64_t encode_gmma_desc_sw128(
    uint32_t smem_addr_bytes, uint32_t sbo_bytes = 1024u, uint32_t lbo_bytes = 16u) {
  const uint32_t mbo = gmma_swizzle_base_offset(smem_addr_bytes, GmmaSwizzleMode::Swizzle128B);
  return encode_gmma_descriptor(smem_addr_bytes, lbo_bytes, sbo_bytes, GmmaSwizzleMode::Swizzle128B, mbo);
}

// Advances a WGMMA descriptor's start_address field by `delta_bytes` (must be 16-byte aligned).
VX_HOPPER_HD VX_HOPPER_FI constexpr uint64_t gmma_desc_advance_bytes(uint64_t desc, int32_t delta_bytes) {
  const uint64_t addr14 = ((desc & 0x3FFFull) + static_cast<uint64_t>(delta_bytes >> 4)) & 0x3FFFull;
  return (desc & ~0x3FFFull) | addr14;
}

// Exact Hopper XOR swizzle address bijection for 128B / 64B / 32B / None modes (involution: f(f(x)) == x).
// Matches CuTe Swizzle<3,4,3> (128B), Swizzle<2,4,3> (64B), Swizzle<1,4,3> (32B) and TMA hardware layout.
VX_HOPPER_HD VX_HOPPER_FI constexpr uint32_t gmma_swizzle_offset(
    uint32_t linear_byte_offset, GmmaSwizzleMode swizzle) {
  switch (swizzle) {
    case GmmaSwizzleMode::Swizzle128B:
      return linear_byte_offset ^ ((linear_byte_offset >> 3) & 0x70u);
    case GmmaSwizzleMode::Swizzle64B:
      return linear_byte_offset ^ ((linear_byte_offset >> 3) & 0x30u);
    case GmmaSwizzleMode::Swizzle32B:
      return linear_byte_offset ^ ((linear_byte_offset >> 3) & 0x10u);
    case GmmaSwizzleMode::None:
      return linear_byte_offset;
  }
  return linear_byte_offset;
}

// 2D (row, col_byte) -> physical byte offset inside an [rows x 128B] 128B-swizzled SMEM tile.
VX_HOPPER_HD VX_HOPPER_FI constexpr uint32_t gmma_sw128_2d_byte_offset(uint32_t row, uint32_t col_byte) {
  return (row << 7) | (col_byte ^ ((row & 7u) << 4));
}

// =================================================================================================
// 2. TMA 2D Descriptor Alignment & Geometry Validation (Pure Host-Testable)
// =================================================================================================
struct Tma2DValidation {
  bool valid = false;
  uint32_t tx_bytes = 0;
  const char* error = "";
};

inline constexpr Tma2DValidation validate_tma_2d_params(
    uint64_t global_addr,
    uint64_t dim0_elems,
    uint64_t dim1_rows,
    uint64_t row_stride_bytes,
    uint32_t box0_elems,
    uint32_t box1_rows,
    uint32_t elem_bytes,
    GmmaSwizzleMode swizzle) {
  if (global_addr == 0u || (global_addr & 15ull) != 0ull) {
    return {false, 0u, "global_addr must be non-null and 16-byte aligned"};
  }
  if (elem_bytes != 1u && elem_bytes != 2u && elem_bytes != 4u) {
    return {false, 0u, "elem_bytes must be 1, 2, or 4"};
  }
  if (dim0_elems == 0u || dim1_rows == 0u || dim0_elems > (1ull << 32) || dim1_rows > (1ull << 32)) {
    return {false, 0u, "global dims must be in [1, 2^32]"};
  }
  if (row_stride_bytes < dim0_elems * elem_bytes || (row_stride_bytes & 15ull) != 0ull) {
    return {false, 0u, "row_stride_bytes must be >= dim0_bytes and 16-byte aligned"};
  }
  if (box0_elems == 0u || box0_elems > 256u || box1_rows == 0u || box1_rows > 256u) {
    return {false, 0u, "box dims must be in [1, 256]"};
  }
  const uint32_t box0_bytes = box0_elems * elem_bytes;
  if ((box0_bytes & 15u) != 0u) {
    return {false, 0u, "box0 byte width must be 16-byte aligned"};
  }
  if (swizzle == GmmaSwizzleMode::Swizzle128B && box0_bytes > 128u) {
    return {false, 0u, "128B swizzle requires inner box width <= 128 bytes"};
  }
  if (swizzle == GmmaSwizzleMode::Swizzle64B && box0_bytes > 64u) {
    return {false, 0u, "64B swizzle requires inner box width <= 64 bytes"};
  }
  if (swizzle == GmmaSwizzleMode::Swizzle32B && box0_bytes > 32u) {
    return {false, 0u, "32B swizzle requires inner box width <= 32 bytes"};
  }
  return {true, box0_bytes * box1_rows, ""};
}

// =================================================================================================
// 3. Runtime Per-Device Hopper Hardware Telemetry & Environment Overrides
// =================================================================================================
struct HopperDeviceTelemetry {
  int device = 0;
  int cc_major = 9;
  int cc_minor = 0;
  int sm_count = 132;                         // H100 SXM5 = 132, H100 PCIe = 114, H200 = 132
  size_t l2_bytes = kHopperL2CacheBytes;      // 50 MiB
  size_t max_persisting_l2_bytes = 38ull * 1024 * 1024;
  int optin_smem_bytes = kHopperMaxSmemBytes; // 228 KiB
  uint64_t total_vram_bytes = 80ull << 30;    // 80 GiB H100 / 141 GiB H200
  int sm_clock_khz = 1980000;
  double measured_hbm_gbs = 0.0;              // 0 -> derive from VRAM/clocks (3350 SXM5 / 4800 H200)
  double measured_peer_gbs = 0.0;             // > 100 GB/s indicates NVLink 4.0 fabric
  bool has_nvlink4 = false;
  bool is_wddm = false;
  bool compiled_has_wgmma = false;            // True when binary contains sm_90a SASS

  int cc() const { return cc_major * 10 + cc_minor; }
  bool is_hopper_exact() const { return cc() == 90; }

  double effective_hbm_gbs() const {
    if (measured_hbm_gbs > 100.0) return measured_hbm_gbs;
    if (total_vram_bytes >= (120ull << 30)) return kHopperHbm3eSxmGbs;
    return (sm_count >= 120) ? kHopperHbm3SxmGbs : 2000.0;
  }

  // Hopper 4th-gen WGMMA FP8 dense throughput: 4096 FP8 ops/clk/SM -> ~1,979 TFLOPS on H100 SXM5.
  double dense_fp8_tflops() const {
    if (sm_count <= 0 || sm_clock_khz <= 0) return 1500.0;
    return static_cast<double>(sm_count) * 4096.0 * (static_cast<double>(sm_clock_khz) * 1e-9);
  }

  double fp8_ops_per_byte() const {
    return (dense_fp8_tflops() * 1e3) / std::max(1.0, effective_hbm_gbs());
  }
};

enum class HopperTriState : int {
  Auto = -1,
  Off = 0,
  On = 1,
};

struct HopperEnvConfig {
  HopperTriState enable_hopper_pack = HopperTriState::Auto;
  HopperTriState enable_pdl = HopperTriState::Auto;
  HopperTriState enable_tma = HopperTriState::Auto;
  HopperTriState enable_wgmma = HopperTriState::Auto;
  HopperTriState enable_l2_persist = HopperTriState::Auto;
  HopperTriState enable_fa3_mla = HopperTriState::Auto;
  HopperTriState enable_fa3_dense = HopperTriState::Auto;
  HopperTriState enable_moe_grouped = HopperTriState::Auto;
  HopperTriState enable_w4a8_fp8 = HopperTriState::Auto;
  HopperTriState enable_fp8_kv = HopperTriState::Auto;
  HopperTriState enable_persistent_gemm = HopperTriState::Auto;
  HopperTriState enable_cluster_multicast = HopperTriState::Auto;
  int fa3_splitkv_override = -1;
  double l2_persist_frac_override = -1.0;
};

inline HopperTriState parse_hopper_tri_env(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return HopperTriState::Auto;
  if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return HopperTriState::Off;
  if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return HopperTriState::On;
  return HopperTriState::Auto;
}

inline HopperEnvConfig read_hopper_env_config() {
  HopperEnvConfig cfg{};
  cfg.enable_hopper_pack = parse_hopper_tri_env("VX_HOPPER_ENABLE");
  cfg.enable_pdl = parse_hopper_tri_env("VX_HOPPER_PDL");
  cfg.enable_tma = parse_hopper_tri_env("VX_HOPPER_TMA");
  cfg.enable_wgmma = parse_hopper_tri_env("VX_HOPPER_WGMMA");
  cfg.enable_l2_persist = parse_hopper_tri_env("VX_HOPPER_L2_PERSIST");
  cfg.enable_fa3_mla = parse_hopper_tri_env("VX_HOPPER_FA3_MLA");
  cfg.enable_fa3_dense = parse_hopper_tri_env("VX_HOPPER_FA3");
  cfg.enable_moe_grouped = parse_hopper_tri_env("VX_HOPPER_MOE_GROUPED");
  cfg.enable_w4a8_fp8 = parse_hopper_tri_env("VX_HOPPER_W4A8_FP8");
  cfg.enable_fp8_kv = parse_hopper_tri_env("VX_HOPPER_FP8_KV");
  cfg.enable_persistent_gemm = parse_hopper_tri_env("VX_HOPPER_PERSISTENT");
  cfg.enable_cluster_multicast = parse_hopper_tri_env("VX_HOPPER_CLUSTER");
  if (const char* sp = std::getenv("VX_HOPPER_FA3_SPLITKV"); sp && *sp) {
    const int sv = std::atoi(sp);
    if (sv >= 0 && sv <= 16) cfg.fa3_splitkv_override = sv;
  }
  if (const char* lf = std::getenv("VX_HOPPER_L2_FRAC"); lf && *lf) {
    const double f = std::atof(lf);
    if (std::isfinite(f) && f >= 0.0 && f <= 0.85) cfg.l2_persist_frac_override = f;
  }
  return cfg;
}

inline bool hopper_feature_enabled(HopperTriState pack_flag, HopperTriState feat_flag, bool hw_eligible) {
  if (pack_flag == HopperTriState::Off || feat_flag == HopperTriState::Off) return false;
  return hw_eligible;
}

// =================================================================================================
// 4. 50 MiB L2 Persistence & NVLink 4.0 (900 GB/s) Policy Planners
// =================================================================================================
enum class HopperWorkloadKind : int {
  Prefill = 0,
  Decode = 1,
  MoeGrouped = 2,
  Fa3Mla = 3,
};

struct HopperL2Plan {
  bool enable = false;
  size_t limit_bytes = 0;
  size_t window_bytes = 0;
  float hit_ratio = 0.0f;
};

inline HopperL2Plan plan_hopper_l2_persistence(const HopperDeviceTelemetry& t,
                                               const HopperEnvConfig& env,
                                               HopperWorkloadKind workload,
                                               size_t working_set_bytes) {
  HopperL2Plan p{};
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_l2_persist,
                              t.l2_bytes >= (16ull << 20) && t.max_persisting_l2_bytes >= (4ull << 20))) {
    return p;
  }
  if (working_set_bytes < 65536ull) return p;

  double frac = t.is_wddm ? 0.50 : 0.72;
  if (env.l2_persist_frac_override >= 0.0) frac = env.l2_persist_frac_override;
  double wl_mult = 1.0;
  switch (workload) {
    case HopperWorkloadKind::Prefill:    wl_mult = 1.00; break;
    case HopperWorkloadKind::Decode:     wl_mult = 0.85; break;
    case HopperWorkloadKind::MoeGrouped: wl_mult = 0.92; break;
    case HopperWorkloadKind::Fa3Mla:     wl_mult = 0.90; break;
  }
  const size_t align1m = size_t(1024) * size_t(1024);
  const size_t desired = static_cast<size_t>(static_cast<double>(t.max_persisting_l2_bytes) * frac * wl_mult);
  size_t limit = (desired / align1m) * align1m;
  if (limit < 2ull * align1m) limit = std::min<size_t>(t.max_persisting_l2_bytes, 2ull * align1m);
  if (limit == 0) return p;

  const size_t max_win = std::min<size_t>(t.l2_bytes, limit * size_t(2));
  if (working_set_bytes > max_win * size_t(2)) return p;
  const size_t win = std::min<size_t>(working_set_bytes, max_win);
  const float hr = static_cast<float>(std::clamp(
      static_cast<double>(limit) / static_cast<double>(std::max<size_t>(win, size_t(1))),
      0.20, 1.0));

  p.enable = true;
  p.limit_bytes = limit;
  p.window_bytes = win;
  p.hit_ratio = hr;
  return p;
}

enum class HopperLinkTier : int {
  SingleGpu = 0,
  NvLink4Mesh = 1,   // H100/H200 SXM5 NVSwitch / NVLink 4.0 (900 GB/s bidi)
  PcieGen5P2P = 2,   // H100 PCIe Gen5 x16 direct P2P (~50-64 GB/s)
  HostMailbox = 3,   // Cross-root-complex fallback
};

struct HopperNvlinkPlan {
  HopperLinkTier link_tier = HopperLinkTier::SingleGpu;
  bool use_pdl_fused_allreduce = false;
  bool use_ll16_direct_push = false;
  int pull_ctas = 16;
  int allreduce_chunk_bytes = 65536;
  double est_collective_gbs = 0.0;
};

inline HopperNvlinkPlan plan_hopper_nvlink_policy(const HopperDeviceTelemetry& t,
                                                  int world_size,
                                                  bool p2p_accessible) {
  HopperNvlinkPlan p{};
  p.pull_ctas = (t.sm_count >= 120) ? 16 : ((t.sm_count >= 96) ? 12 : 8);
  if (world_size <= 1) {
    p.link_tier = HopperLinkTier::SingleGpu;
    return p;
  }
  const bool nvlink4 = t.has_nvlink4 || (t.measured_peer_gbs >= 180.0);
  if (nvlink4 && p2p_accessible) {
    p.link_tier = HopperLinkTier::NvLink4Mesh;
    p.use_pdl_fused_allreduce = true;
    p.use_ll16_direct_push = (world_size <= 8);
    p.allreduce_chunk_bytes = 262144;  // 256 KiB bursts saturate 900 GB/s NVLink 4.0
    p.est_collective_gbs = (t.measured_peer_gbs > 100.0) ? t.measured_peer_gbs : kHopperNvlink4BidiGbs * 0.5;
  } else if (p2p_accessible) {
    p.link_tier = HopperLinkTier::PcieGen5P2P;
    p.use_pdl_fused_allreduce = true;
    p.use_ll16_direct_push = (world_size <= 4);
    p.allreduce_chunk_bytes = 65536;
    p.est_collective_gbs = (t.measured_peer_gbs > 10.0) ? t.measured_peer_gbs : 48.0;
  } else {
    p.link_tier = HopperLinkTier::HostMailbox;
    p.use_pdl_fused_allreduce = false;
    p.use_ll16_direct_push = false;
    p.allreduce_chunk_bytes = 32768;
    p.est_collective_gbs = 24.0;
  }
  return p;
}

// =================================================================================================
// 5. Hopper WGMMA (FP8 / FITQ 2.0), FlashAttention-3 / MLA, and Grouped MoE Planners
// =================================================================================================
struct HopperWgmmaTilePlan {
  int bm = 64;
  int bn = 64;
  int bk = 128;
  int stages = 4;
  int cta_threads = 256;       // 1 consumer WG (128) + 1 producer WG (128)
  size_t smem_bytes = 0;
  bool use_tma = true;
  bool use_pdl = true;
  bool use_wgmma = true;
  int split_k = 1;
};

inline HopperWgmmaTilePlan plan_hopper_fp8_wgmma_tile(int M, int N, int K,
                                                      const HopperDeviceTelemetry& t,
                                                      const HopperEnvConfig& env) {
  HopperWgmmaTilePlan p{};
  p.use_wgmma = hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, t.is_hopper_exact());
  p.use_tma = hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, t.is_hopper_exact());
  p.use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, t.is_hopper_exact());
  p.bm = 64;
  p.bk = 128;  // 128 B == exact 128B swizzle atom width for FP8 E4M3 (4x wgmma.k32)
  p.cta_threads = 256;
  // Choose BN=128 (64 accum regs) for large prefill grids; BN=64 (32 accum regs) for higher CTA occupancy.
  const int ctas_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
  if (M >= 128 && N >= 128 && ctas_64x128 >= std::max(1, t.sm_count / 2)) {
    p.bn = 128;
    p.stages = 4;  // 4 * (64*128 + 128*128) = 96 KiB -> 2 CTAs/SM inside 228 KiB SMEM!
  } else {
    p.bn = 64;
    p.stages = 4;  // 4 * (64*128 + 64*128) = 64 KiB -> 3 CTAs/SM inside 228 KiB SMEM!
  }
  const size_t stage_bytes = static_cast<size_t>(p.bm) * p.bk + static_cast<size_t>(p.bn) * p.bk;
  p.smem_bytes = static_cast<size_t>(p.stages) * stage_bytes + 1024u;  // +1 KiB mbarrier/align header
  if (p.smem_bytes > static_cast<size_t>(kHopperUsableSmemBytes)) {
    p.stages = 2;
    p.smem_bytes = static_cast<size_t>(p.stages) * stage_bytes + 1024u;
  }
  (void)K;
  return p;
}

inline HopperWgmmaTilePlan plan_hopper_fitq2_tile(int R, int N, int K,
                                                  const HopperDeviceTelemetry& t,
                                                  const HopperEnvConfig& env) {
  HopperWgmmaTilePlan p{};
  p.use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, t.is_hopper_exact());
  p.use_tma = hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, t.is_hopper_exact());
  const bool wgmma_ok = hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, t.is_hopper_exact());
  if (R >= 32 && (K & 127) == 0 && wgmma_ok) {
    // FITQ 2.0 WGMMA INT8 prefill (`m64n64k32.s32.s8.s8`, 128B swizzle, BK=128 = exact Block-128 A8!).
    p.use_wgmma = true;
    p.bm = 64;
    p.bn = 64;
    p.bk = 128;
    p.stages = 2;
    p.cta_threads = 128;  // 1 warp-group: 32 int32 + 32 float accum regs -> <=112 regs, 0 B spills
    // SMEM: 2 stages X[64][128] (16 KiB) + W[64][128] (8 KiB) + raw[32*48*4] (6 KiB) + align
    p.smem_bytes = 32768u;
    p.split_k = 1;
  } else {
    // FITQ 2.0 HBM3 (3.35 TB/s) + PDL decode path (`M = 1..31`).
    p.use_wgmma = false;
    p.bm = std::max(1, std::min(R, 16));
    p.bn = 64;
    p.bk = 128;
    p.stages = 1;
    p.cta_threads = 128;
    p.smem_bytes = 8192u;
    const int n_ctas = (N + 63) / 64;
    const int sms = std::max(1, t.sm_count);
    const int k_blks = std::max(1, K / 128);
    if (R <= 4 && n_ctas < sms && k_blks >= 8) {
      const int target = std::clamp((sms * 2) / std::max(1, n_ctas), 1, 8);
      p.split_k = std::min(target, k_blks / 4);
      if (p.split_k < 1) p.split_k = 1;
    }
  }
  return p;
}

struct HopperFa3MlaTilePlan {
  int br = 64;
  int bc = 64;
  int d_qk = 128;
  int d_v = 128;
  int kv_stages = 3;
  int cta_threads = 256;  // WG0 consumer (128) + WG1 TMA producer (128)
  size_t smem_bytes = 0;
  bool is_mla = false;
  bool fits_228k_smem = false;
  bool use_pdl = true;
};

inline HopperFa3MlaTilePlan plan_hopper_fa3_mla_tile(int d_qk, int d_v,
                                                     bool is_mla,
                                                     const HopperDeviceTelemetry& t,
                                                     const HopperEnvConfig& env) {
  HopperFa3MlaTilePlan p{};
  p.br = 64;
  p.bc = 64;
  p.d_qk = d_qk;
  p.d_v = d_v;
  p.is_mla = is_mla;
  p.cta_threads = 256;
  p.use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, t.is_hopper_exact());

  // Alignment-padded 128B swizzle tiles (FP16 = 2 bytes/elem):
  // Q: [Br, d_qk] * 2 B, K: [kv_stages, Bc, d_qk] * 2 B, V: [kv_stages, Bc, d_v] * 2 B, + 1 KiB mbarriers.
  auto calc_smem = [&](int st) -> size_t {
    const size_t q_b = static_cast<size_t>(p.br) * static_cast<size_t>(p.d_qk) * 2u;
    const size_t k_b = static_cast<size_t>(st) * static_cast<size_t>(p.bc) * static_cast<size_t>(p.d_qk) * 2u;
    const size_t v_b = static_cast<size_t>(st) * static_cast<size_t>(p.bc) * static_cast<size_t>(p.d_v) * 2u;
    return ((q_b + k_b + v_b + 1023u) & ~size_t(1023u)) + 1024u;
  };

  const size_t cap = static_cast<size_t>(std::min(t.optin_smem_bytes, kHopperUsableSmemBytes));
  p.kv_stages = 3;
  p.smem_bytes = calc_smem(3);
  if (p.smem_bytes > cap) {
    p.kv_stages = 2;
    p.smem_bytes = calc_smem(2);
  }
  if (p.smem_bytes > cap) {
    p.kv_stages = 1;
    p.smem_bytes = calc_smem(1);
  }
  p.fits_228k_smem = (p.smem_bytes <= cap);
  return p;
}

struct HopperMoeDispatchPlan {
  ModelFamily family = ModelFamily::Qwen4Exp;
  bool use_grouped_wgmma = false;
  bool use_tma_expert_slab = false;
  bool use_pdl_chain = false;
  int tile_m = 64;             // Matches WGMMA m64 granularity
  int tile_n = 64;
  int persistent_ctas = 132;
  HopperL2Plan l2_plan{};
  HopperNvlinkPlan nvlink_plan{};
};

inline HopperMoeDispatchPlan plan_hopper_moe_grouped_dispatch(
    ModelFamily family,
    int n_experts,
    int top_k,
    int n_tokens,
    int hidden_dim,
    int inter_dim,
    const HopperDeviceTelemetry& t,
    const HopperEnvConfig& env,
    int world_size = 1,
    bool p2p_accessible = false) {
  HopperMoeDispatchPlan p{};
  p.family = family;
  const bool hw_ok = t.is_hopper_exact();
  p.use_grouped_wgmma = hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped,
                                               hw_ok && n_tokens >= 8 && inter_dim >= 64 && hidden_dim >= 128);
  p.use_tma_expert_slab = p.use_grouped_wgmma &&
                          hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma,
                                                 (hidden_dim & 127) == 0 && (inter_dim & 63) == 0);
  p.use_pdl_chain = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, hw_ok);
  p.tile_m = 64;
  p.tile_n = (inter_dim >= 128 && n_tokens >= 64) ? 128 : 64;

  // Persistent CTA grid sized to active SM count (2 CTAs/SM for 64 KiB SMEM tiles -> 264 CTAs on H100 SXM5).
  const int sms = std::max(1, t.sm_count);
  const int ctas_per_sm = (p.tile_n == 64) ? 2 : 1;
  const int est_work_tiles = std::max(1, (n_tokens * std::max(1, top_k) + p.tile_m - 1) / p.tile_m) *
                             std::max(1, (inter_dim + p.tile_n - 1) / p.tile_n);
  p.persistent_ctas = std::min(sms * ctas_per_sm, std::max(sms, est_work_tiles));

  // Pin active token activation + latent/router tables inside Hopper's 50 MiB L2 cache.
  const size_t act_ws = static_cast<size_t>(std::max(1, n_tokens)) * static_cast<size_t>(std::max(1, hidden_dim)) * 2u +
                        static_cast<size_t>(std::max(1, n_experts)) * 4096u;
  p.l2_plan = plan_hopper_l2_persistence(t, env, HopperWorkloadKind::MoeGrouped, act_ws);
  p.nvlink_plan = plan_hopper_nvlink_policy(t, world_size, p2p_accessible);
  return p;
}

// =================================================================================================
// 6. Hopper W4A8-FP8 (NVFP4 / MXFP4 -> E4M3 -> WGMMA) & FP8 E4M3 KV Pure Host+Device Math & Planners
// =================================================================================================
inline constexpr float kHopperFp8ActPeak = 224.0f;  // Headroom below 448.0 prevents intermediate TC overflow
inline constexpr float kHopperFp4WgtScaleNorm = 64.0f;  // 6.0 * 64.0 = 384.0 <= 448.0 max finite E4M3

// Multi-segment output descriptor matching `axd::kern::gpu::OutSeg4` (supports fused QKV / Gate+Up
// projections with per-segment FP32 `weight_scale_2` in `scale[s]`, zero runtime array indexing).
struct HopperOutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  float scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  int nseg = 1;

  static VX_HOPPER_HD VX_HOPPER_FI HopperOutSeg4 single(
      float* d_y, int N, int ldy_val, float s_val = 1.0f) {
    HopperOutSeg4 s{};
    s.y[0] = d_y;
    s.end_row[0] = N;
    s.ldy[0] = ldy_val;
    s.scale[0] = s_val;
    s.nseg = 1;
    return s;
  }

  VX_HOPPER_HD VX_HOPPER_FI float* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[0]) + g_row;
    }
    if (g_row < end_row[1]) {
      return y[1] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[1]) + (g_row - end_row[0]);
    }
    if (g_row < end_row[2]) {
      return y[2] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[2]) + (g_row - end_row[1]);
    }
    return y[3] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[3]) + (g_row - end_row[2]);
  }

  VX_HOPPER_HD VX_HOPPER_FI float scale_at(int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) return scale[0];
    if (g_row < end_row[1]) return scale[1];
    if (g_row < end_row[2]) return scale[2];
    return scale[3];
  }
};

// Exact bit-for-bit E2M1 (4-bit FP4) -> FP8 E4M3FN (8-bit) conversion (ZERO rounding error, all 16 codes):
//   0..7: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} -> {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C}
//   8..15: negative mirror with bit 7 (0x80) set.
VX_HOPPER_HD VX_HOPPER_FI constexpr uint8_t hopper_e2m1_to_e4m3_exact_u8(uint8_t nib) {
  constexpr uint8_t kMag[8] = {0x00u, 0x30u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0x48u, 0x4Cu};
  return static_cast<uint8_t>(kMag[nib & 7u] | ((nib & 8u) ? 0x80u : 0x00u));
}

// Zero-FP16-roundtrip 4x E2M1 (packed uint16_t: nib0=[3:0], nib1=[7:4], nib2=[11:8], nib3=[15:12]) ->
// 4x exact FP8 E4M3FN packed into uint32_t (1 HW PRMT on sm_90a, pure bit-exact fallback on host).
VX_HOPPER_HD VX_HOPPER_FI uint32_t hopper_e2m1x4_to_e4m3x4_exact(uint16_t nib4) {
#if defined(__CUDA_ARCH__)
  const uint32_t q = static_cast<uint32_t>(nib4);
  const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, q & 0x7777u);
  const uint32_t sgn = ((q & 0x0008u) << 4) | ((q & 0x0080u) << 8) |
                       ((q & 0x0800u) << 12) | ((q & 0x8000u) << 16);
  return mag | sgn;
#else
  const uint32_t b0 = hopper_e2m1_to_e4m3_exact_u8(static_cast<uint8_t>(nib4 & 0xFu));
  const uint32_t b1 = hopper_e2m1_to_e4m3_exact_u8(static_cast<uint8_t>((nib4 >> 4) & 0xFu));
  const uint32_t b2 = hopper_e2m1_to_e4m3_exact_u8(static_cast<uint8_t>((nib4 >> 8) & 0xFu));
  const uint32_t b3 = hopper_e2m1_to_e4m3_exact_u8(static_cast<uint8_t>((nib4 >> 12) & 0xFu));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// Exact MXFP4 power-of-two shifted E2M1 -> E4M3 magnitude LUT for `shift = e_max - e_sb` (`shift >= 0`).
// Scales every E2M1 magnitude by `2^(6 - shift)`:
//   - For `shift in [0..11]`, all 7 non-zero magnitudes stay exact E4M3 normals in `[0x08..0x7C]` (0 ULP error!)
//     and compute in 2 integer ops (`0x6C686000u - shift*0x08080800u`, `0x7C787470u - shift*0x08080808u`).
//   - For `shift in [12..15]`, exact E4M3 subnormal / normal bytes are emitted cleanly with zero NaN/underflow.
//   - For `shift >= 16` (sub-block < 2^-16 of dominant block) or invalid `shift < 0`, emits 0.
VX_HOPPER_HD VX_HOPPER_FI void hopper_mxfp4_shifted_e4m3_lut(
    int shift, uint32_t& lut_lo, uint32_t& lut_hi) {
  if (shift < 0 || shift >= 16) {
    lut_lo = 0u;
    lut_hi = 0u;
    return;
  }
  if (shift <= 11) {
    const uint32_t s8 = static_cast<uint32_t>(shift) * 0x08080808u;
    lut_lo = 0x6C686000u - (s8 & 0xFFFFFF00u);  // byte 0 remains 0x00 (exact 0.0)
    lut_hi = 0x7C787470u - s8;
    return;
  }
  // Exact subnormal/normal table for shift = 12..15 (2^(6 - shift) * {0, 0.5, 1, 1.5, 2, 3, 4, 6}):
  //   shift=12 (scale 2^-6):  {0, 2^-7=0x04, 2^-6=0x08, 1.5*2^-6=0x0C, 2^-5=0x10, 3*2^-6=0x14, 2^-4=0x18, 6*2^-6=0x1C}
  //   shift=13 (scale 2^-7):  {0, 2^-8=0x02, 2^-7=0x04, 1.5*2^-7=0x06, 2^-6=0x08, 3*2^-7=0x0C, 2^-5=0x10, 6*2^-7=0x14}
  //   shift=14 (scale 2^-8):  {0, 2^-9=0x01, 2^-8=0x02, 1.5*2^-8=0x03, 2^-7=0x04, 3*2^-8=0x06, 2^-6=0x08, 6*2^-8=0x0C}
  //   shift=15 (scale 2^-9):  {0, 0x00(RNE), 2^-9=0x01, 2^-9*2=0x02,  2^-8=0x02, 3*2^-9=0x03, 2^-7=0x04, 6*2^-9=0x06}
  if (shift == 12) {
    lut_lo = 0x0C080400u;
    lut_hi = 0x1C181410u;
  } else if (shift == 13) {
    lut_lo = 0x06040200u;
    lut_hi = 0x14100C08u;
  } else if (shift == 14) {
    lut_lo = 0x03020100u;
    lut_hi = 0x0C080604u;
  } else {
    lut_lo = 0x02010000u;
    lut_hi = 0x06040302u;
  }
}

// Host+device UE4M3 (non-negative FP8 E4M3FN, bit7 masked, 0x7F -> 0) to FP32 helper.
VX_HOPPER_HD VX_HOPPER_FI float hopper_ue4m3_to_f32(uint8_t b) {
  const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
  if (u == 0u || u == 0x7Fu) return 0.0f;
  const uint32_t exp = (u >> 3) & 0xFu;
  const uint32_t mant = u & 0x7u;
  if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
  const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

// Host+device UE8M0 (MXFP4 block-32 exponent `2^(e - 127)`, 0xFF -> 0) to FP32 helper.
VX_HOPPER_HD VX_HOPPER_FI float hopper_ue8m0_to_f32(uint8_t e) {
  if (e == 0xFFu) return 0.0f;
  const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

// Computes block-128 NVFP4 normalized block scale (`sfb = s_max / 64.0f`) and per-sub-block ratios
// `r[s] = ue4m3(d[s]) * (64.0f / s_max)` for the 8 x 16-element sub-blocks inside a K=128 block.
VX_HOPPER_HD VX_HOPPER_FI float hopper_nvfp4_k128_subblock_ratios(
    const uint8_t d8[8], float r_out[8]) {
  float s_max = 0.0f;
  float sc[8];
  for (int i = 0; i < 8; ++i) {
    sc[i] = hopper_ue4m3_to_f32(d8[i]);
    if (sc[i] > s_max) s_max = sc[i];
  }
  const float inv = (s_max > 0.0f) ? (kHopperFp4WgtScaleNorm / s_max) : 0.0f;
  for (int i = 0; i < 8; ++i) r_out[i] = sc[i] * inv;
  return s_max * (1.0f / kHopperFp4WgtScaleNorm);
}

enum class HopperW4A8Mode : int {
  Fallback = 0,          // Non-Hopper GPU, disabled via env, or unaligned K
  DecodeHbm3Pdl = 1,     // M in [1..8]: HBM3 3.35 TB/s coalesced 4-bit GEMV + PDL
  PrefillWgmmaFp8 = 2,   // M >= 9 (or M >= 16): TMA + E2M1->E4M3 register unpack + QGMMA.64x64x32 + PDL
};

struct HopperW4A8DispatchPlan {
  HopperW4A8Mode mode = HopperW4A8Mode::Fallback;
  bool is_mxfp4 = false;
  bool use_tma = false;
  bool use_pdl = false;
  bool zero_fp16_roundtrip = true;
  int bm = 64;
  int bn = 64;
  int bk = 128;
  int stages = 3;
  size_t smem_bytes = 0;
  size_t act_scratch_bytes = 0;
};

inline HopperW4A8DispatchPlan plan_hopper_w4a8_dispatch(
    int M, int N, int K, bool is_mxfp4,
    const HopperDeviceTelemetry& t,
    const HopperEnvConfig& env) {
  HopperW4A8DispatchPlan p{};
  p.is_mxfp4 = is_mxfp4;
  const int k_align = is_mxfp4 ? 32 : 64;
  if (M <= 0 || N <= 0 || K <= 0 || (K % k_align) != 0) return p;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, t.is_hopper_exact())) {
    return p;
  }
  p.use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  p.use_tma = hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, true);

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  if (M >= 16 && (K & 127) == 0 && hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) {
    p.mode = HopperW4A8Mode::PrefillWgmmaFp8;
    p.bm = 64;
    p.bn = 64;
    p.bk = 128;
    p.stages = 3;
    // 3 * (A[64*128] + B[64*128] + sfb[64]*4) + facc[64*64]*4 + 1 KiB headers ~= 67 KiB -> 3 CTAs/SM inside 228 KiB!
    p.smem_bytes = 3u * (64u * 128u + 64u * 128u + 256u) + 64u * 64u * 4u + 1024u;
    p.act_scratch_bytes = al256(static_cast<size_t>(M) * static_cast<size_t>(K)) +
                          al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
  } else if (M <= 15) {
    p.mode = HopperW4A8Mode::DecodeHbm3Pdl;
    p.bm = M;
    p.bn = 4;
    p.bk = is_mxfp4 ? 32 : 64;
    p.stages = 1;
    p.smem_bytes = 0u;
    p.act_scratch_bytes = 0u;
  }
  return p;
}

inline HopperFa3MlaTilePlan plan_hopper_fa3_mla_fp8kv_tile(
    int d_qk, int d_v, bool is_mla,
    const HopperDeviceTelemetry& t,
    const HopperEnvConfig& env) {
  HopperFa3MlaTilePlan p{};
  p.br = 64;
  p.bc = 64;
  p.d_qk = d_qk;
  p.d_v = d_v;
  p.is_mla = is_mla;
  p.cta_threads = 256;
  p.use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, t.is_hopper_exact());
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_fp8_kv, t.is_hopper_exact())) {
    p.fits_228k_smem = false;
    return p;
  }

  // FP8 E4M3 (1 byte/elem) cuts Q/K/V SMEM in half vs FP16, plus 4 KiB P_e4m3 + 32 KiB FP32 O:
  auto calc_smem = [&](int st) -> size_t {
    const size_t q_b = static_cast<size_t>(p.br) * static_cast<size_t>(p.d_qk);
    const size_t k_b = static_cast<size_t>(st) * static_cast<size_t>(p.bc) * static_cast<size_t>(p.d_qk);
    const size_t v_raw_b = static_cast<size_t>(st) * static_cast<size_t>(p.bc) * static_cast<size_t>(p.d_v);
    const size_t v_t_b = static_cast<size_t>(st) * static_cast<size_t>(p.bc) * static_cast<size_t>(p.d_v);
    const size_t p_b = static_cast<size_t>(p.br) * static_cast<size_t>(p.bc);
    const size_t o_b = static_cast<size_t>(p.br) * static_cast<size_t>(p.d_v) * sizeof(float);
    return ((q_b + k_b + v_raw_b + v_t_b + p_b + o_b + 1023u) & ~size_t(1023u)) + 1024u;
  };
  const size_t cap = static_cast<size_t>(std::min(t.optin_smem_bytes, kHopperUsableSmemBytes));
  p.kv_stages = 3;
  p.smem_bytes = calc_smem(3);
  if (p.smem_bytes > cap) {
    p.kv_stages = 2;
    p.smem_bytes = calc_smem(2);
  }
  p.fits_228k_smem = (p.smem_bytes <= cap);
  return p;
}

// =================================================================================================
// 7. Cycle 6+ Persistent 132-CTA / 2x1 Cluster TMA Multicast GEMM & Split-KV FA3 (D=128) Planners
// =================================================================================================
struct HopperPersistentGemmPlan {
  int m_tiles = 0;
  int n_tiles = 0;
  int total_tiles = 0;
  int group_m = 8;
  int launch_ctas = 0;
  bool use_persistent = false;
  bool use_cluster_2x1 = false;
};

// Pure host+device tile coordinate swizzle matching BOTH 1-CTA persistent and 2x1 cluster modes.
// For `use_cluster_2x1 == true`, `m_tiles` and `group_m` are guaranteed even, and every cluster pair
// `(2*pair_idx, 2*pair_idx + 1)` maps to identical `nt` and adjacent `mt = 2*pair_m + rank`.
VX_HOPPER_HD VX_HOPPER_FI void hopper_swizzle_tile_128x128(
    int lin_id, int m_tiles, int n_tiles, int group_m, int& out_mt, int& out_nt) {
  const int gm = (group_m > 0) ? group_m : 1;
  const int tiles_per_grp = gm * n_tiles;
  const int grp_id = lin_id / tiles_per_grp;
  const int first_m = grp_id * gm;
  const int grp_m = (m_tiles - first_m < gm) ? (m_tiles - first_m) : gm;
  const int in_grp = lin_id - grp_id * tiles_per_grp;
  out_mt = first_m + (in_grp % grp_m);
  out_nt = in_grp / grp_m;
}

VX_HOPPER_HD VX_HOPPER_FI void hopper_swizzle_cluster_pair_128x128(
    int pair_idx, int cluster_rank, int m_tiles, int n_tiles, int group_m, int& out_mt, int& out_nt) {
  const int m_pairs = m_tiles >> 1;
  const int grp_pairs = (group_m >= 2) ? (group_m >> 1) : 1;
  const int pairs_per_grp = grp_pairs * n_tiles;
  const int grp_id = pair_idx / pairs_per_grp;
  const int first_mp = grp_id * grp_pairs;
  const int gm_p = (m_pairs - first_mp < grp_pairs) ? (m_pairs - first_mp) : grp_pairs;
  const int in_grp = pair_idx - grp_id * pairs_per_grp;
  const int mp = first_mp + (in_grp % gm_p);
  out_mt = (mp << 1) + cluster_rank;
  out_nt = in_grp / gm_p;
}

inline HopperPersistentGemmPlan plan_hopper_persistent_gemm(
    int M, int N, int K, int sm_count, const HopperEnvConfig& env) {
  HopperPersistentGemmPlan p{};
  if (M <= 0 || N <= 0 || K <= 0) return p;
  p.m_tiles = (M + 127) >> 7;
  p.n_tiles = (N + 127) >> 7;
  p.total_tiles = p.m_tiles * p.n_tiles;
  const int sms = std::max(1, sm_count);

  // Adaptive GROUP_M: 16 on large prefill chunks (halves HBM3 B re-reads while keeping A+B in H100 half-L2),
  // 8 on medium chunks, or m_tiles on small chunks.
  if (p.m_tiles >= 16) {
    p.group_m = 16;
  } else if (p.m_tiles >= 8) {
    p.group_m = 8;
  } else {
    p.group_m = std::max(1, p.m_tiles);
  }

  p.use_persistent = (env.enable_persistent_gemm != HopperTriState::Off);
  if (!p.use_persistent) {
    p.launch_ctas = p.total_tiles;
    p.use_cluster_2x1 = false;
    return p;
  }

  // 2x1 Cluster TMA Multicast (2 CTAs share identical B[128x128] tile -> -50% B L2 reads):
  // Requires even m_tiles >= 4, even group_m >= 2, and enough pairs to keep clusters busy.
  const bool hw_cluster_ok = (p.m_tiles >= 4) && ((p.m_tiles & 1) == 0) &&
                             (p.total_tiles >= 64) && (sms >= 2);
  const bool forced_cluster = (env.enable_cluster_multicast == HopperTriState::On) &&
                              (p.m_tiles >= 2) && ((p.m_tiles & 1) == 0) && (sms >= 2);
  p.use_cluster_2x1 = (env.enable_cluster_multicast != HopperTriState::Off) &&
                      (hw_cluster_ok || forced_cluster);
  if (p.use_cluster_2x1) {
    if ((p.group_m & 1) != 0) p.group_m = std::max(2, p.group_m & ~1);
    const int total_pairs = (p.m_tiles >> 1) * p.n_tiles;
    const int max_clusters = sms >> 1;
    const int launch_clusters = std::max(1, std::min(total_pairs, max_clusters));
    p.launch_ctas = launch_clusters << 1;
  } else {
    p.launch_ctas = std::max(1, std::min(p.total_tiles, sms));
  }
  return p;
}

struct HopperFa3SplitKvPlan {
  int n_qt = 0;
  int base_ctas = 0;
  int n_splits = 1;
  int total_ctas = 0;
  int eff_kv_span = 0;
};

inline HopperFa3SplitKvPlan plan_hopper_fa3_d128_splitkv(
    int M, int prefix_len, int n_head, int n_head_kv,
    bool is_sliding, int sliding_window,
    int sm_count, int max_splits_cap, int split_override = -1) {
  HopperFa3SplitKvPlan p{};
  if (M <= 0 || n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) return p;
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  p.n_qt = (total_q + 127) / 128;
  p.base_ctas = n_head_kv * p.n_qt;
  p.eff_kv_span = (is_sliding && sliding_window > 0)
                      ? std::min(prefix_len + M, sliding_window + M)
                      : (prefix_len + M);
  const int kv_tiles = (p.eff_kv_span + 63) / 64;
  const int cap = std::clamp(max_splits_cap, 1, 16);

  if (split_override == 0 || split_override == 1) {
    p.n_splits = 1;
  } else if (split_override > 1) {
    const int max_by_kv = std::max(1, kv_tiles / 2);
    p.n_splits = std::clamp(split_override, 1, std::min(cap, max_by_kv));
  } else if (cap > 1 && p.base_ctas > 0 && kv_tiles >= 8) {
    const int sms = std::max(1, sm_count);
    const int max_by_kv = std::max(1, kv_tiles / 4);  // >= 4 KV tiles (256 toks) per split
    int want = 1;
    if (p.base_ctas < sms) {
      // Saturate all H100 SMs (e.g. GQA=8 n_head_kv=2 M=256/512 -> 32/64 CTAs -> 5x/3x splits >= 132 CTAs!).
      want = (sms + p.base_ctas - 1) / p.base_ctas;
    } else if (p.base_ctas < (sms * 3) / 2 && kv_tiles >= 32) {
      // Smooth causal/wave imbalance on long KV spans when base_ctas barely exceeds 1 wave.
      want = 2;
    }
    p.n_splits = std::clamp(want, 1, std::min(cap, max_by_kv));
  }
  p.total_ctas = p.base_ctas * p.n_splits;
  return p;
}

}  // namespace vx::arch::hopper
