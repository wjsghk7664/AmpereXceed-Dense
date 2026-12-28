#pragma once
// SPDX-License-Identifier: MIT
// src/arch/blackwell/bw_datacenter_policy.h
// Unified Blackwell Silicon Policy (sm_120a / sm_121a Consumer & Workstation + sm_100a B200 + sm_103a B300 Ultra):
//   - Structural hardware boundaries (SMEM opt-in caps, tcgen05/TMEM presence, FP6/MXFP8 rate rules)
//   - TMA Hardware Reduce-Add Split-K fail-closed dispatch planner (`cp.reduce.async.bulk...add`)
//   - Datacenter tcgen05 SMEM & Instruction Descriptor encoders/decoders (incl. sm_103a Ultra K=96 FP4)
//   - Datacenter B200 (sm_100a) & B300 Ultra (sm_103a) GEMM & Attention policy planners (TMEM 2-WG LDTM,
//     PDL overlap, MXFP4 TDP headroom, MUFU.EX2 2x softmax ratio, CLC persistent tile scheduling)
//
// Pure C++20 host+device header: zero CUDA driver or runtime link dependencies.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace vx::arch::blackwell {

#if defined(__CUDACC__)
#define VX_BW_DC_HD __host__ __device__
#else
#define VX_BW_DC_HD
#endif

// =================================================================================================
// 1. Compile-Time PTX Feature Guards (CUDA 12.9+ / PTX ISA 8.7+)
// =================================================================================================

// 1D/2D TMA Hardware Reduce-Add (`cp.reduce.async.bulk.global.shared::cta.bulk_group.add.*`): sm_90+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define VX_ARCH_HAS_TMA_REDUCE_ADD 1
#define VX_ARCH_HAS_BLACKWELL_PDL 1
#else
#define VX_ARCH_HAS_TMA_REDUCE_ADD 0
#define VX_ARCH_HAS_BLACKWELL_PDL 0
#endif

// Datacenter Blackwell 5th-gen tcgen05 + TMEM + CLC (`sm_100a` B200 & `sm_103a` B300 Ultra ONLY).
// Explicitly EXCLUDES `sm_120a` / `sm_121a` (no tcgen05 / no TMEM on GeForce/Workstation/Spark).
#if defined(__CUDA_ARCH__) && (                                                                     \
    ((__CUDA_ARCH__ == 1000) && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||                             \
    ((__CUDA_ARCH__ == 1030) && defined(__CUDA_ARCH_FEAT_SM103_ALL)) ||                             \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) &&                                                      \
     (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000) && (__CUDA_ARCH_FAMILY_SPECIFIC__ < 1100)))
#define VX_ARCH_HAS_TCGEN05_SM100 1
#define VX_ARCH_HAS_BLACKWELL_CLC 1
#else
#define VX_ARCH_HAS_TCGEN05_SM100 0
#define VX_ARCH_HAS_BLACKWELL_CLC 0
#endif

// Blackwell Ultra (`sm_103a` B300 Ultra) K=96 FP4 Tensor Core (`k_size = 1u << 31`, 1.50x rate) & 2x MUFU.EX2.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030) && defined(__CUDA_ARCH_FEAT_SM103_ALL)
#define VX_ARCH_HAS_TCGEN05_ULTRA_K96 1
#else
#define VX_ARCH_HAS_TCGEN05_ULTRA_K96 0
#endif

// =================================================================================================
// 2. Blackwell Hardware Constants & Capability Taxonomy (1st-Party Silicon Measured Constants)
// =================================================================================================

inline constexpr int kBwConsumerSmemCapBytes = 101376;     // 99 KiB opt-in SMEM (sm_120a / sm_121a)
inline constexpr int kBwDatacenterSmemCapBytes = 232448;   // 227 KiB opt-in SMEM (sm_100a / sm_103a)
inline constexpr int kBwDatacenterTmemCols = 512;          // 512 columns x 128 rows x 32b = 256 KiB TMEM / SM
inline constexpr int kBwDatacenterTmemBwBytesPerCyc = 256; // Saturated via 2-WG + 2x LDTM.16x256b.x4
inline constexpr int kBwB200PdlOverlapNs = 352;            // B200 sm_100a PDL epilogue overlap savings (ns)
inline constexpr int kBwB300PdlOverlapNs = 448;            // B300 Ultra sm_103a PDL epilogue overlap savings (ns)
inline constexpr int kBwB200TensormapReplaceCyc = 756;     // B200 sm_100a device tensormap.replace cycles
inline constexpr int kBwB300TensormapReplaceCyc = 297;     // B300 Ultra sm_103a device tensormap.replace cycles (2.54x)
inline constexpr int kBwB200Mxfp4ClockHeadroomMhz = 97;    // B200 sm_100a MXFP4 vs NVFP4 TDP clock advantage (MHz)

enum class BlackwellSubArch : int {
  None = 0,
  ConsumerSm120 = 1,       // RTX 50xx GeForce (sm_120a, 99 KiB SMEM, acc_f32_halved=true, MXFP8 2x, FP6 0.5x)
  WorkstationSm120 = 2,    // RTX PRO 6000 / PRO 4000 Blackwell (sm_120a, 99 KiB SMEM, acc_f32_halved=false)
  SparkUmaSm121 = 3,       // DGX Spark GB10 (sm_121a, 99 KiB SMEM, UMA LPDDR5X)
  DatacenterB200Sm100 = 4, // B200 / GB200 (sm_100a, 227 KiB SMEM, tcgen05/TMEM, PDL, MXFP4 TDP headroom)
  DatacenterB300Sm103 = 5, // B300 Ultra (sm_103a, 227 KiB SMEM, tcgen05/TMEM, Ultra K=96 FP4, 2x MUFU.EX2, CLC)
};

struct BlackwellSiliconCaps {
  BlackwellSubArch sub_arch = BlackwellSubArch::None;
  int cc = 0;                       // major * 10 + minor
  int smem_optin_cap_bytes = 49152; // Exact opt-in SMEM ceiling in bytes
  int smem_optin_cap_kib = 48;      // Exact opt-in SMEM ceiling in KiB (floor(bytes / 1024))
  bool is_blackwell = false;
  bool is_datacenter_blackwell = false;  // true on sm_100a / sm_103a ONLY
  bool has_tcgen05 = false;              // true on sm_100a / sm_103a ONLY (FALSE on sm_120a / sm_121a!)
  bool has_tmem = false;                 // true on sm_100a / sm_103a ONLY
  int tmem_bw_b_per_cyc = 0;             // 256 B/c/SM on sm_100a/103a (via 2-WG + 2x LDTM.16x256b.x4)
  bool has_stmatrix_x4_trans = false;    // true on sm_90+ (Hopper & Blackwell)
  bool has_tma_reduce_add = false;       // true on sm_90+ (Hopper & Blackwell)
  bool mxfp8_2x_required = false;        // true on consumer sm_120a/121a where acc_f32_halved == true
  bool fp6_f32_full_rate = false;        // true on sm_100a/103a & WS sm_120a; FALSE on consumer sm_120a (0.50x fused!)
  bool has_ultra_k96_fp4 = false;        // true on B300 Ultra sm_103a ONLY (k_size = 1<<31, 1.50x)
  bool prefer_mxfp4_over_nvfp4 = false;  // true on B200 sm_100a (+97 MHz TDP headroom)
  bool prefer_clc_scheduling = false;    // true on B300 Ultra sm_103a (484.3 c/steal vs atomicAdd)
  int mufu_ex2_ops_per_cyc = 16;         // 32 ops/c/SM on sm_103a (2.00x), 16 on sm_70..100a/120a
  int pdl_overlap_ns = 0;                // 352 ns (B200), 448 ns (B300 Ultra)
  int tensormap_replace_cyc = 0;         // 756 c (B200), 297 c (B300 Ultra), 400 c (sm_120a)
};

VX_BW_DC_HD inline constexpr int canonical_optin_smem_bytes_for_cc(int cc) {
  if (cc == 90 || cc == 100 || cc == 103) return 232448;  // 227 KiB (Hopper / B200 / B300 Ultra)
  if (cc == 80 || cc == 87) return 166912;                // 163 KiB (A100 / Orin)
  if (cc == 86 || cc == 89 || cc == 120 || cc == 121) return 101376;  // 99 KiB (Ampere GA10x / Ada / sm_120a / sm_121a)
  if (cc == 70) return 98304;                             // 96 KiB (Volta)
  if (cc == 75) return 65536;                             // 64 KiB (Turing)
  return 49152;                                           // 48 KiB (Pascal / generic)
}

VX_BW_DC_HD inline constexpr BlackwellSiliconCaps query_blackwell_silicon_caps(
    int cc_major,
    int cc_minor,
    bool acc_f32_halved,
    int observed_optin_smem_bytes = 0) {
  BlackwellSiliconCaps c{};
  const int cc = cc_major * 10 + cc_minor;
  c.cc = cc;
  const int canon_smem = canonical_optin_smem_bytes_for_cc(cc);
  c.smem_optin_cap_bytes = (observed_optin_smem_bytes > 0) ? observed_optin_smem_bytes : canon_smem;
  c.smem_optin_cap_kib = c.smem_optin_cap_bytes / 1024;
  c.has_stmatrix_x4_trans = (cc >= 90);
  c.has_tma_reduce_add = (cc >= 90);
  c.mufu_ex2_ops_per_cyc = (cc == 103) ? 32 : 16;

  if (cc == 100) {
    c.sub_arch = BlackwellSubArch::DatacenterB200Sm100;
    c.is_blackwell = true;
    c.is_datacenter_blackwell = true;
    c.has_tcgen05 = true;
    c.has_tmem = true;
    c.tmem_bw_b_per_cyc = kBwDatacenterTmemBwBytesPerCyc;
    c.mxfp8_2x_required = false;
    c.fp6_f32_full_rate = true;
    c.has_ultra_k96_fp4 = false;
    c.prefer_mxfp4_over_nvfp4 = true;
    c.prefer_clc_scheduling = false;
    c.pdl_overlap_ns = kBwB200PdlOverlapNs;
    c.tensormap_replace_cyc = kBwB200TensormapReplaceCyc;
  } else if (cc == 103) {
    c.sub_arch = BlackwellSubArch::DatacenterB300Sm103;
    c.is_blackwell = true;
    c.is_datacenter_blackwell = true;
    c.has_tcgen05 = true;
    c.has_tmem = true;
    c.tmem_bw_b_per_cyc = kBwDatacenterTmemBwBytesPerCyc;
    c.mxfp8_2x_required = false;
    c.fp6_f32_full_rate = true;
    c.has_ultra_k96_fp4 = true;
    c.prefer_mxfp4_over_nvfp4 = false;
    c.prefer_clc_scheduling = true;
    c.pdl_overlap_ns = kBwB300PdlOverlapNs;
    c.tensormap_replace_cyc = kBwB300TensormapReplaceCyc;
  } else if (cc == 120) {
    c.sub_arch = acc_f32_halved ? BlackwellSubArch::ConsumerSm120 : BlackwellSubArch::WorkstationSm120;
    c.is_blackwell = true;
    c.is_datacenter_blackwell = false;
    c.has_tcgen05 = false;
    c.has_tmem = false;
    c.tmem_bw_b_per_cyc = 0;
    c.mxfp8_2x_required = acc_f32_halved;
    // Consumer GeForce sm_120a fuses FP6 (e3m2/e2m3) accF32 to 0.50x rate; workstation RTX PRO 6000 is 1.00x.
    c.fp6_f32_full_rate = !acc_f32_halved;
    c.has_ultra_k96_fp4 = false;
    c.prefer_mxfp4_over_nvfp4 = false;
    c.prefer_clc_scheduling = false;
    c.pdl_overlap_ns = 0;
    c.tensormap_replace_cyc = 400;
  } else if (cc == 121) {
    c.sub_arch = BlackwellSubArch::SparkUmaSm121;
    c.is_blackwell = true;
    c.is_datacenter_blackwell = false;
    c.has_tcgen05 = false;
    c.has_tmem = false;
    c.tmem_bw_b_per_cyc = 0;
    c.mxfp8_2x_required = acc_f32_halved;
    c.fp6_f32_full_rate = !acc_f32_halved;
    c.has_ultra_k96_fp4 = false;
    c.prefer_mxfp4_over_nvfp4 = false;
    c.prefer_clc_scheduling = false;
    c.pdl_overlap_ns = 0;
    c.tensormap_replace_cyc = 400;
  }
  return c;
}

inline constexpr const char* blackwell_sub_arch_slug(BlackwellSubArch s) {
  switch (s) {
    case BlackwellSubArch::ConsumerSm120:       return "blackwell_consumer_sm120a";
    case BlackwellSubArch::WorkstationSm120:    return "blackwell_workstation_sm120a";
    case BlackwellSubArch::SparkUmaSm121:       return "blackwell_spark_uma_sm121a";
    case BlackwellSubArch::DatacenterB200Sm100: return "blackwell_b200_sm100a";
    case BlackwellSubArch::DatacenterB300Sm103: return "blackwell_b300_ultra_sm103a";
    case BlackwellSubArch::None:                return "non_blackwell";
  }
  return "non_blackwell";
}

// =================================================================================================
// 3. Environment Controls (Tri-State: -1 = Auto, 0 = Force Off, 1 = Force On)
// =================================================================================================

enum class BwTriState : int {
  Auto = -1,
  Off = 0,
  On = 1,
};

struct BlackwellWave4EnvConfig {
  BwTriState enable_tma_reduce_add = BwTriState::Auto;  // VX_BW_TMA_REDUCE_ADD
  BwTriState enable_tcgen05 = BwTriState::Auto;         // VX_BW_TCGEN05
  BwTriState enable_pdl = BwTriState::Auto;             // VX_BW_PDL
  BwTriState enable_clc = BwTriState::Auto;             // VX_BW_CLC
  BwTriState enable_ultra_k96 = BwTriState::Auto;       // VX_BW_ULTRA_K96
};

inline BwTriState parse_bw_tri_env(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return BwTriState::Auto;
  return (std::atoi(v) != 0) ? BwTriState::On : BwTriState::Off;
}

inline BlackwellWave4EnvConfig read_blackwell_wave4_env_config() {
  BlackwellWave4EnvConfig cfg{};
  cfg.enable_tma_reduce_add = parse_bw_tri_env("VX_BW_TMA_REDUCE_ADD");
  cfg.enable_tcgen05 = parse_bw_tri_env("VX_BW_TCGEN05");
  cfg.enable_pdl = parse_bw_tri_env("VX_BW_PDL");
  cfg.enable_clc = parse_bw_tri_env("VX_BW_CLC");
  cfg.enable_ultra_k96 = parse_bw_tri_env("VX_BW_ULTRA_K96");
  return cfg;
}

inline const BlackwellWave4EnvConfig& cached_blackwell_wave4_env_config() {
  static const BlackwellWave4EnvConfig kCfg = read_blackwell_wave4_env_config();
  return kCfg;
}

VX_BW_DC_HD inline constexpr bool bw_resolve_tri(BwTriState flag, bool auto_default) {
  if (flag == BwTriState::Off) return false;
  if (flag == BwTriState::On) return true;
  return auto_default;
}

// =================================================================================================
// 4. Datacenter Blackwell `tcgen05` 64-Bit SMEM & 32-Bit Instruction Descriptor Encoders
//    Bit layouts verified against PTX ISA 8.7+ and 1st-party B200 (sm_100a) & B300 (sm_103a) probes.
// =================================================================================================

enum class Tcgen05Swizzle : uint64_t {
  None = 0ull,         // SWIZZLE_NONE (e.g. UTCCP 32x128b.warpx4 scale broadcasts)
  Swizzle128B32B = 1ull,
  Swizzle128B = 2ull,  // Canonical 128B K-major swizzle (layout bits [63:61] == 2)
  Swizzle64B = 4ull,
  Swizzle32B = 6ull,
};

VX_BW_DC_HD inline constexpr uint64_t tcgen05_desc_addr14(uint64_t bytes) {
  return (bytes & 0x3FFFFull) >> 4ull;
}

// Encodes 64-bit `tcgen05` SMEM matrix descriptor:
//   bits [13:0]  = start_address >> 4
//   bits [29:16] = LBO >> 4 (leading dimension byte offset)
//   bits [45:32] = SBO >> 4 (stride dimension byte offset)
//   bit  [46]    = version = 1 (required on sm_100a / sm_103a)
//   bits [63:61] = swizzle layout mode
VX_BW_DC_HD inline constexpr uint64_t encode_tcgen05_smem_desc(
    uint32_t smem_addr_bytes,
    uint32_t lbo_bytes,
    uint32_t sbo_bytes,
    Tcgen05Swizzle swizzle) {
  return tcgen05_desc_addr14(smem_addr_bytes) |
         (tcgen05_desc_addr14(lbo_bytes) << 16ull) |
         (tcgen05_desc_addr14(sbo_bytes) << 32ull) |
         (1ull << 46ull) |
         (static_cast<uint64_t>(swizzle) << 61ull);
}

struct Tcgen05SmemDescFields {
  uint32_t start_addr_bytes = 0;
  uint32_t lbo_bytes = 0;
  uint32_t sbo_bytes = 0;
  uint32_t version = 0;
  uint32_t swizzle_raw = 0;
};

VX_BW_DC_HD inline constexpr Tcgen05SmemDescFields decode_tcgen05_smem_desc(uint64_t desc) {
  Tcgen05SmemDescFields f{};
  f.start_addr_bytes = static_cast<uint32_t>((desc & 0x3FFFull) << 4ull);
  f.lbo_bytes = static_cast<uint32_t>(((desc >> 16ull) & 0x3FFFull) << 4ull);
  f.sbo_bytes = static_cast<uint32_t>(((desc >> 32ull) & 0x3FFFull) << 4ull);
  f.version = static_cast<uint32_t>((desc >> 46ull) & 0x1ull);
  f.swizzle_raw = static_cast<uint32_t>((desc >> 61ull) & 0x7ull);
  return f;
}

// Encodes 32-bit `tcgen05.mma.kind::f16` Instruction Descriptor (FP16 or BF16, FP32/FP16 accum):
//   bit  [4]     = c_format (1 = F32, 0 = F16)
//   bits [9:7]   = a_format (0 = F16, 1 = BF16)
//   bits [12:10] = b_format (0 = F16, 1 = BF16)
//   bits [22:17] = n_dim >> 3
//   bits [28:24] = m_dim >> 4
VX_BW_DC_HD inline constexpr uint32_t encode_tcgen05_idesc_f16(
    uint32_t m_dim,
    uint32_t n_dim,
    bool is_bf16 = false,
    bool acc_f32 = true) {
  const uint32_t c_fmt = acc_f32 ? (1u << 4) : 0u;
  const uint32_t ab_fmt = is_bf16 ? ((1u << 7) | (1u << 10)) : 0u;
  return c_fmt | ab_fmt | (((n_dim >> 3) & 0x3Fu) << 17) | (((m_dim >> 4) & 0x1Fu) << 24);
}

// Encodes 32-bit `tcgen05.mma.kind::f8f6f4` Instruction Descriptor (FP8 E4M3 x E4M3 -> F32).
VX_BW_DC_HD inline constexpr uint32_t encode_tcgen05_idesc_fp8(
    uint32_t m_dim,
    uint32_t n_dim,
    bool acc_f32 = true) {
  const uint32_t c_fmt = acc_f32 ? (1u << 4) : 0u;
  return c_fmt | (((n_dim >> 3) & 0x3Fu) << 17) | (((m_dim >> 4) & 0x1Fu) << 24);
}

enum class Tcgen05BlockScaleFormat : uint32_t {
  Nvfp4Block16 = 0u,  // E2M1 x E2M1, UE4M3 scale_format=0 (bit [23]=0), K=64 (or K=96 on sm_103a)
  Mxfp4Block32 = 1u,  // E2M1 x E2M1, UE8M0 scale_format=1 (bit [23]=1), K=64 (or K=96 on sm_103a)
  Mxfp8Block32 = 2u,  // E4M3 x E4M3, UE8M0 scale_format=1 (bit [23]=1), K=32
};

// Encodes 32-bit `tcgen05.mma.kind::{mxf4nvf4,mxf8f6f4}.block_scale` Instruction Descriptor:
//   bits [9:7]   = a_format (1 = e2m1, 0 = e4m3)
//   bits [12:10] = b_format (1 = e2m1, 0 = e4m3)
//   bits [22:17] = n_dim >> 3
//   bit  [23]    = scale_format (0 = UE4M3 NVFP4, 1 = UE8M0 MXFP4/MXFP8)
//   bits [28:24] = m_dim >> 4
//   bit  [31]    = k_size (0 = K=64 standard, 1 = K=96 Ultra FP4 on B300 sm_103a ONLY!)
VX_BW_DC_HD inline constexpr uint32_t encode_tcgen05_idesc_block_scaled(
    Tcgen05BlockScaleFormat fmt,
    uint32_t m_dim,
    uint32_t n_dim,
    bool ultra_k96 = false) {
  const bool is_fp4 = (fmt != Tcgen05BlockScaleFormat::Mxfp8Block32);
  const uint32_t ab_fmt = is_fp4 ? ((1u << 7) | (1u << 10)) : 0u;
  const uint32_t scale_fmt = (fmt == Tcgen05BlockScaleFormat::Nvfp4Block16) ? 0u : (1u << 23);
  const uint32_t k_bit = (is_fp4 && ultra_k96) ? (1u << 31) : 0u;
  return ab_fmt | (((n_dim >> 3) & 0x3Fu) << 17) | scale_fmt | (((m_dim >> 4) & 0x1Fu) << 24) | k_bit;
}

// Exact PTX ISA 8.8 (Figures 239/241/243/251, SFA_ID=00 / SFB_ID=00) scale-factor SMEM layout
// for `tcgen05.cp.cta_group::1.32x128b.warpx4`:
//   - Each 512 B UTCCP block stores 32 lanes x 16 B (4 consecutive 32-bit TMEM cols [X..X+3]),
//     mapping row r in [0..127] to lane (r & 31), TMEM col X + (r >> 5), byte (sf_idx & 3).
//   - `sf_step` = 2 (MXFP4 K=64), 3 (MXFP4 K=96), 4 (NVFP4 K=64) -> 1 UTCCP block (cols X..X+3);
//     `sf_step` = 6 (NVFP4 K=96) -> 2 UTCCP blocks (cols X..X+3 for SF0..3, cols X+4..X+7 for SF4..5).
VX_BW_DC_HD inline constexpr int tcgen05_fp4_sf_utccp_blocks(int sf_step) {
  return (sf_step + 3) >> 2;
}

VX_BW_DC_HD inline constexpr int tcgen05_fp4_sf_smem_byte_offset(int row, int sf_idx) {
  return ((sf_idx >> 2) * 512) + ((row & 31) * 16) + ((row >> 5) * 4) + (sf_idx & 3);
}

// =================================================================================================
// 5. Pillar 1: Fail-Closed TMA Reduce-Add Split-K Planner (sm_90a / sm_100a / sm_103a / sm_120a)
// =================================================================================================

struct TmaReduceSplitKPlan {
  bool use_tma_reduce = false;  // true ONLY when all hardware, determinism, alignment, and epilogue gates pass
  bool need_zero_dst = false;   // true when use_tma_reduce && !accumulate (host must zero [M, N] dst first)
  uint32_t row_bytes = 0;       // Valid bytes per row (guaranteed positive multiple of 16 when use_tma_reduce)
  const char* reject_reason = "ok";
};

// Strictly fail-closed planner for direct TMA Hardware Reduce-Add Split-K epilogue.
// Guarantees fallback to deterministic workspace+combine whenever:
//   - det_mode == true (deterministic / reproducible / exact mode)
//   - GPU is pre-Hopper (cc < 90) or compiled binary lacks sm_90+ cubin/PTX
//   - split_k < 2 or multi-segment output (n_segs != 1)
//   - non-linear epilogue (e.g. SiLU/ReLU/GeLU must run AFTER full K reduction)
//   - element type is not 4-byte float (or 2-byte half/bf16 when allow_fp16_reduce == true)
//   - global pointer, row stride (ldy * elem_bytes), or row width (N * elem_bytes) violates 16-byte TMA alignment
//   - !accumulate with strided ldy != N (prevents over-zeroing padding columns without 2D memset)
VX_BW_DC_HD inline constexpr TmaReduceSplitKPlan plan_blackwell_splitk_tma_reduce(
    int cc,
    bool binary_has_tma_reduce,
    bool det_mode,
    int split_k,
    int n_segs,
    int elem_bytes,
    uintptr_t dst_addr,
    int M,
    int N,
    int64_t ldy,
    bool accumulate,
    bool linear_epilogue,
    bool env_enabled = true,
    bool allow_fp16_reduce = false) {
  TmaReduceSplitKPlan p{};
  if (!env_enabled) { p.reject_reason = "env_disabled"; return p; }
  if (det_mode) { p.reject_reason = "det_mode"; return p; }
  if (cc < 90) { p.reject_reason = "arch_lt_sm90"; return p; }
  if (!binary_has_tma_reduce) { p.reject_reason = "binary_lacks_sm90"; return p; }
  if (split_k < 2) { p.reject_reason = "split_k_lt_2"; return p; }
  if (n_segs != 1) { p.reject_reason = "multi_segment"; return p; }
  if (!linear_epilogue) { p.reject_reason = "nonlinear_epilogue"; return p; }
  if (elem_bytes != 4 && !(allow_fp16_reduce && elem_bytes == 2)) {
    p.reject_reason = "unsupported_elem_bytes";
    return p;
  }
  if (M <= 0 || N <= 0 || ldy < static_cast<int64_t>(N)) {
    p.reject_reason = "invalid_dims";
    return p;
  }
  if (dst_addr == 0u || (dst_addr & 15u) != 0u) {
    p.reject_reason = "dst_not_16b_aligned";
    return p;
  }
  const int64_t row_b = static_cast<int64_t>(N) * static_cast<int64_t>(elem_bytes);
  const int64_t stride_b = ldy * static_cast<int64_t>(elem_bytes);
  if ((row_b & 15) != 0 || (stride_b & 15) != 0) {
    p.reject_reason = "stride_or_width_not_16b";
    return p;
  }
  if (!accumulate && ldy != static_cast<int64_t>(N)) {
    p.reject_reason = "strided_non_accumulate";
    return p;
  }
  p.use_tma_reduce = true;
  p.need_zero_dst = !accumulate;
  p.row_bytes = static_cast<uint32_t>(row_b);
  p.reject_reason = "ok";
  return p;
}

// =================================================================================================
// 6. Pillar 3: Datacenter B200 (sm_100a) & B300 Ultra (sm_103a) tcgen05/TMEM Policy Planners
// =================================================================================================

struct Tcgen05GemmPlan {
  bool supported = false;
  bool use_2cta_cluster = false;
  bool use_pdl = false;
  bool use_clc_scheduler = false;
  bool use_ultra_k96 = false;
  bool prefer_mxfp4 = false;
  bool use_tma_reduce_splitk = false;
  int bm = 128;
  int bn = 128;
  int bk = 64;
  int epilogue_warpgroups = 2;  // 2-WG + 2x LDTM.16x256b.x4 saturates 256 B/c/SM TMEM bandwidth
  int tmem_cols = 256;
  int smem_bytes = 0;
  const char* reject_reason = "ok";
};

VX_BW_DC_HD inline constexpr Tcgen05GemmPlan plan_tcgen05_gemm(
    const BlackwellSiliconCaps& caps,
    int M,
    int N,
    int K,
    bool is_fp4,
    bool det_mode,
    const BlackwellWave4EnvConfig& env) {
  Tcgen05GemmPlan p{};
  if (!caps.has_tcgen05 || !caps.has_tmem) {
    p.reject_reason = "no_tcgen05_tmem";
    return p;
  }
  if (!bw_resolve_tri(env.enable_tcgen05, true)) {
    p.reject_reason = "env_disabled";
    return p;
  }
  const bool can_ultra_k96 = is_fp4 && caps.has_ultra_k96_fp4 && ((K % 96) == 0) &&
                             bw_resolve_tri(env.enable_ultra_k96, true);
  if (M <= 0 || N <= 0 || K <= 0 || (((K & 63) != 0) && !can_ultra_k96)) {
    p.reject_reason = "invalid_dims";
    return p;
  }
  p.supported = true;
  p.use_2cta_cluster = (M >= 256 && N >= 256);
  p.bm = p.use_2cta_cluster ? 256 : 128;
  p.bn = (N >= 256) ? 256 : 128;
  p.use_ultra_k96 = can_ultra_k96;
  p.bk = is_fp4 ? (p.use_ultra_k96 ? 96 : 64) : 64;
  p.prefer_mxfp4 = is_fp4 && caps.prefer_mxfp4_over_nvfp4;
  p.use_pdl = bw_resolve_tri(env.enable_pdl, caps.pdl_overlap_ns > 0);
  p.use_clc_scheduler = bw_resolve_tri(env.enable_clc, caps.prefer_clc_scheduling) && !det_mode;
  p.use_tma_reduce_splitk = caps.has_tma_reduce_add && !det_mode &&
                            bw_resolve_tri(env.enable_tma_reduce_add, true);
  p.epilogue_warpgroups = 2;  // 2-WG (256 threads) + pipelined 2x LDTM.16x256b.x4 -> 256 B/c/SM
  p.tmem_cols = (p.bn >= 256) ? 512 : 256;
  // 2-stage A + B SMEM budget (fits easily inside 227 KiB sm_100a/sm_103a SMEM cap):
  const int elem_num = is_fp4 ? 1 : 2;
  const int elem_den = is_fp4 ? 2 : 1;
  const int a_tile = (128 * p.bk * elem_num) / elem_den;
  const int b_tile = (p.bn * p.bk * elem_num) / elem_den;
  p.smem_bytes = 2 * (a_tile + b_tile) + 4096;
  if (p.smem_bytes > caps.smem_optin_cap_bytes) {
    p.supported = false;
    p.reject_reason = "smem_exceeds_cap";
  }
  return p;
}

struct Tcgen05AttnPlan {
  bool supported = false;
  bool use_ts_mma_pv = false;       // A=P stays in TMEM for P*V TS-MMA (zero SMEM roundtrip)
  bool use_pdl = false;
  bool use_clc_scheduler = false;
  int mufu_ex2_ops_per_cyc = 16;    // 32 on B300 Ultra sm_103a (2.00x softmax overlap!)
  int softmax_ex2_batch = 8;        // 16 elements/step on sm_103a (2x MUFU.EX2), 8 on sm_100a
  int tile_q = 128;
  int tile_kv = 128;
  int smem_bytes = 0;
  const char* reject_reason = "ok";
};

VX_BW_DC_HD inline constexpr Tcgen05AttnPlan plan_tcgen05_attention(
    const BlackwellSiliconCaps& caps,
    int head_dim,
    bool det_mode,
    const BlackwellWave4EnvConfig& env) {
  Tcgen05AttnPlan p{};
  if (!caps.has_tcgen05 || !caps.has_tmem) {
    p.reject_reason = "no_tcgen05_tmem";
    return p;
  }
  if (!bw_resolve_tri(env.enable_tcgen05, true)) {
    p.reject_reason = "env_disabled";
    return p;
  }
  if (head_dim != 64 && head_dim != 128 && head_dim != 192 && head_dim != 256) {
    p.reject_reason = "unsupported_head_dim";
    return p;
  }
  p.supported = true;
  p.use_ts_mma_pv = true;
  p.use_pdl = bw_resolve_tri(env.enable_pdl, caps.pdl_overlap_ns > 0);
  p.use_clc_scheduler = bw_resolve_tri(env.enable_clc, caps.prefer_clc_scheduling) && !det_mode;
  p.mufu_ex2_ops_per_cyc = caps.mufu_ex2_ops_per_cyc;
  p.softmax_ex2_batch = (caps.mufu_ex2_ops_per_cyc >= 32) ? 16 : 8;
  p.tile_q = 128;
  p.tile_kv = (head_dim <= 128) ? 128 : 64;
  // Q(tile_q * D * 2) + 2-stage K + 2-stage V + mbar/meta <= 227 KiB
  p.smem_bytes = (p.tile_q * head_dim * 2) + 2 * (p.tile_kv * head_dim * 2) +
                 2 * (p.tile_kv * (head_dim > 128 ? 128 : head_dim) * 2) + 4096;
  if (p.smem_bytes > caps.smem_optin_cap_bytes) {
    p.tile_kv = 64;
    p.smem_bytes = (p.tile_q * head_dim * 2) + 2 * (p.tile_kv * head_dim * 2) +
                   2 * (p.tile_kv * (head_dim > 128 ? 128 : head_dim) * 2) + 4096;
  }
  if (p.smem_bytes > caps.smem_optin_cap_bytes) {
    p.supported = false;
    p.reject_reason = "smem_exceeds_cap";
  }
  return p;
}

}  // namespace vx::arch::blackwell
