#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_m5_mxfp4_sm90.cuh
// Native Hopper (sm_90a) Pre-Quantized E4M3 + `kBM=64, kBN=128, kBK=128` 2-Stage Overlapped `QGMMA`
// Grouped Latent MoE Kernel for Mistral-5 / NemoChonk-95B & Flash-422B (uniform & ragged `exp_ff_opt`).
//
// Cycle 4 Breakthroughs:
//   - `HopperE4m3Act128` (144 B == `sizeof(FitqAct128)` -> 100% reuses existing `d_z_xq` / `d_exp_hq`, ZERO new VRAM!)
//   - 1-pass `k_hopper_m5_quant_act_e4m3<FUSE_RELU2>`: fuses clamped ReLU^2 + FP32->E4M3 ONCE per layer
//     (guarantees exact ReLU^2 parity and cuts Down activation HBM traffic by 8x with `kBN=128`!).
//   - `kBN = 128` (`wgmma_m64n128k32_f32_e4m3_ss`, 1 thread per B row -> ZERO warp shuffles in weight unpack,
//     2x fewer WGMMA issues, OOB-safe `ld.global.cs.b32` 32-bit streaming loads for MXFP4 weights!).

#include <cstdint>

#include "arch/hopper/hopper_nvfp4_e4m3_sm90.cuh"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace vx::arch::hopper {

struct alignas(16) HopperE4m3Act128 {
  uint8_t q[128];
  float scale;
  uint32_t _pad[3];
};
static_assert(sizeof(HopperE4m3Act128) == 144, "HopperE4m3Act128 must match FitqAct128 (144 B)");

__device__ __forceinline__ uint32_t hop_ld_cs_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 hop_ld_cs_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t hop_shf_r_clamp(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  uint32_t out;
  asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sh));
  return out;
#else
  return (sh >= 32u) ? hi : ((sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh))));
#endif
}

__device__ __forceinline__ int32_t hop_dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// Fused low/high E2M1 nibbles -> 4 signed FP8 E4M3FN bytes directly from packed 4-byte word `w`
// (eliminates 16-bit nibble pack + 4x sign scatter shifts, bit-identical to hop_e2m1x4_lut_to_e4m3x4).
__device__ __forceinline__ uint32_t hop_mxfp4_lo_to_e4m3x4(uint32_t w, uint32_t lut_lo, uint32_t lut_hi) {
  const uint32_t v = w & 0x07070707u;
  const uint32_t t = v | (v >> 4);
  const uint32_t sel = (t & 0x00FFu) | ((t >> 8) & 0xFF00u);
  return __byte_perm(lut_lo, lut_hi, sel) | ((w << 4) & 0x80808080u);
}

__device__ __forceinline__ uint32_t hop_mxfp4_hi_to_e4m3x4(uint32_t w, uint32_t lut_lo, uint32_t lut_hi) {
  const uint32_t v = (w >> 4) & 0x07070707u;
  const uint32_t t = v | (v >> 4);
  const uint32_t sel = (t & 0x00FFu) | ((t >> 8) & 0xFF00u);
  return __byte_perm(lut_lo, lut_hi, sel) | (w & 0x80808080u);
}

struct HopperQ8Act32 {
  float d;
  int32_t q[8];
};
static_assert(sizeof(HopperQ8Act32) == 36, "HopperQ8Act32 must be 36 B (4x == 144 B HopperE4m3Act128)");

// Smooth tanh-clamped ReLU^2 matching vx::mistral5::fitq::clamped_relu2 (clamp_c <= 0 disables clamp).
__device__ __forceinline__ float hop_m5_clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    float t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x / clamp_c));
#else
    t = tanhf(x / clamp_c);
#endif
    const float y = clamp_c * t;
    return y * y;
  }
  return x * x;
}

template <bool FUSE_RELU2>
__global__ void __launch_bounds__(128) k_hopper_m5_quant_act_e4m3(
    const float* CX_PDL_RESTRICT src_f32,
    int src_stride,
    int n_rows_max,
    int K,
    float clamp_c,
    const int* CX_PDL_RESTRICT d_counts,
    HopperE4m3Act128* __restrict__ dst_q,
    int ng_max = 0,
    const int* CX_PDL_RESTRICT starts = nullptr,
    const int* CX_PDL_RESTRICT exp_ff_opt = nullptr) {
  pdl_wait();
  const int n_rows = d_counts ? min(n_rows_max, d_counts[1]) : n_rows_max;
  const int nb = (K + 127) >> 7;
  const int total_blks = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total_blks) {
    pdl_launch_dependents();
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;

  // Ragged expert clamp: binary-search starts[0..ng] to get this cell's exact eff_k so
  // uninitialized/stale tail columns [eff_k .. K) NEVER leak into warp amax or E4M3 payload!
  int row_k = K;
  if (exp_ff_opt != nullptr && starts != nullptr) {
    const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
    if (ng <= 0 || r >= starts[ng]) {
      row_k = 0;
    } else {
      int lo = 0;
      int hi = ng;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (starts[mid] <= r) lo = mid;
        else hi = mid;
      }
      row_k = min(K, exp_ff_opt[lo]);
    }
  }
  if ((b << 7) >= row_k) {
    pdl_launch_dependents();
    return;
  }

  const int col = (b << 7) + (lane << 2);
  const float* xp = src_f32 + static_cast<int64_t>(r) * src_stride + col;
  float4 fv;
  if (col + 4 <= row_k) {
    if ((src_stride & 3) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(fv.x), "=f"(fv.y), "=f"(fv.z), "=f"(fv.w)
                   : "l"(xp));
#else
      fv = __ldg(reinterpret_cast<const float4*>(xp));
#endif
    } else {
      fv = make_float4(xp[0], xp[1], xp[2], xp[3]);
    }
    if constexpr (FUSE_RELU2) {
      fv.x = hop_m5_clamped_relu2(fv.x, clamp_c);
      fv.y = hop_m5_clamped_relu2(fv.y, clamp_c);
      fv.z = hop_m5_clamped_relu2(fv.z, clamp_c);
      fv.w = hop_m5_clamped_relu2(fv.w, clamp_c);
    }
  } else {
    fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < row_k) {
      fv.x = xp[0];
      if (col + 1 < row_k) fv.y = xp[1];
      if (col + 2 < row_k) fv.z = xp[2];
      if (col + 3 < row_k) fv.w = xp[3];
      if constexpr (FUSE_RELU2) {
        fv.x = hop_m5_clamped_relu2(fv.x, clamp_c);
        if (col + 1 < row_k) fv.y = hop_m5_clamped_relu2(fv.y, clamp_c);
        if (col + 2 < row_k) fv.z = hop_m5_clamped_relu2(fv.z, clamp_c);
        if (col + 3 < row_k) fv.w = hop_m5_clamped_relu2(fv.w, clamp_c);
      }
    }
  }
  float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
  }
  const bool valid = (amax > 1e-30f) && isfinite(amax);  // Prevents subnormal ReLU^2 amax (~1e-40) -> inv=+Inf -> 0*Inf=0x7F (E4M3 NaN)!
  const float sc = valid ? (amax * (1.0f / kHopperFp8ActPeak)) : 0.0f;
  const float inv = valid ? (kHopperFp8ActPeak / amax) : 0.0f;

  const uint32_t packed =
      static_cast<uint32_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(fv.x * inv, fv.y * inv)) |
      (static_cast<uint32_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(fv.z * inv, fv.w * inv)) << 16);

  HopperE4m3Act128* out = dst_q + wid;
  reinterpret_cast<uint32_t*>(out->q)[lane] = packed;
  if (lane == 0) out->scale = sc;
  pdl_launch_dependents();
}

template <bool FUSE_RELU2>
__global__ void __launch_bounds__(128) k_hopper_m5_quant_act_q8(
    const float* CX_PDL_RESTRICT src_f32,
    int src_stride,
    int n_rows_max,
    int K,
    float clamp_c,
    const int* CX_PDL_RESTRICT d_counts,
    HopperQ8Act32* __restrict__ dst_q8,
    int ng_max = 0,
    const int* CX_PDL_RESTRICT starts = nullptr,
    const int* CX_PDL_RESTRICT exp_ff_opt = nullptr) {
  pdl_wait();
  const int n_rows = d_counts ? min(n_rows_max, d_counts[1]) : n_rows_max;
  const int nb = K >> 5;
  const int total_blks = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total_blks) {
    pdl_launch_dependents();
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;

  int row_k = K;
  if (exp_ff_opt != nullptr && starts != nullptr) {
    const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
    if (ng <= 0 || r >= starts[ng]) {
      row_k = 0;
    } else {
      int lo = 0;
      int hi = ng;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (starts[mid] <= r) lo = mid;
        else hi = mid;
      }
      row_k = min(K, exp_ff_opt[lo]);
    }
  }
  if ((b << 5) >= row_k) {
    pdl_launch_dependents();
    return;
  }

  const int col = (b << 5) + lane;
  float v = (col < row_k) ? src_f32[static_cast<int64_t>(r) * src_stride + col] : 0.0f;
  if constexpr (FUSE_RELU2) {
    if (col < row_k) v = hop_m5_clamped_relu2(v, clamp_c);
  }
  float mx = fabsf(v);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const bool valid = (mx > 0.0f && isfinite(mx));
  const float d = valid ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv = valid ? (127.0f / mx) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
  const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
  const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
  const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
  HopperQ8Act32* out = dst_q8 + wid;
  if ((lane & 3) == 0) {
    out->q[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
  }
  if (lane == 0) out->d = d;
  pdl_launch_dependents();
}

__device__ __forceinline__ void hop_m5_unpack_mxfp4_row128_sw128(
    const uint8_t* __restrict__ wbase,
    size_t row_stride_bytes,
    int eff_m,
    int g_row,
    int kt,
    int nkt,
    int valid_sbs,
    int sm_r,
    uint8_t* smem_b_tile,
    float* smem_sfb_row) {
  if (g_row >= eff_m || valid_sbs <= 0) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int c16 = 0; c16 < 8; ++c16) {
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r),
                                                  static_cast<uint32_t>(c16 << 4))) = z4;
    }
    smem_sfb_row[sm_r] = 0.0f;
    return;
  }

  const uint8_t* blk_base = wbase + static_cast<size_t>(g_row) * row_stride_bytes +
                            static_cast<size_t>(kt << 2) * kHopperMxfp4BlockBytes;
  // Pass 1: Read up to 4 UE8M0 exponents -> e_max (4 bytes, zero register buffering, OOB-safe on ragged half-tiles!)
  const uint8_t eu0 = (0 < valid_sbs) ? __ldg(blk_base + 0) : 0xFFu;
  const uint8_t eu1 = (1 < valid_sbs) ? __ldg(blk_base + 17) : 0xFFu;
  const uint8_t eu2 = (2 < valid_sbs) ? __ldg(blk_base + 34) : 0xFFu;
  const uint8_t eu3 = (3 < valid_sbs) ? __ldg(blk_base + 51) : 0xFFu;
  const int e0 = (eu0 == 0xFFu) ? -1 : static_cast<int>(eu0);
  const int e1 = (eu1 == 0xFFu) ? -1 : static_cast<int>(eu1);
  const int e2 = (eu2 == 0xFFu) ? -1 : static_cast<int>(eu2);
  const int e3 = (eu3 == 0xFFu) ? -1 : static_cast<int>(eu3);
  const int e_max = max(max(e0, e1), max(e2, e3));
  smem_sfb_row[sm_r] = (e_max >= 0) ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                                       (1.0f / kHopperFp4WgtScaleNorm))
                                    : 0.0f;

  // Pass 2: Stream one 17-byte MXFP4 block at a time (peak 7 live regs -> STRICT 0 B local stack spills!)
  const bool tail_safe = (kt + 1 < nkt) || (g_row + 1 < eff_m);
  auto emit_sb = [&](int sb, int e_sb) {
    const uint32_t col_off = static_cast<uint32_t>(sb << 5);
    if (sb >= valid_sbs) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off)) = z4;
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off + 16u)) = z4;
      return;
    }
    uint32_t lut_lo = 0u, lut_hi = 0u;
    if (e_max >= 0 && e_sb >= 0) {
      hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
    }
    const uint8_t* qp = blk_base + sb * 17 + 1;
    const uintptr_t qaddr = reinterpret_cast<uintptr_t>(qp);
    const uint32_t bo = static_cast<uint32_t>(qaddr & 3u);
    uint32_t w0, w1, w2, w3;
    if (bo == 0u) {
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(qaddr);
      w0 = hop_ld_cs_u32(wp + 0);
      w1 = hop_ld_cs_u32(wp + 1);
      w2 = hop_ld_cs_u32(wp + 2);
      w3 = hop_ld_cs_u32(wp + 3);
    } else if (tail_safe || (sb + 1 < valid_sbs)) {
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(qaddr & ~uintptr_t(3));
      const uint32_t u0 = hop_ld_cs_u32(wp + 0);
      const uint32_t u1 = hop_ld_cs_u32(wp + 1);
      const uint32_t u2 = hop_ld_cs_u32(wp + 2);
      const uint32_t u3 = hop_ld_cs_u32(wp + 3);
      const uint32_t u4 = hop_ld_cs_u32(wp + 4);
      const unsigned sh = bo << 3;
      w0 = __funnelshift_r(u0, u1, sh);
      w1 = __funnelshift_r(u1, u2, sh);
      w2 = __funnelshift_r(u2, u3, sh);
      w3 = __funnelshift_r(u3, u4, sh);
    } else {
      w0 = hop_ld_u32_unaligned(qp + 0);
      w1 = hop_ld_u32_unaligned(qp + 4);
      w2 = hop_ld_u32_unaligned(qp + 8);
      w3 = hop_ld_u32_unaligned(qp + 12);
    }
    uint4 lo16, hi16;
    lo16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w0), lut_lo, lut_hi);
    lo16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w1), lut_lo, lut_hi);
    lo16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w2), lut_lo, lut_hi);
    lo16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w3), lut_lo, lut_hi);
    hi16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w0), lut_lo, lut_hi);
    hi16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w1), lut_lo, lut_hi);
    hi16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w2), lut_lo, lut_hi);
    hi16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w3), lut_lo, lut_hi);

    *reinterpret_cast<uint4*>(
        smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off)) = lo16;
    *reinterpret_cast<uint4*>(
        smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off + 16u)) = hi16;
  };
  emit_sb(0, e0);
  emit_sb(1, e1);
  emit_sb(2, e2);
  emit_sb(3, e3);
}

template <bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(128, 3) k_hopper_m5_moe_mxfp4_wgmma_sm90(
    int ng_max,
    int K_max,
    int M_max,
    const uint64_t* __restrict__ ptrs,
    const int* __restrict__ starts,
    const int* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const HopperE4m3Act128* __restrict__ act_q,
    int act_nb_k,
    float* __restrict__ out_f32,
    int out_stride,
    const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBM = 64;
  constexpr int kBN = 128;
  constexpr int kStages = 2;

  struct alignas(1024) M5Mx128Smem {
    alignas(1024) uint8_t A[kStages][kBM * 128];  // 16 KiB (128B swizzled)
    alignas(1024) uint8_t B[kStages][kBN * 128];  // 32 KiB (128B swizzled)
    alignas(16)   float   sfa[kStages][kBM];      // 512 B
    alignas(16)   float   sfb[kStages][kBN];      // 1024 B
  };
  extern __shared__ uint8_t raw_smem[];
  M5Mx128Smem& sm = *reinterpret_cast<M5Mx128Smem*>(raw_smem);

  // CRITICAL: wait for preceding stream kernels (bucket_resident + quant_act_e4m3) BEFORE reading d_counts[0]!
  pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int row_begin = static_cast<int>(blockIdx.x) * kBN;
  if (row_begin >= M_max) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..127 (1 warpgroup)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g_id;
  const int r1 = r0 + 8;

  const int st_r = tid >> 1;          // 0..63
  const int st_half = tid & 1;        // 0..1 (cols 0..63 or 64..127)
  const int st_col_base = st_half << 6;

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0], 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0) {
      if constexpr (IS_DOWN && !ATOMIC_OUT) {
        const int e0 = starts[g];
        const int e1 = starts[g + 1];
        for (int eb = e0 + static_cast<int>(blockIdx.z) * kBM; eb < e1; eb += static_cast<int>(gridDim.z) * kBM) {
          const int cnt = min(kBM, e1 - eb);
          const int c = row_begin + tid;
          if (c < M_max) {
            for (int r = 0; r < cnt; ++r) {
              out_f32[static_cast<int64_t>(eb + r) * out_stride + c] = 0.0f;
            }
          }
        }
      }
      continue;
    }
    if ((IS_DOWN ? ((eff_k & 31) != 0) : ((eff_k & 127) != 0)) || row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    if (e0 >= e1) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int nb32 = eff_k >> 5;
    const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;
    const int nkt = (eff_k + 127) >> 7;

    for (int eb = e0 + static_cast<int>(blockIdx.z) * kBM; eb < e1; eb += static_cast<int>(gridDim.z) * kBM) {
      const int cnt = min(kBM, e1 - eb);
      const bool row_ok = (st_r < cnt);
      const int src_row = row_ok ? (IS_DOWN ? (eb + st_r) : __ldg(cell_row + eb + st_r)) : 0;

      auto stage_ab = [&](int kt, int buf) {
        // 1) Coalesced uint4 copy from pre-quantized `HopperE4m3Act128` -> 128B swizzled SMEM A
        if (row_ok) {
          const HopperE4m3Act128* ap = act_q + static_cast<size_t>(src_row) * act_nb_k + kt;
          const uint4* q4 = reinterpret_cast<const uint4*>(ap->q + st_col_base);
#pragma unroll
          for (int c16 = 0; c16 < 4; ++c16) {
            *reinterpret_cast<uint4*>(
                sm.A[buf] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(st_r),
                                                      static_cast<uint32_t>(st_col_base + (c16 << 4)))) = __ldg(q4 + c16);
          }
          if (st_half == 0) sm.sfa[buf][st_r] = __ldg(&ap->scale);
        } else {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int c16 = 0; c16 < 4; ++c16) {
            *reinterpret_cast<uint4*>(
                sm.A[buf] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(st_r),
                                                      static_cast<uint32_t>(st_col_base + (c16 << 4)))) = z4;
          }
          if (st_half == 0) sm.sfa[buf][st_r] = 0.0f;
        }

        // 2) 128-row MXFP4 -> 128B-swizzled E4M3 unpack (1 thread per row, zero shuffles, ragged half-tile zeroing!)
        const int valid_sbs = min(4, nb32 - (kt << 2));
        hop_m5_unpack_mxfp4_row128_sw128(
            wbase, rb, eff_m, row_begin + tid, kt, nkt, valid_sbs, tid, sm.B[buf], sm.sfb[buf]);
      };

      float acc[64];
      float facc[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

      stage_ab(0, 0);
      fence_proxy_async_shared_cta();
      __syncthreads();

      for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1;
        uint64_t da = gmma_desc_advance_bytes(desc_a0, cur * 8192);
        uint64_t db = gmma_desc_advance_bytes(desc_b0, cur * 16384);

        wgmma_fence();
        wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da, db);
        wgmma_commit_group();

        if (kt + 1 < nkt) {
          stage_ab(kt + 1, cur ^ 1);
          fence_proxy_async_shared_cta();
        }

        wgmma_wait_group<0>();

        const float sa0 = sm.sfa[cur][r0];
        const float sa1 = sm.sfa[cur][r1];
        const float* sfb_p = sm.sfb[cur];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c0 = (i << 3) + (t4 << 1);
          const float sb0 = sfb_p[c0];
          const float sb1 = sfb_p[c0 + 1];
          facc[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc[4 * i + 0]);
          facc[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc[4 * i + 1]);
          facc[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc[4 * i + 2]);
          facc[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc[4 * i + 3]);
        }

        if (kt + 1 < nkt) {
          __syncthreads();
        }
      }

      // Epilogue: store Up (`h_out`) or weighted/atomic Down (`z_out`)
      const bool ok_r0 = (r0 < cnt);
      const bool ok_r1 = (r1 < cnt);
      if constexpr (!IS_DOWN) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c0 = row_begin + (i << 3) + (t4 << 1);
          const int c1 = c0 + 1;
          if (ok_r0) {
            float* dst0 = out_f32 + static_cast<int64_t>(eb + r0) * out_stride;
            if (c0 < eff_m) dst0[c0] = facc[4 * i + 0];
            if (c1 < eff_m) dst0[c1] = facc[4 * i + 1];
          }
          if (ok_r1) {
            float* dst1 = out_f32 + static_cast<int64_t>(eb + r1) * out_stride;
            if (c0 < eff_m) dst1[c0] = facc[4 * i + 2];
            if (c1 < eff_m) dst1[c1] = facc[4 * i + 3];
          }
        }
      } else {
        const float w0 = ok_r0 ? (cell_w ? __ldg(cell_w + eb + r0) : 1.0f) : 0.0f;
        const float w1 = ok_r1 ? (cell_w ? __ldg(cell_w + eb + r1) : 1.0f) : 0.0f;
        const int dst_r0 = ok_r0 ? (ATOMIC_OUT ? __ldg(cell_row + eb + r0) : (eb + r0)) : 0;
        const int dst_r1 = ok_r1 ? (ATOMIC_OUT ? __ldg(cell_row + eb + r1) : (eb + r1)) : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c0 = row_begin + (i << 3) + (t4 << 1);
          const int c1 = c0 + 1;
          if (ok_r0) {
            float* dst0 = out_f32 + static_cast<int64_t>(dst_r0) * out_stride;
            if constexpr (ATOMIC_OUT) {
              if (c0 < eff_m) atomicAdd(dst0 + c0, facc[4 * i + 0] * w0);
              if (c1 < eff_m) atomicAdd(dst0 + c1, facc[4 * i + 1] * w0);
            } else {
              if (c0 < eff_m) dst0[c0] = facc[4 * i + 0] * w0;
              if (c1 < eff_m) dst0[c1] = facc[4 * i + 1] * w0;
            }
          }
          if (ok_r1) {
            float* dst1 = out_f32 + static_cast<int64_t>(dst_r1) * out_stride;
            if constexpr (ATOMIC_OUT) {
              if (c0 < eff_m) atomicAdd(dst1 + c0, facc[4 * i + 2] * w1);
              if (c1 < eff_m) atomicAdd(dst1 + c1, facc[4 * i + 3] * w1);
            } else {
              if (c0 < eff_m) dst1[c0] = facc[4 * i + 2] * w1;
              if (c1 < eff_m) dst1[c1] = facc[4 * i + 3] * w1;
            }
          }
        }
      }
      __syncthreads();
    }
  }
  pdl_launch_dependents();
#else
  (void)ng_max; (void)K_max; (void)M_max; (void)ptrs; (void)starts; (void)cell_row;
  (void)cell_w; (void)exp_ff_opt; (void)act_q; (void)act_nb_k; (void)out_f32;
  (void)out_stride; (void)d_counts;
#endif
}

// =================================================================================================
// Cycle 10: 4-Thread Coalesced MXFP4 (68 B = 17 u32s) -> 128B-Swizzled E4M3 Unpack
//   - Eliminates 4-way `bo` warp divergence, 4 separate `__ldg` scale loads, and overlapping loads!
//   - Uses 128-bit `ld.global.cs.v4.u32` on 16B-aligned tiles + 1-op `__shfl_down_sync` + branchless
//     `shf.r.clamp.b32` + fused sign-bit `hop_mxfp4_lo/hi_to_e4m3x4` (0 B spills!).
// =================================================================================================
__device__ __forceinline__ void hop_m5_unpack_mxfp4_sb32_sw128(
    const uint8_t* __restrict__ wbase,
    size_t row_stride_bytes,
    int eff_m,
    int g_row,
    int kt,
    int nkt,
    int valid_sbs,
    int sm_r,
    int sb,
    uint8_t* smem_b_tile,
    float* smem_sfb_row) {
  (void)nkt;
  const uint32_t col_off = static_cast<uint32_t>(sb << 5);
  const bool row_valid = (g_row < eff_m);
  const bool sb_valid = row_valid && (sb < valid_sbs);
  const uint8_t* blk_base = row_valid
                                ? (wbase + static_cast<size_t>(g_row) * row_stride_bytes +
                                   static_cast<size_t>(kt << 2) * kHopperMxfp4BlockBytes)
                                : nullptr;
  const bool aligned4 = row_valid && (valid_sbs == 4) && ((reinterpret_cast<uintptr_t>(blk_base) & 3u) == 0u);

  uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
  if (aligned4) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk_base);
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
      const uint4 v4 = hop_ld_cs_u4(reinterpret_cast<const uint4*>(p) + sb);
      u0 = v4.x; u1 = v4.y; u2 = v4.z; u3 = v4.w;
    } else {
      const uint32_t* ps = p + (sb << 2);
      u0 = hop_ld_cs_u32(ps + 0);
      u1 = hop_ld_cs_u32(ps + 1);
      u2 = hop_ld_cs_u32(ps + 2);
      u3 = hop_ld_cs_u32(ps + 3);
    }
  }
  // All 32 warp lanes converge on both the u0->u4 neighbor shuffle and the e_max 4-lane shuffle.
  const uint32_t u4_shfl = __shfl_down_sync(0xFFFFFFFFu, u0, 1);

  uint8_t eu = 0xFFu;
  uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
  if (aligned4) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(blk_base);
    const uint32_t u4 = (sb == 3) ? hop_ld_cs_u32(p + 16) : u4_shfl;
    eu = static_cast<uint8_t>((u0 >> (sb << 3)) & 0xFFu);
    const uint32_t sh_c = static_cast<uint32_t>((sb + 1) << 3);  // 8, 16, 24, or 32
    w0 = hop_shf_r_clamp(u0, u1, sh_c);
    w1 = hop_shf_r_clamp(u1, u2, sh_c);
    w2 = hop_shf_r_clamp(u2, u3, sh_c);
    w3 = hop_shf_r_clamp(u3, u4, sh_c);
  } else if (sb_valid) {
    const uint8_t* qp = blk_base + sb * 17;
    eu = __ldg(qp);
    w0 = hop_ld_u32_unaligned(qp + 1);
    w1 = hop_ld_u32_unaligned(qp + 5);
    w2 = hop_ld_u32_unaligned(qp + 9);
    w3 = hop_ld_u32_unaligned(qp + 13);
  }

  const int e_sb = (sb_valid && eu != 0xFFu) ? static_cast<int>(eu) : -1;
  int e_max = max(e_sb, __shfl_xor_sync(0xFFFFFFFFu, e_sb, 1));
  e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 2));
  if (sb == 0) {
    smem_sfb_row[sm_r] = (row_valid && e_max >= 0)
                             ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                                (1.0f / kHopperFp4WgtScaleNorm))
                             : 0.0f;
  }
  if (!sb_valid) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(
        smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off)) = z4;
    *reinterpret_cast<uint4*>(
        smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off + 16u)) = z4;
    return;
  }

  uint32_t lut_lo = 0u, lut_hi = 0u;
  if (e_max >= 0 && e_sb >= 0) {
    hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
  }

  uint4 lo16, hi16;
  lo16.x = hop_mxfp4_lo_to_e4m3x4(w0, lut_lo, lut_hi);
  lo16.y = hop_mxfp4_lo_to_e4m3x4(w1, lut_lo, lut_hi);
  lo16.z = hop_mxfp4_lo_to_e4m3x4(w2, lut_lo, lut_hi);
  lo16.w = hop_mxfp4_lo_to_e4m3x4(w3, lut_lo, lut_hi);
  hi16.x = hop_mxfp4_hi_to_e4m3x4(w0, lut_lo, lut_hi);
  hi16.y = hop_mxfp4_hi_to_e4m3x4(w1, lut_lo, lut_hi);
  hi16.z = hop_mxfp4_hi_to_e4m3x4(w2, lut_lo, lut_hi);
  hi16.w = hop_mxfp4_hi_to_e4m3x4(w3, lut_lo, lut_hi);

  *reinterpret_cast<uint4*>(
      smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off)) = lo16;
  *reinterpret_cast<uint4*>(
      smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sm_r), col_off + 16u)) = hi16;
}

struct alignas(1024) M5Mx2WgSmem {
  alignas(1024) uint8_t A[2][128 * 128];  // 32 KiB (128B swizzled, 2 stages x 128 rows)
  alignas(1024) uint8_t B[2][64 * 128];   // 16 KiB (128B swizzled, 2 stages x 64 rows)
  alignas(16)   float   sfa[2][128];      // 1,024 B
  alignas(16)   float   sfb[2][64];       //   512 B
};

template <bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90(
    int ng_max,
    int K_max,
    int M_max,
    const uint64_t* CX_PDL_RESTRICT ptrs,
    const int* CX_PDL_RESTRICT starts,
    const int* CX_PDL_RESTRICT cell_row,
    const float* CX_PDL_RESTRICT cell_w,
    const int* CX_PDL_RESTRICT exp_ff_opt,
    const HopperE4m3Act128* CX_PDL_RESTRICT act_q,
    int act_nb_k,
    float* __restrict__ out_f32,
    int out_stride,
    const int* CX_PDL_RESTRICT d_counts) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBM = 128;
  constexpr int kBN = 64;

  extern __shared__ uint8_t raw_smem[];
  M5Mx2WgSmem& sm = *reinterpret_cast<M5Mx2WgSmem*>(raw_smem);

  pdl_wait();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) {
    pdl_launch_dependents();
    return;
  }

  const int row_begin = static_cast<int>(blockIdx.x) * kBN;
  if (row_begin >= M_max) {
    pdl_launch_dependents();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (2 warpgroups)
  const int wg = tid >> 7;                        // 0 or 1
  const int wg_tid = tid & 127;
  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (wg << 6) + (warp << 4) + g_id;
  const int r1 = r0 + 8;

  // 8 consecutive threads load 1 complete 128-byte A row (32 rows per pass x 4 passes = 128 rows)
  const int a_r_base = tid >> 3;          // 0..31
  const int a_c16 = tid & 7;              // 0..7
  const uint32_t a_col = static_cast<uint32_t>(a_c16 << 4);

  // 4 consecutive threads unpack 1 complete 128-elem B row (64 rows x 4 sub-blocks = 256 threads)
  const int b_r = tid >> 2;               // 0..63
  const int b_sb = tid & 3;               // 0..3

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0] + (wg << 13), 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0) {
      if constexpr (IS_DOWN && !ATOMIC_OUT) {
        const int e0 = starts[g];
        const int e1 = starts[g + 1];
        for (int eb = e0 + static_cast<int>(blockIdx.z) * kBM; eb < e1; eb += static_cast<int>(gridDim.z) * kBM) {
          const int cnt = min(kBM, e1 - eb);
          const int c = row_begin + (tid & 63);
          if (c < M_max) {
            for (int r = (tid >> 6); r < cnt; r += 4) {
              out_f32[static_cast<int64_t>(eb + r) * out_stride + c] = 0.0f;
            }
          }
        }
      }
      continue;
    }
    if ((IS_DOWN ? ((eff_k & 31) != 0) : ((eff_k & 127) != 0)) || row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    if (e0 >= e1) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int nb32 = eff_k >> 5;
    const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;
    const int nkt = (eff_k + 127) >> 7;

    for (int eb = e0 + static_cast<int>(blockIdx.z) * kBM; eb < e1; eb += static_cast<int>(gridDim.z) * kBM) {
      const int cnt = min(kBM, e1 - eb);

      int src_rows[4];
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int sr = (p << 5) + a_r_base;
        const int srow = (sr < cnt) ? (IS_DOWN ? (eb + sr) : cell_row[eb + sr]) : -1;
        src_rows[p] = srow;
        // Zero padded rows ONCE in both double-buffered stages before the K-loop (zero redundant zeros per kt!).
        if (srow < 0) {
          const uint32_t off_a = gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sr), a_col);
          *reinterpret_cast<uint4*>(sm.A[0] + off_a) = z4;
          *reinterpret_cast<uint4*>(sm.A[1] + off_a) = z4;
          if (a_c16 == 0) {
            sm.sfa[0][sr] = 0.0f;
            sm.sfa[1][sr] = 0.0f;
          }
        }
      }

      auto stage_ab = [&](int kt, int buf) {
        // 1) 100% coalesced 8-thread/row uint4 load of active A rows only
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int srow = src_rows[p];
          if (srow >= 0) {
            const int sr = (p << 5) + a_r_base;
            const HopperE4m3Act128* ap = act_q + static_cast<size_t>(srow) * act_nb_k + kt;
            const uint4* qp = reinterpret_cast<const uint4*>(ap->q + a_col);
            uint4 v;
            asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(qp));
            *reinterpret_cast<uint4*>(
                sm.A[buf] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(sr), a_col)) = v;
            if (a_c16 == 0) sm.sfa[buf][sr] = ap->scale;
          }
        }

        // 2) 4-thread/row coalesced MXFP4 -> 128B-swizzled E4M3 unpack (with ragged half-tile zeroing!)
        const int valid_sbs = min(4, nb32 - (kt << 2));
        hop_m5_unpack_mxfp4_sb32_sw128(
            wbase, rb, eff_m, row_begin + b_r, kt, nkt, valid_sbs, b_r, b_sb, sm.B[buf], sm.sfb[buf]);
      };

      float acc[32];
      float facc[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) facc[i] = 0.0f;

      stage_ab(0, 0);
      fence_proxy_async_shared_cta();
      __syncthreads();

      for (int kt = 0; kt < nkt; ++kt) {
        const int cur = kt & 1;
        uint64_t da = gmma_desc_advance_bytes(desc_a0, cur * 16384);
        uint64_t db = gmma_desc_advance_bytes(desc_b0, cur * 8192);
        // Unconditional WGMMA across all 256 threads avoids ptxas (C7518) divergent WG.DP serialization!
        wgmma_fence();
        wgmma_m64n64k32_f32_e4m3_ss<0>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
        da = gmma_desc_advance_bytes(da, 32);
        db = gmma_desc_advance_bytes(db, 32);
        wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
        wgmma_commit_group();

        if (kt + 1 < nkt) {
          stage_ab(kt + 1, cur ^ 1);
          fence_proxy_async_shared_cta();
        }

        wgmma_wait_group<0>();
        const float sa0 = sm.sfa[cur][r0];
        const float sa1 = sm.sfa[cur][r1];
        const float* sfb_p = sm.sfb[cur];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = (i << 3) + (t4 << 1);
          const float sb0 = sfb_p[c0];
          const float sb1 = sfb_p[c0 + 1];
          facc[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc[4 * i + 0]);
          facc[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc[4 * i + 1]);
          facc[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc[4 * i + 2]);
          facc[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc[4 * i + 3]);
        }

        if (kt + 1 < nkt) {
          __syncthreads();
        }
      }

      if ((wg << 6) < cnt) {
        const bool ok_r0 = (r0 < cnt);
        const bool ok_r1 = (r1 < cnt);
        if constexpr (!IS_DOWN) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = row_begin + (i << 3) + (t4 << 1);
            const int c1 = c0 + 1;
            if (ok_r0) {
              float* dst0 = out_f32 + static_cast<int64_t>(eb + r0) * out_stride;
              if (c0 < eff_m) dst0[c0] = facc[4 * i + 0];
              if (c1 < eff_m) dst0[c1] = facc[4 * i + 1];
            }
            if (ok_r1) {
              float* dst1 = out_f32 + static_cast<int64_t>(eb + r1) * out_stride;
              if (c0 < eff_m) dst1[c0] = facc[4 * i + 2];
              if (c1 < eff_m) dst1[c1] = facc[4 * i + 3];
            }
          }
        } else {
          const float w0 = ok_r0 ? (cell_w ? cell_w[eb + r0] : 1.0f) : 0.0f;
          const float w1 = ok_r1 ? (cell_w ? cell_w[eb + r1] : 1.0f) : 0.0f;
          const int dst_r0 = ok_r0 ? (ATOMIC_OUT ? cell_row[eb + r0] : (eb + r0)) : 0;
          const int dst_r1 = ok_r1 ? (ATOMIC_OUT ? cell_row[eb + r1] : (eb + r1)) : 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = row_begin + (i << 3) + (t4 << 1);
            const int c1 = c0 + 1;
            if (ok_r0) {
              float* dst0 = out_f32 + static_cast<int64_t>(dst_r0) * out_stride;
              if constexpr (ATOMIC_OUT) {
                if (c0 < eff_m) atomicAdd(dst0 + c0, facc[4 * i + 0] * w0);
                if (c1 < eff_m) atomicAdd(dst0 + c1, facc[4 * i + 1] * w0);
              } else {
                if (c0 < eff_m) dst0[c0] = facc[4 * i + 0] * w0;
                if (c1 < eff_m) dst0[c1] = facc[4 * i + 1] * w0;
              }
            }
            if (ok_r1) {
              float* dst1 = out_f32 + static_cast<int64_t>(dst_r1) * out_stride;
              if constexpr (ATOMIC_OUT) {
                if (c0 < eff_m) atomicAdd(dst1 + c0, facc[4 * i + 2] * w1);
                if (c1 < eff_m) atomicAdd(dst1 + c1, facc[4 * i + 3] * w1);
              } else {
                if (c0 < eff_m) dst1[c0] = facc[4 * i + 2] * w1;
                if (c1 < eff_m) dst1[c1] = facc[4 * i + 3] * w1;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
  pdl_launch_dependents();
#else
  (void)ng_max; (void)K_max; (void)M_max; (void)ptrs; (void)starts; (void)cell_row;
  (void)cell_w; (void)exp_ff_opt; (void)act_q; (void)act_nb_k; (void)out_f32;
  (void)out_stride; (void)d_counts;
#endif
}

// =================================================================================================
// Cycle 10: Low-M Prefill (`avg_cells <= 4`, e.g. C=16 TTFT prompts R=32..127) Coalesced-uint4
//   HBM3 Streaming MXFP4 MoE Kernels (eliminates 98.5% zero-padding waste of 128-row WGMMA!).
//   - Reuses `act_q_scratch` as `HopperQ8Act32` (36 B/32 elems == 144 B/128 elems, ZERO new VRAM!)
//   - Coalesced 128-bit `ld.global.cs.v4.u32` -> SMEM + branchless `shf.r.clamp.b32` + `dp4a` + PDL.
// =================================================================================================
__device__ __forceinline__ void hop_unpack_mxfp4_from_smem(
    const uint32_t* sw, int byte_off, float& dw, int32_t (&qw)[8]) {
  const int w_idx = byte_off >> 2;
  const uint32_t bo = static_cast<uint32_t>(byte_off & 3);
  const uint32_t u0 = sw[w_idx + 0];
  const uint32_t u1 = sw[w_idx + 1];
  const uint32_t u2 = sw[w_idx + 2];
  const uint32_t u3 = sw[w_idx + 3];
  const uint32_t u4 = sw[w_idx + 4];
  dw = vx::quant::nvfp::ue8m0_to_f32_half(static_cast<uint8_t>((u0 >> (bo << 3)) & 0xFFu));
  const uint32_t sh_c = (bo + 1u) << 3;
  const uint32_t w0 = hop_shf_r_clamp(u0, u1, sh_c);
  const uint32_t w1 = hop_shf_r_clamp(u1, u2, sh_c);
  const uint32_t w2 = hop_shf_r_clamp(u2, u3, sh_c);
  const uint32_t w3 = hop_shf_r_clamp(u3, u4, sh_c);
  qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
  qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
  qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
  qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
  qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
  qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
  qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
  qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
}

template <int Unused = 0>
__global__ void __launch_bounds__(256) k_hopper_m5_moe_mxfp4_lowm_up_sm90(
    const uint64_t* CX_PDL_RESTRICT ptrs, const int* CX_PDL_RESTRICT starts,
    const int* CX_PDL_RESTRICT cell_row, const HopperQ8Act32* CX_PDL_RESTRICT x_q8,
    float* __restrict__ out, int out_stride, int ng_max, int K, int M,
    const int* CX_PDL_RESTRICT d_counts,
    const int* CX_PDL_RESTRICT exp_ff_opt = nullptr) {
  constexpr int kBatchC = 8;
  constexpr int kMaxSmemX = 384;    // 384 * 36 B = 13,824 B (covers 8 tokens x D_lat=1536, nb=48!)
  constexpr int kMaxTileU32 = 6532; // 32 rows x 48 blks x 17 B = 26,112 B + 16 B pad = 26,128 B (total SMEM 39.0 KiB < 48 KiB!)
  __shared__ HopperQ8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[kMaxTileU32];

  pdl_wait();

  const int tid = static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const int eff_m = exp_ff_opt ? exp_ff_opt[g] : M;
  const int o0 = static_cast<int>(blockIdx.x) * 32;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ptrs[g]);
  if (c0 >= c1 || eff_m <= 0 || o0 >= eff_m || !wbase) {
    pdl_launch_dependents();
    return;
  }

  const int nb = K >> 5;
  const int row_bytes = nb * 17;
  const int rows_cta = min(32, eff_m - o0);
  const uint8_t* tile_ptr = wbase + static_cast<int64_t>(o0) * row_bytes;
  const int tile_bytes = rows_cta * row_bytes;
  const bool use_smem_w = (nb <= 48) && ((reinterpret_cast<uintptr_t>(tile_ptr) & 15u) == 0u) &&
                          ((tile_bytes & 15u) == 0u) && (tile_bytes <= (kMaxTileU32 - 4) * 4);

  // Load ALL `rows_cta` MXFP4 weight rows ONCE into SMEM via 128-bit coalesced `ld.global.cs.v4.u32`!
  if (use_smem_w) {
    const int n_u4 = tile_bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(tile_ptr);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w);
    for (int i = tid; i < n_u4; i += 256) dst4[i] = hop_ld_cs_u4(src4 + i);
  }

  const int row_loc = tid >> 3;  // 0..31
  const int lane8 = tid & 7;     // 0..7
  const int o = o0 + row_loc;

  for (int ec = c0; ec < c1; ec += kBatchC) {
    const int nc = min(kBatchC, c1 - ec);
    const int x_blks = nc * nb;
    const bool use_smem_x = (x_blks <= kMaxSmemX);
    if (use_smem_x) {
      for (int c = 0; c < nc; ++c) {
        const int ar = cell_row[ec + c];
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ar) * nb);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x + c * nb);
        const int n_u32 = nb * 9;
        for (int i = tid; i < n_u32; i += 256) dst_u32[i] = src_u32[i];
      }
    }
    if (use_smem_x || (use_smem_w && ec == c0)) {
      __syncthreads();
    }

    if (nc == 1) {
      const int ar0 = use_smem_x ? 0 : cell_row[ec];
      float acc0 = 0.0f;
      if (o < eff_m) {
        const uint8_t* wrow = wbase + static_cast<int64_t>(o) * row_bytes;
        for (int b = lane8; b < nb; b += 8) {
          float dw;
          int32_t qw[8];
          if (use_smem_w) {
            hop_unpack_mxfp4_from_smem(sm_w, row_loc * row_bytes + b * 17, dw, qw);
          } else {
            const uint8_t* bp = wrow + b * 17;
            dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
            const uint32_t w0 = hop_ld_u32_unaligned(bp + 1);
            const uint32_t w1 = hop_ld_u32_unaligned(bp + 5);
            const uint32_t w2 = hop_ld_u32_unaligned(bp + 9);
            const uint32_t w3 = hop_ld_u32_unaligned(bp + 13);
            qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
            qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
            qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
            qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
            qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
            qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
            qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
            qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
          }
          const HopperQ8Act32* ax = use_smem_x ? (sm_x + b) : (x_q8 + static_cast<int64_t>(ar0) * nb + b);
          const float dx = ax->d;
          int32_t isum = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k) isum = hop_dp4a_s8s8(qw[k], ax->q[k], isum);
          acc0 = fmaf(dw * dx, static_cast<float>(isum), acc0);
        }
      }
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      if (lane8 == 0 && o < eff_m) {
        out[static_cast<int64_t>(ec) * out_stride + o] = acc0;
      }
    } else {
      float acc[kBatchC];
#pragma unroll
      for (int c = 0; c < kBatchC; ++c) acc[c] = 0.0f;
      if (o < eff_m) {
        const uint8_t* wrow = wbase + static_cast<int64_t>(o) * row_bytes;
        for (int b = lane8; b < nb; b += 8) {
          float dw;
          int32_t qw[8];
          if (use_smem_w) {
            hop_unpack_mxfp4_from_smem(sm_w, row_loc * row_bytes + b * 17, dw, qw);
          } else {
            const uint8_t* bp = wrow + b * 17;
            dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
            const uint32_t w0 = hop_ld_u32_unaligned(bp + 1);
            const uint32_t w1 = hop_ld_u32_unaligned(bp + 5);
            const uint32_t w2 = hop_ld_u32_unaligned(bp + 9);
            const uint32_t w3 = hop_ld_u32_unaligned(bp + 13);
            qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
            qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
            qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
            qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
            qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
            qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
            qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
            qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
          }
#pragma unroll
          for (int c = 0; c < kBatchC; ++c) {
            if (c < nc) {
              const HopperQ8Act32* ax =
                  use_smem_x ? (sm_x + c * nb + b) : (x_q8 + static_cast<int64_t>(cell_row[ec + c]) * nb + b);
              const float dx = ax->d;
              int32_t isum = 0;
#pragma unroll
              for (int k = 0; k < 8; ++k) isum = hop_dp4a_s8s8(qw[k], ax->q[k], isum);
              acc[c] = fmaf(dw * dx, static_cast<float>(isum), acc[c]);
            }
          }
        }
      }
#pragma unroll
      for (int c = 0; c < kBatchC; ++c) {
        if (c < nc) {
          acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 4);
          acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 2);
          acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
          if (lane8 == 0 && o < eff_m) {
            out[static_cast<int64_t>(ec + c) * out_stride + o] = acc[c];
          }
        }
      }
    }
    if (use_smem_x && (ec + kBatchC < c1)) __syncthreads();
  }
  pdl_launch_dependents();
}

template <bool ATOMIC_OUT>
__global__ void __launch_bounds__(256) k_hopper_m5_moe_mxfp4_lowm_down_sm90(
    const uint64_t* CX_PDL_RESTRICT ptrs, const int* CX_PDL_RESTRICT starts,
    const int* CX_PDL_RESTRICT cell_row, const float* CX_PDL_RESTRICT cell_w,
    const HopperQ8Act32* CX_PDL_RESTRICT x_q8, int x_stride_k, float* __restrict__ out,
    int ng_max, int K, int M, const int* CX_PDL_RESTRICT d_counts,
    const int* CX_PDL_RESTRICT exp_ff_opt = nullptr) {
  constexpr int kBatchC = 8;
  constexpr int kMaxSmemX = 512;  // 512 * 36 B = 18,432 B (covers 4 tokens x K=4096)
  __shared__ HopperQ8Act32 sm_x[kMaxSmemX];
  __shared__ alignas(16) uint32_t sm_w[8][140];  // 8 x 560 B = 4,480 B (16B-aligned per warp!)

  pdl_wait();

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = static_cast<int>(blockIdx.y);
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (g >= ng) {
    pdl_launch_dependents();
    return;
  }
  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  if (c0 >= c1) {
    pdl_launch_dependents();
    return;
  }

  const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K;
  if (eff_k <= 0) {
    if constexpr (!ATOMIC_OUT) {
      if (lane == 0 && o < M) {
        for (int ec = c0; ec < c1; ++ec) {
          out[static_cast<int64_t>(ec) * M + o] = 0.0f;
        }
      }
    }
    pdl_launch_dependents();
    return;
  }
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(ptrs[g]);
  if (!wbase || (eff_k & 31) != 0) {
    pdl_launch_dependents();
    return;
  }

  const int nb = eff_k >> 5;
  const int x_stride_nb = (x_stride_k > 0 ? x_stride_k : K) >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb) * 17;
  const uint8_t* wrow = (o < M) ? (wbase + static_cast<int64_t>(o) * row_bytes) : nullptr;

  for (int ec = c0; ec < c1; ec += kBatchC) {
    const int nc = min(kBatchC, c1 - ec);
    const int x_blks = nc * nb;
    const bool use_smem_x = (x_blks <= kMaxSmemX);
    if (use_smem_x) {
      if (x_stride_nb == nb) {
        const int n_u32 = x_blks * 9;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ec) * x_stride_nb);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x);
        for (int i = tid; i < n_u32; i += 256) dst_u32[i] = src_u32[i];
      } else {
        const int row_u32 = nb * 9;
        for (int c = 0; c < nc; ++c) {
          const uint32_t* src_u32 =
              reinterpret_cast<const uint32_t*>(x_q8 + static_cast<int64_t>(ec + c) * x_stride_nb);
          uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sm_x + c * nb);
          for (int i = tid; i < row_u32; i += 256) dst_u32[i] = src_u32[i];
        }
      }
      __syncthreads();
    }

    if (o < M) {
      if (nc == 1) {
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 32) {
          const int b_cnt = min(32, nb - b0);
          const uint8_t* cptr = wrow + static_cast<int64_t>(b0) * 17;
          const int cbytes = b_cnt * 17;
          const bool al16 = ((reinterpret_cast<uintptr_t>(cptr) & 15u) == 0u) && ((cbytes & 15u) == 0u);
          if (al16) {
            const int n_u4 = cbytes >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(cptr);
            uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
            for (int i = lane; i < n_u4; i += 32) d4[i] = hop_ld_cs_u4(s4 + i);
            __syncwarp();
          }
          if (lane < b_cnt) {
            const int b = b0 + lane;
            float dw;
            int32_t qw[8];
            if (al16) {
              hop_unpack_mxfp4_from_smem(sm_w[warp], lane * 17, dw, qw);
            } else {
              const uint8_t* bp = cptr + lane * 17;
              dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
              const uint32_t w0 = hop_ld_u32_unaligned(bp + 1);
              const uint32_t w1 = hop_ld_u32_unaligned(bp + 5);
              const uint32_t w2 = hop_ld_u32_unaligned(bp + 9);
              const uint32_t w3 = hop_ld_u32_unaligned(bp + 13);
              qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
              qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
              qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
              qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
              qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
              qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
              qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
              qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
            }
            const HopperQ8Act32* ax =
                use_smem_x ? (sm_x + b) : (x_q8 + static_cast<int64_t>(ec) * x_stride_nb + b);
            const float dx = ax->d;
            int32_t isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) isum = hop_dp4a_s8s8(qw[k], ax->q[k], isum);
            acc0 = fmaf(dw * dx, static_cast<float>(isum), acc0);
          }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
        if (lane == 0) {
          const float val = acc0 * (cell_w ? cell_w[ec] : 1.0f);
          if constexpr (ATOMIC_OUT) {
            atomicAdd(out + static_cast<int64_t>(cell_row[ec]) * M + o, val);
          } else {
            out[static_cast<int64_t>(ec) * M + o] = val;
          }
        }
      } else {
        float acc[kBatchC];
#pragma unroll
        for (int c = 0; c < kBatchC; ++c) acc[c] = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 32) {
          const int b_cnt = min(32, nb - b0);
          const uint8_t* cptr = wrow + static_cast<int64_t>(b0) * 17;
          const int cbytes = b_cnt * 17;
          const bool al16 = ((reinterpret_cast<uintptr_t>(cptr) & 15u) == 0u) && ((cbytes & 15u) == 0u);
          if (al16) {
            const int n_u4 = cbytes >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(cptr);
            uint4* d4 = reinterpret_cast<uint4*>(sm_w[warp]);
            for (int i = lane; i < n_u4; i += 32) d4[i] = hop_ld_cs_u4(s4 + i);
            __syncwarp();
          }
          if (lane < b_cnt) {
            const int b = b0 + lane;
            float dw;
            int32_t qw[8];
            if (al16) {
              hop_unpack_mxfp4_from_smem(sm_w[warp], lane * 17, dw, qw);
            } else {
              const uint8_t* bp = cptr + lane * 17;
              dw = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
              const uint32_t w0 = hop_ld_u32_unaligned(bp + 1);
              const uint32_t w1 = hop_ld_u32_unaligned(bp + 5);
              const uint32_t w2 = hop_ld_u32_unaligned(bp + 9);
              const uint32_t w3 = hop_ld_u32_unaligned(bp + 13);
              qw[0] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w0 & 0x0F0F0F0Fu));
              qw[4] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w0 >> 4) & 0x0F0F0F0Fu));
              qw[1] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w1 & 0x0F0F0F0Fu));
              qw[5] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w1 >> 4) & 0x0F0F0F0Fu));
              qw[2] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w2 & 0x0F0F0F0Fu));
              qw[6] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w2 >> 4) & 0x0F0F0F0Fu));
              qw[3] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4(w3 & 0x0F0F0F0Fu));
              qw[7] = static_cast<int32_t>(vx::quant::nvfp::e2m1_nibbles4_to_i8x4((w3 >> 4) & 0x0F0F0F0Fu));
            }
#pragma unroll
            for (int c = 0; c < kBatchC; ++c) {
              if (c < nc) {
                const HopperQ8Act32* ax =
                    use_smem_x ? (sm_x + c * nb + b) : (x_q8 + static_cast<int64_t>(ec + c) * x_stride_nb + b);
                const float dx = ax->d;
                int32_t isum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) isum = hop_dp4a_s8s8(qw[k], ax->q[k], isum);
                acc[c] = fmaf(dw * dx, static_cast<float>(isum), acc[c]);
              }
            }
          }
        }
#pragma unroll
        for (int c = 0; c < kBatchC; ++c) {
          if (c < nc) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], m);
            if (lane == 0) {
              const float val = acc[c] * (cell_w ? cell_w[ec + c] : 1.0f);
              if constexpr (ATOMIC_OUT) {
                atomicAdd(out + static_cast<int64_t>(cell_row[ec + c]) * M + o, val);
              } else {
                out[static_cast<int64_t>(ec + c) * M + o] = val;
              }
            }
          }
        }
      }
    }
    if (use_smem_x && (ec + kBatchC < c1)) __syncthreads();
  }
  pdl_launch_dependents();
}

inline int hopper_m5_moe_lowm_max_avg() {
  static const int kVal = []() {
    const char* e = std::getenv("VX_HOPPER_M5_MOE_LOWM_MAX_AVG");
    if (!e || !*e) return 4;
    const int v = std::atoi(e);
    return (v < 0) ? 0 : v;
  }();
  return kVal;
}

inline bool hopper_m5_moe_2wg_env_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_M5_MOE_2WG");
    if (e && e[0] == '0' && e[1] == '\0') return false;
    const auto cfg = read_hopper_env_config();
    return hopper_feature_enabled(cfg.enable_hopper_pack, cfg.enable_wgmma, true) &&
           hopper_feature_enabled(cfg.enable_hopper_pack, cfg.enable_moe_grouped, true) &&
           hopper_feature_enabled(cfg.enable_hopper_pack, cfg.enable_w4a8_fp8, true);
  }();
  return kOn;
}

template <typename KernelFn>
inline bool hopper_m5_cfg_smem_once(vx::gpu::PerDeviceOnce& once, int dev, cudaStream_t stream,
                                    KernelFn kernel, size_t smem_bytes) {
  if (once.is_done(dev)) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  once.mark_done(dev);
  return true;
}

inline bool hopper_launch_m5_moe_mxfp4_up_2wg(
    int ng_max, int K, int M,
    const uint64_t* ptr_up, const int* starts, const int* cell_row,
    const int* exp_ff_opt, const float* x_f32, void* act_q_scratch, float* h_out, int h_stride,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint,
    bool skip_quant = false) {
  if (!hopper_m5_moe_2wg_env_enabled()) return false;
  if (ng_max <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 ||
      !ptr_up || !starts || !cell_row || !x_f32 || !act_q_scratch || !h_out) {
    return false;
  }
  if (R_hint <= 0 || R_hint < 32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc != 90) return false;

  const bool pdl = hopper_pdl_enabled(dev);
  const int lowm_max_avg = hopper_m5_moe_lowm_max_avg();
  if (!skip_quant && lowm_max_avg > 0 &&
      n_cells_hint > 0 && n_cells_hint <= ng_max * lowm_max_avg) {
    auto* x_q8 = static_cast<HopperQ8Act32*>(act_q_scratch);
    const int nb_q8 = K >> 5;
    const int total_q8 = R_hint * nb_q8;
    (void)launch_kernel_pdl(k_hopper_m5_quant_act_q8<false>,
                            dim3(static_cast<unsigned>((total_q8 + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                            x_f32, K, R_hint, K, 0.0f, static_cast<const int*>(nullptr), x_q8,
                            0, static_cast<const int*>(nullptr), static_cast<const int*>(nullptr));
    const dim3 lowm_grid(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_lowm_up_sm90<0>,
                             lowm_grid, dim3(256u), 0u, stream, pdl,
                             ptr_up, starts, cell_row, x_q8, h_out, h_stride > 0 ? h_stride : M,
                             ng_max, K, M, d_counts, exp_ff_opt) == cudaSuccess;
  }

  constexpr size_t kSmem = sizeof(M5Mx2WgSmem);
  static vx::gpu::PerDeviceOnce s_up_2wg_smem;
  if (!hopper_m5_cfg_smem_once(s_up_2wg_smem, dev, stream,
                               k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<false, false>, kSmem)) {
    return false;
  }

  auto* act_q = static_cast<HopperE4m3Act128*>(act_q_scratch);
  const int nb_k = K >> 7;
  if (!skip_quant) {
    const int total_blks = R_hint * nb_k;
    (void)launch_kernel_pdl(k_hopper_m5_quant_act_e4m3<false>,
                            dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                            x_f32, K, R_hint, K, 0.0f, static_cast<const int*>(nullptr), act_q,
                            0, static_cast<const int*>(nullptr), static_cast<const int*>(nullptr));
  }

  const int avg_cells = (n_cells_hint > 0) ? ((n_cells_hint + ng_max - 1) / ng_max) : 64;
  const int z_tiles = (avg_cells + 127) / 128;
  const int eff_z = (z_tiles < 1) ? 1 : ((z_tiles > 8) ? 8 : z_tiles);
  const dim3 grid(static_cast<unsigned>((M + 63) >> 6),
                  static_cast<unsigned>(ng_max < 512 ? ng_max : 512),
                  static_cast<unsigned>(eff_z));
  return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<false, false>,
                           grid, dim3(256u), kSmem, stream, pdl,
                           ng_max, K, M, ptr_up, starts, cell_row, static_cast<const float*>(nullptr),
                           exp_ff_opt, act_q, nb_k, h_out, h_stride > 0 ? h_stride : M, d_counts) == cudaSuccess;
}

inline bool hopper_launch_m5_moe_mxfp4_down_2wg(
    int ng_max, int K, int M, bool atomic_out,
    const uint64_t* ptr_down, const int* starts, const int* cell_row, const float* cell_w,
    const int* exp_ff_opt, const float* h_f32, void* act_q_scratch, int h_stride, float* z_out,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint,
    bool fuse_relu2, float clamp_c) {
  if (!hopper_m5_moe_2wg_env_enabled()) return false;
  if (ng_max <= 0 || K <= 0 || M <= 0 || (K & 63) != 0 ||
      !ptr_down || !starts || !cell_row || !h_f32 || !act_q_scratch || !z_out) {
    return false;
  }
  if (R_hint <= 0 || R_hint < 32 || n_cells_hint <= 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc != 90) return false;

  const bool pdl = hopper_pdl_enabled(dev);
  const int lowm_max_avg = hopper_m5_moe_lowm_max_avg();
  if (lowm_max_avg > 0 && n_cells_hint <= ng_max * lowm_max_avg) {
    auto* h_q8 = static_cast<HopperQ8Act32*>(act_q_scratch);
    const int nb_q8 = K >> 5;
    const int act_ld = h_stride > 0 ? h_stride : K;
    const int total_q8 = n_cells_hint * nb_q8;
    if (fuse_relu2) {
      (void)launch_kernel_pdl(k_hopper_m5_quant_act_q8<true>,
                              dim3(static_cast<unsigned>((total_q8 + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                              h_f32, act_ld, n_cells_hint, K, clamp_c, d_counts, h_q8,
                              ng_max, starts, exp_ff_opt);
    } else {
      (void)launch_kernel_pdl(k_hopper_m5_quant_act_q8<false>,
                              dim3(static_cast<unsigned>((total_q8 + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                              h_f32, act_ld, n_cells_hint, K, 0.0f, d_counts, h_q8,
                              ng_max, starts, exp_ff_opt);
    }
    const dim3 lowm_grid(static_cast<unsigned>((M + 7) >> 3), static_cast<unsigned>(ng_max));
    if (atomic_out) {
      return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_lowm_down_sm90<true>,
                               lowm_grid, dim3(256u), 0u, stream, pdl,
                               ptr_down, starts, cell_row, cell_w, h_q8, K, z_out, ng_max, K, M, d_counts,
                               exp_ff_opt) == cudaSuccess;
    }
    return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_lowm_down_sm90<false>,
                             lowm_grid, dim3(256u), 0u, stream, pdl,
                             ptr_down, starts, cell_row, cell_w, h_q8, K, z_out, ng_max, K, M, d_counts,
                             exp_ff_opt) == cudaSuccess;
  }

  constexpr size_t kSmem = sizeof(M5Mx2WgSmem);
  static vx::gpu::PerDeviceOnce s_dn_at_2wg_smem, s_dn_na_2wg_smem;
  if (atomic_out) {
    if (!hopper_m5_cfg_smem_once(s_dn_at_2wg_smem, dev, stream,
                                 k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<true, true>, kSmem)) {
      return false;
    }
  } else {
    if (!hopper_m5_cfg_smem_once(s_dn_na_2wg_smem, dev, stream,
                                 k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<true, false>, kSmem)) {
      return false;
    }
  }

  auto* act_q = static_cast<HopperE4m3Act128*>(act_q_scratch);
  const int nb_k = (K + 127) >> 7;
  const int act_ld = h_stride > 0 ? h_stride : K;
  const int total_blks = n_cells_hint * nb_k;
  if (fuse_relu2) {
    (void)launch_kernel_pdl(k_hopper_m5_quant_act_e4m3<true>,
                            dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                            h_f32, act_ld, n_cells_hint, K, clamp_c, d_counts, act_q,
                            ng_max, starts, exp_ff_opt);
  } else {
    (void)launch_kernel_pdl(k_hopper_m5_quant_act_e4m3<false>,
                            dim3(static_cast<unsigned>((total_blks + 3) >> 2)), dim3(128u), 0u, stream, pdl,
                            h_f32, act_ld, n_cells_hint, K, 0.0f, d_counts, act_q,
                            ng_max, starts, exp_ff_opt);
  }

  const int avg_cells = (n_cells_hint + ng_max - 1) / ng_max;
  const int z_tiles = (avg_cells + 127) / 128;
  const int eff_z = (z_tiles < 1) ? 1 : ((z_tiles > 8) ? 8 : z_tiles);
  const dim3 grid(static_cast<unsigned>((M + 63) >> 6),
                  static_cast<unsigned>(ng_max < 512 ? ng_max : 512),
                  static_cast<unsigned>(eff_z));
  if (atomic_out) {
    return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<true, true>,
                             grid, dim3(256u), kSmem, stream, pdl,
                             ng_max, K, M, ptr_down, starts, cell_row, cell_w,
                             exp_ff_opt, act_q, nb_k, z_out, M, d_counts) == cudaSuccess;
  }
  return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_wgmma_2wg_sm90<true, false>,
                           grid, dim3(256u), kSmem, stream, pdl,
                           ng_max, K, M, ptr_down, starts, cell_row, cell_w,
                           exp_ff_opt, act_q, nb_k, z_out, M, d_counts) == cudaSuccess;
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
