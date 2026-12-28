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
    const float* __restrict__ src_f32,
    int src_stride,
    int n_rows_max,
    int K,
    float clamp_c,
    const int* __restrict__ d_counts,
    HopperE4m3Act128* __restrict__ dst_q) {
  const int n_rows = d_counts ? min(n_rows_max, d_counts[1]) : n_rows_max;
  const int nb = K >> 7;
  const int total_blks = n_rows * nb;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= total_blks) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nb;
  const int b = wid - r * nb;

  const float* xp = src_f32 + static_cast<int64_t>(r) * src_stride + (b << 7) + (lane << 2);
  float4 fv;
  if ((src_stride & 3) == 0) {
    fv = __ldg(reinterpret_cast<const float4*>(xp));
  } else {
    fv = make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
  }
  if constexpr (FUSE_RELU2) {
    fv.x = hop_m5_clamped_relu2(fv.x, clamp_c);
    fv.y = hop_m5_clamped_relu2(fv.y, clamp_c);
    fv.z = hop_m5_clamped_relu2(fv.z, clamp_c);
    fv.w = hop_m5_clamped_relu2(fv.w, clamp_c);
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
}

__device__ __forceinline__ void hop_m5_unpack_mxfp4_row128_sw128(
    const uint8_t* __restrict__ wbase,
    size_t row_stride_bytes,
    int eff_m,
    int g_row,
    int kt,
    int nkt,
    int sm_r,
    uint8_t* smem_b_tile,
    float* smem_sfb_row) {
  if (g_row >= eff_m) {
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
  // Pass 1: Read 4 UE8M0 exponents -> e_max (4 bytes, zero register buffering!)
  const uint8_t eu0 = __ldg(blk_base + 0);
  const uint8_t eu1 = __ldg(blk_base + 17);
  const uint8_t eu2 = __ldg(blk_base + 34);
  const uint8_t eu3 = __ldg(blk_base + 51);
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
    } else if (tail_safe || sb < 3) {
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

    const uint32_t col_off = static_cast<uint32_t>(sb << 5);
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
    if (eff_k <= 0 || (eff_k & 127) != 0 || row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    if (e0 >= e1) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const size_t rb = static_cast<size_t>(eff_k >> 5) * kHopperMxfp4BlockBytes;
    const int nkt = eff_k >> 7;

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

        // 2) 128-row MXFP4 -> 128B-swizzled E4M3 unpack (1 thread per row, zero shuffles, streaming cs loads!)
        hop_m5_unpack_mxfp4_row128_sw128(
            wbase, rb, eff_m, row_begin + tid, kt, nkt, tid, sm.B[buf], sm.sfb[buf]);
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

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
