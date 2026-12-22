#pragma once
// Volta `sm_70` (Tesla V100 16GB/32GB) + Turing `sm_75` + Ampere `sm_80`/`sm_86` FITQ-128 & Multi-Format
// Dense Linear CUDA Kernels for VoltaXceed-Dense (`vxd`).
//
// Four complementary execution tiers for y[M, N] = x[M, K] * W[N, K]^T (+= optional accumulate):
//   1a. `fitq_wmma_gemm_sm70` (M >= 8, N % 16 == 0, Volta `sm_70` / Turing `sm_75` — 125 TFLOPS FP16 Tensor Core on V100!):
//       - Zero-HBM-dequant SMEM-direct 4-step trellis unpack (`decode_4steps_smem`) -> skewed `__half` SMEM tile
//       - Hardware Volta `HMMA.884.F32.F32` (`nvcuda::wmma` `16x16x16` `__half -> float` FP32 accumulator)
//       - `19.4 KiB` SMEM at `MTILE=16` (`4 CTAs = 16 warps/SM` on V100 `96 KiB` SMEM!) for DFlash-2 `B=16` drafting & verify,
//         and `32.1 KiB` SMEM at `MTILE=64` for high-throughput Chunked Prefill!
//   1b. `fitq_imma_gemm_sm86` (M >= 8, N % 16 == 0, Ampere `sm_80` / `sm_86`+):
//       - Double-buffered `cp.async.cg.16B` + INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`.
//   2.  `fitq_dp4a_gemv_sm86` (M = 1..7, any N, `sm_61`+ including V100 `sm_70`):
//       - Low-latency warp-per-row rotated INT8 `dp4a.u32.s32` multi-row GEMV decoding each FITQ weight block once across M rows.
//   3.  `fitq_exact_fp32_gemv` (Exact FP32 rotated activations) + `k_generic_dense_gemv` (F32 / F16 / BF16 / Q8_0 / Q4_0,
//       zero `<cuda_bf16.h>` dependency for pure `sm_70` compatibility).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/arch_policy.cuh"
#include "kern/cublas_loader.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace axd::kern::gpu {

// Multi-segment output descriptor allowing concatenated FITQ-SP projections (`[wq; wk; wv; wgate]`, `[gate; up]`)
// to write directly into separate contiguous `[M, sub_rows]` destination buffers in a single kernel launch.
struct OutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  int nseg = 1;

  static OutSeg4 single(float* d_y, int N, int ldy_val) {
    OutSeg4 s;
    s.y[0] = d_y;
    s.end_row[0] = N;
    s.ldy[0] = ldy_val;
    s.nseg = 1;
    return s;
  }

  __host__ __device__ __forceinline__ float* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * ldy[0] + g_row;
    }
    if (g_row < end_row[1]) {
      return y[1] + static_cast<size_t>(tok) * ldy[1] + (g_row - end_row[0]);
    }
    if (g_row < end_row[2]) {
      return y[2] + static_cast<size_t>(tok) * ldy[2] + (g_row - end_row[1]);
    }
    return y[3] + static_cast<size_t>(tok) * ldy[3] + (g_row - end_row[2]);
  }
};

struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];  // 128 signed int8 rotated activations (4 per lane 0..31)
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must be 144 bytes (16B aligned)");

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// 100%-in-register R_128 = D(s_128) * H_128 forward rotation across 1 warp (32 lanes x 4 floats = 128 elements).
__device__ __forceinline__ void fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= vx::quant::fitq::kInvSqrt128;
  v1 *= vx::quant::fitq::kInvSqrt128;
  v2 *= vx::quant::fitq::kInvSqrt128;
  v3 *= vx::quant::fitq::kInvSqrt128;
}

__device__ __forceinline__ void store_rot128_outputs(
    float v0, float v1, float v2, float v3,
    int r, int b, int nb, int lane,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    FitqAct128* __restrict__ xq_mapped = nullptr) {
  if (vtq_r64) {
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  } else {
    fwht128_sign_reg(v0, v1, v2, v3, lane);
  }
  if (x_rot_fp32) {
    float* dst_f = x_rot_fp32 + (static_cast<size_t>(r) * nb + b) * 128 + lane * 4;
    dst_f[0] = v0; dst_f[1] = v1; dst_f[2] = v2; dst_f[3] = v3;
    float fsum = v0 + v1 + v2 + v3;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, m);
    if (lane == 0 && x_sum_fp32) x_sum_fp32[static_cast<size_t>(r) * nb + b] = fsum;
  }
  if (x_rot_f16) {
    auto clamp_f16 = [](float v) { return isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f; };
    const int slot = vtq_r64 ? ((((lane >> 2) & 3) << 3) | (((lane >> 4) << 2) | (lane & 3))) : lane;
    __half2* dst_h2 = reinterpret_cast<__half2*>(
        x_rot_f16 + (static_cast<size_t>(r) * nb + b) * 128 + slot * 4);
    dst_h2[0] = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
    dst_h2[1] = __floats2half2_rn(clamp_f16(v2), clamp_f16(v3));
  }
  if (xq || xq_mapped) {
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    if (vtq_r64) {
      if (xq) {
        auto* dst = reinterpret_cast<vtq_gpu::VtqAct128*>(xq) + static_cast<size_t>(r) * nb + b;
        const int q_dst = (lane >> 2) & 3;
        const int w_dst = ((lane >> 4) << 2) | (lane & 3);
        dst->qs[q_dst][w_dst] = pack_s8x4(q0, q1, q2, q3);
        int32_t s_slice = q0 + q1 + q2 + q3;
        s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 1);
        s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 2);
        s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 16);
        if ((lane & 19) == 0) dst->sum_q[q_dst] = static_cast<int16_t>(s_slice);
        if (lane == 0) {
          dst->scale = scale;
          dst->pad = 0u;
        }
      }
    } else {
      const int32_t packed_q = pack_s8x4(q0, q1, q2, q3);
      int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
      const float fsum = static_cast<float>(lsum);
      if (xq) {
        FitqAct128* dst = xq + static_cast<size_t>(r) * nb + b;
        dst->qs[lane] = packed_q;
        if (lane == 0) {
          dst->scale = scale;
          dst->sum_a = fsum;
        }
      }
      if (xq_mapped) {
        FitqAct128* mdst = xq_mapped + static_cast<size_t>(r) * nb + b;
        mdst->qs[lane] = packed_q;
        if (lane == 0) {
          mdst->scale = scale;
          mdst->sum_a = fsum;
        }
      }
    }
  }
}

static __global__ void __launch_bounds__(256, 4) k_quantize_fitq_act128(
    const float* __restrict__ x, int ldx, int M, int K,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const float* src = x + static_cast<size_t>(r) * ldx + b * 128 + lane * 4;
    store_rot128_outputs(src[0], src[1], src[2], src[3], r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Fused RMSNorm + In-Register BS=128/2x64 FWHT Rotation + FP16 / INT8 Activation Prep (`D % 128 == 0`):
// Optionally mirrors GPU-quantized `FitqAct128` directly into pinned mapped host RAM + signals zero-WDDM-flush spin word!
static __global__ void __launch_bounds__(256) k_rmsnorm_and_rot128(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y_opt, int ldy,
    float* __restrict__ y_mapped_opt, int ldm,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    FitqAct128* __restrict__ xq_mapped_opt = nullptr,
    uint32_t* __restrict__ done_cnt_dev = nullptr,
    volatile uint32_t* __restrict__ ready_flag_mapped = nullptr,
    uint32_t ready_tag = 0) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y_opt ? (y_opt + static_cast<size_t>(m) * ldy) : nullptr;
  float* mm = y_mapped_opt ? (y_mapped_opt + static_cast<size_t>(m) * ldm) : nullptr;

  float sq = 0.0f;
  if (((D & 3) == 0) && ((ldx & 3) == 0)) {
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    for (int i = tid; i < D4; i += 256) {
      const float4 v4 = __ldg(x4 + i);
      sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = xm[i];
      sq += v * v;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  const int nb = D >> 7;
  const bool vec4 = ((ldx & 3) == 0);
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    float v0, v1, v2, v3;
    if (vec4) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xm + base));
      if (w) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
        v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
        v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
        v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
        v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
      } else {
        v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
      }
      if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
      else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
      if (mm && ((ldm & 3) == 0)) *reinterpret_cast<float4*>(mm + base) = make_float4(v0, v1, v2, v3);
      else if (mm) { mm[base] = v0; mm[base + 1] = v1; mm[base + 2] = v2; mm[base + 3] = v3; }
    } else {
      float v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float sc = inv_rms;
        if (w) {
          const float wi = w[base + u];
          sc *= (add_unit_offset ? (1.0f + wi) : wi);
        }
        v[u] = xm[base + u] * sc;
        if (ym) ym[base + u] = v[u];
        if (mm) mm[base + u] = v[u];
      }
      v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
    }
    store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, xq_mapped_opt);
  }

  if (ready_flag_mapped != nullptr) {
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      if (gridDim.x == 1u || done_cnt_dev == nullptr) {
        *ready_flag_mapped = ready_tag;
      } else if (atomicAdd(done_cnt_dev, 1u) == (gridDim.x - 1u)) {
        *done_cnt_dev = 0u;
        __threadfence_system();
        *ready_flag_mapped = ready_tag;
      }
    }
  }
}

// Fused PostNorm + Residual Add (+ optional CPU Mapped FFN Partial) + Next Sublayer RMSNorm + In-Register BS=128/2x64 FWHT:
// Eliminates 104 separate kernel launches & 104 global `d_x` read roundtrips per 52-layer step (even during CPU AVX2 offload!).
static __global__ void __launch_bounds__(256) k_postnorm_res_and_rmsnorm_rot128(
    float* __restrict__ res, int ldr,
    const float* __restrict__ sub, int lds,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    const float* __restrict__ next_w, float next_eps,
    int D, bool add_unit_offset,
    float* __restrict__ y_opt, int ldy,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    const float* __restrict__ sub2 = nullptr, int lds2 = 0) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = res + static_cast<size_t>(m) * ldr;
  const float* sub_m = sub + static_cast<size_t>(m) * lds;
  const float* sub2_m = sub2 ? (sub2 + static_cast<size_t>(m) * lds2) : nullptr;
  float* ym = y_opt ? (y_opt + static_cast<size_t>(m) * ldy) : nullptr;
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int D4 = D >> 2;

  float inv_post = 1.0f;
  if (post_w) {
    float sq_p = 0.0f;
    const float4* s4 = reinterpret_cast<const float4*>(sub_m);
    const float4* s2_4 = reinterpret_cast<const float4*>(sub2_m);
    for (int i = tid; i < D4; i += 256) {
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      sq_p += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_bcast;
  }

  // Pass 2: Update `res_m` in-place AND simultaneously accumulate `sq_next` for the next sublayer's RMSNorm!
  float sq_n = 0.0f;
  float4* r4 = reinterpret_cast<float4*>(res_m);
  const float4* s4 = reinterpret_cast<const float4*>(sub_m);
  const float4* s2_4 = reinterpret_cast<const float4*>(sub2_m);
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      r4[i] = make_float4(x0, x1, x2, x3);
      sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      float4 gv = __ldg(s4 + i);
      if (s2_4) {
        const float4 c4 = s2_4[i];
        gv.x += c4.x; gv.y += c4.y; gv.z += c4.z; gv.w += c4.w;
      }
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      r4[i] = make_float4(x0, x1, x2, x3);
      sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  // Pass 3: `res_m` is L1-hot in this exact CTA -> apply `next_w` + FWHT-128/2x64 directly into `d_xq` / `x_rot_f16`!
  const float inv_next = s_bcast;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(res_m + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next; v1 = xv.y * inv_next; v2 = xv.z * inv_next; v3 = xv.w * inv_next;
    }
    if (ym && ((ldy & 3) == 0)) *reinterpret_cast<float4*>(ym + base) = make_float4(v0, v1, v2, v3);
    else if (ym) { ym[base] = v0; ym[base + 1] = v1; ym[base + 2] = v2; ym[base + 3] = v3; }
    store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

inline void launch_postnorm_res_and_fitq_act(
    cudaStream_t stream,
    float* d_res, int ldr,
    const float* d_sub, int lds,
    const float* d_post_w, float post_eps,
    const float* d_layer_scalar,
    const float* d_next_w, float next_eps,
    int M, int D, bool add_unit_offset,
    float* d_y_opt, int ldy,
    FitqAct128* d_xq, float* d_x_rot_fp32, float* d_x_sum_fp32,
    __half* d_x_rot_f16, bool vtq_r64 = false,
    const float* d_sub2 = nullptr, int lds2 = 0) {
  if (M <= 0 || D <= 0) return;
  k_postnorm_res_and_rmsnorm_rot128<<<M, 256, 0, stream>>>(
      d_res, ldr, d_sub, lds, d_post_w, post_eps, d_layer_scalar,
      d_next_w, next_eps, D, add_unit_offset, d_y_opt, ldy,
      d_xq, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, d_sub2, lds2);
}

// Fused GeGLU / SwiGLU + In-Register BS=128/2x64 FWHT Rotation + FP16 / INT8 Activation Prep (`n_slice % 128 == 0`):
static __global__ void __launch_bounds__(256, 4) k_glu_activate_and_rot128(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int M, int n_slice, bool is_geglu,
    float* __restrict__ h_out_opt,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = n_slice >> 7;
  const int total_blks = M * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const size_t off = static_cast<size_t>(r) * n_slice + b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up + off));
    auto act_fn = [&](float g) {
      if (is_geglu) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + kCoeff * g * g * g)));
      }
      return g / (1.0f + expf(-g));
    };
    const float v0 = act_fn(gv.x) * uv.x;
    const float v1 = act_fn(gv.y) * uv.y;
    const float v2 = act_fn(gv.z) * uv.z;
    const float v3 = act_fn(gv.w) * uv.w;
    if (h_out_opt) {
      *reinterpret_cast<float4*>(h_out_opt + off) = make_float4(v0, v1, v2, v3);
    }
    store_rot128_outputs(v0, v1, v2, v3, r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Fused Multiplicative Sigmoid Attention Gate + In-Register BS=128/2x64 FWHT Rotation (`q_dim % 128 == 0`):
static __global__ void __launch_bounds__(256, 4) k_sigmoid_gate_and_rot128(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int M, int q_dim, bool write_attn_out,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64 = false,
    int ld_gate = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = q_dim >> 7;
  const int total_blks = M * nb;
  const size_t gate_stride = (ld_gate > 0) ? static_cast<size_t>(ld_gate) : static_cast<size_t>(q_dim);
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const size_t off = static_cast<size_t>(r) * q_dim + b * 128 + lane * 4;
    const size_t goff = static_cast<size_t>(r) * gate_stride + b * 128 + lane * 4;
    const float4 av = __ldg(reinterpret_cast<const float4*>(attn_out + off));
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + goff));
    const float v0 = av.x * (1.0f / (1.0f + expf(-gv.x)));
    const float v1 = av.y * (1.0f / (1.0f + expf(-gv.y)));
    const float v2 = av.z * (1.0f / (1.0f + expf(-gv.z)));
    const float v3 = av.w * (1.0f / (1.0f + expf(-gv.w)));
    if (write_attn_out) {
      *reinterpret_cast<float4*>(attn_out + off) = make_float4(v0, v1, v2, v3);
    }
    store_rot128_outputs(v0, v1, v2, v3, r, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// ---- SMEM helpers for FITQ-128 4-step decode (shared by Volta WMMA & Ampere IMMA) ----
__device__ __forceinline__ float smem_fitq_d(const uint32_t* sm_u32, bool odd) {
  const uint32_t w0 = sm_u32[0];
  return vx::quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t smem_fitq_w(const uint32_t* sm_u32, bool odd, int i) {
  return __byte_perm(sm_u32[i], sm_u32[i + 1], odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void smem_fitq_w2(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void smem_fitq_w3(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[wi2];
  const uint32_t d1 = sm_u32[wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace vx::quant::fitq;
  if constexpr (FTYPE == kFITQ_T2) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == kFITQ_T4) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    smem_fitq_w2(sm_u32, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = smem_fitq_w(sm_u32, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

template <int BB>
__host__ __device__ inline constexpr int fitq_w_stride_u32() {
  constexpr int kMaxN16 = (14 + BB + 15) >> 4;
  return ((kMaxN16 & 1) == 0) ? (kMaxN16 * 4 + 4) : (kMaxN16 * 4);
}

// Warp-cooperative coalesced load of `nbytes` (2-byte aligned, e.g. `rem * BB`) into `sm_u32` with zero global over-read.
// Unlocks 100% 32-lane coalesced HBM2/GDDR6 `LDG.E.NC.U32` bursts across 4 consecutive FITQ-128 blocks (`232-264 B/warp`).
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = __ldg(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

template <int BB>
__device__ __forceinline__ void stage_fitq_blk_async_16B(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* lead_out, bool valid_row) {
  if (!valid_row) {
    if (wi == 0) *lead_out = 0;
    if (wi < (fitq_w_stride_u32<BB>() >> 2)) {
      *reinterpret_cast<uint4*>(dst + wi * 4) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 15u);
  const uint4* s16 = reinterpret_cast<const uint4*>(addr & ~uintptr_t(15));
  const int n16 = (lead + BB + 15) >> 4;
  if (wi == 0) *lead_out = static_cast<uint8_t>(lead);
  if (wi < n16) {
    vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(dst) + wi, s16 + wi);
  }
}

// ---- Tier 1a: Volta `sm_70` (Tesla V100) / Turing `sm_75` FP16 WMMA Tensor Core Direct FITQ-128 GEMM ----
// Tile geometry: `NWARPS * 32` Threads (`NWARPS = 2` -> 32 rows/CTA for 80-SM V100 wave saturation at M<=16;
// `NWARPS = 4` -> 64 rows/CTA) x `MTILE` tokens, double-buffered on BOTH `w` and `x_f16`!
template <int FTYPE, int MTILE, int NWARPS = 4>
struct alignas(16) WmmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][NWARPS][16][W_STRIDE];
  union {
    __half q_f16[NWARPS][16][40];  // 16 rows x (32 + 8 bank-conflict skew) FP16 weights per warp
    float c_out[NWARPS][16][16];   // 16 rows x 16 tokens FP32 epilogue buffer per warp
  };
  __half x_f16[2][MTILE][136];     // Double-buffered MTILE tokens x (128 + 8 skew) FP16 rotated activations
  uint8_t lead[2][NWARPS][16];
};

template <int FTYPE, int MTILE, int NWARPS = 4>
__global__ void __launch_bounds__(NWARPS * 32, (MTILE <= 16) ? 4 : 2) k_fitq_wmma_gemm_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kThreads = NWARPS * 32;
  static constexpr int kCtaRows = NWARPS * 16;
  static constexpr int kMTiles16 = MTILE / 16;
  extern __shared__ __align__(16) uint8_t raw_wmma_smem[];
  auto& sm = *reinterpret_cast<WmmaDenseSmem<FTYPE, MTILE, NWARPS>*>(raw_wmma_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;      // 0..NWARPS-1
  const int lane = tid & 31;      // 0..31
  const int sub_r = lane >> 4;    // 0..1
  const int wi = lane & 15;       // 0..15
  const int dec_row = lane & 15;  // 0..15
  const int dec_hi = lane >> 4;   // 0..1

  const int row_cta = static_cast<int>(blockIdx.x) * kCtaRows;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int g_row = row_base + r_loc;
      const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
      stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 16; idx += kThreads) {
      const int r = idx >> 4;
      const int u = idx & 15;
      const int tok = m_cta + r;
      uint4* dst = reinterpret_cast<uint4*>(&sm.x_f16[buf][r][u * 8]);
      if (tok < M) {
        const uint4* src = reinterpret_cast<const uint4*>(
            x_rot_f16 + (static_cast<size_t>(tok) * nb + blk) * 128 + u * 8);
        vx::gpu::cp_async_cg_16B(dst, src);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag[kMTiles16];
#pragma unroll
  for (int mt = 0; mt < kMTiles16; ++mt) {
    nvcuda::wmma::fill_fragment(acc_frag[mt], 0.0f);
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const bool valid_dec_row = (row_base + dec_row) < N;
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      const float d16 = valid_dec_row ? (smem_fitq_d(w_dec, odd_dec) * 16.0f) : 0.0f;
      const float bias16 = -Tr::kCentre * d16;

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        __half2* q_dst = reinterpret_cast<__half2*>(&sm.q_f16[warp][dec_row][dec_hi * 16]);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          q_dst[2 * st + 0] = __floats2half2_rn(f0, f1);
          q_dst[2 * st + 1] = __floats2half2_rn(f2, f3);
        }
        __syncwarp();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
          nvcuda::wmma::load_matrix_sync(a_frag, &sm.q_f16[warp][0][ks * 16], 40);
#pragma unroll
          for (int mt = 0; mt < kMTiles16; ++mt) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(b_frag, &sm.x_f16[cur][mt * 16][s32 * 32 + ks * 16], 136);
            nvcuda::wmma::mma_sync(acc_frag[mt], a_frag, b_frag, acc_frag[mt]);
          }
        }
        __syncwarp();
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  if (row_base < N) {
#pragma unroll
    for (int mt = 0; mt < kMTiles16; ++mt) {
      nvcuda::wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc_frag[mt], 16, nvcuda::wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = m_cta + mt * 16 + tok_loc;
        const int g_row = row_base + r_loc;
        if (g_tok < M && g_row < N) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1a-Volta-Direct: Volta `sm_70` Native `FITQ-SP` + `mma.sync.aligned.m8n8k4` Direct-Register Tensor Core (`M = 1..16`) ----
// Ported from VoltaXceed (`dense_tc2_mma.cuh` + `dense_tc2.cuh` + `fitq_sp.cuh`):
//   - ZERO weight shared memory (`0 B`): weights are fetched via `fitq_sp_load1_x4` (`ld.global.cs.nc`), decoded in
//     registers (`fitq_sp_decode1_x4`), converted to exact `__half2` via the `0x6400` trick (`fitq_tc2_code2`), and fed
//     directly into Volta native quadpair `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (`HMMA.884`)!
//   - 64 output rows per 256-thread CTA (`8` rows/warp), 1 pass (`NP = 1`) for `M = 1..8`, 2 passes (`NP = 2`) for `M = 9..16`.
//   - Software-pipelined HBM2 register prefetching + deterministic `S`-way Split-K (`S <= 8`) for `N <= 16384`,
//     with strict batch invariance (`M = 1` and `M = 16` produce bit-for-bit identical logits on row 0!).

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__)
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void tc2_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, const float (&c)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int src_r0 = lane & 0x1d;
  const int src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] = c[idx0] + fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] = c[idx1] + fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

template <int FTYPE>
__device__ __forceinline__ uint32_t fitq_tc2_code2(uint32_t qv, uint32_t sel) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  constexpr uint32_t kBias2 =
      (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);
  const uint32_t raw = __byte_perm(qv, 0x64646464u, sel);
  __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kBias2));
  if constexpr (FTYPE == vx::quant::fitq::kFITQ_T4 || FTYPE == vx::quant::fitq::kFITQ_T5) {
    const uint32_t half05 = 0x38003800u;  // exact 0.5f in FP16
    h = __hsub2(h, *reinterpret_cast<const __half2*>(&half05));
  }
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int FTYPE, int NP>
struct alignas(16) FitqSpTcSm70Smem {
  static constexpr int kChunkBlks = 8;  // 8 * 128 = 1024 columns staged per barrier (2x fewer barriers!)
  static constexpr int kPadK = kChunkBlks * 128 + 8;  // 1032 = bank-conflict-free 128-bit LDS.128!
  static constexpr bool kNeedXSum = (FTYPE == vx::quant::fitq::kFITQ_T2 ||
                                     FTYPE == vx::quant::fitq::kFITQ_T2P5 ||
                                     FTYPE == vx::quant::fitq::kFITQ_T3);
  __half x_f16[8 * NP][kPadK];
  float x_sum[kNeedXSum ? (8 * NP) : 1][kChunkBlks];
  int is_last_split;
};

template <int FTYPE, int NP>
__global__ void __launch_bounds__(256, (NP == 1) ? 3 : 2) k_fitq_sp_tc_sm70(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kChunkBlks = FitqSpTcSm70Smem<FTYPE, NP>::kChunkBlks;
  static constexpr bool kNeedXSum = FitqSpTcSm70Smem<FTYPE, NP>::kNeedXSum;
  extern __shared__ __align__(16) uint8_t raw_sp_tc_smem[];
  auto& sm = *reinterpret_cast<FitqSpTcSm70Smem<FTYPE, NP>*>(raw_sp_tc_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;           // 0..7 (8 rows per warp -> 64 rows per CTA)
  const int lane = tid & 31;           // 0..31
  const int h = lane >> 4;             // 0..1
  const int qp = (lane >> 2) & 3;      // 0..3 (quadpair)
  const int t4 = lane & 3;             // 0..3
  const int btok = 4 * h + t4;         // 0..7 (B token column in 8-col MMA pass)

  const int n_tiles = (N + 63) >> 6;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  const int split_unit = (nb >= 8) ? 8 : 4;
  const int s = static_cast<int>(blockIdx.y);
  const int g0 = (s * nb_split) / S;
  const int g1 = ((s + 1) * nb_split) / S;
  const int b_start = g0 * split_unit;
  const int b_end = min(nb, g1 * split_unit);
  const int max_rg = max(0, (N >> 3) - 1);

  for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
    const int row0 = tile * 64 + warp * 8;
    const int rg = min(tile * 8 + warp, max_rg);
    const uint8_t* rg_base = weight_sp + static_cast<size_t>(rg) * nb * kTileBytes;

    float acc[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
    }

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int rem = min(kChunkBlks, b_end - b0);

      // 1) Preload `kDepth`-deep `[8-row x 1-block]` super-tile ring into registers BEFORE barrier (`STACK:0` across all 6 tiers!):
      static constexpr int kDepth =
          (NP == 1 && (FTYPE == vx::quant::fitq::kFITQ_T2P5 || FTYPE == vx::quant::fitq::kFITQ_T5)) ? 2 : 3;
      fitq_sp::FitqSp8Raw<FTYPE> rb[kDepth];
#pragma unroll
      for (int k = 0; k < kDepth; ++k) {
        if (k < rem) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + k, lane, rb[k]);
      }

      // 2) Cooperatively stage `8*NP x (rem*128)` FP16 rotated activations into bank-skewed SMEM.
      const int valid_k_u4 = rem << 4;
#pragma unroll
      for (int ld_s = 0; ld_s < 4 * NP; ++ld_s) {
        const int idx = ld_s * 256 + tid;
        const int tok = idx >> 7;
        const int ku4 = idx & 127;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_k_u4) {
          val = __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
        }
        *reinterpret_cast<uint4*>(&sm.x_f16[tok][ku4 << 3]) = val;
      }
      __syncthreads();

      if constexpr (kNeedXSum) {
        for (int job = warp; job < (8 * NP) * rem; job += 8) {
          const int tok = job / rem;
          const int bj = job - tok * rem;
          float s4 = 0.0f;
          if (tok < M) {
            const __half2* xh2 = reinterpret_cast<const __half2*>(&sm.x_f16[tok][bj * 128 + lane * 4]);
            const float2 f0 = __half22float2(xh2[0]);
            const float2 f1 = __half22float2(xh2[1]);
            s4 = f0.x + f0.y + f1.x + f1.y;
          }
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, mask);
          if (lane == 0) sm.x_sum[tok][bj] = s4;
        }
        __syncthreads();
      }

      // 3) 3-deep software-pipelined register ring (`rb[0..2]`, unrolled by 3 -> static register indices, `STACK:0`!):
      auto consume_one = [&](int bj, const fitq_sp::FitqSp8Raw<FTYPE>& cur) {
        float sc_lo = 0.0f, sc_hi = 0.0f;
        uint32_t q_lo[4], q_hi[4];
        fitq_sp::fitq_sp8_decode<FTYPE>(cur, lane, sc_lo, sc_hi, q_lo, q_hi);

        const int sl0 = (lane & 1) << 3;
        const int sl1 = (2 + (lane & 1)) << 3;
        const float s0_lo = __shfl_sync(0xffffffffu, sc_lo, sl0);
        const float s0_hi = __shfl_sync(0xffffffffu, sc_hi, sl0);
        const float s1_lo = __shfl_sync(0xffffffffu, sc_lo, sl1);
        const float s1_hi = __shfl_sync(0xffffffffu, sc_hi, sl1);
        const float s_r0 = h ? s0_hi : s0_lo;
        const float s_r1 = h ? s1_hi : s1_lo;

        float cs[NP][8];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) cs[p][i] = 0.0f;
        }

        const int col_blk = bj * 128;
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
          const int a_src_lane = (t4 << 3) | (4 * hs + qp);
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
            const int st0 = 2 * m2;
            const int st1 = 2 * m2 + 1;
            const uint32_t u0_lo = __shfl_sync(0xffffffffu, q_lo[st0], a_src_lane);
            const uint32_t u0_hi = __shfl_sync(0xffffffffu, q_hi[st0], a_src_lane);
            const uint32_t qv0 = h ? u0_hi : u0_lo;
            const uint32_t a0 = fitq_tc2_code2<FTYPE>(qv0, 0x4140u);
            const uint32_t a1 = fitq_tc2_code2<FTYPE>(qv0, 0x4342u);

            const uint32_t u1_lo = __shfl_sync(0xffffffffu, q_lo[st1], a_src_lane);
            const uint32_t u1_hi = __shfl_sync(0xffffffffu, q_hi[st1], a_src_lane);
            const uint32_t qv1 = h ? u1_hi : u1_lo;
            const uint32_t a2 = fitq_tc2_code2<FTYPE>(qv1, 0x4140u);
            const uint32_t a3 = fitq_tc2_code2<FTYPE>(qv1, 0x4342u);

            const int c_off = col_blk + 64 * hs + 16 * qp + 8 * m2;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const uint4 bv = *reinterpret_cast<const uint4*>(&sm.x_f16[8 * p + btok][c_off]);
              tc2_mma_m8n8k4(cs[p], a0, a1, bv.x, bv.y, cs[p]);
              tc2_mma_m8n8k4(cs[p], a2, a3, bv.z, bv.w, cs[p]);
            }
          }
        }

#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float v = cs[p][i];
            if constexpr (kNeedXSum) {
              if (qp == 0) {
                const int t_col = 8 * p + (i & 4) + (lane & 2) + (i & 1);
                v -= Tr::kCentreRem * sm.x_sum[t_col][bj];
              }
            }
            acc[p][i] = __fmaf_rn(v, (i & 2) ? s_r1 : s_r0, acc[p][i]);
          }
        }
      };

      for (int bj0 = 0; bj0 < rem; bj0 += kDepth) {
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
          const int bj = bj0 + k;
          if (bj < rem) {
            consume_one(bj, rb[k]);
            if (bj + kDepth < rem) {
              fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + bj + kDepth, lane, rb[k]);
            }
          }
        }
      }
      __syncthreads();
    }

    // 4) Reduce 4 quadpairs in registers (`0` epilogue SMEM!) and write directly (or deterministically via Split-K).
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    }

    if (S <= 1) {
      if (qp == 0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row0 + 4 * h + (i & 2) + (lane & 1);
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              float* dst = out_segs.ptr(t, r);
              *dst = accumulate ? (*dst + acc[p][i]) : acc[p][i];
            }
          }
        }
      }
    } else {
      if (qp == 0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row0 + 4 * h + (i & 2) + (lane & 1);
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (r < N && t < M) {
              split_ws[(static_cast<size_t>(s) * (8 * NP) + t) * N + r] = acc[p][i];
            }
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm.is_last_split =
            (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm.is_last_split) {
        __threadfence();
        const int tile_rows = min(64, N - tile * 64);
        const int total_cells = M * tile_rows;
        for (int e = tid; e < total_cells; e += 256) {
          const int t = e / tile_rows;
          const int r_loc = e - t * tile_rows;
          const int g_row = tile * 64 + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * (8 * NP) + t) * N + g_row);
          }
          float* dst = out_segs.ptr(t, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
    }
  }
}

struct VoltaSplitKScratch {
  static constexpr int kMaxSplits = 8;
  static constexpr int kMaxToks = 16;
  static constexpr int kMaxRows = 16384;
  static constexpr int kMaxTiles = 1024;  // 4 KiB (covers both M<=16 and 64x64 batched Split-K!)
  static constexpr size_t kBaseWsElems = static_cast<size_t>(kMaxSplits) * kMaxToks * kMaxRows;  // 8.0 MiB
  static constexpr size_t kHighBatchWsElems = static_cast<size_t>(4) * 128 * 8192;                // 16.0 MiB
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  size_t ws_elems = 0;
};

inline VoltaSplitKScratch get_volta_splitk_scratch() {
  static std::mutex mu;
  static VoltaSplitKScratch per_dev[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev < 0 || dev >= 16) return {};
  std::lock_guard<std::mutex> lk(mu);
  auto& sc = per_dev[dev];
  if (!sc.d_ws) {
    size_t want_elems = VoltaSplitKScratch::kHighBatchWsElems;
    if (cudaMalloc(&sc.d_ws, want_elems * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      want_elems = VoltaSplitKScratch::kBaseWsElems;
      if (cudaMalloc(&sc.d_ws, want_elems * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        sc.d_ws = nullptr;
        return {};
      }
    }
    const size_t cnt_b = static_cast<size_t>(VoltaSplitKScratch::kMaxTiles) * sizeof(unsigned int);
    if (cudaMalloc(&sc.d_cnt, cnt_b) == cudaSuccess) {
      (void)cudaMemset(sc.d_cnt, 0, cnt_b);
      sc.ws_elems = want_elems;
    } else {
      (void)cudaGetLastError();
      (void)cudaFree(sc.d_ws);
      sc.d_ws = nullptr;
      sc.d_cnt = nullptr;
      sc.ws_elems = 0;
    }
  }
  return sc;
}

// Legacy row-major fallback for non-SP synthetic kcheck (`fitq_sp == false`) on `sm_70`:
template <int FTYPE>
struct alignas(16) Wmma4BlkM16Smem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;
  static constexpr int kPadK = 520;
  uint32_t raw_w[16][kSmWordsPerWarp];
  union {
    struct {
      __half w_f16[16][kPadK];
      __half x_f16[16][kPadK];
    };
    float c_part[16][256];
  };
};

template <int FTYPE>
__global__ void __launch_bounds__(512, 2) k_fitq_wmma_4blk_m16_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    OutSeg4 out_segs, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kPadK = Wmma4BlkM16Smem<FTYPE>::kPadK;
  extern __shared__ __align__(16) uint8_t raw_m16_smem[];
  auto& sm = *reinterpret_cast<Wmma4BlkM16Smem<FTYPE>*>(raw_m16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int row_cta = static_cast<int>(blockIdx.x) * 16;
  const int g_row_warp = row_cta + warp;
  const int nb = K >> 7;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    uint4* w_dst = reinterpret_cast<uint4*>(&sm.w_f16[warp][bi * 128 + sub * 16]);
    if (g_row_warp < N) {
      const uint8_t* src = weight + static_cast<size_t>(g_row_warp) * rb + static_cast<size_t>(b0) * BB;
      const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm.raw_w[warp]);
      __syncwarp();
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const uint32_t* w_dec = sm.raw_w[warp] + (boff >> 2);
        const bool odd = (boff & 2) != 0;
        const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
        const float bias16 = -Tr::kCentre * d16;
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
          out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
        w_dst[0] = out_vec.u4[0];
        w_dst[1] = out_vec.u4[1];
      } else {
        w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
        w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
      w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    const int valid_k_u4 = rem << 4;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = s * 512 + tid;
      const int tok = idx >> 6;
      const int ku4 = idx & 63;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M && ku4 < valid_k_u4) {
        val = __ldg(reinterpret_cast<const uint4*>(
            x_rot_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
      }
      *reinterpret_cast<uint4*>(&sm.x_f16[tok][ku4 << 3]) = val;
    }
    __syncthreads();

    const int k_warp_base = warp * 32;
    if (k_warp_base < rem * 128) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = k_warp_base + ks * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, &sm.w_f16[0][k_off], kPadK);
        wmma::load_matrix_sync(bf, &sm.x_f16[0][k_off], kPadK);
        wmma::mma_sync(acc, af, bf, acc);
      }
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(sm.c_part[warp], acc, 16, wmma::mem_row_major);
  __syncthreads();

  if (tid < 256) {
    const int r = tid & 15;
    const int tok = tid >> 4;
    const int g_row = row_cta + r;
    if (tok < M && g_row < N) {
      const int cell = r * 16 + tok;
      float s0 = (sm.c_part[0][cell] + sm.c_part[1][cell]) + (sm.c_part[2][cell] + sm.c_part[3][cell]);
      float s1 = (sm.c_part[4][cell] + sm.c_part[5][cell]) + (sm.c_part[6][cell] + sm.c_part[7][cell]);
      float s2 = (sm.c_part[8][cell] + sm.c_part[9][cell]) + (sm.c_part[10][cell] + sm.c_part[11][cell]);
      float s3 = (sm.c_part[12][cell] + sm.c_part[13][cell]) + (sm.c_part[14][cell] + sm.c_part[15][cell]);
      const float sum = ((s0 + s1) + (s2 + s3)) * 0.0625f;
      float* dst = out_segs.ptr(tok, g_row);
      *dst = accumulate ? (*dst + sum) : sum;
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)out_segs; (void)accumulate;
#endif
}

// ---- Tier 1a-Prefill: Volta `sm_70` Zero-SMEM `FITQ-SP` / Row-Major Strip Unpack + cuBLAS / 128x128x32 HMMA.884 GEMM ----
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_fitq_sp_strip_f16(
    const uint8_t* __restrict__ weight_sp, int N_total, int row_offset, int n_rows, int K,
    __half* __restrict__ w_f16_out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kSmWordsPerWarp = (BB + 3) / 4 + 2;
  union SmemU {
    uint4 out[8][8][16];
    uint32_t tail[8][kSmWordsPerWarp];
  };
  __shared__ SmemU sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = K >> 7;
  const int full_rows = N_total & ~7;

  if ((row_offset & 7) == 0 && (row_offset + n_rows) <= full_rows) {
    // Coalesced FITQ-SP8 path: 100% sector-aligned load + XOR-swizzled SMEM transpose -> 256B full-sector HBM2 stores (0 RMW!).
    const int n_rg = (n_rows + 7) >> 3;
    const int total_tiles = n_rg * nb;
    const int base_rg = row_offset >> 3;
    const int r_half = lane >> 4;
    const int u4_col = lane & 15;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_tiles; idx += static_cast<int>(gridDim.x) * 8) {
      const int rg_loc = idx / nb;
      const int b = idx - rg_loc * nb;
      const uint8_t* rg_base = weight_sp + static_cast<size_t>(base_rg + rg_loc) * nb * kTileBytes;

      fitq_sp::FitqSp8Raw<FTYPE> raw;
      fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b, lane, raw);
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);

      auto stage_row = [&](int r_sub, float sc, const uint32_t (&q)[4]) {
        const float d16 = sc * 16.0f;
        const float bias16 = -Tr::kCentre * d16;
        union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
          out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
        const int sw = r_sub & 1;
        sm.out[warp][r_sub][(2 * sub + 0) ^ sw] = out_vec.u4[0];
        sm.out[warp][r_sub][(2 * sub + 1) ^ sw] = out_vec.u4[1];
      };
      stage_row(bi, sc_lo, q_lo);
      stage_row(4 + bi, sc_hi, q_hi);
      __syncwarp();

#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_sub = 2 * p + r_half;
        const int r_loc = rg_loc * 8 + r_sub;
        if (r_loc < n_rows) {
          reinterpret_cast<uint4*>(w_f16_out + static_cast<size_t>(r_loc) * K + b * 128)[u4_col] =
              sm.out[warp][r_sub][u4_col ^ (r_sub & 1)];
        }
      }
      __syncwarp();
    }
    return;
  }

  // Generic unaligned / tail fallback via `fitq_sp_fetch_odd_word`:
  const int total_blks = n_rows * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = idx / nb;
    const int b = idx - r_loc * nb;
    const int g_row = row_offset + r_loc;
    if (lane < kSmWordsPerWarp) {
      sm.tail[warp][lane] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight_sp, N_total, nb, g_row, b, lane);
    }
    __syncwarp();
    if (bi == 0) {
      const float d16 = smem_fitq_d(sm.tail[warp], /*odd=*/true) * 16.0f;
      const float bias16 = -Tr::kCentre * d16;
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm.tail[warp], /*odd=*/true, sub, q);
      union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t qw = q[st];
        const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
        const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
        const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
        const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
        out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
        out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
      }
      uint4* dst = reinterpret_cast<uint4*>(
          w_f16_out + static_cast<size_t>(r_loc) * K + b * 128 + sub * 16);
      dst[0] = out_vec.u4[0];
      dst[1] = out_vec.u4[1];
    }
    __syncwarp();
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_fitq_strip_f16(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    __half* __restrict__ w_f16_out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  const int total_groups = n_rows * nb4;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_groups; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb4;
    const int b0 = (idx - r * nb4) << 2;
    const int rem = min(4, nb - b0);
    const uint8_t* src = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b0) * BB;
    const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const uint32_t* w_dec = sm_w[warp] + (boff >> 2);
      const bool odd = (boff & 2) != 0;
      const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
      const float bias16 = -Tr::kCentre * d16;
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);

      union { uint4 u4[2]; __half2 h2[8]; } out_vec;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t qw = q[st];
        const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
        const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
        const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
        const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
        out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
        out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
      }
      uint4* dst = reinterpret_cast<uint4*>(
          w_f16_out + static_cast<size_t>(r) * K + (b0 + bi) * 128 + sub * 16);
      dst[0] = out_vec.u4[0];
      dst[1] = out_vec.u4[1];
    }
    __syncwarp();
  }
}

struct alignas(16) WmmaF16GemmSmem {
  static constexpr int kPadK = 40;
  union {
    struct {
      __half w[2][128][kPadK];
      __half x[2][128][kPadK];
    };
    float c_out[8][16][16];
  };
};

static __global__ void __launch_bounds__(256, 2) k_wmma_gemm_f16_sm70(
    const __half* __restrict__ w_f16, int n_rows, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_wf16_smem[];
  auto& sm = *reinterpret_cast<WmmaF16GemmSmem*>(raw_wf16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp >> 1;
  const int warp_m = warp & 1;

  const int n_cta = static_cast<int>(blockIdx.x) * 128;
  const int m_cta = static_cast<int>(blockIdx.y) * 128;

  const int idx0 = tid;
  const int idx1 = tid + 256;
  const int r0_l = idx0 >> 2, c0_l = (idx0 & 3) * 8;
  const int r1_l = idx1 >> 2, c1_l = (idx1 & 3) * 8;

  auto ldg_wx_to_regs = [&](int k_off, uint4 (&rw)[2], uint4 (&rx)[2]) {
    const int gw0 = n_cta + r0_l, gw1 = n_cta + r1_l;
    const int gx0 = m_cta + r0_l, gx1 = m_cta + r1_l;
    rw[0] = (gw0 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw0) * K + k_off + c0_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rw[1] = (gw1 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw1) * K + k_off + c1_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rx[0] = (gx0 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx0) * K + k_off + c0_l))
                      : make_uint4(0u, 0u, 0u, 0u);
    rx[1] = (gx1 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx1) * K + k_off + c1_l))
                      : make_uint4(0u, 0u, 0u, 0u);
  };

  auto sts_wx_from_regs = [&](int buf, const uint4 (&rw)[2], const uint4 (&rx)[2]) {
    *reinterpret_cast<uint4*>(&sm.w[buf][r0_l][c0_l]) = rw[0];
    *reinterpret_cast<uint4*>(&sm.w[buf][r1_l][c1_l]) = rw[1];
    *reinterpret_cast<uint4*>(&sm.x[buf][r0_l][c0_l]) = rx[0];
    *reinterpret_cast<uint4*>(&sm.x[buf][r1_l][c1_l]) = rx[1];
  };

  uint4 reg_w[2], reg_x[2];
  ldg_wx_to_regs(0, reg_w, reg_x);
  sts_wx_from_regs(0, reg_w, reg_x);
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      wmma::fill_fragment(acc[rn][rm], 0.0f);
    }
  }

  for (int k_off = 0; k_off < K; k_off += 32) {
    const int cur = (k_off >> 5) & 1;
    const int nxt = cur ^ 1;
    uint4 nxt_w[2], nxt_x[2];
    if (k_off + 32 < K) {
      ldg_wx_to_regs(k_off + 32, nxt_w, nxt_x);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        wmma::load_matrix_sync(af[rn], &sm.w[cur][warp_n * 32 + rn * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        wmma::load_matrix_sync(bf[rm], &sm.x[cur][warp_m * 64 + rm * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          wmma::mma_sync(acc[rn][rm], af[rn], bf[rm], acc[rn][rm]);
        }
      }
    }

    if (k_off + 32 < K) {
      sts_wx_from_regs(nxt, nxt_w, nxt_x);
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
    const int row_tile = n_cta + warp_n * 32 + rn * 16;
    if (row_tile >= n_rows) continue;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok_tile = m_cta + warp_m * 64 + rm * 16;
      if (tok_tile >= M) continue;
      wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc[rn][rm], 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = tok_tile + tok_loc;
        const int g_row = row_tile + r_loc;
        if (g_tok < M && g_row < n_rows) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)w_f16; (void)n_rows; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1b-SP8: Ampere sm_86 / sm_80 Native Coalesced `FITQ-SP8` Zero-Weight-SMEM INT8 IMMA (`mma.m16n8k32.u8.s8`) ----
// Eliminates scalar `fitq_sp_fetch_odd_word` AND removes `sm.w` entirely (0 B weight SMEM -> 12.5-25.6 KB total SMEM!):
//   - 4 warps (128 threads/CTA) = 64 output rows/CTA (`16` rows/warp = 2 coalesced `FITQ-SP8` super-tiles `rg0, rg1`).
//   - 2-deep register weight prefetch (`fitq_sp8_load` `LDG.E.EF.64/128`) overlapped with decode + `mma_m16n8k32_s32_u8_s8`.
//   - Bank-conflict-free XOR-swizzled `uint4 sm.q[4][16][8]` (`8 KB` total) + `cp.async.cg.16B` double-buffered `sm.x_qs`.
//   - Supports `MTILE = 16`, `MTILE = 32` (Offload Wide SpecTree!), and `MTILE = 64` (Prefill), with deterministic Split-K!
template <int MTILE>
struct alignas(16) ImmaSp8Smem {
  uint4 q[4][16][8];         // 4 warps x 16 rows x 8 uint4 (128 u8 cols, XOR-swizzled: 0-way STS.128 & LDS.32!)
  int32_t x_qs[2][MTILE][32];
  float x_sc[2][MTILE];
  float x_sum[2][MTILE];
  int is_last_split;
};

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 32) ? 4 : 2) k_fitq_sp8_imma_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kMTiles8 = MTILE / 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_imma_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8Smem<MTILE>*>(raw_sp8_imma_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int tile = static_cast<int>(blockIdx.x);
  const int row_cta = tile * 64;
  const int row_base = row_cta + warp * 16;
  const bool warp_valid = (row_base < N);

  const int nb = K >> 7;
  int b_start = 0;
  int b_end = nb;
  int m_cta = 0;
  int s = 0;
  if constexpr (MTILE <= 32) {
    s = static_cast<int>(blockIdx.y);
    b_start = (s * nb) / S;
    b_end = ((s + 1) * nb) / S;
  } else {
    m_cta = static_cast<int>(blockIdx.y) * MTILE;
  }

  const int max_rg = max(0, (N >> 3) - 1);
  const int rg0 = min(tile * 8 + warp * 2, max_rg);
  const int rg1 = min(rg0 + 1, max_rg);
  const uint8_t* rg0_base = weight_sp + static_cast<size_t>(rg0) * nb * kTileBytes;
  const uint8_t* rg1_base = weight_sp + static_cast<size_t>(rg1) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 8; idx += 128) {
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  float acc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  if (b_start < b_end) {
    fitq_sp::FitqSp8Raw<FTYPE> r0_cur, r1_cur;
    if (warp_valid) {
      fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b_start, lane, r0_cur);
      fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b_start, lane, r1_cur);
    }
    stage_x(b_start, 0);
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int sc_src = (g_id & 3) << 3;
    const int sw_k = (g_id & 7) << 2;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(sm.q[warp]);

    for (int b = b_start; b < b_end; ++b) {
      const int cur = (b - b_start) & 1;
      const int nxt = cur ^ 1;
      fitq_sp::FitqSp8Raw<FTYPE> r0_nxt, r1_nxt;
      if (b + 1 < b_end) {
        if (warp_valid) {
          fitq_sp::fitq_sp8_load<FTYPE, true>(rg0_base, b + 1, lane, r0_nxt);
          fitq_sp::fitq_sp8_load<FTYPE, true>(rg1_base, b + 1, lane, r1_nxt);
        }
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      if (warp_valid) {
        float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
        const int sw_lo = sub ^ (bi & 7);
        const int sw_hi = sub ^ ((4 + bi) & 7);
        {
          uint32_t q_lo[4], q_hi[4];
          fitq_sp::fitq_sp8_decode<FTYPE>(r0_cur, lane, sc0_lo, sc0_hi, q_lo, q_hi);
          sm.q[warp][bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
          sm.q[warp][4 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
        }
        {
          uint32_t q_lo[4], q_hi[4];
          fitq_sp::fitq_sp8_decode<FTYPE>(r1_cur, lane, sc1_lo, sc1_hi, q_lo, q_hi);
          sm.q[warp][8 + bi][sw_lo] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
          sm.q[warp][12 + bi][sw_hi] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
        }
        __syncwarp();

        int32_t id[kMTiles8][4];
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
        }

#pragma unroll
        for (int s32 = 0; s32 < 4; ++s32) {
          const int sw_e = (2 * s32) ^ (g_id & 7);
          const int sw_o = (2 * s32 + 1) ^ (g_id & 7);
          const uint32_t a0 = q_u32[g_id * 32 + sw_e * 4 + t_id];
          const uint32_t a1 = q_u32[(g_id + 8) * 32 + sw_e * 4 + t_id];
          const uint32_t a2 = q_u32[g_id * 32 + sw_o * 4 + t_id];
          const uint32_t a3 = q_u32[(g_id + 8) * 32 + sw_o * 4 + t_id];
          const int k0 = 8 * s32 + t_id;
          const int k1 = k0 + 4;
          const int k0_sw = k0 ^ sw_k;
          const int k1_sw = k1 ^ sw_k;
#pragma unroll
          for (int mt = 0; mt < kMTiles8; ++mt) {
            const int col_g = 8 * mt + g_id;
            const int32_t b0 = sm.x_qs[cur][col_g][k0_sw];
            const int32_t b1 = sm.x_qs[cur][col_g][k1_sw];
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt][0], id[mt][1], id[mt][2], id[mt][3], a0, a1, a2, a3, b0, b1);
          }
        }
        __syncwarp();

        const float s0l = __shfl_sync(0xffffffffu, sc0_lo, sc_src);
        const float s0h = __shfl_sync(0xffffffffu, sc0_hi, sc_src);
        const float s1l = __shfl_sync(0xffffffffu, sc1_lo, sc_src);
        const float s1h = __shfl_sync(0xffffffffu, sc1_hi, sc_src);
        const float sc_lo = (g_id < 4) ? s0l : s0h;
        const float sc_hi = (g_id < 4) ? s1l : s1h;
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int c0 = 8 * mt + 2 * t_id;
          const int c1 = c0 + 1;
          const float as0 = sm.x_sc[cur][c0];
          const float am0 = sm.x_sum[cur][c0];
          const float as1 = sm.x_sc[cur][c1];
          const float am1 = sm.x_sum[cur][c1];
          acc[mt][0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][0])) * (sc_lo * as0);
          acc[mt][1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][1])) * (sc_lo * as1);
          acc[mt][2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][2])) * (sc_hi * as0);
          acc[mt][3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][3])) * (sc_hi * as1);
        }
      }

      if (b + 1 < b_end) {
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  const int out_r0 = row_base + g_id;
  const int out_r1 = row_base + g_id + 8;

  if constexpr (MTILE <= 32) {
    if (S > 1) {
      if (warp_valid) {
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int tok0 = 8 * mt + 2 * t_id;
          const int tok1 = tok0 + 1;
          if (tok0 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok0) * N + out_r0] = acc[mt][0];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok0) * N + out_r1] = acc[mt][2];
          }
          if (tok1 < M) {
            if (out_r0 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok1) * N + out_r0] = acc[mt][1];
            if (out_r1 < N) split_ws[(static_cast<size_t>(s) * MTILE + tok1) * N + out_r1] = acc[mt][3];
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm.is_last_split =
            (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm.is_last_split) {
        __threadfence();
        const int tile_rows = min(64, N - tile * 64);
        const int total_cells = M * tile_rows;
        for (int e = tid; e < total_cells; e += 128) {
          const int t = e / tile_rows;
          const int r_loc = e - t * tile_rows;
          const int g_row = tile * 64 + r_loc;
          float sum = 0.0f;
          for (int ks = 0; ks < S; ++ks) {
            sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * MTILE + t) * N + g_row);
          }
          float* dst = out_segs.ptr(t, g_row);
          *dst = accumulate ? (*dst + sum) : sum;
        }
      }
      return;
    }
  }

  if (warp_valid) {
#pragma unroll
    for (int mt = 0; mt < kMTiles8; ++mt) {
      const int tok0 = m_cta + 8 * mt + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[mt][0]) : acc[mt][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[mt][2]) : acc[mt][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[mt][1]) : acc[mt][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[mt][3]) : acc[mt][3];
        }
      }
    }
  }
}

// ---- Tier 1b-SP8-Prefill: Ampere sm_86 / sm_80 High-TOPS `64x128` 2D-Warp-Tiled `ldmatrix.x4` INT8 IMMA Prefill ----
// Designed specifically for `M > 64` (Prefill & Large-Batch Verification) on consumer/datacenter Ampere (`sm_86`/`sm_80`):
//   - `N_CTA = 64, M_CTA = 128` (`8` warps = `256` threads = `2N x 4M` warp grid, `32N x 32M` per warp):
//     * 2x fewer global weight loads & 2x fewer trellis decodes across the GPU vs `MTILE = 64`.
//     * Cooperative 8-warp decode: each warp decodes ONLY ONE `FITQ-SP8` super-tile (`8` rows) per `K=128` block
//       (4x higher MMA-to-decode ratio per warp, halved peak `FitqSp8Raw` registers!).
//     * `ldmatrix.sync.aligned.m8n8.x4.shared.b16` on XOR-swizzled `sm.q` & `sm.x_qs` -> 0-way bank conflicts & 5x fewer SMEM ops!
//     * L2-friendly CTA swizzling (`GROUP_N = 8` N-tiles share all M-tiles concurrently -> 100% L2 cache hit on BOTH W & X!)
//       paired with cached `STREAM_CS = false` (`__ldg`) weight loads.
//     * Exact `42.25 KiB` SMEM -> 2 CTAs/SM (`16` warps/SM = 4 warps/scheduler) on `sm_86` `100 KiB` SMEM!
struct alignas(16) ImmaSp8PrefillSmem {
  uint4 q[64][8];            // 64 rows x 128 u8 (8,192 B, XOR-swizzled: sw = sub ^ (row & 7))
  int32_t x_qs[2][128][32];  // Double-buffered 128 tokens x 128 s8 (32,768 B, XOR-swizzled: sw = l8 ^ (tok & 7))
  float x_sc[2][128];        // 1,024 B
  float x_sum[2][128];       // 1,024 B
  float w_sc[64];            // 256 B
};

template <int FTYPE>
__global__ void __launch_bounds__(256, 2) k_fitq_sp8_imma_prefill_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, int n_tiles, int m_tiles) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kGroupN = 8;
  extern __shared__ __align__(16) uint8_t raw_sp8_pf_smem[];
  auto& sm = *reinterpret_cast<ImmaSp8PrefillSmem*>(raw_sp8_pf_smem);

  // L2 CTA Swizzle: execute all `m_tiles` for a group of `kGroupN` N-tiles together so weights stay L2-resident!
  const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  const int grp_sz = kGroupN * m_tiles;
  const int grp = linear_cta / grp_sz;
  const int in_grp = linear_cta - grp * grp_sz;
  const int grp_n0 = grp * kGroupN;
  const int grp_w = min(kGroupN, n_tiles - grp_n0);
  const int tile = grp_n0 + (in_grp % grp_w);
  const int m_tile = in_grp / grp_w;
  const int row_cta = tile * 64;
  const int m_cta = m_tile * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int bi = lane >> 3;    // 0..3
  const int sub = lane & 7;    // 0..7
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int wn = warp >> 2;    // 0..1 (32 rows/warp)
  const int wm = warp & 3;     // 0..3 (32 tokens/warp)
  const int row_w0 = wn * 32;
  const int tok_w0 = wm * 32;

  const int nb = K >> 7;
  const int rg = tile * 8 + warp;
  const bool rg_valid = (rg * 8 < N);
  const int max_rg = max(0, (N >> 3) - 1);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  auto stage_x = [&](int blk, int buf) {
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int idx = tid + step * 256;
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  auto decode_w_to_smem = [&](const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
    const int r_lo = warp * 8 + bi;
    const int r_hi = r_lo + 4;
    if (rg_valid) {
      float sc_lo = 0.0f, sc_hi = 0.0f;
      uint32_t q_lo[4], q_hi[4];
      fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
      sm.q[r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
      sm.q[r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
      if (sub == 0) {
        sm.w_sc[r_lo] = sc_lo;
        sm.w_sc[r_hi] = sc_hi;
      }
    } else if (sub == 0) {
      sm.w_sc[r_lo] = 0.0f;
      sm.w_sc[r_hi] = 0.0f;
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      acc[rn][rm][0] = 0.0f; acc[rn][rm][1] = 0.0f; acc[rn][rm][2] = 0.0f; acc[rn][rm][3] = 0.0f;
    }
  }

  if (nb > 0) {
    fitq_sp::FitqSp8Raw<FTYPE> r_cur;
    if (rg_valid) {
      fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, 0, lane, r_cur);
    }
    stage_x(0, 0);
    vx::gpu::cp_async_commit();
    decode_w_to_smem(r_cur);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    const int ar0 = row_w0 + (lane & 15);
    const int ar1 = ar0 + 16;
    const int a_row_sw = ar0 & 7;
    const int a_hi_k = lane >> 4;
    const int b_lane_tok = ((lane >> 4) << 3) + (lane & 7);
    const int b_hi_k = (lane >> 3) & 1;

    for (int b = 0; b < nb; ++b) {
      const int cur = b & 1;
      const int nxt = cur ^ 1;
      fitq_sp::FitqSp8Raw<FTYPE> r_nxt;
      if (b + 1 < nb) {
        if (rg_valid) {
          fitq_sp::fitq_sp8_load<FTYPE, false>(rg_base, b + 1, lane, r_nxt);
        }
        stage_x(b + 1, nxt);
        vx::gpu::cp_async_commit();
      }

      int32_t id[2][4][4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          id[rn][rm][0] = 0; id[rn][rm][1] = 0; id[rn][rm][2] = 0; id[rn][rm][3] = 0;
        }
      }

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t a0[4], a1[4];
        const int ac = (2 * s32 + a_hi_k) ^ a_row_sw;
        vx::gpu::ldmatrix_m8n8_x4_b16(a0, &sm.q[ar0][ac]);
        vx::gpu::ldmatrix_m8n8_x4_b16(a1, &sm.q[ar1][ac]);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t bm[4];
          const int bt = tok_w0 + rp * 16 + b_lane_tok;
          const int bc = (2 * s32 + b_hi_k) ^ (bt & 7);
          vx::gpu::ldmatrix_m8n8_x4_b16(bm, reinterpret_cast<const uint4*>(sm.x_qs[cur][bt]) + bc);
          const int rm0 = rp * 2;
          const int rm1 = rm0 + 1;
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm0][0], id[0][rm0][1], id[0][rm0][2], id[0][rm0][3],
                                          a0[0], a0[1], a0[2], a0[3],
                                          static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm0][0], id[1][rm0][1], id[1][rm0][2], id[1][rm0][3],
                                          a1[0], a1[1], a1[2], a1[3],
                                          static_cast<int32_t>(bm[0]), static_cast<int32_t>(bm[1]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[0][rm1][0], id[0][rm1][1], id[0][rm1][2], id[0][rm1][3],
                                          a0[0], a0[1], a0[2], a0[3],
                                          static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[1][rm1][0], id[1][rm1][1], id[1][rm1][2], id[1][rm1][3],
                                          a1[0], a1[1], a1[2], a1[3],
                                          static_cast<int32_t>(bm[2]), static_cast<int32_t>(bm[3]));
        }
      }

      const float sc0l = sm.w_sc[row_w0 + g_id];
      const float sc0h = sm.w_sc[row_w0 + g_id + 8];
      const float sc1l = sm.w_sc[row_w0 + 16 + g_id];
      const float sc1h = sm.w_sc[row_w0 + 16 + g_id + 8];
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        const int c0 = tok_w0 + 8 * rm + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float b0 = (-Tr::kCentre * sm.x_sum[cur][c0]) * as0;
        const float as1 = sm.x_sc[cur][c1];
        const float b1 = (-Tr::kCentre * sm.x_sum[cur][c1]) * as1;
        acc[0][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][0]), as0, b0), sc0l, acc[0][rm][0]);
        acc[0][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][1]), as1, b1), sc0l, acc[0][rm][1]);
        acc[0][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][2]), as0, b0), sc0h, acc[0][rm][2]);
        acc[0][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[0][rm][3]), as1, b1), sc0h, acc[0][rm][3]);
        acc[1][rm][0] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][0]), as0, b0), sc1l, acc[1][rm][0]);
        acc[1][rm][1] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][1]), as1, b1), sc1l, acc[1][rm][1]);
        acc[1][rm][2] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][2]), as0, b0), sc1h, acc[1][rm][2]);
        acc[1][rm][3] = __fmaf_rn(__fmaf_rn(static_cast<float>(id[1][rm][3]), as1, b1), sc1h, acc[1][rm][3]);
      }

      if (b + 1 < nb) {
        float sc_lo_n = 0.0f, sc_hi_n = 0.0f;
        uint32_t q_lo_n[4] = {0u, 0u, 0u, 0u};
        uint32_t q_hi_n[4] = {0u, 0u, 0u, 0u};
        if (rg_valid) {
          fitq_sp::fitq_sp8_decode<FTYPE>(r_nxt, lane, sc_lo_n, sc_hi_n, q_lo_n, q_hi_n);
        }
        __syncthreads();
        const int r_lo = warp * 8 + bi;
        const int r_hi = r_lo + 4;
        if (rg_valid) {
          sm.q[r_lo][sub ^ (r_lo & 7)] = make_uint4(q_lo_n[0], q_lo_n[1], q_lo_n[2], q_lo_n[3]);
          sm.q[r_hi][sub ^ (r_hi & 7)] = make_uint4(q_hi_n[0], q_hi_n[1], q_hi_n[2], q_hi_n[3]);
          if (sub == 0) {
            sm.w_sc[r_lo] = sc_lo_n;
            sm.w_sc[r_hi] = sc_hi_n;
          }
        } else if (sub == 0) {
          sm.w_sc[r_lo] = 0.0f;
          sm.w_sc[r_hi] = 0.0f;
        }
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
    const int out_r0 = row_cta + row_w0 + rn * 16 + g_id;
    const int out_r1 = out_r0 + 8;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok0 = m_cta + tok_w0 + 8 * rm + 2 * t_id;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok0, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][0]) : acc[rn][rm][0];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok0, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][2]) : acc[rn][rm][2];
        }
      }
      if (tok1 < M) {
        if (out_r0 < N) {
          float* p = out_segs.ptr(tok1, out_r0);
          *p = accumulate ? (*p + acc[rn][rm][1]) : acc[rn][rm][1];
        }
        if (out_r1 < N) {
          float* p = out_segs.ptr(tok1, out_r1);
          *p = accumulate ? (*p + acc[rn][rm][3]) : acc[rn][rm][3];
        }
      }
    }
  }
}

// ---- Tier 2-SP8: Native Coalesced `FITQ-SP8` 8-Row/Warp Zero-Weight-SMEM `dp4a.u32.s32` GEMV (`M = 1..8`, `N % 8 == 0`) ----
template <int FTYPE, int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M == 1) ? 6 : 4) k_fitq_sp8_dp4a_gemv_sm86(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr size_t kTileBytes = static_cast<size_t>(8 * BB);
  static constexpr int kDepth = (FTYPE == vx::quant::fitq::kFITQ_T5) ? 2 : 3;

  __shared__ FitqAct128 sm_x[(MAX_M > 1) ? MAX_M : 1][4];
  __shared__ int sm_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3
  const int sub = lane & 7;   // 0..7

  const int tile = static_cast<int>(blockIdx.x);
  const int rg = tile * 4 + warp;
  const int row0 = rg * 8;
  const bool warp_valid = (row0 < N);
  const int nb = K >> 7;
  const int s = static_cast<int>(blockIdx.y);
  const int b_start = (s * nb) / S;
  const int b_end = ((s + 1) * nb) / S;

  const int max_rg = max(0, (N >> 3) - 1);
  const uint8_t* rg_base = weight_sp + static_cast<size_t>(min(rg, max_rg)) * nb * kTileBytes;

  if constexpr (MAX_M == 1) {
    float acc_lo = 0.0f, acc_hi = 0.0f;
    if (warp_valid && b_start < b_end) {
      fitq_sp::FitqSp8Raw<FTYPE> rb[kDepth];
#pragma unroll
      for (int k = 0; k < kDepth; ++k) {
        if (b_start + k < b_end) fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b_start + k, lane, rb[k]);
      }
      auto consume1 = [&](int b, const fitq_sp::FitqSp8Raw<FTYPE>& raw) {
        float sc_lo = 0.0f, sc_hi = 0.0f;
        uint32_t q_lo[4], q_hi[4];
        fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(xq[b].qs) + sub);
        int32_t ilo = dp4a_u8s8(q_lo[0], xq4.x, 0);
        ilo = dp4a_u8s8(q_lo[1], xq4.y, ilo);
        ilo = dp4a_u8s8(q_lo[2], xq4.z, ilo);
        ilo = dp4a_u8s8(q_lo[3], xq4.w, ilo);
        int32_t ihi = dp4a_u8s8(q_hi[0], xq4.x, 0);
        ihi = dp4a_u8s8(q_hi[1], xq4.y, ihi);
        ihi = dp4a_u8s8(q_hi[2], xq4.z, ihi);
        ihi = dp4a_u8s8(q_hi[3], xq4.w, ihi);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 4);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 4);
        if (sub == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b].scale));
          acc_lo += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ilo)) * (sc_lo * ss.x);
          acc_hi += __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ihi)) * (sc_hi * ss.x);
        }
      };
      for (int b0 = b_start; b0 < b_end; b0 += kDepth) {
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
          const int b = b0 + k;
          if (b < b_end) {
            consume1(b, rb[k]);
            if (b + kDepth < b_end) {
              fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b + kDepth, lane, rb[k]);
            }
          }
        }
      }
    }
    if (S <= 1) {
      if (warp_valid && sub == 0) {
        if (row0 + bi < N) {
          float* dst = out_segs.ptr(0, row0 + bi);
          *dst = accumulate ? (*dst + acc_lo) : acc_lo;
        }
        if (row0 + 4 + bi < N) {
          float* dst = out_segs.ptr(0, row0 + 4 + bi);
          *dst = accumulate ? (*dst + acc_hi) : acc_hi;
        }
      }
      return;
    }
    if (warp_valid && sub == 0) {
      if (row0 + bi < N) split_ws[static_cast<size_t>(s) * N + (row0 + bi)] = acc_lo;
      if (row0 + 4 + bi < N) split_ws[static_cast<size_t>(s) * N + (row0 + 4 + bi)] = acc_hi;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      if (tid < tile_rows) {
        const int g_row = tile * 32 + tid;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) sum += ld_cg_f32(split_ws + static_cast<size_t>(ks) * N + g_row);
        float* dst = out_segs.ptr(0, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  } else {
    float acc_lo[MAX_M], acc_hi[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) { acc_lo[t] = 0.0f; acc_hi[t] = 0.0f; }

    for (int b0 = b_start; b0 < b_end; b0 += 4) {
      const int rem = min(4, b_end - b0);
      const int n_u4 = M * rem * 9;
      for (int idx = tid; idx < n_u4; idx += 128) {
        const int s_idx = idx / 9;
        const int u4_off = idx - s_idx * 9;
        const int t = s_idx / rem;
        const int bj = s_idx - t * rem;
        reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
            __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
      }
      __syncthreads();

      if (warp_valid) {
        for (int bj = 0; bj < rem; ++bj) {
          fitq_sp::FitqSp8Raw<FTYPE> raw;
          fitq_sp::fitq_sp8_load<FTYPE, true>(rg_base, b0 + bj, lane, raw);
          float sc_lo = 0.0f, sc_hi = 0.0f;
          uint32_t q_lo[4], q_hi[4];
          fitq_sp::fitq_sp8_decode<FTYPE>(raw, lane, sc_lo, sc_hi, q_lo, q_hi);
#pragma unroll
          for (int t = 0; t < MAX_M; ++t) {
            if (t < M) {
              const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bj].qs)[sub];
              int32_t ilo = dp4a_u8s8(q_lo[0], xq4.x, 0);
              ilo = dp4a_u8s8(q_lo[1], xq4.y, ilo);
              ilo = dp4a_u8s8(q_lo[2], xq4.z, ilo);
              ilo = dp4a_u8s8(q_lo[3], xq4.w, ilo);
              int32_t ihi = dp4a_u8s8(q_hi[0], xq4.x, 0);
              ihi = dp4a_u8s8(q_hi[1], xq4.y, ihi);
              ihi = dp4a_u8s8(q_hi[2], xq4.z, ihi);
              ihi = dp4a_u8s8(q_hi[3], xq4.w, ihi);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
              ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 4);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
              ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 4);
              if (sub == 0) {
                const float x_sc = sm_x[t][bj].scale;
                const float x_sm = sm_x[t][bj].sum_a;
                acc_lo[t] += __fmaf_rn(-Tr::kCentre, x_sm, static_cast<float>(ilo)) * (sc_lo * x_sc);
                acc_hi[t] += __fmaf_rn(-Tr::kCentre, x_sm, static_cast<float>(ihi)) * (sc_hi * x_sc);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    if (S <= 1) {
      if (warp_valid && sub == 0) {
#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
          if (t < M) {
            if (row0 + bi < N) {
              float* dst = out_segs.ptr(t, row0 + bi);
              *dst = accumulate ? (*dst + acc_lo[t]) : acc_lo[t];
            }
            if (row0 + 4 + bi < N) {
              float* dst = out_segs.ptr(t, row0 + 4 + bi);
              *dst = accumulate ? (*dst + acc_hi[t]) : acc_hi[t];
            }
          }
        }
      }
      return;
    }

    if (warp_valid && sub == 0) {
#pragma unroll
      for (int t = 0; t < MAX_M; ++t) {
        if (t < M) {
          if (row0 + bi < N) split_ws[(static_cast<size_t>(s) * MAX_M + t) * N + (row0 + bi)] = acc_lo[t];
          if (row0 + 4 + bi < N) split_ws[(static_cast<size_t>(s) * MAX_M + t) * N + (row0 + 4 + bi)] = acc_hi[t];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 32 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          sum += ld_cg_f32(split_ws + (static_cast<size_t>(ks) * MAX_M + t) * N + g_row);
        }
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

// ---- Tier 1b: Ampere sm_86 / sm_80 INT8 IMMA Tensor Core Direct FITQ-128 GEMM (`mma.m16n8k32.u8.s8`) ----
template <int FTYPE, int MTILE>
struct alignas(16) ImmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][4][16][W_STRIDE];
  uint32_t q[4][128];
  int32_t x_qs[2][MTILE][32];
  float x_sc[2][MTILE];
  float x_sum[2][MTILE];
  uint8_t lead[2][4][16];
};

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 64) ? 2 : 1) k_fitq_imma_gemm_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kMTiles8 = MTILE / 8;
  extern __shared__ __align__(16) uint8_t raw_smem[];
  auto& sm = *reinterpret_cast<ImmaDenseSmem<FTYPE, MTILE>*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int row_cta = static_cast<int>(blockIdx.x) * 64;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
    if (is_sp) {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int g_row = row_base + r_loc;
        if (wi == 0) sm.lead[buf][warp][r_loc] = 2u;  // odd = true, offset = 0 words
        for (int ws = wi; ws < ImmaDenseSmem<FTYPE, MTILE>::W_STRIDE; ws += 16) {
          sm.w[buf][warp][r_loc][ws] =
              (g_row < N) ? fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, g_row, blk, ws) : 0u;
        }
      }
    } else {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const int g_row = row_base + r_loc;
        const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
      }
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 8; idx += 128) {
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float acc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      int32_t id[kMTiles8][4];
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
      }

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        reinterpret_cast<uint4*>(sm.q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
        __syncwarp();
        const uint32_t a0 = sm.q[warp][lane];
        const uint32_t a1 = sm.q[warp][32 + lane];
        const uint32_t a2 = sm.q[warp][64 + lane];
        const uint32_t a3 = sm.q[warp][96 + lane];
        __syncwarp();
        const int k0 = 8 * s32 + t_id;
        const int k1 = k0 + 4;
        const int sw_k = (g_id & 7) << 2;
        const int k0_sw = k0 ^ sw_k;
        const int k1_sw = k1 ^ sw_k;
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int col_g = 8 * mt + g_id;
          const int32_t b0 = sm.x_qs[cur][col_g][k0_sw];
          const int32_t b1 = sm.x_qs[cur][col_g][k1_sw];
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt][0], id[mt][1], id[mt][2], id[mt][3], a0, a1, a2, a3, b0, b1);
        }
      }

      const uint8_t ld_lo = sm.lead[cur][warp][g_id];
      const uint8_t ld_hi = sm.lead[cur][warp][g_id + 8];
      const float sc_lo = smem_fitq_d(sm.w[cur][warp][g_id] + (ld_lo >> 2), (ld_lo & 2u) != 0);
      const float sc_hi = smem_fitq_d(sm.w[cur][warp][g_id + 8] + (ld_hi >> 2), (ld_hi & 2u) != 0);
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        const int c0 = 8 * mt + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float am0 = sm.x_sum[cur][c0];
        const float as1 = sm.x_sc[cur][c1];
        const float am1 = sm.x_sum[cur][c1];
        acc[mt][0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][0])) * (sc_lo * as0);
        acc[mt][1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][1])) * (sc_lo * as1);
        acc[mt][2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][2])) * (sc_hi * as0);
        acc[mt][3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][3])) * (sc_hi * as1);
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const int out_r0 = row_base + g_id;
  const int out_r1 = row_base + g_id + 8;
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    const int tok0 = m_cta + 8 * mt + 2 * t_id;
    const int tok1 = tok0 + 1;
    if (tok0 < M) {
      if (out_r0 < N) {
        float* p = out_segs.ptr(tok0, out_r0);
        *p = accumulate ? (*p + acc[mt][0]) : acc[mt][0];
      }
      if (out_r1 < N) {
        float* p = out_segs.ptr(tok0, out_r1);
        *p = accumulate ? (*p + acc[mt][2]) : acc[mt][2];
      }
    }
    if (tok1 < M) {
      if (out_r0 < N) {
        float* p = out_segs.ptr(tok1, out_r0);
        *p = accumulate ? (*p + acc[mt][1]) : acc[mt][1];
      }
      if (out_r1 < N) {
        float* p = out_segs.ptr(tok1, out_r1);
        *p = accumulate ? (*p + acc[mt][3]) : acc[mt][3];
      }
    }
  }
}

// ---- Tier 2: High-Bandwidth 4-Block Multi-Row M=1..16 `dp4a.u32.s32` FITQ-128 GEMV (supports `FITQ-SP` Zero-SMEM!) ----
template <int FTYPE, int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M == 1) ? 4 : 3) k_fitq_dp4a_gemv_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kWordsPerSpBlk = (BB + 2) / 4;  // `odd = true` (`lead = 2`) exact u32 words per block (`BB` is always 2 mod 4!)
  static constexpr int kSmWordsPerWarp = BB + 8;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];
  __shared__ FitqAct128 sm_x[(MAX_M > 1) ? MAX_M : 1][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = (row < N);

  const int nb = K >> 7;
  const uint8_t* w_row = valid ? (weight + static_cast<size_t>(row) * rb) : weight;

  auto stage_sp4_warp = [&](int b0, int rem) {
    const int tot_w = rem * kWordsPerSpBlk;
    for (int idx = lane; idx < tot_w; idx += 32) {
      const int bj = idx / kWordsPerSpBlk;
      const int wi = idx - bj * kWordsPerSpBlk;
      sm_w[warp][idx] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b0 + bj, wi);
    }
    if (tot_w < kSmWordsPerWarp && lane == 0) sm_w[warp][tot_w] = 0u;
  };

  if constexpr (MAX_M == 1) {
    if (!valid) return;
    float acc0 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      int lead = 2;
      if (is_sp) {
        stage_sp4_warp(b0, rem);
      } else {
        lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      }
      __syncwarp();

      int32_t isum = 0;
      float d_val = 0.0f;
      if (bi < rem) {
        const uint32_t* w_dec = is_sp ? (sm_w[warp] + bi * kWordsPerSpBlk) : (sm_w[warp] + ((lead + bi * BB) >> 2));
        const bool odd = is_sp ? true : (((lead + bi * BB) & 2) != 0);
        d_val = smem_fitq_d(w_dec, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        const FitqAct128* ax = xq + (b0 + bi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
      }
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b0 + bi].scale));
        v = __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(isum)) * (d_val * ss.x);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc0 += v;
      __syncwarp();
    }
    if (lane == 0) {
      float* dst = out_segs.ptr(0, row);
      *dst = accumulate ? (*dst + acc0) : acc0;
    }
  } else {
    float acc[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      const int n_u4 = M * rem * 9;
      if (rem == 4) {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx >> 2;
          const int bj = s_idx & 3;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      } else {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx / rem;
          const int bj = s_idx - t * rem;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      }
      __syncthreads();

      if (valid) {
        float d_val = 0.0f;
        uint32_t q[4] = {0u, 0u, 0u, 0u};
        int lead = 2;
        if (is_sp) {
          stage_sp4_warp(b0, rem);
        } else {
          lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
        }
        __syncwarp();
        if (bi < rem) {
          const uint32_t* w_dec = is_sp ? (sm_w[warp] + bi * kWordsPerSpBlk) : (sm_w[warp] + ((lead + bi * BB) >> 2));
          const bool odd = is_sp ? true : (((lead + bi * BB) & 2) != 0);
          d_val = smem_fitq_d(w_dec, odd);
          decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        }

#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
          if (t < M) {
            int32_t isum = 0;
            if (bi < rem) {
              const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[t] += v;
          }
        }
      }
      __syncthreads();
    }

    if (valid && lane == 0) {
#pragma unroll
      for (int t = 0; t < MAX_M; ++t) {
        if (t < M) {
          float* dst = out_segs.ptr(t, row);
          *dst = accumulate ? (*dst + acc[t]) : acc[t];
        }
      }
    }
  }
}

// ---- Tier 3: Exact FP32 Rotated FITQ-128 GEMV (supports both FITQ-SP8 and row-major) ----
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_fitq_exact_fp32_gemv(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x_rot, const float* __restrict__ x_sum, int M,
    OutSeg4 out_segs, bool accumulate, bool is_sp) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  (void)x_sum;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int nb = K >> 7;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      float d = 0.0f;
      uint32_t w[Tr::kW128];
      if (is_sp) {
        d = vx::quant::fitq::f16_to_f32(
            static_cast<uint16_t>(fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b, 0) >> 16));
#pragma unroll
        for (int i = 0; i < Tr::kW128; ++i) {
          w[i] = fitq_sp::fitq_sp_fetch_odd_word<FTYPE>(weight, N, nb, row, b, i + 1);
        }
      } else {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * Tr::kBlockBytes;
        d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
#pragma unroll
        for (int i = 0; i < Tr::kW128; ++i) w[i] = vx::quant::fitq::rd_u32_le(blk + 2 + 4 * i);
      }
      const uint32_t q = Tr::decode_step(w, lane);
      const float q0 = static_cast<float>(q & 0xFFu) - Tr::kCentre;
      const float q1 = static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre;
      const float q2 = static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre;
      const float q3 = static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre;

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_rot + (static_cast<size_t>(m0 + r) * nb + b) * 128) + lane);
          float p = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) p += __shfl_xor_sync(0xFFFFFFFFu, p, mask);
          if (lane == 0) acc[r] += d * p;
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

// ---- Generic Non-FITQ GPU Helpers & Kernels (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS) ----
__device__ __forceinline__ int8_t iq4nl_val_dev(uint32_t idx) {
  static constexpr int8_t kIq4Nl[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  return kIq4Nl[idx & 15u];
}

__device__ __forceinline__ void scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
  if (j < 4) {
    d_out = static_cast<uint8_t>(q[j] & 63u);
    m_out = static_cast<uint8_t>(q[j + 4] & 63u);
  } else {
    d_out = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

__device__ __forceinline__ int unpack_q3k_sc_dev(const uint8_t* sc, int is) {
  if (is < 4) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 8] >> 0) & 3u) << 4));
  if (is < 8) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 4] >> 2) & 3u) << 4));
  if (is < 12) return static_cast<int>((sc[is - 8] >> 4) | (((sc[is + 0] >> 4) & 3u) << 4));
  return static_cast<int>((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4));
}

__host__ __device__ __forceinline__ constexpr size_t ggml_blk32_bytes(uint32_t type) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q4_0): return 18u;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1): return 20u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0): return 22u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1): return 24u;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0): return 34u;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): return 18u;
    default: return 0u;
  }
}

__host__ __device__ __forceinline__ constexpr size_t ggml_blk256_bytes(uint32_t type) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q2_K): return 84u;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K): return 110u;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K): return 144u;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K): return 176u;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K): return 210u;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): return 136u;
    default: return 0u;
  }
}

__device__ __forceinline__ float decode_ggml_blk32_lane(uint32_t type, const uint8_t* blk, int lane) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q8_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
      return static_cast<float>(q) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint8_t byte = blk[2 + (lane & 15)];
      const int q = static_cast<int>((lane < 16) ? (byte & 0x0Fu) : (byte >> 4)) - 8;
      return static_cast<float>(q) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_1): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float m = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t byte = blk[4 + (lane & 15)];
      const uint32_t q = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      return static_cast<float>(q) * d + m;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_0): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint32_t qh = vx::quant::fitq::rd_u32_le(blk + 2);
      const uint8_t byte = blk[6 + (lane & 15)];
      const uint32_t lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      const uint32_t hi = ((qh >> lane) & 1u) << 4;
      return static_cast<float>(static_cast<int>(lo | hi) - 16) * d;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_1): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float m = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint32_t qh = vx::quant::fitq::rd_u32_le(blk + 4);
      const uint8_t byte = blk[8 + (lane & 15)];
      const uint32_t lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      const uint32_t hi = ((qh >> lane) & 1u) << 4;
      return static_cast<float>(lo | hi) * d + m;
    }
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint8_t byte = blk[2 + (lane & 15)];
      const uint32_t idx = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
      return d * static_cast<float>(iq4nl_val_dev(idx));
    }
    default:
      return 0.0f;
  }
}

// Decodes all 8 elements `e = sub * 32 + lane` (`sub = 0..7`) of a 256-element K-quant / IQ4_XS super-block.
__device__ __forceinline__ void decode_ggml_blk256_lane(uint32_t type, const uint8_t* blk, int lane, float (&w)[8]) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::Q2_K): {
      const uint8_t* sc = blk;
      const uint8_t* qs = blk + 16;
      const float dall = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 80));
      const float dmin = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 82));
      const uint8_t q0 = qs[lane];
      const uint8_t q1 = qs[32 + lane];
      const int lhi = lane >> 4;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        const uint8_t qb = (sub < 4) ? q0 : q1;
        const uint32_t qv = (qb >> (2 * (sub & 3))) & 3u;
        const uint8_t s = sc[(sub << 1) + lhi];
        w[sub] = dall * static_cast<float>(s & 0x0Fu) * static_cast<float>(qv) -
                 dmin * static_cast<float>(s >> 4);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q3_K): {
      const uint8_t* hm = blk;
      const uint8_t* qs = blk + 32;
      const uint8_t* sc = blk + 96;
      const float dall = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 108));
      const uint8_t hmb = hm[lane];
      const uint8_t q0 = qs[lane];
      const uint8_t q1 = qs[32 + lane];
      const int lhi = lane >> 4;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        const uint8_t qb = (sub < 4) ? q0 : q1;
        const int qv = static_cast<int>((qb >> (2 * (sub & 3))) & 3u) - ((hmb & (1u << sub)) ? 0 : 4);
        const int is = (sub << 1) + lhi;
        const float dl = dall * static_cast<float>(unpack_q3k_sc_dev(sc, is) - 32);
        w[sub] = dl * static_cast<float>(qv);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q4_K): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float mn = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t* sc = blk + 4;
      const uint8_t* qs = blk + 16;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        scale_min_k4_dev(2 * ch + 0, sc, s0, m0);
        scale_min_k4_dev(2 * ch + 1, sc, s1, m1);
        const uint8_t qb = qs[ch * 32 + lane];
        w[2 * ch + 0] = (d * static_cast<float>(s0)) * static_cast<float>(qb & 0x0Fu) - mn * static_cast<float>(m0);
        w[2 * ch + 1] = (d * static_cast<float>(s1)) * static_cast<float>(qb >> 4) - mn * static_cast<float>(m1);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q5_K): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const float mn = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 2));
      const uint8_t* sc = blk + 4;
      const uint8_t qhb = blk[16 + lane];
      const uint8_t* ql = blk + 48;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        scale_min_k4_dev(2 * ch + 0, sc, s0, m0);
        scale_min_k4_dev(2 * ch + 1, sc, s1, m1);
        const uint8_t qb = ql[ch * 32 + lane];
        const int q0 = static_cast<int>(qb & 0x0Fu) + ((qhb & (1u << (2 * ch + 0))) ? 16 : 0);
        const int q1 = static_cast<int>(qb >> 4) + ((qhb & (1u << (2 * ch + 1))) ? 16 : 0);
        w[2 * ch + 0] = (d * static_cast<float>(s0)) * static_cast<float>(q0) - mn * static_cast<float>(m0);
        w[2 * ch + 1] = (d * static_cast<float>(s1)) * static_cast<float>(q1) - mn * static_cast<float>(m1);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::Q6_K): {
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk + 208));
      const int is = lane >> 4;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint8_t ql0 = ql[half * 64 + lane];
        const uint8_t ql1 = ql[half * 64 + 32 + lane];
        const uint8_t qhb = qh[half * 32 + lane];
        const int8_t* sch = sc + half * 8;
        const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;
        w[half * 4 + 0] = d * static_cast<float>(sch[is + 0]) * static_cast<float>(q1);
        w[half * 4 + 1] = d * static_cast<float>(sch[is + 2]) * static_cast<float>(q2);
        w[half * 4 + 2] = d * static_cast<float>(sch[is + 4]) * static_cast<float>(q3);
        w[half * 4 + 3] = d * static_cast<float>(sch[is + 6]) * static_cast<float>(q4);
      }
      return;
    }
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): {
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      const uint16_t sh = vx::quant::fitq::rd_u16_le(blk + 2);
      const uint8_t* sl = blk + 4;
      const uint8_t* qs = blk + 8;
      const int j = lane & 15;
      const bool hi = (lane >= 16);
#pragma unroll
      for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t qb = qs[ib * 16 + j];
        const uint32_t idx = hi ? (qb >> 4) : (qb & 0x0Fu);
        w[ib] = dl * static_cast<float>(iq4nl_val_dev(idx));
      }
      return;
    }
    default:
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] = 0.0f;
      return;
  }
}

__device__ __forceinline__ __half clamp_f32_to_f16_dev(float v) {
  const float c = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
  return __float2half_rn(c);
}

static __global__ void __launch_bounds__(256, 4) k_cast_f32_to_f16(
    const float* __restrict__ x, int ldx, int M, int K, __half* __restrict__ dst) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(K);
    const size_t k = idx - m * static_cast<size_t>(K);
    dst[idx] = clamp_f32_to_f16_dev(x[m * static_cast<size_t>(ldx) + k]);
  }
}

template <uint32_t GTYPE>
static __global__ void __launch_bounds__(256, 4) k_dequant_generic_strip_f16(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    __half* __restrict__ dst_f16) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr size_t bb32 = ggml_blk32_bytes(GTYPE);
  constexpr size_t bb256 = ggml_blk256_bytes(GTYPE);

  if constexpr (bb256 > 0u) {
    const int nb = K >> 8;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb256;
      float w8[8];
      decode_ggml_blk256_lane(GTYPE, blk, lane, w8);
      __half* out = dst_f16 + static_cast<size_t>(r) * K + b * 256 + lane;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        out[sub * 32] = clamp_f32_to_f16_dev(w8[sub]);
      }
    }
  } else if constexpr (bb32 > 0u) {
    const int nb = K >> 5;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb32;
      const float wf = decode_ggml_blk32_lane(GTYPE, blk, lane);
      dst_f16[static_cast<size_t>(r) * K + b * 32 + lane] = clamp_f32_to_f16_dev(wf);
    }
  } else {
    const int nb = (K + 127) >> 7;
    const int total = n_rows * nb;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total; idx += static_cast<int>(gridDim.x) * 8) {
      const int r = idx / nb;
      const int b = idx - r * nb;
      const uint8_t* w_row = weight + static_cast<size_t>(r) * rb;
      __half* out = dst_f16 + static_cast<size_t>(r) * K;
      if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
        const __half* wh = reinterpret_cast<const __half*>(w_row);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int k = b * 128 + s * 32 + lane;
          if (k < K) out[k] = __ldg(wh + k);
        }
      } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_row);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int k = b * 128 + s * 32 + lane;
          if (k < K) {
            const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb + k)) << 16);
            out[k] = clamp_f32_to_f16_dev(wf);
          }
        }
      }
    }
  }
}

template <uint32_t GTYPE>
static __global__ void __launch_bounds__(256, 4) k_generic_typed_gemv(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    OutSeg4 out_segs, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  constexpr size_t bb32 = ggml_blk32_bytes(GTYPE);
  constexpr size_t bb256 = ggml_blk256_bytes(GTYPE);

  if (M == 1) {
    float acc0 = 0.0f;
    if constexpr (bb256 > 0u) {
      const int nb = K >> 8;
      for (int b = 0; b < nb; ++b) {
        float w8[8];
        decode_ggml_blk256_lane(GTYPE, w_row + static_cast<size_t>(b) * bb256, lane, w8);
        const int base = b * 256 + lane;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
          acc0 = __fmaf_rn(w8[sub], __ldg(x + base + sub * 32), acc0);
        }
      }
    } else if constexpr (bb32 > 0u) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const float wf = decode_ggml_blk32_lane(GTYPE, w_row + static_cast<size_t>(b) * bb32, lane);
        acc0 = __fmaf_rn(wf, __ldg(x + b * 32 + lane), acc0);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F32)) {
      const float* wf_row = reinterpret_cast<const float*>(w_row);
      for (int k = lane; k < K; k += 32) acc0 = __fmaf_rn(__ldg(wf_row + k), __ldg(x + k), acc0);
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const __half* wh_row = reinterpret_cast<const __half*>(w_row);
      for (int k = lane; k < K; k += 32) acc0 = __fmaf_rn(__half2float(__ldg(wh_row + k)), __ldg(x + k), acc0);
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const uint16_t* wb_row = reinterpret_cast<const uint16_t*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb_row + k)) << 16);
        acc0 = __fmaf_rn(wf, __ldg(x + k), acc0);
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, mask);
    if (lane == 0) {
      float* dst = out_segs.ptr(0, row);
      *dst = accumulate ? (*dst + acc0) : acc0;
    }
    return;
  }

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int rem_m = min(4, M - m0);
    const float* x0 = x + static_cast<size_t>(m0 + 0) * ldx;
    const float* x1 = (rem_m > 1) ? (x + static_cast<size_t>(m0 + 1) * ldx) : x0;
    const float* x2 = (rem_m > 2) ? (x + static_cast<size_t>(m0 + 2) * ldx) : x0;
    const float* x3 = (rem_m > 3) ? (x + static_cast<size_t>(m0 + 3) * ldx) : x0;

    if constexpr (bb256 > 0u) {
      const int nb = K >> 8;
      for (int b = 0; b < nb; ++b) {
        float w8[8];
        decode_ggml_blk256_lane(GTYPE, w_row + static_cast<size_t>(b) * bb256, lane, w8);
        const int base = b * 256 + lane;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
          const float wf = w8[sub];
          const int col = base + sub * 32;
          acc[0] = __fmaf_rn(wf, __ldg(x0 + col), acc[0]);
          if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + col), acc[1]);
          if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + col), acc[2]);
          if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + col), acc[3]);
        }
      }
    } else if constexpr (bb32 > 0u) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const float wf = decode_ggml_blk32_lane(GTYPE, w_row + static_cast<size_t>(b) * bb32, lane);
        const int col = b * 32 + lane;
        acc[0] = __fmaf_rn(wf, __ldg(x0 + col), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + col), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + col), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + col), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F32)) {
      const float* wf_row = reinterpret_cast<const float*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __ldg(wf_row + k);
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const __half* wh_row = reinterpret_cast<const __half*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __half2float(__ldg(wh_row + k));
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    } else if constexpr (GTYPE == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const uint16_t* wb_row = reinterpret_cast<const uint16_t*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(__ldg(wb_row + k)) << 16);
        acc[0] = __fmaf_rn(wf, __ldg(x0 + k), acc[0]);
        if (rem_m > 1) acc[1] = __fmaf_rn(wf, __ldg(x1 + k), acc[1]);
        if (rem_m > 2) acc[2] = __fmaf_rn(wf, __ldg(x2 + k), acc[2]);
        if (rem_m > 3) acc[3] = __fmaf_rn(wf, __ldg(x3 + k), acc[3]);
      }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rem_m) {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], mask);
        }
        if (lane == 0) {
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

inline void launch_dequant_generic_strip_f16(cudaStream_t stream, uint32_t type, int up_grid,
                                             const uint8_t* d_w, size_t rb, int n_rows, int K, __half* dst) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::F16):    k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::F16)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::BF16):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::BF16)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_1)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_1)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q8_0)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q2_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q2_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q3_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q4_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q5_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K):   k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::Q6_K)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::IQ4_NL)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): k_dequant_generic_strip_f16<static_cast<uint32_t>(vx::GgmlType::IQ4_XS)><<<up_grid, 256, 0, stream>>>(d_w, rb, n_rows, K, dst); break;
    default: break;
  }
}

inline void launch_generic_typed_gemv(cudaStream_t stream, uint32_t type,
                                      const uint8_t* d_w, size_t rb, int N, int K,
                                      const float* d_x, int ldx, int M,
                                      const OutSeg4& out_segs, bool accumulate) {
  if (N <= 0 || M <= 0) return;
  const int grid = (N + 7) / 8;
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::F32):    k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::F32)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::F16):    k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::F16)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::BF16):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::BF16)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_1):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_1)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_1):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_1)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q8_0):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q8_0)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q2_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q2_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q3_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q3_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q4_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q4_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q5_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q5_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::Q6_K):   k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::Q6_K)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_NL): k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::IQ4_NL)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    case static_cast<uint32_t>(vx::GgmlType::IQ4_XS): k_generic_typed_gemv<static_cast<uint32_t>(vx::GgmlType::IQ4_XS)><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate); break;
    default: break;
  }
}

// ---- Host Architecture Query & Launch Wrappers ----
inline int current_device_cc_major() {
  static int cached[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    if (cached[dev] == 0) {
      int maj = 7;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
      cached[dev] = maj;
    }
    return cached[dev];
  }
  int maj = 7;
  (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  return maj;
}

inline bool device_prefers_wmma_fp16() {
  return current_device_cc_major() == 7;  // Volta sm_70 (Tesla V100) & Turing sm_75 (Tesla T4)
}

inline void launch_quantize_fitq_act(cudaStream_t stream, const float* d_x, int ldx, int M, int K,
                                     FitqAct128* d_xq,
                                     float* d_x_rot = nullptr,
                                     float* d_x_sum = nullptr,
                                     __half* d_x_rot_f16 = nullptr,
                                     bool vtq_r64 = false) {
  const int total_blks = M * (K / 128);
  const int grid = std::min(1024, (total_blks + 7) / 8);
  if (grid > 0) {
    k_quantize_fitq_act128<<<grid, 256, 0, stream>>>(d_x, ldx, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64);
  }
}

inline void launch_rmsnorm_and_fitq_act(cudaStream_t stream,
                                        const float* d_x, int ldx,
                                        const float* d_w, int D, int M,
                                        float eps, bool add_unit_offset,
                                        float* d_y_opt, int ldy,
                                        float* d_y_mapped_opt, int ldm,
                                        FitqAct128* d_xq,
                                        float* d_x_rot,
                                        float* d_x_sum,
                                        __half* d_x_rot_f16,
                                        bool vtq_r64 = false,
                                        FitqAct128* d_xq_mapped_opt = nullptr,
                                        uint32_t* d_done_cnt = nullptr,
                                        volatile uint32_t* d_ready_flag_mapped = nullptr,
                                        uint32_t ready_tag = 0) {
  if (M <= 0 || D <= 0) return;
  k_rmsnorm_and_rot128<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      d_x, ldx, d_w, D, eps, add_unit_offset, d_y_opt, ldy, d_y_mapped_opt, ldm,
      d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64,
      d_xq_mapped_opt, d_done_cnt, d_ready_flag_mapped, ready_tag);
}

inline void launch_glu_and_fitq_act(cudaStream_t stream,
                                    const float* d_gate, const float* d_up,
                                    int M, int n_slice, bool is_geglu,
                                    float* d_h_opt,
                                    FitqAct128* d_xq,
                                    float* d_x_rot,
                                    float* d_x_sum,
                                    __half* d_x_rot_f16,
                                    bool vtq_r64 = false) {
  const int total_blks = M * (n_slice / 128);
  const int grid = std::min(1024, (total_blks + 7) / 8);
  if (grid > 0) {
    k_glu_activate_and_rot128<<<grid, 256, 0, stream>>>(
        d_gate, d_up, M, n_slice, is_geglu, d_h_opt, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64);
  }
}

inline void launch_sigmoid_gate_and_fitq_act(cudaStream_t stream,
                                             float* d_attn_out, const float* d_gate,
                                             int M, int q_dim, bool write_attn_out,
                                             FitqAct128* d_xq,
                                             float* d_x_rot,
                                             float* d_x_sum,
                                             __half* d_x_rot_f16,
                                             bool vtq_r64 = false,
                                             int ld_gate = 0) {
  const int total_blks = M * (q_dim / 128);
  const int grid = std::min(1024, (total_blks + 7) / 8);
  if (grid > 0) {
    k_sigmoid_gate_and_rot128<<<grid, 256, 0, stream>>>(
        d_attn_out, d_gate, M, q_dim, write_attn_out, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, vtq_r64, ld_gate);
  }
}

inline int current_device_sms() {
  static int cached[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    if (cached[dev] == 0) {
      int sms = 80;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 80;
      cached[dev] = sms;
    }
    return cached[dev];
  }
  return 80;
}

template <int FTYPE, int NP>
inline void launch_fitq_sp_tc_sm70_np(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                      const __half* d_x_rot_f16, int M,
                                      const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(FitqSpTcSm70Smem<FTYPE, NP>);
  static int cached_bps = 0;
  if (cached_bps == 0) {
    (void)cudaFuncSetAttribute(k_fitq_sp_tc_sm70<FTYPE, NP>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int bps = (NP == 1) ? 3 : 2;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_fitq_sp_tc_sm70<FTYPE, NP>, 256, smem_bytes) != cudaSuccess || bps <= 0) {
      bps = (NP == 1) ? 3 : 2;
    }
    cached_bps = bps;
  }
  const int sms = current_device_sms();
  const int n_tiles = (N + 63) / 64;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  // Batch-invariant Split-K (`S` depends ONLY on `(N, K)`, never on `M` or `NP` -> `M=1` vs `M=16` diff == 0.0f!):
  if (N <= VoltaSplitKScratch::kMaxRows && M <= VoltaSplitKScratch::kMaxToks && nb_split >= 2 && n_tiles < 2 * sms) {
    const auto sc = get_volta_splitk_scratch();
    if (sc.d_ws && sc.d_cnt) {
      S = std::min({VoltaSplitKScratch::kMaxSplits, nb_split, std::max(1, (2 * sms + n_tiles / 2) / std::max(1, n_tiles))});
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  // When `S == 1`, launch persistent resident grid (`min(n_tiles, bps * sms)`) to eliminate tail-wave SM idling!
  const int grid_x = (S == 1) ? std::min(n_tiles, std::max(1, cached_bps * sms)) : n_tiles;
  const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(S));
  k_fitq_sp_tc_sm70<FTYPE, NP><<<grid, 256, smem_bytes, stream>>>(
      d_w_sp, N, K, d_x_rot_f16, M, out_segs, accumulate, S, d_ws, d_cnt);
}

template <int FTYPE>
inline void launch_fitq_sp_tc_sm70_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                         const __half* d_x_rot_f16, int M,
                                         const OutSeg4& out_segs, bool accumulate) {
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const __half* x_sub = d_x_rot_f16 + static_cast<size_t>(m0) * K;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn <= 8) {
      launch_fitq_sp_tc_sm70_np<FTYPE, 1>(stream, d_w_sp, N, K, x_sub, mn, sub_segs, accumulate);
    } else {
      launch_fitq_sp_tc_sm70_np<FTYPE, 2>(stream, d_w_sp, N, K, x_sub, mn, sub_segs, accumulate);
    }
  }
}

template <int FTYPE>
inline void launch_fitq_wmma_4blk_m16_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                                 const __half* d_x_rot_f16, int M,
                                                 const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(Wmma4BlkM16Smem<FTYPE>);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const unsigned grid = static_cast<unsigned>((N + 15) / 16);
  k_fitq_wmma_4blk_m16_sm70<FTYPE><<<grid, 512, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate);
}

template <int FTYPE, int MTILE, int NWARPS = 4>
inline void launch_fitq_wmma_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                        const __half* d_x_rot_f16, int M, float* d_y, int ldy, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(WmmaDenseSmem<FTYPE, MTILE, NWARPS>);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  constexpr int kCtaRows = NWARPS * 16;
  const dim3 grid(static_cast<unsigned>((N + kCtaRows - 1) / kCtaRows),
                  static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS><<<grid, NWARPS * 32, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
}

// Per-device 2-stream double-buffered ping-pong pool overlapping `Unpack(strip i+1) || cublasGemmEx(strip i)`
// AND cross-op strip-0 prefetching (`Unpack(next_op strip 0) || FlashAttn/SwiGLU/PostNorm`) in Prefill!
struct VoltaPrefillOverlapPool {
  cudaStream_t unpack_stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_up[2] = {nullptr, nullptr};
  cudaEvent_t ev_gm[2] = {nullptr, nullptr};
  bool ready = false;
  // Cross-op prefetch state: when non-null, `buf[0]` holds strip 0 of `pf_w` and `ev_up[0]` signals completion.
  const uint8_t* pf_w = nullptr;
  void* pf_scratch = nullptr;
  int pf_rows = 0;
  int pf_K = 0;
  int pf_vtype = 0;
};

inline VoltaPrefillOverlapPool* get_volta_prefill_overlap_for_dev(int dev, bool create) {
  static std::mutex mu;
  static VoltaPrefillOverlapPool per_dev[16] = {};
  if (dev < 0 || dev >= 16) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  auto& p = per_dev[dev];
  if (!p.ready) {
    if (!create) return nullptr;
    if (cudaStreamCreateWithFlags(&p.unpack_stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_start, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_up[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_up[1], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_gm[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&p.ev_gm[1], cudaEventDisableTiming) == cudaSuccess) {
      p.ready = true;
    } else {
      (void)cudaGetLastError();
      return nullptr;
    }
  }
  return &p;
}

inline VoltaPrefillOverlapPool* get_volta_prefill_overlap() {
  int dev = 0;
  (void)cudaGetDevice(&dev);
  return get_volta_prefill_overlap_for_dev(dev, /*create=*/true);
}

inline void drain_prefill_overlap_if_pending(cudaStream_t stream, void* d_scratch) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap_for_dev(dev, /*create=*/false);
  if (!ov || !ov->ready || ov->pf_w == nullptr) return;
  if (d_scratch == nullptr || ov->pf_scratch == d_scratch) {
    (void)cudaStreamWaitEvent(stream, ov->ev_up[0], 0);
    ov->pf_w = nullptr;
  }
}

inline void sync_prefill_overlap_stream(int dev) {
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap_for_dev(dev, /*create=*/false);
  if (!ov || !ov->ready) return;
  (void)cudaSetDevice(dev);
  if (ov->unpack_stream) (void)cudaStreamSynchronize(ov->unpack_stream);
  ov->pf_w = nullptr;
}

template <int FTYPE>
inline void launch_fitq_wmma_prefill_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N_total, int K,
                                                const __half* d_x_rot_f16, int M,
                                                const OutSeg4& out_segs, bool accumulate,
                                                void* d_scratch, size_t scratch_bytes, bool is_sp) {
  constexpr size_t smem_bytes = sizeof(WmmaF16GemmSmem);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_unpack_fitq_sp_strip_f16<FTYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  drain_prefill_overlap_if_pending(stream, d_scratch);
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  const float alpha = 0.0625f;
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 2048);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0), seg_y, seg_ldy};
      }
    }
  }

  VoltaPrefillOverlapPool* ov = (can_overlap && n_jobs >= 2 && n_jobs < 64) ? get_volta_prefill_overlap() : nullptr;
  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    (void)cudaEventRecord(ov->ev_start, stream);
    (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
      const int up_grid = std::min(2048, (jb.n_strip * nb4 + 7) / 8);
      if (is_sp) {
        k_unpack_fitq_sp_strip_f16<FTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w, N_total, jb.seg_start + jb.r0, jb.n_strip, K, buf[pp]);
      } else {
        k_unpack_fitq_strip_f16<FTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w + static_cast<size_t>(jb.seg_start + jb.r0) * rb, rb, jb.n_strip, K, buf[pp]);
      }
      (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, alpha, buf[pp], K, d_x_rot_f16, K, beta,
                                            jb.seg_y + jb.r0, jb.seg_ldy)) {
        const dim3 grid(static_cast<unsigned>((jb.n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            buf[pp], jb.n_strip, K, d_x_rot_f16, M, jb.seg_y + jb.r0, jb.seg_ldy, accumulate);
      }
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
    }
    return;
  }

  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    float* seg_y = out_segs.y[s];
    const int seg_ldy = out_segs.ldy[s];
    if (!seg_y || seg_rows <= 0) continue;

    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      const int n_strip = std::min(max_rows, seg_rows - r0);
      const int total_groups = n_strip * nb4;
      const int up_grid = std::min(2048, (total_groups + 7) / 8);
      if (is_sp) {
        k_unpack_fitq_sp_strip_f16<FTYPE><<<up_grid, 256, 0, stream>>>(
            d_w, N_total, seg_start + r0, n_strip, K, d_w_f16);
      } else {
        k_unpack_fitq_strip_f16<FTYPE><<<up_grid, 256, 0, stream>>>(
            d_w + static_cast<size_t>(seg_start + r0) * rb, rb, n_strip, K, d_w_f16);
      }
      if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, alpha, d_w_f16, K, d_x_rot_f16, K, beta,
                                            seg_y + r0, seg_ldy)) {
        const dim3 grid(static_cast<unsigned>((n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            d_w_f16, n_strip, K, d_x_rot_f16, M, seg_y + r0, seg_ldy, accumulate);
      }
    }
  }
}

template <int FTYPE, int MTILE>
inline void launch_fitq_sp8_imma_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                            const FitqAct128* d_xq, int M,
                                            const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8Smem<MTILE>);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_sp8_imma_sm86<FTYPE, MTILE>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_sm86<FTYPE, MTILE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const int n_tiles = (N + 63) / 64;
  const int nb = K >> 7;
  if constexpr (MTILE <= 32) {
    // Batch-invariant Split-K (`max_s = 4` fits inside `8 * 16 * 16384 = 4 * 32 * 16384` scratch with ZERO extra VRAM!).
    const int sms = current_device_sms();
    int S = 1;
    float* d_ws = nullptr;
    unsigned int* d_cnt = nullptr;
    if (N <= VoltaSplitKScratch::kMaxRows && nb >= 4 && n_tiles < 4 * sms) {
      const auto sc = get_volta_splitk_scratch();
      if (sc.d_ws && sc.d_cnt) {
        const int target_ctas = 4 * sms;
        S = std::min({4, nb, std::max(1, (target_ctas + n_tiles / 2) / std::max(1, n_tiles))});
        d_ws = sc.d_ws;
        d_cnt = sc.d_cnt;
      }
    }
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S));
    k_fitq_sp8_imma_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, S, d_ws, d_cnt);
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>((M + MTILE - 1) / MTILE));
    k_fitq_sp8_imma_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
        d_w_sp, N, K, d_xq, M, out_segs, accumulate, 1, nullptr, nullptr);
  }
}

template <int FTYPE>
inline void launch_fitq_sp8_imma_prefill_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                                    const FitqAct128* d_xq, int M,
                                                    const OutSeg4& out_segs, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaSp8PrefillSmem);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_sp8_imma_prefill_sm86<FTYPE>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_sp8_imma_prefill_sm86<FTYPE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 127) / 128;
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
  k_fitq_sp8_imma_prefill_sm86<FTYPE><<<grid, 256, smem_bytes, stream>>>(
      d_w_sp, N, K, d_xq, M, out_segs, accumulate, n_tiles, m_tiles);
}

template <int FTYPE, int MAX_M>
inline void launch_fitq_sp8_dp4a_sm86_typed(cudaStream_t stream, const uint8_t* d_w_sp, int N, int K,
                                            const FitqAct128* d_xq, int M,
                                            const OutSeg4& out_segs, bool accumulate) {
  const int sms = current_device_sms();
  const int n_tiles = (N + 31) / 32;
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (N <= VoltaSplitKScratch::kMaxRows && nb >= 4 && n_tiles < 6 * sms) {
    const auto sc = get_volta_splitk_scratch();
    if (sc.d_ws && sc.d_cnt) {
      const int target_ctas = (K >= 16384) ? (8 * sms) : (6 * sms);
      S = std::min({VoltaSplitKScratch::kMaxSplits, nb,
                    std::max(1, (target_ctas + n_tiles / 2) / std::max(1, n_tiles))});
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S));
  k_fitq_sp8_dp4a_gemv_sm86<FTYPE, MAX_M><<<grid, 128, 0, stream>>>(
      d_w_sp, N, K, d_xq, M, out_segs, accumulate, S, d_ws, d_cnt);
}

template <int FTYPE, int MTILE>
inline void launch_fitq_imma_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                   const FitqAct128* d_xq, int M,
                                   const OutSeg4& out_segs, bool accumulate, bool is_sp) {
  constexpr size_t smem_bytes = sizeof(ImmaDenseSmem<FTYPE, MTILE>);
  static bool attr_set = false;
  if (!attr_set && smem_bytes > 48 * 1024) {
    (void)cudaFuncSetAttribute(k_fitq_imma_gemm_sm86<FTYPE, MTILE>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem_bytes));
    attr_set = true;
  }
  const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_imma_gemm_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(
      d_w, rb, N, K, d_xq, M, out_segs, accumulate, is_sp);
}

template <int FTYPE>
inline void dispatch_fitq_linear_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                       const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                       const __half* d_x_rot_f16,
                                       int M, const OutSeg4& out_segs, bool accumulate,
                                       bool exact_fp32, bool allow_tc, bool force_wmma_fp16,
                                       void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                       bool is_sp = false) {
  if (N <= 0 || M <= 0) return;
  if (exact_fp32) {
    const int grid = (N + 7) / 8;
    k_fitq_exact_fp32_gemv<FTYPE><<<grid, 256, 0, stream>>>(
        d_w, rb, N, K, d_x_rot, d_x_sum, M, out_segs, accumulate, is_sp);
    return;
  }
  if (allow_tc) {
    const int cc_maj = current_device_cc_major();
    // Volta sm_70 (`cc_maj == 7`) & forced parity mode:
    //  - `is_sp && M <= 16` (INCLUDING M = 1!): Direct-Register `FITQ-SP` + native `mma.sync.aligned.m8n8k4` (`k_fitq_sp_tc_sm70`)
    //  - `M >= 32` (with scratch): Zero-SMEM `FITQ-SP` strip unpack + cuBLAS 125 TFLOPS HMMA.884 GEMM
    if ((force_wmma_fp16 || cc_maj == 7) && d_x_rot_f16 != nullptr && cc_maj >= 7) {
      if (M >= 32 && d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_fitq_wmma_prefill_sm70_typed<FTYPE>(
            stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, is_sp);
        return;
      }
      if (is_sp) {
        launch_fitq_sp_tc_sm70_typed<FTYPE>(stream, d_w, N, K, d_x_rot_f16, M, out_segs, accumulate);
        return;
      }
      if ((N % 16 == 0) && M >= 2) {
        if (M <= 16) {
          launch_fitq_wmma_4blk_m16_sm70_typed<FTYPE>(stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs, accumulate);
        } else if (out_segs.nseg == 1) {
          launch_fitq_wmma_sm70_typed<FTYPE, 64, 4>(stream, d_w, rb, N, K, d_x_rot_f16, M, out_segs.y[0], out_segs.ldy[0], accumulate);
        }
        return;
      }
    }
    if (cc_maj >= 8 && M >= 8 && (N % 16 == 0) && d_xq != nullptr) {
      if (is_sp) {
        if (M <= 16) {
          launch_fitq_sp8_imma_sm86_typed<FTYPE, 16>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
        } else if (M <= 32) {
          launch_fitq_sp8_imma_sm86_typed<FTYPE, 32>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
        } else if (M <= 64) {
          launch_fitq_sp8_imma_sm86_typed<FTYPE, 64>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
        } else {
          launch_fitq_sp8_imma_prefill_sm86_typed<FTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
        }
        return;
      }
      if (M <= 16) {
        launch_fitq_imma_typed<FTYPE, 16>(stream, d_w, rb, N, K, d_xq, M, out_segs, accumulate, false);
      } else {
        launch_fitq_imma_typed<FTYPE, 64>(stream, d_w, rb, N, K, d_xq, M, out_segs, accumulate, false);
      }
      return;
    }
  }
  if (is_sp && (N % 8 == 0) && d_xq != nullptr) {
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int mn = std::min(8, M - m0);
      const FitqAct128* xq_sub = d_xq + static_cast<size_t>(m0) * (K / 128);
      OutSeg4 sub_segs = out_segs;
      for (int s = 0; s < sub_segs.nseg; ++s) {
        if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
      }
      if (mn == 1) {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 1>(stream, d_w, N, K, xq_sub, 1, sub_segs, accumulate);
      } else if (mn <= 4) {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 4>(stream, d_w, N, K, xq_sub, mn, sub_segs, accumulate);
      } else {
        launch_fitq_sp8_dp4a_sm86_typed<FTYPE, 8>(stream, d_w, N, K, xq_sub, mn, sub_segs, accumulate);
      }
    }
    return;
  }
  const int grid = (N + 7) / 8;
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const FitqAct128* xq_sub = d_xq + static_cast<size_t>(m0) * (K / 128);
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn == 1) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 1><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, 1, sub_segs, accumulate, is_sp);
    } else if (mn <= 4) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 4><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    } else if (mn <= 8) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 8><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    } else {
      k_fitq_dp4a_gemv_sm86<FTYPE, 16><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, sub_segs, accumulate, is_sp);
    }
  }
}

template <int VTYPE>
inline void launch_vtq_qp_tc_sm70_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                        const __half* d_x_rot_qp_f16, int M,
                                        const OutSeg4& out_segs, bool accumulate) {
  static bool attrs_init = false;
  if (!attrs_init) {
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attrs_init = true;
  }

  // Batch-invariant Split-K `S` for `M >= 2` depends ONLY on `(N, K, sms)` -> guarantees `M=2..8` vs `M=16` diff == `0.0f`!
  const int cc_maj = current_device_cc_major();
  const int sms = current_device_sms();
  const int n_tiles_64 = (N + 63) / 64;
  const int n_tiles_32 = (N + 31) / 32;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  const int target_ctas = (cc_maj >= 8) ? (5 * sms) : (2 * sms);
  if (N <= VoltaSplitKScratch::kMaxRows && nb_split >= 2 && n_tiles_64 < target_ctas) {
    const auto sc = get_volta_splitk_scratch();
    if (sc.d_ws && sc.d_cnt) {
      const int max_s = (cc_maj >= 8) ? std::min(VoltaSplitKScratch::kMaxSplits, std::max(1, nb / 8)) : std::min(VoltaSplitKScratch::kMaxSplits, nb_split);
      S = std::min({max_s,
                    std::max(1, (target_ctas + n_tiles_64 / 2) / std::max(1, n_tiles_64))});
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  const bool aligned8 = ((N & 7) == 0);
  if (cc_maj >= 8) {
    static bool sm86_c100_done = false;
    if (!sm86_c100_done) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st == cudaStreamCaptureStatusNone)) {
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm86_c100_done = true;
      }
    }
  }

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const __half* x_sub = d_x_rot_qp_f16 + static_cast<size_t>(m0) * K;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    if (mn == 1) {
      // Dedicated power-cool FP16x2->FP32 `M=1` kernel (`750-790 GB/s`, ZERO 300W Tensor Core throttle!):
      int S1 = S;
      if (N <= VoltaSplitKScratch::kMaxRows && nb_split >= 2 && n_tiles_32 < 4 * sms) {
        const auto sc = get_volta_splitk_scratch();
        if (sc.d_ws && sc.d_cnt) {
          const int target_ctas = (K >= 16384) ? (6 * sms) : (4 * sms);
          S1 = std::min({VoltaSplitKScratch::kMaxSplits, nb_split,
                         std::max(S1, (target_ctas + n_tiles_32 / 2) / std::max(1, n_tiles_32))});
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
      if (S1 <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S1));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_m1_f16dot_sm70<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, sub_segs, accumulate, S1, d_ws, d_cnt);
        }
      }
    } else if (cc_maj >= 8) {
      // Native Ampere sm_80/sm_86 `mma.m16n8k16` FP16->FP32 Tensor Core (replaces sm_70 warp-shuffle emulation!).
      if (mn <= 8) {
        if (S <= 1) {
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 1, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          }
        }
      } else {
        if (S <= 1) {
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
          if (aligned8) {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          } else {
            vtq_gpu::k_vtq_qp_tc_sm86<VTYPE, 2, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
                d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
          }
        }
      }
    } else if (mn <= 8) {
      if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_32, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_32), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m8_sm70<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    } else {
      if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, true><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, false, false><<<n_tiles_64, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, true><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_tc_m16_sm70<VTYPE, OutSeg4, true, false><<<grid, 256, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    }
  }
}

template <int VTYPE>
inline void prefetch_vtq_strip0_sm70_typed(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                           int max_strip_rows, void* d_scratch, size_t scratch_bytes, bool is_qp) {
  if (!d_w || !d_scratch || N_total <= 0 || K <= 0) return;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) return;
  VoltaPrefillOverlapPool* ov = get_volta_prefill_overlap();
  if (!ov) return;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  if (half_rows < 1024) return;
  const int n_strip = std::min({N_total, max_strip_rows > 0 ? max_strip_rows : N_total, half_rows});
  if (n_strip <= 0) return;
  (void)cudaEventRecord(ov->ev_start, stream);
  (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
  const int nb = K >> 7;
  const int total_tiles = ((n_strip + 7) >> 3) * nb;
  const int up_grid = std::min(320, (total_tiles + 7) / 8);
  vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
      d_w, N_total, 0, n_strip, K, static_cast<__half*>(d_scratch), is_qp);
  (void)cudaEventRecord(ov->ev_up[0], ov->unpack_stream);
  ov->pf_w = d_w;
  ov->pf_scratch = d_scratch;
  ov->pf_rows = n_strip;
  ov->pf_K = K;
  ov->pf_vtype = VTYPE;
}

inline void prefetch_vtq_strip0_cuda(cudaStream_t stream, uint32_t type, const uint8_t* d_w, int N_total, int K,
                                     int max_strip_rows, void* d_scratch, size_t scratch_bytes, bool is_qp) {
  switch (type) {
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T2):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T2>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T2P5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T3):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T3>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T3P5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T4):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T4>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    case static_cast<uint32_t>(vx::GgmlType::VTQ_T5):
      prefetch_vtq_strip0_sm70_typed<vx::quant::vtq::kVTQ_T5>(stream, d_w, N_total, K, max_strip_rows, d_scratch, scratch_bytes, is_qp); break;
    default: break;
  }
}

template <int VTYPE>
inline void launch_vtq_wmma_prefill_sm70_typed(cudaStream_t stream, const uint8_t* d_w, int N_total, int K,
                                               const __half* d_x_rot_qp_f16, int M,
                                               const OutSeg4& out_segs, bool accumulate,
                                               void* d_scratch, size_t scratch_bytes, bool is_qp) {
  constexpr size_t smem_bytes = sizeof(WmmaF16GemmSmem);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(vtq_gpu::k_unpack_vtq_strip_f16<VTYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  const int half_rows = static_cast<int>((scratch_bytes / 2) / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 7;
  const float alpha = 0.0625f;
  const float beta = accumulate ? 1.0f : 0.0f;

  struct StripJob { int seg_start; int r0; int n_strip; float* seg_y; int seg_ldy; };
  StripJob jobs[64];
  int n_jobs = 0;
  bool can_overlap = (half_rows >= 1024);
  if (can_overlap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      can_overlap = false;
    }
  }
  if (can_overlap) {
    for (int s = 0; s < out_segs.nseg && n_jobs < 64; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      for (int r0 = 0; r0 < seg_rows && n_jobs < 64; r0 += half_rows) {
        jobs[n_jobs++] = StripJob{seg_start, r0, std::min(half_rows, seg_rows - r0), seg_y, seg_ldy};
      }
    }
  }

  VoltaPrefillOverlapPool* ov_raw = can_overlap ? get_volta_prefill_overlap() : nullptr;
  if (!can_overlap) drain_prefill_overlap_if_pending(stream, d_scratch);
  const bool pf_hit = (ov_raw != nullptr && n_jobs >= 1 && n_jobs < 64 &&
                       ov_raw->pf_w == d_w && ov_raw->pf_scratch == d_scratch &&
                       ov_raw->pf_K == K && ov_raw->pf_vtype == VTYPE &&
                       jobs[0].seg_start == 0 && jobs[0].r0 == 0 && ov_raw->pf_rows == jobs[0].n_strip);
  if (ov_raw != nullptr && ov_raw->pf_w != nullptr && !pf_hit) {
    // Safety barrier: wait for any stale cross-op prefetch targeting `d_scratch` before overwriting it.
    if (ov_raw->pf_scratch == d_scratch) {
      (void)cudaStreamWaitEvent(stream, ov_raw->ev_up[0], 0);
    }
    ov_raw->pf_w = nullptr;
  }
  VoltaPrefillOverlapPool* ov = (ov_raw && (n_jobs >= 2 || pf_hit) && n_jobs < 64) ? ov_raw : nullptr;
  static const bool pf_prof_lin = []() {
    const char* e = std::getenv("VXD_PROFILE_PREFILL");
    return e && e[0] == '1';
  }();
  static int pf_prof_printed = 0;
  if (ov) {
    __half* buf[2] = {d_w_f16, d_w_f16 + static_cast<size_t>(half_rows) * K};
    if (pf_hit) {
      ov->pf_w = nullptr;
    } else {
      (void)cudaEventRecord(ov->ev_start, stream);
      (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_start, 0);
    }
    bool cublas_ok_any = false;
    for (int i = 0; i < n_jobs; ++i) {
      const auto& jb = jobs[i];
      const int pp = i & 1;
      if (!(i == 0 && pf_hit)) {
        if (i >= 2) (void)cudaStreamWaitEvent(ov->unpack_stream, ov->ev_gm[pp], 0);
        const int total_tiles = ((jb.n_strip + 7) >> 3) * nb;
        const int up_grid = std::min(320, (total_tiles + 7) / 8);
        vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, ov->unpack_stream>>>(
            d_w, N_total, jb.seg_start + jb.r0, jb.n_strip, K, buf[pp], is_qp);
        (void)cudaEventRecord(ov->ev_up[pp], ov->unpack_stream);
      }
      (void)cudaStreamWaitEvent(stream, ov->ev_up[pp], 0);
      const bool cb = dynamic_cublas().gemm_f16_tn_f32(stream, jb.n_strip, M, K, alpha, buf[pp], K, d_x_rot_qp_f16, K, beta,
                                                       jb.seg_y + jb.r0, jb.seg_ldy);
      cublas_ok_any = cublas_ok_any || cb;
      if (!cb) {
        const dim3 grid(static_cast<unsigned>((jb.n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            buf[pp], jb.n_strip, K, d_x_rot_qp_f16, M, jb.seg_y + jb.r0, jb.seg_ldy, accumulate);
      }
      (void)cudaEventRecord(ov->ev_gm[pp], stream);
    }
    if (pf_prof_lin && pf_prof_printed < 8) {
      ++pf_prof_printed;
      std::printf("[PF-LIN] ov=YES pf_hit=%d cublas=%d N=%d K=%d M=%d nseg=%d half_rows=%d n_jobs=%d scratch=%.1fMiB\n",
                  pf_hit ? 1 : 0, cublas_ok_any ? 1 : 0, N_total, K, M, out_segs.nseg, half_rows, n_jobs, scratch_bytes / 1048576.0);
    }
    return;
  }

  bool cublas_ok_seq = false;
  int seq_strips = 0;
  for (int s = 0; s < out_segs.nseg; ++s) {
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    float* seg_y = out_segs.y[s];
    const int seg_ldy = out_segs.ldy[s];
    if (!seg_y || seg_rows <= 0) continue;

    for (int r0 = 0; r0 < seg_rows; r0 += max_rows) {
      ++seq_strips;
      const int n_strip = std::min(max_rows, seg_rows - r0);
      const int total_tiles = ((n_strip + 7) >> 3) * nb;
      const int up_grid = std::min(2048, (total_tiles + 7) / 8);
      vtq_gpu::k_unpack_vtq_strip_f16<VTYPE><<<up_grid, 256, 0, stream>>>(
          d_w, N_total, seg_start + r0, n_strip, K, d_w_f16, is_qp);
      const bool cb = dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, alpha, d_w_f16, K, d_x_rot_qp_f16, K, beta,
                                                       seg_y + r0, seg_ldy);
      cublas_ok_seq = cublas_ok_seq || cb;
      if (!cb) {
        const dim3 grid(static_cast<unsigned>((n_strip + 127) / 128),
                        static_cast<unsigned>((M + 127) / 128));
        k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
            d_w_f16, n_strip, K, d_x_rot_qp_f16, M, seg_y + r0, seg_ldy, accumulate);
      }
    }
  }
  if (pf_prof_lin && pf_prof_printed < 8) {
    ++pf_prof_printed;
    std::printf("[PF-LIN] ov=NO  cublas=%d N=%d K=%d M=%d nseg=%d max_rows=%d half_rows=%d strips=%d scratch=%.1fMiB\n",
                cublas_ok_seq ? 1 : 0, N_total, K, M, out_segs.nseg, max_rows, half_rows, seq_strips, scratch_bytes / 1048576.0);
  }
}

template <int VTYPE>
inline void launch_vtq_qp_imma_sm86_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                          const FitqAct128* d_xq, int M,
                                          const OutSeg4& out_segs, bool accumulate) {
  static bool imma_c100_set = false;
  if (!imma_c100_set) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 1, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 1, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 2, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, 2, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      imma_c100_set = true;
    }
  }
  const int sms = current_device_sms();
  const int n_tiles_64 = (N + 63) / 64;
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  const int target_ctas = 5 * sms;
  if (N <= VoltaSplitKScratch::kMaxRows && nb >= 16 && n_tiles_64 < target_ctas) {
    const auto sc = get_volta_splitk_scratch();
    if (sc.d_ws && sc.d_cnt) {
      const int max_s = std::min(VoltaSplitKScratch::kMaxSplits, std::max(1, nb / 8));
      S = std::min(max_s, std::max(1, (target_ctas + n_tiles_64 / 2) / std::max(1, n_tiles_64)));
      d_ws = sc.d_ws;
      d_cnt = sc.d_cnt;
    }
  }
  const bool aligned8 = ((N & 7) == 0);
  const auto* xq_v = reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq);
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const auto* x_sub = xq_v + static_cast<size_t>(m0) * nb;
    OutSeg4 sub_segs = out_segs;
    for (int s = 0; s < sub_segs.nseg; ++s) {
      if (sub_segs.y[s]) sub_segs.y[s] += static_cast<size_t>(m0) * sub_segs.ldy[s];
    }
    auto run_np = [&]<int NP>() {
      if (S <= 1) {
        if (aligned8) {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, false, true><<<n_tiles_64, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        } else {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, false, false><<<n_tiles_64, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
        }
      } else {
        const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
        if (aligned8) {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        } else {
          vtq_gpu::k_vtq_qp_imma_sm86<VTYPE, NP, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
              d_w_qp, N, K, x_sub, mn, sub_segs, accumulate, S, d_ws, d_cnt);
        }
      }
    };
    if (mn <= 8) run_np.template operator()<1>();
    else run_np.template operator()<2>();
  }
}

template <int VTYPE>
inline void launch_vtq_qp_imma_64x64_sm86_typed(cudaStream_t stream, const uint8_t* d_w_qp, int N, int K,
                                                const FitqAct128* d_xq, int M,
                                                const OutSeg4& out_segs, bool accumulate) {
  static bool imma64_c100_set = false;
  if (!imma64_c100_set) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                              cap_st == cudaStreamCaptureStatusNone)) {
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, true>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      imma64_c100_set = true;
    }
  }
  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 63) / 64;
  const int base_ctas = n_tiles * m_tiles;
  const int sms = current_device_sms();
  const int nb = K >> 7;
  int S = 1;
  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  if (base_ctas > 0 && base_ctas < 3 * sms && base_ctas <= VoltaSplitKScratch::kMaxTiles && nb >= 16) {
    const auto sc = get_volta_splitk_scratch();
    if (sc.d_ws && sc.d_cnt) {
      const size_t per_split_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
      const int max_ws_s = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
      const int max_s = std::min({4, nb / 8, max_ws_s});
      if (max_s >= 2) {
        auto wave_eff = [&](int g) {
          const int c = base_ctas * g;
          const int waves = (c + sms - 1) / sms;
          return static_cast<double>(c) / static_cast<double>(waves * sms);
        };
        int best_s = 1;
        double best_score = wave_eff(1) * (base_ctas >= 2 * sms ? 1.0 : (base_ctas >= sms ? 0.85 : 0.65));
        for (int g = 2; g <= max_s; ++g) {
          const int c = base_ctas * g;
          const double eff = wave_eff(g);
          const double score = eff * (c >= 3 * sms ? 1.08 : (c >= 2 * sms ? 1.03 : 0.92)) - 0.015 * (g - 1);
          if (score > best_score + 0.03) {
            best_score = score;
            best_s = g;
            if (c >= 3 * sms && eff >= 0.90) break;
          }
        }
        if (best_s > 1) {
          S = best_s;
          d_ws = sc.d_ws;
          d_cnt = sc.d_cnt;
        }
      }
    }
  }
  const auto* xq_v = reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq);
  const bool aligned8 = ((N & 7) == 0);
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    if (aligned8) {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, true><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate, S, d_ws, d_cnt);
    } else {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, true><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate, S, d_ws, d_cnt);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    if (aligned8) {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, true, false><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate);
    } else {
      vtq_gpu::k_vtq_qp_imma_64x64_sm86<VTYPE, OutSeg4, false, false><<<grid, 128, 0, stream>>>(
          d_w_qp, N, K, xq_v, M, out_segs, accumulate);
    }
  }
}

template <int VTYPE>
inline void dispatch_vtq_linear_typed(cudaStream_t stream, const uint8_t* d_w, int N, int K,
                                      const FitqAct128* d_xq, const float* d_x_rot,
                                      const __half* d_x_rot_qp_f16,
                                      int M, const OutSeg4& out_segs, bool accumulate,
                                      bool exact_fp32, bool allow_tc, bool force_wmma_fp16,
                                      void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                      bool is_qp = false) {
  if (N <= 0 || M <= 0) return;
  if (exact_fp32) {
    const int grid = (N + 7) / 8;
    vtq_gpu::k_vtq_exact_fp32_gemv<VTYPE, OutSeg4><<<grid, 256, 0, stream>>>(
        d_w, N, K, d_x_rot, M, out_segs, accumulate, is_qp);
    return;
  }
  if (allow_tc) {
    const int cc_maj = current_device_cc_major();
    if (cc_maj >= 8 && !force_wmma_fp16 && is_qp && d_xq != nullptr && M >= 2) {
      if (M <= 32) {
        launch_vtq_qp_imma_sm86_typed<VTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      } else {
        launch_vtq_qp_imma_64x64_sm86_typed<VTYPE>(stream, d_w, N, K, d_xq, M, out_segs, accumulate);
      }
      return;
    }
    if ((force_wmma_fp16 || cc_maj >= 7) && d_x_rot_qp_f16 != nullptr) {
      if (M >= 32 && d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_vtq_wmma_prefill_sm70_typed<VTYPE>(
            stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, is_qp);
        return;
      }
      if (is_qp) {
        launch_vtq_qp_tc_sm70_typed<VTYPE>(stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate);
        return;
      }
      if (d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_vtq_wmma_prefill_sm70_typed<VTYPE>(
            stream, d_w, N, K, d_x_rot_qp_f16, M, out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes, false);
        return;
      }
    }
  }
  const int n_rg = (N + 7) / 8;
  const int grid = (n_rg + 7) / 8;
  vtq_gpu::k_vtq_dp4a_gemv<VTYPE, OutSeg4><<<grid, 256, 0, stream>>>(
      d_w, N, K, reinterpret_cast<const vtq_gpu::VtqAct128*>(d_xq), M, out_segs, accumulate, is_qp);
}

inline bool launch_generic_cublas_prefill(
    cudaStream_t stream, uint32_t type,
    const uint8_t* d_w, size_t rb, int N, int K,
    const float* d_x, int ldx, int M,
    const OutSeg4& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes) {
  if (M < 16 || N <= 0 || K <= 0 || (K & 7) != 0 || !d_scratch || scratch_bytes == 0) return false;
  const bool supported =
      (type == static_cast<uint32_t>(vx::GgmlType::F16) ||
       type == static_cast<uint32_t>(vx::GgmlType::BF16) ||
       ggml_blk32_bytes(type) > 0u || ggml_blk256_bytes(type) > 0u);
  if (!supported) return false;
  if (ggml_blk32_bytes(type) > 0u && (K & 31) != 0) return false;
  if (ggml_blk256_bytes(type) > 0u && (K & 255) != 0) return false;

  auto overlaps = [](const void* a, size_t ab, const void* b, size_t bb) -> bool {
    if (!a || !b || ab == 0 || bb == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return (a0 < b0 + bb) && (b0 < a0 + ab);
  };
  const size_t x_in_bytes = static_cast<size_t>(M) * static_cast<size_t>(ldx) * sizeof(float);
  if (overlaps(d_scratch, scratch_bytes, d_x, x_in_bytes)) return false;
  for (int s = 0; s < out_segs.nseg; ++s) {
    if (!out_segs.y[s]) continue;
    const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(out_segs.ldy[s]) * sizeof(float);
    if (overlaps(d_scratch, scratch_bytes, out_segs.y[s], y_bytes)) return false;
  }

  const size_t row_f16_bytes = static_cast<size_t>(K) * sizeof(__half);
  const size_t min_w_bytes = 64u * row_f16_bytes;
  const size_t min_x_bytes = ((16u * row_f16_bytes + 255u) & ~size_t(255u));
  if (scratch_bytes < min_w_bytes + min_x_bytes) return false;
  if (!dynamic_cublas().available()) return false;

  const size_t full_x_bytes = ((static_cast<size_t>(M) * row_f16_bytes + 255u) & ~size_t(255u));
  int m_chunk = M;
  size_t x_bytes = full_x_bytes;
  if (full_x_bytes + min_w_bytes > scratch_bytes) {
    const size_t w_reserve = std::max(min_w_bytes, std::min(scratch_bytes / 2u, 1024u * row_f16_bytes));
    const size_t x_budget = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : 0u;
    m_chunk = static_cast<int>(x_budget / row_f16_bytes);
    if (m_chunk < 16) return false;
    x_bytes = ((static_cast<size_t>(m_chunk) * row_f16_bytes + 255u) & ~size_t(255u));
    if (x_bytes + min_w_bytes > scratch_bytes) return false;
  }
  const int max_strip_rows = static_cast<int>((scratch_bytes - x_bytes) / row_f16_bytes) & ~7;
  if (max_strip_rows < 64) return false;

  drain_prefill_overlap_if_pending(stream, d_scratch);
  __half* d_x_f16 = static_cast<__half*>(d_scratch);
  __half* d_w_f16 = reinterpret_cast<__half*>(static_cast<uint8_t*>(d_scratch) + x_bytes);
  const float beta = accumulate ? 1.0f : 0.0f;
  const int nb_jobs = (ggml_blk256_bytes(type) > 0u)
                          ? (K >> 8)
                          : ((ggml_blk32_bytes(type) > 0u) ? (K >> 5) : ((K + 127) >> 7));

  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mn = std::min(m_chunk, M - m0);
    const float* x_sub = d_x + static_cast<size_t>(m0) * ldx;
    const size_t tot_x = static_cast<size_t>(mn) * static_cast<size_t>(K);
    const unsigned cast_grid = static_cast<unsigned>(std::min<size_t>(2048u, (tot_x + 255u) / 256u));
    k_cast_f32_to_f16<<<cast_grid, 256, 0, stream>>>(x_sub, ldx, mn, K, d_x_f16);

    for (int s = 0; s < out_segs.nseg; ++s) {
      const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
      const int seg_rows = out_segs.end_row[s] - seg_start;
      float* seg_y = out_segs.y[s];
      const int seg_ldy = out_segs.ldy[s];
      if (!seg_y || seg_rows <= 0) continue;
      float* seg_y_m = seg_y + static_cast<size_t>(m0) * seg_ldy;

      const int n_aligned = seg_rows & ~7;
      for (int r0 = 0; r0 < n_aligned; r0 += max_strip_rows) {
        const int n_strip = std::min(max_strip_rows, n_aligned - r0);
        const int up_grid = std::min(2048, (n_strip * nb_jobs + 7) / 8);
        launch_dequant_generic_strip_f16(stream, type, up_grid,
                                         d_w + static_cast<size_t>(seg_start + r0) * rb, rb, n_strip, K, d_w_f16);
        if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, mn, K, 1.0f, d_w_f16, K,
                                              d_x_f16, K, beta, seg_y_m + r0, seg_ldy)) {
          launch_generic_typed_gemv(stream, type, d_w + static_cast<size_t>(seg_start + r0) * rb, rb,
                                    n_strip, K, x_sub, ldx, mn,
                                    OutSeg4::single(seg_y_m + r0, n_strip, seg_ldy), accumulate);
        }
      }
      const int tail = seg_rows - n_aligned;
      if (tail > 0) {
        launch_generic_typed_gemv(stream, type, d_w + static_cast<size_t>(seg_start + n_aligned) * rb, rb,
                                  tail, K, x_sub, ldx, mn,
                                  OutSeg4::single(seg_y_m + n_aligned, tail, seg_ldy), accumulate);
      }
    }
  }
  return true;
}

inline void launch_dense_linear_segs_cuda(cudaStream_t stream, uint32_t type,
                                          const uint8_t* d_w, size_t rb, int N, int K,
                                          const float* d_x, int ldx,
                                          const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                          int M, const OutSeg4& out_segs,
                                          bool accumulate = false, bool exact_fp32 = false, bool allow_tc = true,
                                          const __half* d_x_rot_f16 = nullptr, bool force_wmma_fp16 = false,
                                          void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                          bool fitq_sp = false) {
  if (N <= 0 || M <= 0) return;
  if (vx::quant::fitq::is_fitq(static_cast<int>(type))) {
    switch (type) {
      case vx::quant::fitq::kFITQ_T2:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::fitq::kFITQ_T2P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::fitq::kFITQ_T3:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::fitq::kFITQ_T3P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::fitq::kFITQ_T4:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T4>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::fitq::kFITQ_T5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      default:
        break;
    }
  }
  if (vx::quant::vtq::is_vtq(static_cast<int>(type))) {
    switch (type) {
      case vx::quant::vtq::kVTQ_T2:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T2>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::vtq::kVTQ_T2P5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T2P5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::vtq::kVTQ_T3:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T3>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::vtq::kVTQ_T3P5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T3P5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::vtq::kVTQ_T4:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T4>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      case vx::quant::vtq::kVTQ_T5:
        dispatch_vtq_linear_typed<vx::quant::vtq::kVTQ_T5>(
            stream, d_w, N, K, d_xq, d_x_rot, d_x_rot_f16, M, out_segs, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
        return;
      default:
        break;
    }
  }
  if (!exact_fp32 && allow_tc && M >= 16 && d_w_unpack_scratch != nullptr && unpack_scratch_bytes > 0) {
    if (launch_generic_cublas_prefill(stream, type, d_w, rb, N, K, d_x, ldx, M,
                                      out_segs, accumulate, d_w_unpack_scratch, unpack_scratch_bytes)) {
      return;
    }
  }
  launch_generic_typed_gemv(stream, type, d_w, rb, N, K, d_x, ldx, M, out_segs, accumulate);
}

inline void launch_dense_linear_cuda(cudaStream_t stream, uint32_t type,
                                     const uint8_t* d_w, size_t rb, int N, int K,
                                     const float* d_x, int ldx,
                                     const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                     int M, float* d_y, int ldy,
                                     bool accumulate = false, bool exact_fp32 = false, bool allow_tc = true,
                                     const __half* d_x_rot_f16 = nullptr, bool force_wmma_fp16 = false,
                                     void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
                                     bool fitq_sp = false) {
  launch_dense_linear_segs_cuda(stream, type, d_w, rb, N, K, d_x, ldx, d_xq, d_x_rot, d_x_sum,
                                M, OutSeg4::single(d_y, N, ldy), accumulate, exact_fp32, allow_tc,
                                d_x_rot_f16, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes, fitq_sp);
}

// Wave 3B (Pillar 2): Zero-Spill FITQ DirectPush LL16 Epilogue (`world in {2, 3, 4}`).
// Publishes payload words with `st.relaxed.sys.global.u32` then sequence with `st.release.sys.global.u32`.
__device__ __forceinline__ void fitq_ll16_st_rel(uint4* p, uint4 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#endif
}

template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_fitq_direct_push_ll16_epilogue(
    const float* __restrict__ d_proj,
    int D, int C,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  constexpr int kPktsPerBlk = USE_F16 ? 22 : 43;
  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const uint32_t seq = (((*d_epoch_ptr) & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* src = d_proj + static_cast<size_t>(m) * D + col0;
  uint4* peers[3] = {peer0, peer1, peer2};
  const int n_pkts = n_blk * kPktsPerBlk;

  if constexpr (USE_F16) {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 6;
      const float* sb = src + (bl_loc << 7);
      auto sat = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
      const __half2 h01 = __floats2half2_rn(sat(sb[loc]), sat((loc + 1 < 128) ? sb[loc + 1] : 0.0f));
      const __half2 h23 = __floats2half2_rn(sat((loc + 2 < 128) ? sb[loc + 2] : 0.0f),
                                            sat((loc + 3 < 128) ? sb[loc + 3] : 0.0f));
      const __half2 h45 = __floats2half2_rn(sat((loc + 4 < 128) ? sb[loc + 4] : 0.0f),
                                            sat((loc + 5 < 128) ? sb[loc + 5] : 0.0f));
      const uint4 pkt = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                                   *reinterpret_cast<const uint32_t*>(&h23),
                                   *reinterpret_cast<const uint32_t*>(&h45), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        fitq_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  } else {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 3;
      const float* sb = src + (bl_loc << 7);
      const uint4 pkt = make_uint4(__float_as_uint(sb[loc]),
                                   __float_as_uint((loc + 1 < 128) ? sb[loc + 1] : 0.0f),
                                   __float_as_uint((loc + 2 < 128) ? sb[loc + 2] : 0.0f), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        fitq_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  }
}

inline void launch_fitq_direct_push_ll16_epilogue(
    cudaStream_t stream, bool use_f16, int world,
    const float* d_proj, int M, int D, int cta_per_row,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* d_epoch_ptr, int sync_id) {
  if (M <= 0 || D <= 0 || world < 2 || world > 4) return;
  const int C = (cta_per_row < 1) ? 1 : ((cta_per_row > 16) ? 16 : cta_per_row);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (world == 2) {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else if (world == 3) {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else {
    if (use_f16) k_fitq_direct_push_ll16_epilogue<true, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_fitq_direct_push_ll16_epilogue<false, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  }
}

}  // namespace axd::kern::gpu
