#pragma once
// Gemma 4 & Multi-Family Dense Transformer CUDA Operators for AmpereXceed-Dense (sm_86 / sm_80).
//
// Includes:
//   - Fused RMSNorm (standard `w`, Gemma `1 + w` unit offset, and weightless V-norm `w == nullptr`)
//   - Per-head QK-Norm + Standard / Proportional RoPE (p-RoPE, NeoX half-split & classic interleaved)
//   - Circular Ring-Buffer SWA KV Write + Global Unified `K == V` (`V = RMSNorm_noweight(K_raw)`) KV Write
//   - Parallel FlashDecoding Attention supporting:
//       * SWA Circular Ring-Buffer (`sliding_window > 0`, `head_dim <= 256`)
//       * Global Unified `K == V` or Standard GQA (`head_dim <= 512`)
//       * Attention logit softcapping (`cap * tanh(score / cap)`)
//       * Chunked Prefill causal masking AND Speculative Tree Ancestry Masking (`uint32_t tree_mask[M]`)!
//   - Fused GeGLU (`GELU_tanh(g) * u`) / SwiGLU (`SiLU(g) * u`)
//   - Fused 3-Way Hybrid Join (`y_gpu + y_cpu` -> optional Post-Norm -> optional `layer_scalar` -> `+ residual`)
//   - Final Logit Softcap + Fast Device Argmax
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kern/arch_policy.cuh"
#include "model/dense_model.h"
#include "multi/dcp_policy.h"
#include "spec/paged_attn_policy.h"
#include "spec/topk_lse_policy.h"

namespace axd::kern::gpu {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float dev_relu(float x) {
  return (x > 0.0f) ? x : 0.0f;
}

// ---- 1. RMSNorm (`M` rows x `D` cols, with optional zero-copy mapped host mirror `y_mapped`) ----
static __global__ void __launch_bounds__(256) k_rmsnorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y + static_cast<size_t>(m) * ldy;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;

  float sq = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xm[i];
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  for (int i = tid; i < D; i += 256) {
    float scale = inv_rms;
    if (w) {
      const float wi = w[i];
      scale *= (add_unit_offset ? (1.0f + wi) : wi);
    }
    const float out_v = xm[i] * scale;
    ym[i] = out_v;
    if (mm) mm[i] = out_v;
  }
}

// ---- 1b. LayerNorm (`(x - mean) * rsqrt(var + eps) * w + b`, for GPT-2 / Falcon / OPT / Phi-2) ----
static __global__ void __launch_bounds__(256) k_layernorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, const float* __restrict__ b,
    int D, float eps,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0) {
  __shared__ float warp_sums[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y + static_cast<size_t>(m) * ldy;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;

  float sum = 0.0f;
  for (int i = tid; i < D; i += 256) sum += xm[i];
  sum = warp_reduce_sum(sum);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_mean = tot / static_cast<float>(D);
  }
  __syncthreads();

  const float mean = s_mean;
  float var = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float d = xm[i] - mean;
    var += d * d;
  }
  var = warp_reduce_sum(var);
  if (lane == 0) warp_sums[warp] = var;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_inv_std = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_std = s_inv_std;
  for (int i = tid; i < D; i += 256) {
    float out_v = (xm[i] - mean) * inv_std;
    if (w) out_v *= w[i];
    if (b) out_v += b[i];
    ym[i] = out_v;
    if (mm) mm[i] = out_v;
  }
}

// ---- 1c. Row-wise Bias Add (`y[m, c] += bias[c]`) & Fused QKV Split ----
static __global__ void __launch_bounds__(256) k_add_bias_rows(
    float* __restrict__ y, int ldy, const float* __restrict__ bias, int M, int cols) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * cols;
  if (idx < total) {
    const int m = idx / cols;
    const int c = idx - m * cols;
    y[static_cast<size_t>(m) * ldy + c] += bias[c];
  }
}

static __global__ void __launch_bounds__(256) k_split_qkv_rows(
    const float* __restrict__ qkv, int M, int q_dim, int kv_dim,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v) {
  const int stride = q_dim + 2 * kv_dim;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * stride;
  if (idx < total) {
    const int m = idx / stride;
    const int c = idx - m * stride;
    const float val = qkv[idx];
    if (c < q_dim) {
      q[static_cast<size_t>(m) * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
      k[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = val;
    } else {
      v[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = val;
    }
  }
}

// Exact HuggingFace Llama-3 smoothstep RoPE frequency scaling (`_compute_llama3_parameters`).
// Zero-overhead no-op when `factor <= 1.0f`.
static __device__ __forceinline__ float apply_llama3_rope_scaling(
    float inv_freq, float factor, float low_freq_factor, float high_freq_factor, int orig_ctx) {
  if (factor <= 1.0f || orig_ctx <= 0 || high_freq_factor <= low_freq_factor || inv_freq <= 0.0f) {
    return inv_freq;
  }
  constexpr float kTwoPi = 6.28318530717958647692f;
  const float f_orig = static_cast<float>(orig_ctx);
  const float wavelen = kTwoPi / inv_freq;
  const float low_freq_wavelen = f_orig / low_freq_factor;
  const float high_freq_wavelen = f_orig / high_freq_factor;
  if (wavelen > low_freq_wavelen) {
    return inv_freq / factor;
  }
  if (wavelen >= high_freq_wavelen) {
    const float smooth = (f_orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
    return (1.0f - smooth) * (inv_freq / factor) + smooth * inv_freq;
  }
  return inv_freq;
}

// ---- 2. Fused Bias + QK-Norm + V-Norm + RoPE / p-RoPE + SWA Ring / Unified K==V Cache Write ----
// Supports arbitrary head_dim <= 512 (1 warp per head!) and BOTH FP16 (`KV_INT8=false`) and
// symmetric per-head INT8 + FP16 scale (`KV_INT8=true`, cutting KV VRAM & KV GDDR bandwidth by ~2x!).
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_and_cache_write(
    float* __restrict__ q,                  // [M, n_head * head_dim] (modified in-place)
    const float* __restrict__ k_raw,        // [M, n_head_kv * head_dim]
    const float* __restrict__ v_raw,        // [M, n_head_kv * head_dim] (nullptr if k_eq_v)
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm_w,     // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,     // [head_dim] or nullptr
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,  // [M] logical sequence position per row
    const int32_t* __restrict__ kv_slots,   // [M] physical slot in cache per row
    void* __restrict__ k_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    void* __restrict__ v_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    __half* __restrict__ k_scale_cache = nullptr,  // [kv_cap_tokens, n_head_kv] when KV_INT8
    __half* __restrict__ v_scale_cache = nullptr,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    const float* __restrict__ d_rope_inv_freq = nullptr,
    float rope_mscale = 1.0f) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const int h = h_all;
      float* qh = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
      float vals[16];
      const int n_per_lane = (head_dim + 31) >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) {
          float v = qh[d] + (bq ? bq[h * head_dim + d] : 0.0f);
          vals[u] = v;
          sq += v * v;
        } else {
          vals[u] = 0.0f;
        }
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
            vals[u] *= inv * nw;
          }
        }
      }
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) qh[d] = vals[u];
      }
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = d_rope_inv_freq
            ? d_rope_inv_freq[pair]
            : apply_llama3_rope_scaling(
                  exp2f(static_cast<float>(2 * pair) * neg_log2_base),
                  rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= rope_mscale;
        s *= rope_mscale;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw) ? (v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim) : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      const int n_per_lane = (head_dim + 31) >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) {
          const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
          kvals[u] = kv;
          sq += kv * kv;
        } else {
          kvals[u] = 0.0f;
        }
      }
      sq = warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
            vvals[u] = vv;
            vsq += vv * vv;
          } else {
            vvals[u] = 0.0f;
          }
        }
        if (has_v_norm) {
          vsq = warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0; u < n_per_lane; ++u) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = 0.0f;
      }

      if constexpr (KV_INT8) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
            vh_dst[d] = static_cast<int8_t>(qv);
          }
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) vh_dst[d] = __float2half_rn(vvals[u]);
        }
      }

      if (k_norm_w) {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
            kvals[u] *= inv_k_rms * nw;
          }
        }
      }
      __shared__ float k_smem[8][512];
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) k_smem[warp][d] = kvals[u];
      }
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = d_rope_inv_freq
            ? d_rope_inv_freq[pair]
            : apply_llama3_rope_scaling(
                  exp2f(static_cast<float>(2 * pair) * neg_log2_base),
                  rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= rope_mscale;
        s *= rope_mscale;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = k_smem[warp][i0], x1 = k_smem[warp][i1];
        k_smem[warp][i0] = x0 * c - x1 * s;
        k_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (KV_INT8) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) kamax = fmaxf(kamax, fabsf(k_smem[warp][d]));
        }
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv)));
            kh_dst[d] = static_cast<int8_t>(qk);
          }
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) kh_dst[d] = __float2half_rn(k_smem[warp][d]);
        }
      }
    }
  }
}

// Fast Zero-SMEM Register-Only `head_dim == 128` QK-Norm + NeoX RoPE + KV Cache Write (`30` regs, `1.7x` faster!)
// Optional `q_in != q_out` + `ld_q_in`/`ld_kv_in` supports reading directly from a single contiguous `[M, Q+K+V+Gate]`
// prefill GEMM output buffer while writing compact `[M, n_head*128]` prepped Q for FlashPrefill.
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_d128_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv, int rope_dim,
    float neg_log2_base_over_denom, float rms_eps, bool norm_add_unit,
    bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 128;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 128;

  const float f0 = (rope_dim > 0)
      ? apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_denom),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx)
      : 0.0f;
  const float f1 = (rope_dim > 0)
      ? apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_denom),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx)
      : 0.0f;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 128;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 128;
      float v0 = qh_in[lane], v1 = qh_in[lane + 32], v2 = qh_in[lane + 64], v3 = qh_in[lane + 96];
      if (q_norm_w) {
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + q_norm_w[lane])      : q_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + q_norm_w[lane + 32]) : q_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + q_norm_w[lane + 64]) : q_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + q_norm_w[lane + 96]) : q_norm_w[lane + 96];
        v0 *= inv * nw0; v1 *= inv * nw1; v2 *= inv * nw2; v3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        qh_out[lane]      = v0 * c0 - v2 * s0;
        qh_out[lane + 64] = v2 * c0 + v0 * s0;
        qh_out[lane + 32] = v1 * c1 - v3 * s1;
        qh_out[lane + 96] = v3 * c1 + v1 * s1;
      } else {
        qh_out[lane] = v0; qh_out[lane + 32] = v1; qh_out[lane + 64] = v2; qh_out[lane + 96] = v3;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      const float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];

      if constexpr (KV_INT8) {
        float vamax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
        vd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * v_inv))));
        vd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * v_inv))));
        vd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v2 * v_inv))));
        vd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v3 * v_inv))));
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
        vd[lane]      = __float2half_rn(v0);
        vd[lane + 32] = __float2half_rn(v1);
        vd[lane + 64] = __float2half_rn(v2);
        vd[lane + 96] = __float2half_rn(v3);
      }

      if (k_norm_w) {
        float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + k_norm_w[lane])      : k_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + k_norm_w[lane + 32]) : k_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + k_norm_w[lane + 64]) : k_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + k_norm_w[lane + 96]) : k_norm_w[lane + 96];
        k0 *= inv * nw0; k1 *= inv * nw1; k2 *= inv * nw2; k3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        const float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
        const float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;
        k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3;
      }
      if constexpr (KV_INT8) {
        float kamax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
        kd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k0 * k_inv))));
        kd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k1 * k_inv))));
        kd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k2 * k_inv))));
        kd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k3 * k_inv))));
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
        kd[lane]      = __float2half_rn(k0);
        kd[lane + 32] = __float2half_rn(k1);
        kd[lane + 64] = __float2half_rn(k2);
        kd[lane + 96] = __float2half_rn(k3);
      }
    }
  }
}

template <bool KV_INT8 = false>
inline void launch_qkv_prep_and_cache_write(
    cudaStream_t stream, int prep_grid,
    float* q, const float* k_raw, const float* v_raw,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm_w, const float* k_norm_w,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* positions, const int32_t* kv_slots,
    void* k_cache_raw, void* v_cache_raw,
    __half* k_scale_cache = nullptr, __half* v_scale_cache = nullptr,
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    const float* d_rope_inv_freq = nullptr, float rope_mscale = 1.0f) {
  if (head_dim == 128 && (rope_dim == 0 || rope_dim == 128) && rope_neox && !rope_proportional &&
      !bq && !bk && !bv && !k_eq_v && !has_v_norm && v_raw != nullptr &&
      d_rope_inv_freq == nullptr && rope_mscale == 1.0f) {
    const float neg_log2 = (rope_dim > 0 && rope_base > 0.0f) ? (-std::log2(rope_base) / 128.0f) : 0.0f;
    k_qkv_prep_d128_fast<KV_INT8><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
        neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
    return;
  }
  k_qkv_prep_and_cache_write<KV_INT8><<<prep_grid, 256, 0, stream>>>(
      q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
      rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
      d_rope_inv_freq, rope_mscale);
}

// Fast Specialized `head_dim == 128` Online-Softmax Multi-Warp FlashDecoding (`4.7 KiB` SMEM vs `18.5 KiB`,
// `o_acc[4]` vs `o_acc[16]`, `__expf` Volta SFU, ZERO integer `%` inside KV loop -> 2-3x faster Decode/Tree Attention!):
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention_d128(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[128];
  __shared__ int8_t s_q_i8[128];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  if (tid < 128) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) qmax = fmaxf(qmax, fabsf(s_q[u * 32 + lane]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int d = u * 32 + lane;
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  int32_t qp = 0;
  float q_reg[4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    qp = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) q_reg[u] = s_q[u * 32 + lane];
  }

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * 128;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
      int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      dot = static_cast<float>(qk_i32) * (__half2float(__ldg(&k_scale_cache[head_idx])) * q_attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(__ldg(&v_scale_cache[head_idx]));
      l_sum = l_sum * alpha + beta;

      const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      const char4 vb = *reinterpret_cast<const char4*>(&vw);
      o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
#pragma unroll
      for (int u = 0; u < 4; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  if (block_table != nullptr) {
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      const int bid = block_table[t >> 4];
      if (bid >= 0) attend_slot((bid << 4) + (t & 15));
    }
  } else if (hist_begin + warp < hist_end) {
    int slot = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(slot);
      slot += kWarps;
      if (is_sliding && slot >= ring_mod) slot -= ring_mod;
    }
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < M; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[j];
      } else if (block_table) {
        const int pj = positions[j];
        const int bid = block_table[pj >> 4];
        if (bid < 0) continue;
        slot = (bid << 4) + (pj & 15);
      } else {
        slot = is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if constexpr (KV_INT8) {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][lane * 4 + u] = o_acc[u];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
      dst[d] = val * inv_sum;
    }
  }
}

// ---- 3. Online-Softmax Multi-Warp FlashDecoding with SWA Ring + Speculative Tree Ancestry Mask ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention(
    const float* __restrict__ q,            // [M, n_head * head_dim]
    const void* __restrict__ k_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    const void* __restrict__ v_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ int8_t s_q_i8[512];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
      for (int d = lane; d < head_dim; d += 32) qmax = fmaxf(qmax, fabsf(s_q[d]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax / 127.0f) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  const int n_per_lane = (head_dim + 31) >> 5;
  const bool vec_dp4a = KV_INT8 && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    if (head_dim == 512) {
      qp4 = reinterpret_cast<const int4*>(s_q_i8)[lane];
    } else if (head_dim == 256) {
      const int2 qp2 = reinterpret_cast<const int2*>(s_q_i8)[lane];
      qp4.x = qp2.x;
      qp4.y = qp2.y;
    } else if (head_dim == 128) {
      qp4.x = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
    }
  }

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      if (vec_dp4a) {
        int32_t qk_i32 = 0;
        if (head_dim == 512) {
          const int4 kw = reinterpret_cast<const int4*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
          qk_i32 = __dp4a(qp4.z, kw.z, qk_i32);
          qk_i32 = __dp4a(qp4.w, kw.w, qk_i32);
        } else if (head_dim == 256) {
          const int2 kw = reinterpret_cast<const int2*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
        } else {
          const int32_t kw = reinterpret_cast<const int32_t*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw, 0);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
        }
        dot = static_cast<float>(qk_i32) * (__half2float(k_scale_cache[head_idx]) * q_attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;

        auto acc_v32 = [&](int base, int32_t vw) {
          const char4 vb = *reinterpret_cast<const char4*>(&vw);
          o_acc[base + 0] = o_acc[base + 0] * alpha + beta_vs * static_cast<float>(vb.x);
          o_acc[base + 1] = o_acc[base + 1] * alpha + beta_vs * static_cast<float>(vb.y);
          o_acc[base + 2] = o_acc[base + 2] * alpha + beta_vs * static_cast<float>(vb.z);
          o_acc[base + 3] = o_acc[base + 3] * alpha + beta_vs * static_cast<float>(vb.w);
        };
        if (head_dim == 512) {
          const int4 vw = reinterpret_cast<const int4*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
          acc_v32(8, vw.z);
          acc_v32(12, vw.w);
        } else if (head_dim == 256) {
          const int2 vw = reinterpret_cast<const int2*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
        } else {
          const int32_t vw = reinterpret_cast<const int32_t*>(vh)[lane];
          acc_v32(0, vw);
        }
        m_max = m_new;
      } else {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) dot += s_q[d] * static_cast<float>(kh[d]);
        }
        dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
        }
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  // 1) Attend to committed prefix history `[hist_begin, hist_end)`.
  // Caution with SWA ring buffer: during speculative window M, slots for window rows are placed in dedicated
  // scratch slots `[sliding_window .. sliding_window + M)` when `is_sliding`, so committed history `[hist_begin, hist_end)`
  // at `t % sliding_window` is NEVER overwritten before commit!
  const int ring_mod = kv_ring_cap;
  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot;
    if (block_table != nullptr) {
      const int bid = block_table[t >> 4];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    } else {
      slot = is_sliding ? (t % ring_mod) : t;
    }
    attend_slot(slot);
  }

  // 2) Attend to in-window tokens `j in [0, M)`.
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < M; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[j];
      } else if (block_table) {
        const int pj = positions[j];
        const int bid = block_table[pj >> 4];
        if (bid < 0) continue;
        slot = (bid << 4) + (pj & 15);
      } else {
        slot = is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if (vec_dp4a) {
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][lane * n_per_lane + u] = o_acc[u];
    }
  } else {
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) s_out[warp][d] = o_acc[u];
    }
  }
  __syncthreads();

  // Merge 8 warps on Warp 0 via exact LogSumExp.
  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) {
        float val = 0.0f;
        for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
        dst[d] = val * inv_sum;
      }
    }
  }
}

// Exact 0x6400 PRMT + HADD2 + HMUL2 vector INT8 -> scaled FP16x8 conversion:
// Subtracting 1152.0 BEFORE scaling avoids the ~0.5 ULP(1152*sc) ~= 0.5*sc bias of pre-scaled FMA!
__device__ __forceinline__ uint4 int8x8_to_half8_scaled(uint2 raw8, __half2 sc_h2) {
  const uint32_t u0 = raw8.x ^ 0x80808080u;
  const uint32_t u1 = raw8.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;  // FP16(+1024.0)
  const uint32_t nb_u = 0xE480E480u;   // FP16(-1152.0 = -(1024 + 128)), exact!
  const __half2 neg_bias = *reinterpret_cast<const __half2*>(&nb_u);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), neg_bias), sc_h2);
  out.h2[1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), neg_bias), sc_h2);
  out.h2[2] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), neg_bias), sc_h2);
  out.h2[3] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), neg_bias), sc_h2);
  return out.u4;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void fa_mma_m8n8k4_rc(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa_mma_m8n8k4_rr(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

// ---- 3a. Volta sm_70 Zero-Spill (`STACK:0`) XOR-Swizzled `m8n8k4` FlashPrefill GQA (`head_dim == 128`, `kBQ=128, kBK=32`, 8 warps) ----
// 8 warps x 16 Q rows/warp = 128 Q rows/CTA (2x less HBM2 KV traffic, 16 warps/SM occupancy!),
// Reverse causal tile scheduling (longest tiles launch first -> zero tail-wave idling),
// XOR-swizzled exact 48.0 KiB SMEM (0-way bank conflicts on Q, K, V, and P -> 2 CTAs/SM on Volta 96 KiB SMEM).
__device__ __forceinline__ int fa_sw128(int r) {
  return (r & 1) | (((r >> 3) & 3) << 1) | (((r >> 1) & 1) << 3);
}
__device__ __forceinline__ int fa_a128(int r, int k) {
  return r * 128 + ((((k >> 2) ^ fa_sw128(r)) << 2) | (k & 3));
}
__device__ __forceinline__ int fa_a32(int r, int k) {
  return r * 32 + ((((k >> 2) ^ ((r >> 1) & 1)) << 2) | (k & 3));
}
__device__ __forceinline__ uint2 fa_l128(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a128(r, k));
}
__device__ __forceinline__ uint2 fa_l32(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a32(r, k));
}

struct alignas(16) FlashPrefillSm70D128Smem {
  __half q[128 * 128];   // 32,768 B (fa_a128)
  __half kv[32 * 128];   //  8,192 B (fa_a128)
  __half p[128 * 32];    //  8,192 B (fa_a32)
};
static_assert(sizeof(FlashPrefillSm70D128Smem) == 49152, "FlashPrefillSm70D128Smem must be exact 48 KiB for 2 CTAs/SM");

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m8n8k4_d128_sm70(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm70D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Y-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage Q[128][128] into XOR-swizzled sm.q (16 iterations/thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 4); idx += 256) {
    const int rq = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int flat_q = base_flat_q + rq;
    uint2 dst_u2 = make_uint2(0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qv = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d4));
      __half2 h0 = __floats2half2_rn(qv.x, qv.y);
      __half2 h1 = __floats2half2_rn(qv.z, qv.w);
      dst_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint2*>(sm.q + fa_a128(rq, d4)) = dst_u2;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  float o_acc[2][4][8];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh)
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[qh][g][i] = 0.0f;

  float row_ma[2] = {-1e30f, -1e30f};
  float row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-1e30f, -1e30f};
  float row_lb[2] = {0.0f, 0.0f};

  const int t_begin = (cta_t_start / kBK) * kBK;
  const bool no_softcap = (softcap <= 0.0f);

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    const int v_d8 = (tid & 15) << 3;
    // 1. Load K[32][128] into XOR-swizzled sm.kv (2 vectors/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(kv4.x, kv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Q * K^T (2x1 K-reuse across qh=0,1; 0 bank conflicts).
    const int qp = (lane >> 2) & 3;
    const int j_row = (lane & 3) + 4 * (lane >> 4);
    float s_acc[2][8] = {};
#pragma unroll 8
    for (int ks = 0; ks < kD / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 kb  = fa_l128(sm.kv, qp * 8 + j_row, kk);
      const uint2 qa0 = fa_l128(sm.q, warp * 16 + j_row, kk);
      const uint2 qa1 = fa_l128(sm.q, warp * 16 + 8 + j_row, kk);
      fa_mma_m8n8k4_rc(s_acc[0], qa0.x, qa0.y, kb.x, kb.y);
      fa_mma_m8n8k4_rc(s_acc[1], qa1.x, qa1.y, kb.x, kb.y);
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before softmax.
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(vv4.x, vv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(vv4.z, vv4.w);
    }

    // 4. Online Softmax + write XOR-swizzled sm.p[128][32].
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const int ra = (lane & 1) + 4 * (lane >> 4);
    const int p_c0 = qp * 8 + (lane & 2);
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      float sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3;
      float lma, lmb;
      if (all_in_win) {
        sa0 = s_acc[qh][0] * attn_scale; sa1 = s_acc[qh][1] * attn_scale;
        sa2 = s_acc[qh][4] * attn_scale; sa3 = s_acc[qh][5] * attn_scale;
        sb0 = s_acc[qh][2] * attn_scale; sb1 = s_acc[qh][3] * attn_scale;
        sb2 = s_acc[qh][6] * attn_scale; sb3 = s_acc[qh][7] * attn_scale;
        lma = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
        lmb = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
      } else {
        const int fqa = warp_flat_base + qh * 8 + ra;
        const int fqb = fqa + 2;
        const bool vqa = (fqa < total_q);
        const bool vqb = (fqb < total_q);
        const int pqa = vqa ? (prefix_len + (fqa / gqa)) : -1;
        const int pqb = vqb ? (prefix_len + (fqb / gqa)) : -1;
        const int mpa = is_sliding ? max(0, pqa - sliding_window + 1) : 0;
        const int mpb = is_sliding ? max(0, pqb - sliding_window + 1) : 0;
        const int c_base = t0 + p_c0;
        const int c_off[4] = {0, 1, 4, 5};
        float sa_t[4], sb_t[4];
        lma = -1e30f; lmb = -1e30f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx_a = (k < 2) ? k : (k + 2);
          const int t = c_base + c_off[k];
          if (vqa && t < cta_t_end && t >= mpa && t <= pqa) {
            float v = s_acc[qh][idx_a] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sa_t[k] = v; lma = fmaxf(lma, v);
          } else {
            sa_t[k] = -1e30f;
          }
          if (vqb && t < cta_t_end && t >= mpb && t <= pqb) {
            float v = s_acc[qh][idx_a + 2] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sb_t[k] = v; lmb = fmaxf(lmb, v);
          } else {
            sb_t[k] = -1e30f;
          }
        }
        sa0 = sa_t[0]; sa1 = sa_t[1]; sa2 = sa_t[2]; sa3 = sa_t[3];
        sb0 = sb_t[0]; sb1 = sb_t[1]; sb2 = sb_t[2]; sb3 = sb_t[3];
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 4));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 8));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 4));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 8));

      const float new_ma = fmaxf(row_ma[qh], lma);
      const float new_mb = fmaxf(row_mb[qh], lmb);
      const float alpha_a = (new_ma > row_ma[qh] && row_la[qh] > 0.0f) ? __expf(row_ma[qh] - new_ma) : 1.0f;
      const float alpha_b = (new_mb > row_mb[qh] && row_lb[qh] > 0.0f) ? __expf(row_mb[qh] - new_mb) : 1.0f;
      if (alpha_a != 1.0f || alpha_b != 1.0f) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          o_acc[qh][g][0] *= alpha_a; o_acc[qh][g][1] *= alpha_a; o_acc[qh][g][4] *= alpha_a; o_acc[qh][g][5] *= alpha_a;
          o_acc[qh][g][2] *= alpha_b; o_acc[qh][g][3] *= alpha_b; o_acc[qh][g][6] *= alpha_b; o_acc[qh][g][7] *= alpha_b;
        }
      }
      float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
      if (all_in_win) {
        pa0 = __expf(sa0 - new_ma); pa1 = __expf(sa1 - new_ma);
        pa2 = __expf(sa2 - new_ma); pa3 = __expf(sa3 - new_ma);
        pb0 = __expf(sb0 - new_mb); pb1 = __expf(sb1 - new_mb);
        pb2 = __expf(sb2 - new_mb); pb3 = __expf(sb3 - new_mb);
      } else {
        pa0 = (sa0 > -1e29f && new_ma > -1e29f) ? __expf(sa0 - new_ma) : 0.0f;
        pa1 = (sa1 > -1e29f && new_ma > -1e29f) ? __expf(sa1 - new_ma) : 0.0f;
        pa2 = (sa2 > -1e29f && new_ma > -1e29f) ? __expf(sa2 - new_ma) : 0.0f;
        pa3 = (sa3 > -1e29f && new_ma > -1e29f) ? __expf(sa3 - new_ma) : 0.0f;
        pb0 = (sb0 > -1e29f && new_mb > -1e29f) ? __expf(sb0 - new_mb) : 0.0f;
        pb1 = (sb1 > -1e29f && new_mb > -1e29f) ? __expf(sb1 - new_mb) : 0.0f;
        pb2 = (sb2 > -1e29f && new_mb > -1e29f) ? __expf(sb2 - new_mb) : 0.0f;
        pb3 = (sb3 > -1e29f && new_mb > -1e29f) ? __expf(sb3 - new_mb) : 0.0f;
      }
      const int pr_a = warp * 16 + qh * 8 + ra;
      const int pr_b = pr_a + 2;
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0))     = __floats2half2_rn(pa0, pa1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0 + 4)) = __floats2half2_rn(pa2, pa3);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0))     = __floats2half2_rn(pb0, pb1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0 + 4)) = __floats2half2_rn(pb2, pb3);

      float pa_sum = (pa0 + pa1) + (pa2 + pa3);
      float pb_sum = (pb0 + pb1) + (pb2 + pb3);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 4);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 8);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 4);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 8);
      row_ma[qh] = new_ma; row_la[qh] = row_la[qh] * alpha_a + pa_sum;
      row_mb[qh] = new_mb; row_lb[qh] = row_lb[qh] * alpha_b + pb_sum;
    }
    __syncthreads();

    // 5. P * V (2x4 V-reuse across qh=0,1; 0 bank conflicts on both sm.p and sm.kv!).
    const int bk_row = lane & 3;
    const int bn_off = 4 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kBK / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 pa0 = fa_l32(sm.p, warp * 16 + j_row, kk);
      const uint2 pa1 = fa_l32(sm.p, warp * 16 + 8 + j_row, kk);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int d_col = g * 32 + qp * 8 + bn_off;
        const uint2 vb = fa_l128(sm.kv, kk + bk_row, d_col);
        fa_mma_m8n8k4_rr(o_acc[0][g], pa0.x, pa0.y, vb.x, vb.y);
        fa_mma_m8n8k4_rr(o_acc[1][g], pa1.x, pa1.y, vb.x, vb.y);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize and store both Q-halves.
  const int qp_e = (lane >> 2) & 3;
  const int ra_e = (lane & 1) + 4 * (lane >> 4);
  const int pc0_e = qp_e * 8 + (lane & 2);
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const float inv_la = (row_la[qh] > 0.0f) ? (1.0f / row_la[qh]) : 0.0f;
    const float inv_lb = (row_lb[qh] > 0.0f) ? (1.0f / row_lb[qh]) : 0.0f;
    const int fqa = warp_flat_base + qh * 8 + ra_e;
    const int fqb = fqa + 2;
    const bool vqa = (fqa < total_q);
    const bool vqb = (fqb < total_q);
    const int qa_m = vqa ? (fqa / gqa) : 0;
    const int qa_h = vqa ? (hkv * gqa + (fqa - qa_m * gqa)) : 0;
    const int qb_m = vqb ? (fqb / gqa) : 0;
    const int qb_h = vqb ? (hkv * gqa + (fqb - qb_m * gqa)) : 0;
    float* out_a = attn_out + (static_cast<size_t>(qa_m) * n_head + qa_h) * kD;
    float* out_b = attn_out + (static_cast<size_t>(qb_m) * n_head + qb_h) * kD;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int c0 = g * 32 + pc0_e;
      if (vqa) {
        out_a[c0 + 0] = o_acc[qh][g][0] * inv_la; out_a[c0 + 1] = o_acc[qh][g][1] * inv_la;
        out_a[c0 + 4] = o_acc[qh][g][4] * inv_la; out_a[c0 + 5] = o_acc[qh][g][5] * inv_la;
      }
      if (vqb) {
        out_b[c0 + 0] = o_acc[qh][g][2] * inv_lb; out_b[c0 + 1] = o_acc[qh][g][3] * inv_lb;
        out_b[c0 + 4] = o_acc[qh][g][6] * inv_lb; out_b[c0 + 5] = o_acc[qh][g][7] * inv_lb;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache;
#endif
}

// ---- 3a-sm86. Ampere sm_80 / sm_86+ Pipelined Double-Buffered `mma.m16n8k16` FlashPrefill GQA (`head_dim == 128`, `kBQ=128, kBK=32`) ----
// - `48.0 KiB` static SMEM (`32 KiB Q + 2x8 KiB double-buffered KV`, 0-way 16B XOR swizzle) -> 2 CTAs/SM (`96 KiB <= 100 KiB`)!
// - 2x fewer `__syncthreads()` (`4 -> 2`/tile) + true software-pipelined DRAM K/V prefetch overlapping all 64 Tensor Core MMAs!
// - Consumer `sm_86`/`sm_89`: full-rate `142 TFLOPS` `mma.m16n8k16.f16.f16` per 32-token tile + exact FP32 running `o_acc` + `exp2f`!
// - Datacenter `sm_80` (A100): full-rate `312 TFLOPS` `mma.m16n8k16.f32.f16` + double-buffered KV + `exp2f`!
__device__ __forceinline__ int fa86_a128_16B(int r, int c8) {
  return r * 128 + ((c8 ^ (r & 7)) << 3);
}

struct alignas(16) FlashPrefillSm86D128Smem {
  __half q[128 * 128];     // 32,768 B (16B XOR-swizzled via fa86_a128_16B)
  __half kv[2][32 * 128];  // 16,384 B (stage 0 = K, stage 1 = V -> 2 syncs/tile!)
};
static_assert(sizeof(FlashPrefillSm86D128Smem) == 49152, "FlashPrefillSm86D128Smem must be exact 48 KiB");

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  static constexpr float kLog2e = 1.4426950408889634f;
#if (__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 890)
  static constexpr bool kFastF16Acc = true;
#else
  static constexpr bool kFastF16Acc = false;
#endif

  __shared__ FlashPrefillSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Y-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3
  const bool no_softcap = (softcap <= 0.0f);
  const float q_scale = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;

  // Stage Q[128][128] into 16B XOR-swizzled sm.q (`8` iterations/thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_scale, qv0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_scale, qv0.w * q_scale);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_scale, qv1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_scale, qv1.w * q_scale);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  struct RawKvI8 { uint2 r[2]; __half s[2]; };
  auto issue_kv_i8 = [&](int t_tile, const void* raw_ptr, const __half* sc_ptr, RawKvI8& dst) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int t = t_tile + (tid >> 4) + u * 16;
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          dst.s[u] = __float2half_rn(0.0f);
          dst.r[u] = make_uint2(0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        dst.s[u] = __ldg(&sc_ptr[head_idx]);
        dst.r[u] = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(raw_ptr) + elem_off));
      }
    }
  };
  auto store_kv_i8 = [&](int stage, int t_tile, const RawKvI8& src) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const uint4 kv4 = (t < cta_t_end) ? int8x8_to_half8_scaled(src.r[u], __half2half2(src.s[u]))
                                        : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm.kv[stage] + fa86_a128_16B(k, kv_c8)) = kv4;
    }
  };
  auto issue_kv_f16_async = [&](int stage, int t_tile, const void* raw_ptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const int bid = (t < cta_t_end && block_table) ? block_table[t >> 4] : 0;
      const bool valid = (t < cta_t_end) && (!block_table || bid >= 0);
      const int slot = valid ? (block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t)) : 0;
      const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * kD + kv_d8;
      const uint32_t dst_sm = static_cast<uint32_t>(__cvta_generic_to_shared(
          sm.kv[stage] + fa86_a128_16B(k, kv_c8)));
      const uint4* src_ptr = reinterpret_cast<const uint4*>(static_cast<const __half*>(raw_ptr) + elem_off);
      const int cbytes = valid ? 16 : 0;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst_sm), "l"(src_ptr), "r"(cbytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (t_begin < cta_t_end) {
    if constexpr (KV_INT8) {
      RawKvI8 k0;
      issue_kv_i8(t_begin, k_cache_raw, k_scale_cache, k0);
      store_kv_i8(0, t_begin, k0);
    } else {
      issue_kv_f16_async(0, t_begin, k_cache_raw);
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
  }

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Issue V[t0] DRAM loads BEFORE Q*K^T so V latency hides completely behind all 32 Q*K^T MMAs!
    RawKvI8 v_raw;
    if constexpr (KV_INT8) {
      issue_kv_i8(t0, v_cache_raw, v_scale_cache, v_raw);
    } else {
      issue_kv_f16_async(1, t0, v_cache_raw);
    }

    // 2. Q[16, 128] * K[32, 128]^T from sm.kv[0] -> s_acc[4][4]!
    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t sh[4][2] = {};
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
        s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
      }
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
    }

    // 3. Unpack V[t0] into sm.kv[1] (disjoint from sm.kv[0] -> NO __syncthreads() needed yet!).
    if constexpr (KV_INT8) {
      store_kv_i8(1, t0, v_raw);
    }

    // 4. 100%-in-register Online Softmax using native `exp2f` (1 MUFU.EX2 per score!).
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const float sc_log2 = attn_scale * kLog2e;
    (void)sc_log2;
    float lma = -1e30f;
    float lmb = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if constexpr (!kFastF16Acc) {
          s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
          s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
        }
        lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
        lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
      }
    } else {
      const int pos_lo = vq_lo ? (prefix_len + (fq_lo / gqa)) : -1;
      const int pos_hi = vq_hi ? (prefix_len + (fq_hi / gqa)) : -1;
      const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
      const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
      auto eval_s = [&](float raw_s) -> float {
        if constexpr (kFastF16Acc) {
          return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
        } else {
          if (no_softcap) return raw_s * sc_log2;
          return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
        }
      };
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tc0 = t0 + n * 8 + 2 * t_id;
        const int tc1 = tc0 + 1;
        if (vq_lo && tc0 < cta_t_end && tc0 >= min_p_lo && tc0 <= pos_lo) {
          const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][0] = -1e30f; }
        if (vq_lo && tc1 < cta_t_end && tc1 >= min_p_lo && tc1 <= pos_lo) {
          const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][1] = -1e30f; }
        if (vq_hi && tc0 < cta_t_end && tc0 >= min_p_hi && tc0 <= pos_hi) {
          const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][2] = -1e30f; }
        if (vq_hi && tc1 < cta_t_end && tc1 >= min_p_hi && tc1 <= pos_hi) {
          const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][3] = -1e30f; }
      }
    }

    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

    const float new_m_lo = fmaxf(row_m_lo, lma);
    const float new_m_hi = fmaxf(row_m_hi, lmb);
    const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
    const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
    if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
        o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
      }
    }

    float pa_sum = 0.0f;
    float pb_sum = 0.0f;
    uint32_t p_a[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int n0 = 2 * kh;
      const int n1 = n0 + 1;
      float p00, p01, p02, p03, p10, p11, p12, p13;
      if (all_in_win) {
        p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
        p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
        p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
        p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
      } else {
        p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
        p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
        p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
        p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
        p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
        p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
        p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
        p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
      }
      pa_sum += (p00 + p01) + (p10 + p11);
      pb_sum += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
    row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
    row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;

    if constexpr (!KV_INT8) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();  // Barrier #1: V[t0] ready in sm.kv[1], and all warps done reading sm.kv[0]!

    // 5. Issue K[t0+kBK] DRAM loads BEFORE P*V so K latency hides completely behind all 32 P*V MMAs!
    const bool has_next = (t0 + kBK < cta_t_end);
    RawKvI8 k_raw;
    if (has_next) {
      if constexpr (KV_INT8) {
        issue_kv_i8(t0 + kBK, k_cache_raw, k_scale_cache, k_raw);
      } else {
        issue_kv_f16_async(0, t0 + kBK, k_cache_raw);
      }
    }

    // 6. P[16, 32] * V[32, 128] from sm.kv[1] -> o_acc[16][4]!
    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int vc = 2 * d16 + q_hi_c8;
        uint32_t vb[4];
        uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(lane & 15, vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(16 + (lane & 15), vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
        const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
        o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
        o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
      }
    } else {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int vr = kh * 16 + (lane & 15);
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vb[4];
          const int vc = 2 * d16 + q_hi_c8;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(vr, vc));
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
        }
      }
    }

    if (has_next) {
      if constexpr (KV_INT8) {
        store_kv_i8(0, t0 + kBK, k_raw);
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();  // Barrier #2: K[t0+kBK] ready in sm.kv[0], and all warps done reading sm.kv[1]!
    }
  }

  // Epilogue: normalize & write directly from registers via coalesced float2 stores!
  const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
  const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
  if (vq_lo) {
    const int q_m = fq_lo / gqa;
    const int q_h = hkv * gqa + (fq_lo - q_m * gqa);
    float* out_lo = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
    }
  }
  if (vq_hi) {
    const int q_m = fq_hi / gqa;
    const int q_h = hkv * gqa + (fq_hi - q_m * gqa);
    float* out_hi = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

// ---- 3a-spec. Ampere sm_80/sm_86 Tensor-Core GQA SpecDecode/Tree FlashAttention + GQA-Shared M=1 FlashDecoding ----
// 100% CUDA-Graph safe (`d_prefix_len_ptr`, `d_positions`, `d_kv_slots`, `d_tree_mask`, SWA ring wrap, INT8 & FP16 KV)!
struct FlashSpecScratch {
  static constexpr int kMaxQ = 1024;     // Covers M*n_head up to 1024 (e.g. M=16*64, M=32*32)
  static constexpr int kMaxSplits = 16;  // 8.0 MiB static partial_o scratch -> saturates 82-SM RTX 3090!
  float* d_part_o = nullptr;             // [kMaxQ, kMaxSplits, 128]
  float* d_part_m = nullptr;             // [kMaxQ, kMaxSplits]
  float* d_part_l = nullptr;             // [kMaxQ, kMaxSplits]
};

inline FlashSpecScratch get_flash_spec_scratch(cudaStream_t stream) {
  static FlashSpecScratch per_dev[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  auto& sc = per_dev[dev];
  if (sc.d_part_o && sc.d_part_m && sc.d_part_l) return sc;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return {};
  }
  const size_t q_s = static_cast<size_t>(FlashSpecScratch::kMaxQ) * FlashSpecScratch::kMaxSplits;
  if (cudaMalloc(&sc.d_part_o, q_s * 128u * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&sc.d_part_m, q_s * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&sc.d_part_l, q_s * sizeof(float)) == cudaSuccess) {
    return sc;
  }
  if (sc.d_part_o) { (void)cudaFree(sc.d_part_o); sc.d_part_o = nullptr; }
  if (sc.d_part_m) { (void)cudaFree(sc.d_part_m); sc.d_part_m = nullptr; }
  if (sc.d_part_l) { (void)cudaFree(sc.d_part_l); sc.d_part_l = nullptr; }
  (void)cudaGetLastError();
  return {};
}

static __global__ void __launch_bounds__(256) k_flash_spec_combine_d128(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int total_q_rows, int n_splits,
    float* __restrict__ attn_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_idx = static_cast<int>(blockIdx.x) * 8 + warp;
  if (q_idx >= total_q_rows) return;

  const size_t ml_base = static_cast<size_t>(q_idx) * n_splits;
  float g_max = -1e30f;
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) g_max = fmaxf(g_max, __ldg(part_m + ml_base + s));
  }
  float g_sum = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* po_base = reinterpret_cast<const float4*>(part_o + ml_base * 128u);
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) {
      const float w = __expf(__ldg(part_m + ml_base + s) - g_max);
      g_sum += ls * w;
      if (w > 0.0f) {
        const float4 v = __ldg(po_base + static_cast<size_t>(s) * 32u + lane);
        acc.x = __fmaf_rn(v.x, w, acc.x);
        acc.y = __fmaf_rn(v.y, w, acc.y);
        acc.z = __fmaf_rn(v.z, w, acc.z);
        acc.w = __fmaf_rn(v.w, w, acc.w);
      }
    }
  }
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  reinterpret_cast<float4*>(attn_out + static_cast<size_t>(q_idx) * 128u)[lane] =
      make_float4(acc.x * inv_sum, acc.y * inv_sum, acc.z * inv_sum, acc.w * inv_sum);
}

struct alignas(16) FlashSpecSm86D128Smem {
  __half q[64 * 128];   // 16,384 B (16B XOR-swizzled via fa86_a128_16B)
  __half kv[32 * 128];  //  8,192 B (16B XOR-swizzled via fa86_a128_16B)
  int32_t s_pos[32];    //    128 B
  int32_t s_slot[32];   //    128 B
  uint32_t s_mask[32];  //    128 B
};

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(128, 3) k_flash_spec_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashSpecSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;

  if (tid < M) {
    sm.s_pos[tid] = positions[tid];
    if (kv_slots) {
      sm.s_slot[tid] = kv_slots[tid];
    } else if (block_table) {
      const int p = positions[tid];
      const int bid = block_table[p >> 4];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (p & 15)) : -1;
    } else {
      sm.s_slot[tid] = is_sliding ? ((eff_prefix_len + tid) % kv_ring_cap) : (eff_prefix_len + tid);
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  // Fast exit for idle splits when history is short!
  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  // Stage Q[64][128] into 16B XOR-swizzled sm.q (8 uint4/thread).
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
  static constexpr bool kFastF16Acc = true;
#else
  static constexpr bool kFastF16Acc = false;
#endif
  const bool no_softcap = (softcap <= 0.0f);
  const float q_pre = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_pre, qv0.y * q_pre);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_pre, qv0.w * q_pre);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_pre, qv1.y * q_pre);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_pre, qv1.w * q_pre);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);
  const int qm_lo = vq_lo ? (fq_lo / gqa) : 0;
  const int qm_hi = vq_hi ? (fq_hi / gqa) : 0;
  const int pos_lo = vq_lo ? sm.s_pos[qm_lo] : -1;
  const int pos_hi = vq_hi ? sm.s_pos[qm_hi] : -1;
  const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
  const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
  const uint32_t mask_lo = (tree_mask && vq_lo) ? sm.s_mask[qm_lo] : 0u;
  const uint32_t mask_hi = (tree_mask && vq_hi) ? sm.s_mask[qm_hi] : 0u;

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const float sc_log2 = attn_scale * kLog2e;
  (void)sc_log2;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  const bool warp_active = (warp_flat_base < total_q);

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis_lo_fn, auto&& vis_hi_fn, bool fast_all_in_win) {
    // 1. Load K[32][128] into sm.kv (4 uint4/thread for 128 threads).
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = kv4;
    }
    __syncthreads();

    // 2. Q[16, 128] * K[32, 128]^T -> s_acc[4][4] via ldmatrix.x4 + full-rate mma.m16n8k16 (skip inactive warps for M=1!).
    float s_acc[4][4];
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t sh[4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
          s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
      }
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before register softmax to overlap global V loads with softmax ALU.
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = vv4;
    }

    // 4. In-register Online Softmax using native `exp2f` (1 MUFU.EX2/score!) + P[16, 32] fragment packing.
    uint32_t p_a[2][4] = {};
    if (warp_active) {
      float lma = -1e30f, lmb = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          if constexpr (!kFastF16Acc) {
            s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
            s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
          }
          lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
          lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
      } else {
        auto eval_s = [&](float raw_s) -> float {
          if constexpr (kFastF16Acc) {
            return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
          } else {
            if (no_softcap) return raw_s * sc_log2;
            return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
          }
        };
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = n * 8 + 2 * t_id;
          const int c1 = c0 + 1;
          if (vis_lo_fn(c0)) {
            const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][0] = -1e30f; }
          if (vis_lo_fn(c1)) {
            const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][1] = -1e30f; }
          if (vis_hi_fn(c0)) {
            const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][2] = -1e30f; }
          if (vis_hi_fn(c1)) {
            const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][3] = -1e30f; }
        }
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

      const float new_m_lo = fmaxf(row_m_lo, lma);
      const float new_m_hi = fmaxf(row_m_hi, lmb);
      const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
      const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
      if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
          o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
          o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
        }
      }

      float pa_sum = 0.0f, pb_sum = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int n0 = 2 * kh, n1 = n0 + 1;
        float p00, p01, p02, p03, p10, p11, p12, p13;
        if (fast_all_in_win) {
          p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
          p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
          p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
          p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
        } else {
          p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
          p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
          p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
          p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
          p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
          p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
          p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
          p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
        }
        pa_sum += (p00 + p01) + (p10 + p11);
        pb_sum += (p02 + p03) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p02, p03);
        const __half2 h2 = __floats2half2_rn(p10, p11);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
      row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;
    }

    __syncthreads();

    // 5. P[16, 32] * V[32, 128] -> o_acc[16][4] via ldmatrix.x4.trans + full-rate mma.m16n8k16!
    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int vc = 2 * d16 + q_hi_c8;
          uint32_t vb[4];
          uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(lane & 15, vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(16 + (lane & 15), vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
          const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
          const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
          o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
          o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
        }
      } else {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int vr = kh * 16 + (lane & 15);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t vb[4];
            const int vc = 2 * d16 + q_hi_c8;
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(vr, vc));
            const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  // History KV tiles for this split [tile_beg .. tile_end)
  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (block_table) {
            const int bid = block_table[t >> 4];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return is_sliding ? (t % kv_ring_cap) : t;
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_lo && (t < cta_hist_end) && (t >= min_p_lo) && (t <= pos_lo);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_hi && (t < cta_hist_end) && (t >= min_p_hi) && (t <= pos_hi);
        },
        all_in_win);
  }

  // Split 0 also attends the current speculative / tree tokens j = 0 .. M-1 (M <= 32 -> 1 single tile!).
  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < M) ? sm.s_slot[j] : -1; },
        [&](int j) -> bool {
          if (!vq_lo || j >= M) return false;
          const bool vis = tree_mask ? (((mask_lo >> j) & 1u) != 0u) : (j <= qm_lo);
          return vis && (sm.s_pos[j] >= min_p_lo);
        },
        [&](int j) -> bool {
          if (!vq_hi || j >= M) return false;
          const bool vis = tree_mask ? (((mask_hi >> j) & 1u) != 0u) : (j <= qm_hi);
          return vis && (sm.s_pos[j] >= min_p_hi);
        },
        false);
  }

  if (n_splits == 1) {
    const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
    const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      float* out_lo = attn_out + (static_cast<size_t>(qm_lo) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
      }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      float* out_hi = attn_out + (static_cast<size_t>(qm_hi) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
      }
    }
  } else {
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      const size_t ml_idx = static_cast<size_t>(qm_lo * n_head + q_h) * n_splits + sp;
      float* out_lo = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][0], o_acc[d8][1]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_lo > -1e29f) ? (row_m_lo * kLn2) : -1e30f; part_l[ml_idx] = row_l_lo; }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      const size_t ml_idx = static_cast<size_t>(qm_hi * n_head + q_h) * n_splits + sp;
      float* out_hi = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][2], o_acc[d8][3]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_hi > -1e29f) ? (row_m_hi * kLn2) : -1e30f; part_l[ml_idx] = row_l_hi; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)positions;
  (void)kv_slots; (void)tree_mask; (void)attn_out; (void)k_scale_cache;
  (void)v_scale_cache; (void)prefix_len_ptr; (void)n_splits;
  (void)part_o; (void)part_m; (void)part_l; (void)block_table;
#endif
}

// ---- 3b. Volta sm_70 / Ampere sm_86 Tensor-Core GQA FlashAttention-2 Prefill (`16x16x16` FP16->FP32 WMMA, 64x KV Reuse!) ----
struct alignas(16) FlashPrefillWmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kMaxD = 256;
  static constexpr int kPadD = kMaxD + 8;  // 264 `__half` (16B aligned, bank-conflict-free)

  __half q[kBQ][kPadD];
  __half kv[kBK][kPadD];
  float scores[4][16][16];
  __half p[4][16][16];
  float row_m[4][16];
  float row_l[4][16];
  float row_alpha[4][16];
};

template <bool KV_INT8 = false, int FIXED_CHUNKS = 0>
static __global__ void __launch_bounds__(128, (FIXED_CHUNKS == 16) ? 1 : 2) k_flash_prefill_wmma_gqa(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_fp_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillWmmaSmem*>(raw_fp_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * FlashPrefillWmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_chunks = (FIXED_CHUNKS > 0) ? FIXED_CHUNKS : (head_dim >> 4);  // <= 16

  // Cooperatively stage 64 `(query_token, gqa_head)` query vectors into `sm.q` in FP16 via 128-bit `float4` loads.
  const int q_vecs4 = head_dim >> 2;
  const int total_q_vecs4 = FlashPrefillWmmaSmem::kBQ * q_vecs4;
  for (int v_idx = tid; v_idx < total_q_vecs4; v_idx += 128) {
    const int rq = v_idx / q_vecs4;
    const int d4 = (v_idx - rq * q_vecs4) << 2;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qf = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * head_dim + d4));
      __half2* qdst = reinterpret_cast<__half2*>(&sm.q[rq][d4]);
      qdst[0] = __floats2half2_rn(qf.x, qf.y);
      qdst[1] = __floats2half2_rn(qf.z, qf.w);
    } else {
      *reinterpret_cast<uint2*>(&sm.q[rq][d4]) = make_uint2(0u, 0u);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + FlashPrefillWmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[(FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16];
#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) wmma::fill_fragment(o_frag[c], 0.0f);
  }

  const int kv_vecs8 = head_dim >> 3;  // `head_dim % 16 == 0` -> multiple of 8 elements (`uint2` INT8 / `uint4` FP16)
  const int total_kv_vecs8 = FlashPrefillWmmaSmem::kBK * kv_vecs8;
  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += FlashPrefillWmmaSmem::kBK) {
    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          *kv_dst = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, ks2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(s_frag, qa, kb, s_frag);
      }
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = sm.scores[warp][lane][k] * attn_scale;
          if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
        if (FIXED_CHUNKS > 0 || c < n_chunks) {
          wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
          __syncwarp();
          for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int col = idx & 15;
            sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
          }
          __syncwarp();
          wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
          __syncwarp();
        }
      }
    }

    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          *kv_dst = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, vs2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int col = idx & 15;
        const int rq = warp * 16 + r;
        const int flat_q = base_flat_q + rq;
        if (flat_q < total_q) {
          const int q_m = flat_q / gqa;
          const int q_h = hkv * gqa + (flat_q - q_m * gqa);
          const float l_val = sm.row_l[warp][r];
          const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
          attn_out[(static_cast<size_t>(q_m) * n_head + q_h) * head_dim + c * 16 + col] =
              sm.scores[warp][r][col] * inv_l;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)head_dim; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

struct FlashSpecDeferCombine {
  const float* part_o = nullptr;
  const float* part_m = nullptr;
  const float* part_l = nullptr;
  int n_splits = 0;
};

template <bool KV_INT8 = false>
inline void launch_flash_attention(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_prefix_len_ptr = nullptr,
    FlashSpecDeferCombine* defer_combine = nullptr,
    const int32_t* d_block_table = nullptr) {
  static int cached_cc = 0;
  static int cached_cc_min = 0;
  static int cached_sms = 0;
  if (cached_cc == 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int maj = 7, min_v = 0, sms = 28;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    if (cudaDeviceGetAttribute(&min_v, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || min_v < 0) min_v = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 28;
    cached_cc = maj;
    cached_cc_min = min_v;
    cached_sms = sms;
  }
  if (M >= 16 && d_tree_mask == nullptr && d_kv_slots == nullptr && d_prefix_len_ptr == nullptr &&
      head_dim <= FlashPrefillWmmaSmem::kMaxD && (head_dim % 16 == 0) &&
      n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc >= 7) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>((total_q + FlashPrefillWmmaSmem::kBQ - 1) / FlashPrefillWmmaSmem::kBQ));
    if (cached_cc >= 8 && head_dim == 128) {
      static bool sm86_attr_set = false;
      if (!sm86_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m16n8k16_d128_sm86<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm86_attr_set = true;
      }
      const dim3 sm86_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m16n8k16_d128_sm86<KV_INT8><<<sm86_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
      return;
    }
    if (cached_cc == 7 && cached_cc_min == 0 && head_dim == 128 && d_block_table == nullptr) {
      static bool sm70_attr_set = false;
      if (!sm70_attr_set) {
        (void)cudaFuncSetAttribute(k_flash_prefill_m8n8k4_d128_sm70<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        sm70_attr_set = true;
      }
      const dim3 sm70_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m8n8k4_d128_sm70<KV_INT8><<<sm70_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
      return;
    }
    constexpr size_t smem_bytes = sizeof(FlashPrefillWmmaSmem);
    static bool attr_set = false;
    if (!attr_set) {
      auto cfg_fn = [&](auto fn_ptr) {
        (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (smem_bytes >= 48 * 1024) {
          (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
        }
      };
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 0>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 8>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 16>);
      attr_set = true;
    }
    if (head_dim == 128) {
      k_flash_prefill_wmma_gqa<KV_INT8, 8><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    } else if (head_dim == 256) {
      k_flash_prefill_wmma_gqa<KV_INT8, 16><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    } else {
      k_flash_prefill_wmma_gqa<KV_INT8, 0><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    }
    return;
  }
  // Unified Ampere sm_80/sm_86 Tensor-Core GQA Decode/SpecDecode/Tree FlashAttention (`1 <= M <= 32`, `head_dim == 128`):
  // Exact 0.0e+00 M=1 vs M=16 parity + 8x KV reuse + Split-KV (up to 16 splits) + 100% CUDA-Graph safe!
  if (cached_cc >= 8 && head_dim == 128 && M >= 1 && M <= 32 && d_positions != nullptr &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    static bool spec_c100_set = false;
    if (!spec_c100_set) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st == cudaStreamCaptureStatusNone)) {
        (void)cudaFuncSetAttribute(k_flash_spec_m16n8k16_d128_sm86<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        spec_c100_set = true;
      }
    }
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const int n_q_tiles = (total_q + 63) / 64;
    const int base_ctas = n_head_kv * n_q_tiles;
    int n_splits = 1;
    FlashSpecScratch sc{};
    if (M * n_head <= FlashSpecScratch::kMaxQ &&
        (d_prefix_len_ptr != nullptr || prefix_len >= 256)) {
      sc = get_flash_spec_scratch(stream);
      if (sc.d_part_o && sc.d_part_m && sc.d_part_l) {
        const int eff_ctx = (d_prefix_len_ptr == nullptr) ? prefix_len : std::max(prefix_len, 2048);
        int want_s = axd::spec::compute_paged_attn_splits(
            cached_sms, M, n_head_kv, is_sliding && sliding_window > 0 ? std::min(eff_ctx, sliding_window) : eff_ctx);
        want_s = std::max(want_s, (2 * cached_sms) / std::max(1, base_ctas));
        if (is_sliding && sliding_window > 0) {
          const int swa_cap = (M >= 8) ? std::max(1, (sliding_window + 127) / 128)
                                       : std::max(1, (sliding_window + 63) / 64);
          want_s = std::min(want_s, swa_cap);
        }
        if (d_prefix_len_ptr == nullptr) {
          want_s = std::min(want_s, std::max(1, (prefix_len + 31) / 32));
        }
        n_splits = std::clamp(want_s, 1, FlashSpecScratch::kMaxSplits);
      }
    }
    const dim3 spec_grid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(n_q_tiles),
                         static_cast<unsigned>(n_splits));
    k_flash_spec_m16n8k16_d128_sm86<KV_INT8><<<spec_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_k_scale, d_v_scale, d_prefix_len_ptr,
        n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table);
    if (n_splits > 1) {
      if (defer_combine != nullptr) {
        defer_combine->part_o = sc.d_part_o;
        defer_combine->part_m = sc.d_part_m;
        defer_combine->part_l = sc.d_part_l;
        defer_combine->n_splits = n_splits;
      } else {
        k_flash_spec_combine_d128<<<static_cast<unsigned>((M * n_head + 7) / 8), 256, 0, stream>>>(
            sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
      }
    }
    return;
  }

  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (head_dim == 128) {
    k_flash_tree_attention_d128<KV_INT8><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
    return;
  }
  k_flash_tree_attention<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
}

// ---- 3c. Multi-Sequence Batched FlashAttention (Continuous Batching: Pure AR + Batched SpecDecode + Batched DFlash-2) ----
struct BatchSeqDesc {
  int32_t tok_offset;   // Start row in flat batch [0 .. total_M)
  int32_t tok_count;    // Number of tokens for this sequence in this batch (1..32)
  int32_t kv_base;      // Physical KV row base for this slot (slot_id * slot_stride)
  int32_t prefix_len;   // Committed logical length of this slot BEFORE this step
};

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(128, 3) k_flash_batch_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    int n_seqs, int tiles_per_seq,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashSpecSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int seq = by / tiles_per_seq;
  const int q_tile = by - seq * tiles_per_seq;
  if (seq >= n_seqs) return;

  const BatchSeqDesc sd = seqs[seq];
  const int m0 = sd.tok_offset;
  const int m_cnt = sd.tok_count;
  const int kv_base = sd.kv_base;
  const int eff_prefix_len = sd.prefix_len;
  const int gqa = n_head / n_head_kv;
  const int total_q = m_cnt * gqa;
  const int base_flat_q = q_tile * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  if (tid < m_cnt) {
    sm.s_pos[tid] = positions[m0 + tid];
    sm.s_slot[tid] = kv_slots[m0 + tid];
    sm.s_mask[tid] = tree_mask ? tree_mask[m0 + tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>((m0 + q_m) * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
  static constexpr bool kFastF16Acc = true;
#else
  static constexpr bool kFastF16Acc = false;
#endif
  const bool no_softcap = (softcap <= 0.0f);
  const float q_pre = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_pre, qv0.y * q_pre);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_pre, qv0.w * q_pre);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_pre, qv1.y * q_pre);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_pre, qv1.w * q_pre);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);
  const int qm_lo = vq_lo ? (fq_lo / gqa) : 0;
  const int qm_hi = vq_hi ? (fq_hi / gqa) : 0;
  const int pos_lo = vq_lo ? sm.s_pos[qm_lo] : -1;
  const int pos_hi = vq_hi ? sm.s_pos[qm_hi] : -1;
  const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
  const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
  const uint32_t mask_lo = (tree_mask && vq_lo) ? sm.s_mask[qm_lo] : 0u;
  const uint32_t mask_hi = (tree_mask && vq_hi) ? sm.s_mask[qm_hi] : 0u;

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const float sc_log2 = attn_scale * kLog2e;
  (void)sc_log2;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;
  const bool warp_active = (warp_flat_base < total_q);

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis_lo_fn, auto&& vis_hi_fn, bool fast_all_in_win) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t sh[4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
          s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = vv4;
    }

    uint32_t p_a[2][4] = {};
    if (warp_active) {
      float lma = -1e30f, lmb = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          if constexpr (!kFastF16Acc) {
            s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
            s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
          }
          lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
          lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
      } else {
        auto eval_s = [&](float raw_s) -> float {
          if constexpr (kFastF16Acc) {
            return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
          } else {
            if (no_softcap) return raw_s * sc_log2;
            return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
          }
        };
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = n * 8 + 2 * t_id;
          const int c1 = c0 + 1;
          if (vis_lo_fn(c0)) {
            const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][0] = -1e30f; }
          if (vis_lo_fn(c1)) {
            const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][1] = -1e30f; }
          if (vis_hi_fn(c0)) {
            const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][2] = -1e30f; }
          if (vis_hi_fn(c1)) {
            const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][3] = -1e30f; }
        }
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

      const float new_m_lo = fmaxf(row_m_lo, lma);
      const float new_m_hi = fmaxf(row_m_hi, lmb);
      const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
      const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
      if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
          o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
          o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
        }
      }

      float pa_sum = 0.0f, pb_sum = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int n0 = 2 * kh, n1 = n0 + 1;
        float p00, p01, p02, p03, p10, p11, p12, p13;
        if (fast_all_in_win) {
          p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
          p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
          p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
          p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
        } else {
          p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
          p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
          p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
          p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
          p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
          p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
          p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
          p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
        }
        pa_sum += (p00 + p01) + (p10 + p11);
        pb_sum += (p02 + p03) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p02, p03);
        const __half2 h2 = __floats2half2_rn(p10, p11);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
      row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;
    }

    __syncthreads();

    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int vc = 2 * d16 + q_hi_c8;
          uint32_t vb[4];
          uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(lane & 15, vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(16 + (lane & 15), vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
          const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
          const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
          o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
          o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
        }
      } else {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int vr = kh * 16 + (lane & 15);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t vb[4];
            const int vc = 2 * d16 + q_hi_c8;
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(vr, vc));
            const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (block_table_stride > 0 && block_tables != nullptr) {
            const int bid = block_tables[kv_base * block_table_stride + (t >> 4)];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_lo && (t < cta_hist_end) && (t >= min_p_lo) && (t <= pos_lo);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_hi && (t < cta_hist_end) && (t >= min_p_hi) && (t <= pos_hi);
        },
        all_in_win);
  }

  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < m_cnt) ? sm.s_slot[j] : -1; },
        [&](int j) -> bool {
          if (!vq_lo || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask_lo >> j) & 1u) != 0u) : (j <= qm_lo);
          return vis && (sm.s_pos[j] >= min_p_lo);
        },
        [&](int j) -> bool {
          if (!vq_hi || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask_hi >> j) & 1u) != 0u) : (j <= qm_hi);
          return vis && (sm.s_pos[j] >= min_p_hi);
        },
        false);
  }

  if (n_splits == 1) {
    const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
    const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      float* out_lo = attn_out + (static_cast<size_t>(m0 + qm_lo) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
      }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      float* out_hi = attn_out + (static_cast<size_t>(m0 + qm_hi) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
      }
    }
  } else {
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm_lo) * n_head + q_h) * n_splits + sp;
      float* out_lo = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][0], o_acc[d8][1]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_lo > -1e29f) ? (row_m_lo * kLn2) : -1e30f; part_l[ml_idx] = row_l_lo; }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm_hi) * n_head + q_h) * n_splits + sp;
      float* out_hi = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][2], o_acc[d8][3]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_hi > -1e29f) ? (row_m_hi * kLn2) : -1e30f; part_l[ml_idx] = row_l_hi; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)seqs; (void)n_seqs; (void)tiles_per_seq;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap; (void)is_sliding;
  (void)sliding_window; (void)kv_ring_cap; (void)positions; (void)kv_slots; (void)tree_mask;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)n_splits;
  (void)part_o; (void)part_m; (void)part_l;
#endif
}

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_batch_generic(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const BatchSeqDesc sd = seqs[tok_seq_id[m]];
  const int m_local = m - sd.tok_offset;
  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);
  const int n_per_lane = (head_dim + 31) >> 5;

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * static_cast<float>(kh[d]);
      }
      dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
      }
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
    if (visible && positions[sd.tok_offset + j] >= min_pos) {
      attend_slot(kv_slots[sd.tok_offset + j]);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  for (int u = 0; u < n_per_lane; ++u) {
    const int d = u * 32 + lane;
    if (d < head_dim) s_out[warp][d] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) {
        float val = 0.0f;
        for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
        dst[d] = val * inv_sum;
      }
    }
  }
}

// ---- 3f. Ampere sm_80/sm_86 Tensor-Core Batched Multi-Sequence Causal Prefill (`head_dim == 128`, ANY `max_seq_toks`!) ----
// Packs multiple concurrent prefilling sequences into ONE single `mma.m16n8k16` FlashAttention launch with
// 2-stage double-buffered K/V prefetch, full-rate `mma.f16` on `sm_86`, and Contiguous OR Dynamic Paged KV!
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256, 2) k_flash_batch_prefill_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    int n_seqs, int tiles_per_seq,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  static constexpr float kLog2e = 1.4426950408889634f;
#if (__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 890)
  static constexpr bool kFastF16Acc = true;
#else
  static constexpr bool kFastF16Acc = false;
#endif

  __shared__ FlashPrefillSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int seq_id = by / tiles_per_seq;
  const int tile_in_seq = by - seq_id * tiles_per_seq;
  if (seq_id >= n_seqs) return;

  const BatchSeqDesc sd = seqs[seq_id];
  const int m0 = sd.tok_offset;
  const int m_cnt = sd.tok_count;
  const int kv_base = sd.kv_base;
  const int prefix_len = sd.prefix_len;
  const int gqa = n_head / n_head_kv;
  const int total_q = m_cnt * gqa;
  const int base_flat_q = tile_in_seq * kBQ;
  if (m_cnt <= 0 || base_flat_q >= total_q) return;

  const int32_t* seq_bt = (block_table_stride > 0 && block_tables != nullptr)
                              ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                              : nullptr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const bool no_softcap = (softcap <= 0.0f);
  const float q_scale = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_scale, qv0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_scale, qv0.w * q_scale);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_scale, qv1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_scale, qv1.w * q_scale);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + m_cnt, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  struct RawKvI8 { uint2 r[2]; __half s[2]; };
  auto issue_kv_i8 = [&](int t_tile, const void* raw_ptr, const __half* sc_ptr, RawKvI8& dst) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int t = t_tile + (tid >> 4) + u * 16;
      if (t < cta_t_end) {
        int slot = 0;
        if (seq_bt) {
          const int bid = seq_bt[t >> 4];
          if (bid < 0) {
            dst.s[u] = __float2half_rn(0.0f);
            dst.r[u] = make_uint2(0u, 0u);
            continue;
          }
          slot = (bid << 4) + (t & 15);
        } else {
          slot = kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        }
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        dst.s[u] = __ldg(&sc_ptr[head_idx]);
        dst.r[u] = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(raw_ptr) + elem_off));
      }
    }
  };
  auto store_kv_i8 = [&](int stage, int t_tile, const RawKvI8& src) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const uint4 kv4 = (t < cta_t_end) ? int8x8_to_half8_scaled(src.r[u], __half2half2(src.s[u]))
                                        : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm.kv[stage] + fa86_a128_16B(k, kv_c8)) = kv4;
    }
  };
  auto issue_kv_f16_async = [&](int stage, int t_tile, const void* raw_ptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const int bid = (t < cta_t_end && seq_bt) ? seq_bt[t >> 4] : 0;
      const bool valid = (t < cta_t_end) && (!seq_bt || bid >= 0);
      const int slot = valid ? (seq_bt ? ((bid << 4) + (t & 15)) : (kv_base + (is_sliding ? (t % kv_ring_cap) : t))) : 0;
      const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * kD + kv_d8;
      const uint32_t dst_sm = static_cast<uint32_t>(__cvta_generic_to_shared(
          sm.kv[stage] + fa86_a128_16B(k, kv_c8)));
      const uint4* src_ptr = reinterpret_cast<const uint4*>(static_cast<const __half*>(raw_ptr) + elem_off);
      const int cbytes = valid ? 16 : 0;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst_sm), "l"(src_ptr), "r"(cbytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (t_begin < cta_t_end) {
    if constexpr (KV_INT8) {
      RawKvI8 k0;
      issue_kv_i8(t_begin, k_cache_raw, k_scale_cache, k0);
      store_kv_i8(0, t_begin, k0);
    } else {
      issue_kv_f16_async(0, t_begin, k_cache_raw);
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
  }

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    RawKvI8 v_raw;
    if constexpr (KV_INT8) {
      issue_kv_i8(t0, v_cache_raw, v_scale_cache, v_raw);
    } else {
      issue_kv_f16_async(1, t0, v_cache_raw);
    }

    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t sh[4][2] = {};
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
        s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
      }
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
    }

    if constexpr (KV_INT8) {
      store_kv_i8(1, t0, v_raw);
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const float sc_log2 = attn_scale * kLog2e;
    (void)sc_log2;
    float lma = -1e30f;
    float lmb = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if constexpr (!kFastF16Acc) {
          s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
          s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
        }
        lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
        lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
      }
    } else {
      const int pos_lo = vq_lo ? (prefix_len + (fq_lo / gqa)) : -1;
      const int pos_hi = vq_hi ? (prefix_len + (fq_hi / gqa)) : -1;
      const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
      const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
      auto eval_s = [&](float raw_s) -> float {
        if constexpr (kFastF16Acc) {
          return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
        } else {
          if (no_softcap) return raw_s * sc_log2;
          return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
        }
      };
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tc0 = t0 + n * 8 + 2 * t_id;
        const int tc1 = tc0 + 1;
        if (vq_lo && tc0 < cta_t_end && tc0 >= min_p_lo && tc0 <= pos_lo) {
          const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][0] = -1e30f; }
        if (vq_lo && tc1 < cta_t_end && tc1 >= min_p_lo && tc1 <= pos_lo) {
          const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][1] = -1e30f; }
        if (vq_hi && tc0 < cta_t_end && tc0 >= min_p_hi && tc0 <= pos_hi) {
          const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][2] = -1e30f; }
        if (vq_hi && tc1 < cta_t_end && tc1 >= min_p_hi && tc1 <= pos_hi) {
          const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][3] = -1e30f; }
      }
    }

    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

    const float new_m_lo = fmaxf(row_m_lo, lma);
    const float new_m_hi = fmaxf(row_m_hi, lmb);
    const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
    const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
    if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
        o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
      }
    }

    float pa_sum = 0.0f, pb_sum = 0.0f;
    uint32_t p_a[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int n0 = 2 * kh, n1 = n0 + 1;
      float p00, p01, p02, p03, p10, p11, p12, p13;
      if (all_in_win) {
        p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
        p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
        p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
        p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
      } else {
        p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
        p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
        p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
        p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
        p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
        p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
        p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
        p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
      }
      pa_sum += (p00 + p01) + (p10 + p11);
      pb_sum += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
    row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
    row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;

    if constexpr (!KV_INT8) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const bool has_next = (t0 + kBK < cta_t_end);
    RawKvI8 k_raw;
    if (has_next) {
      if constexpr (KV_INT8) {
        issue_kv_i8(t0 + kBK, k_cache_raw, k_scale_cache, k_raw);
      } else {
        issue_kv_f16_async(0, t0 + kBK, k_cache_raw);
      }
    }

    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int vc = 2 * d16 + q_hi_c8;
        uint32_t vb[4];
        uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(lane & 15, vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(16 + (lane & 15), vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
        const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
        o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
        o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
      }
    } else {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int vr = kh * 16 + (lane & 15);
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vb[4];
          const int vc = 2 * d16 + q_hi_c8;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(vr, vc));
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
        }
      }
    }

    if (has_next) {
      if constexpr (KV_INT8) {
        store_kv_i8(0, t0 + kBK, k_raw);
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();
    }
  }

  const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
  const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
  if (vq_lo) {
    const int q_m = fq_lo / gqa;
    const int q_h = hkv * gqa + (fq_lo - q_m * gqa);
    float* out_lo = attn_out + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
    }
  }
  if (vq_hi) {
    const int q_m = fq_hi / gqa;
    const int q_h = hkv * gqa + (fq_hi - q_m * gqa);
    float* out_hi = attn_out + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)seqs; (void)n_seqs; (void)tiles_per_seq;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap; (void)is_sliding;
  (void)sliding_window; (void)kv_ring_cap; (void)attn_out; (void)k_scale_cache; (void)v_scale_cache;
  (void)block_tables; (void)block_table_stride;
#endif
}

inline int compute_flash_batch_splits(int total_M, int n_seqs, int max_seq_toks, int max_prefix_len,
                                      int n_head, int n_head_kv, int head_dim,
                                      bool is_sliding, int sliding_window) {
  static int cached_cc = -1;
  static int cached_sms = 28;
  if (cached_cc < 0) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
      cached_cc = prop.major;
      cached_sms = std::max(1, prop.multiProcessorCount);
    } else {
      cached_cc = 7;
    }
  }
  if (!(cached_cc >= 8 && head_dim == 128 && n_seqs >= 1 && max_seq_toks >= 1 && max_seq_toks <= 32 &&
        n_head_kv > 0 && (n_head % n_head_kv == 0))) {
    return 1;
  }
  const int gqa = n_head / n_head_kv;
  const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
  const int base_ctas = n_head_kv * n_seqs * tiles_per_seq;
  if (total_M * n_head <= FlashSpecScratch::kMaxQ && max_prefix_len >= 256 && base_ctas < 2 * cached_sms) {
    int want_s = axd::spec::compute_paged_attn_splits(
        cached_sms, total_M, n_head_kv, is_sliding && sliding_window > 0 ? std::min(max_prefix_len, sliding_window) : max_prefix_len);
    want_s = std::max(want_s, (2 * cached_sms) / std::max(1, base_ctas));
    if (is_sliding && sliding_window > 0) {
      want_s = std::min(want_s, std::max(1, (sliding_window + 127) / 128));
    }
    want_s = std::min(want_s, std::max(1, (max_prefix_len + 31) / 32));
    return std::clamp(want_s, 1, FlashSpecScratch::kMaxSplits);
  }
  return 1;
}

template <bool KV_INT8 = false>
inline void launch_flash_attention_batch(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int total_M,
    const BatchSeqDesc* d_seqs,
    const int32_t* d_tok_seq_id,
    int n_seqs,
    int max_seq_toks,
    int max_prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    FlashSpecDeferCombine* defer_combine = nullptr,
    const int32_t* d_block_tables = nullptr,
    int block_table_stride = 0) {
  if (defer_combine) *defer_combine = FlashSpecDeferCombine{};
  static int cached_cc = -1;
  static int cached_sms = 28;
  if (cached_cc < 0) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
      cached_cc = prop.major;
      cached_sms = std::max(1, prop.multiProcessorCount);
    } else {
      cached_cc = 7;
    }
  }
  // Batched Multi-Sequence Causal Prefill fast path (`max_seq_toks > 32`, `tree_mask == nullptr`, Ampere `head_dim == 128`)!
  if (cached_cc >= 8 && head_dim == 128 && d_tree_mask == nullptr && n_seqs >= 1 && max_seq_toks > 32 &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    static bool batch_pf_c100_set = false;
    if (!batch_pf_c100_set) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st == cudaStreamCaptureStatusNone)) {
        (void)cudaFuncSetAttribute(k_flash_batch_prefill_m16n8k16_d128_sm86<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        batch_pf_c100_set = true;
      }
    }
    const int gqa = n_head / n_head_kv;
    const int tiles_per_seq = (max_seq_toks * gqa + 127) / 128;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>(n_seqs * tiles_per_seq));
    k_flash_batch_prefill_m16n8k16_d128_sm86<KV_INT8><<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_seqs, n_seqs, tiles_per_seq,
        n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride);
    return;
  }
  if (cached_cc >= 8 && head_dim == 128 && n_seqs >= 1 && max_seq_toks >= 1 && max_seq_toks <= 32 &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    static bool batch_c100_set = false;
    if (!batch_c100_set) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (stream == nullptr || (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st == cudaStreamCaptureStatusNone)) {
        (void)cudaFuncSetAttribute(k_flash_batch_m16n8k16_d128_sm86<KV_INT8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        batch_c100_set = true;
      }
    }
    const int gqa = n_head / n_head_kv;
    const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
    const int want_splits = compute_flash_batch_splits(
        total_M, n_seqs, max_seq_toks, max_prefix_len, n_head, n_head_kv, head_dim, is_sliding, sliding_window);
    int n_splits = 1;
    FlashSpecScratch sc{};
    if (want_splits > 1) {
      sc = get_flash_spec_scratch(stream);
      if (sc.d_part_o && sc.d_part_m && sc.d_part_l) {
        n_splits = want_splits;
      }
    }
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>(n_seqs * tiles_per_seq),
                    static_cast<unsigned>(n_splits));
    k_flash_batch_m16n8k16_d128_sm86<KV_INT8><<<grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_seqs, n_seqs, tiles_per_seq,
        n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale,
        n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
        d_block_tables, block_table_stride);
    if (n_splits > 1) {
      if (defer_combine != nullptr) {
        defer_combine->part_o = sc.d_part_o;
        defer_combine->part_m = sc.d_part_m;
        defer_combine->part_l = sc.d_part_l;
        defer_combine->n_splits = n_splits;
      } else {
        k_flash_spec_combine_d128<<<static_cast<unsigned>((total_M * n_head + 7) / 8), 256, 0, stream>>>(
            sc.d_part_o, sc.d_part_m, sc.d_part_l, total_M * n_head, n_splits, d_attn_out);
      }
    }
    return;
  }
  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(total_M));
  k_flash_batch_generic<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, d_seqs, d_tok_seq_id,
      n_head, n_head_kv, head_dim, attn_scale, softcap,
      is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale,
      d_block_tables, block_table_stride);
}

// ---- 4. Commit Accepted Speculative KV Slots into Canonical Ring / Global Positions ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_commit_kv_slot(
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    int kv_dim, int n_head_kv, int src_slot, int dst_slot,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  if (src_slot == dst_slot) return;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_INT8) {
    int8_t* kc = static_cast<int8_t*>(k_cache_raw);
    int8_t* vc = static_cast<int8_t*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
    if (idx < n_head_kv) {
      k_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          k_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
      v_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          v_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
    }
  } else {
    __half* kc = static_cast<__half*>(k_cache_raw);
    __half* vc = static_cast<__half*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
  }
}

// ---- 5. Fused GeGLU / SwiGLU (`h[M, N_ff] = act(gate) * up`) + Gate-Only Router (`g_act[M, N_cpu] = act(gate)`) ----
static __global__ void __launch_bounds__(256) k_glu_activate(
    const float* gate,
    const float* __restrict__ up,
    int total_elems, bool is_geglu,
    float* out) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float u = up[idx];
    out[idx] = (is_geglu ? dev_gelu_tanh(g) : dev_silu(g)) * u;
  }
}

// Non-gated 2-layer MLP elementwise activation (`act_mode`: 0=GELU, 1=SiLU, 2=ReLU).
static __global__ void __launch_bounds__(256) k_mlp_activate_nongated(
    const float* in, int total_elems, int act_mode, float* out) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float v = in[idx];
    out[idx] = (act_mode == 0) ? dev_gelu_tanh(v) : ((act_mode == 2) ? dev_relu(v) : dev_silu(v));
  }
}

static __global__ void __launch_bounds__(256) k_gate_only_activate(
    const float* __restrict__ gate,
    int total_elems, bool is_geglu,
    float* __restrict__ out_gate_act) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    out_gate_act[idx] = is_geglu ? dev_gelu_tanh(g) : dev_silu(g);
  }
}

// Multiplicative Sigmoid Attention Output Gate (`attn_out *= sigmoid(gate_proj(x_norm))`, Muse Glimmer 1.5!)
static __global__ void __launch_bounds__(256) k_sigmoid_gate_mul_inplace(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int total_elems) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    attn_out[idx] *= (1.0f / (1.0f + expf(-g)));
  }
}

// ---- 6. Fused Sub-Layer Residual Join (`residual = (residual + OptionalPostNorm(sub + opt_cpu_add)) * opt_block_scalar`) ----
// Matches HuggingFace `Gemma4TextDecoderLayer`:
//   - Attention join passes `block_exit_scalar_ptr = nullptr` -> `h = h + post_attn_norm(attn_out)`
//   - FFN join passes `block_exit_scalar_ptr = d_layer_scalar` -> `h = (h + post_ffn_norm(ffn_gpu + ffn_cpu)) * layer_scalar`!
static __global__ void __launch_bounds__(256) k_sublayer_postnorm_residual(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ sub_cpu, int ldc,  // Zero-copy mapped host pointer (or nullptr)
    const float* __restrict__ post_norm_w,       // [D] or nullptr (2-norm models like Llama/Qwen pass nullptr)
    const float* __restrict__ block_exit_scalar_ptr,  // [1] device pointer at FFN block exit, or nullptr
    int D, float eps, bool norm_add_unit) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  if (!post_norm_w) {
    if (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0)) {
      const int D4 = D >> 2;
      float4* r4 = reinterpret_cast<float4*>(res_m);
      const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
      for (int i = tid; i < D4; i += 256) {
        const float4 rv = r4[i];
        const float4 gv = __ldg(g4 + i);
        r4[i] = make_float4((rv.x + gv.x) * l_scale, (rv.y + gv.y) * l_scale,
                            (rv.z + gv.z) * l_scale, (rv.w + gv.w) * l_scale);
      }
    } else {
      for (int i = tid; i < D; i += 256) {
        const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
        res_m[i] = (res_m[i] + v) * l_scale;
      }
    }
    return;
  }

  float sq = 0.0f;
  const bool vec4 = (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0));
  if (vec4) {
    const int D4 = D >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    for (int i = tid; i < D4; i += 256) {
      const float4 gv = __ldg(g4 + i);
      sq += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      sq += v * v;
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  if (vec4) {
    const int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res_m);
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = __ldg(g4 + i);
      const float4 wv = __ldg(w4 + i);
      const float nx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float ny = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float nz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float nw = norm_add_unit ? (1.0f + wv.w) : wv.w;
      r4[i] = make_float4((rv.x + gv.x * (inv_rms * nx)) * l_scale,
                          (rv.y + gv.y * (inv_rms * ny)) * l_scale,
                          (rv.z + gv.z * (inv_rms * nz)) * l_scale,
                          (rv.w + gv.w * (inv_rms * nw)) * l_scale);
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      const float nw = norm_add_unit ? (1.0f + post_norm_w[i]) : post_norm_w[i];
      res_m[i] = (res_m[i] + v * (inv_rms * nw)) * l_scale;
    }
  }
}

// ---- 7. Final Logit Multiplier + Softcap + Fast Multi-CTA Device Argmax per Row ----
inline constexpr int kFastArgmaxChunks = 64;

static __global__ void __launch_bounds__(256) k_fast_argmax_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool write_scaled_logits,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0x7FFFFFFF;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));
  const int stride = kFastArgmaxChunks * 256;

  if (!modify_inplace && (n_vocab & 3) == 0) {
    // Pure read-only argmax fast path (softcap * tanh(v * mult / softcap) is strictly monotonic for mult > 0!):
    // Zero `tanhf()` calls, zero HBM2 stores, 128-bit coalesced `float4` loads across 64 CTAs/row!
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      if (v4.x > best_v || (v4.x == best_v && base + 0 < best_i)) { best_v = v4.x; best_i = base + 0; }
      if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
      if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
      if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (modify_inplace) row[i] = v;
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      const size_t out_off = static_cast<size_t>(m) * kFastArgmaxChunks + chunk_id;
      part_val[out_off] = v;
      part_idx[out_off] = (idx == 0x7FFFFFFF) ? 0 : idx;
    }
  }
}

static __global__ void __launch_bounds__(64) k_fast_argmax_stage2(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[2];
  __shared__ int32_t s_idx[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = part_val[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
  int32_t idx = part_idx[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = v;
    s_idx[warp] = idx;
  }
  __syncthreads();
  if (tid == 0 && argmax_out) {
    const float v0 = s_val[0], v1 = s_val[1];
    const int32_t i0 = s_idx[0], i1 = s_idx[1];
    argmax_out[m] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_and_argmax(
    float* __restrict__ logits, int n_vocab, float softcap,
    int32_t* __restrict__ argmax_out,
    float output_multiplier = 1.0f,
    bool write_scaled_logits = true) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));

  for (int i = tid; i < n_vocab; i += 256) {
    float v = row[i] * output_multiplier;
    if (softcap > 0.0f) {
      v = softcap * tanhf(v / softcap);
    }
    if (modify_inplace) row[i] = v;
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0 && argmax_out) argmax_out[m] = idx;
  }
}

inline void launch_logit_softcap_and_argmax(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, int32_t* d_argmax,
                                            float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_part_val = nullptr,
                                            int32_t* d_part_idx = nullptr) {
  if (logit_rows <= 0) return;
  if (d_part_val != nullptr && d_part_idx != nullptr && n_vocab >= 4096 && output_multiplier > 0.0f) {
    const dim3 g1(static_cast<unsigned>(kFastArgmaxChunks), static_cast<unsigned>(logit_rows));
    k_fast_argmax_stage1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_part_val, d_part_idx);
    if (d_argmax != nullptr) {
      k_fast_argmax_stage2<<<static_cast<unsigned>(logit_rows), 64, 0, stream>>>(
          d_part_val, d_part_idx, d_argmax);
    }
    return;
  }
  k_logit_softcap_and_argmax<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_logits, n_vocab, softcap, d_argmax, output_multiplier, need_scaled_logits);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Top-20 Extraction (Bit-Exact for VoltaXceed Adaptive Relaxed Acceptance `verify_relaxed`)
// ============================================================================================================
inline constexpr int kTopK20 = 20;
inline constexpr int kTopK20Chunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in registers

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  const bool modify = (output_multiplier != 1.0f) || (softcap > 0.0f);
  const int stride = kTopK20Chunks * 256;

  float my_v[16];
  int32_t my_i[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int i = chunk_id * 256 + tid + s * stride;
    if (i < n_vocab) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (need_scaled_logits && modify) row[i] = v;
      const bool fin = isfinite(v);
      my_v[s] = fin ? v : -1e38f;
      my_i[s] = fin ? i : 0x7FFFFFFF;
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  const size_t out_base = (static_cast<size_t>(m) * kTopK20Chunks + chunk_id) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int32_t idx = my_i[s];
      if (idx != 0x7FFFFFFF) {
        const float v = my_v[s];
        if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
        }
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        s1_val[out_base + pick] = gv;
        s1_idx[out_base + pick] = gi;
      }
    }
    __syncthreads();

    const int32_t win_i = s_win_idx;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (my_i[s] == win_i) {
        my_v[s] = -1e38f;
        my_i[s] = 0x7FFFFFFF;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage2(
    const float* __restrict__ s1_val, const int32_t* __restrict__ s1_idx,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kTotalCands = kTopK20Chunks * kTopK20;  // 2560 = 10 per thread
  const size_t in_base = static_cast<size_t>(m) * kTotalCands;
  float my_v[10];
  int32_t my_i[10];
#pragma unroll
  for (int s = 0; s < 10; ++s) {
    const int c = s * 256 + tid;
    my_v[s] = s1_val[in_base + c];
    my_i[s] = s1_idx[in_base + c];
  }

  const size_t out_base = static_cast<size_t>(m) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
      const int32_t idx = my_i[s];
      if (idx == 0x7FFFFFFF) continue;
      const float v = my_v[s];
      if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? -1 : gi;
        if (pick == 0 && argmax_out) argmax_out[m] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      my_v[best_slot] = -1e38f;
      my_i[best_slot] = 0x7FFFFFFF;
    }
    __syncthreads();
  }
}

inline void launch_logit_softcap_and_topk20(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_s1_val, int32_t* d_s1_idx,
                                            float* d_out_val, int32_t* d_out_idx,
                                            int32_t* d_argmax) {
  if (logit_rows <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK20Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk20_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_s1_val, d_s1_idx);
  k_logit_softcap_topk20_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_out_val, d_out_idx, d_argmax);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Exact Lossless SpecInfer Softmax Query + Residual Categorical Sampler (`T > 0`)
// ============================================================================================================
inline constexpr int kSpecProbChunks = 64;
inline constexpr int kSpecMaxRows = 32;
inline constexpr int kSpecMaxQueryEdges = 64;
inline constexpr int kSpecMaxSparseSub = 64;

struct DevEdgeQuery64 {
  int count;
  int32_t row[kSpecMaxQueryEdges];
  int32_t tok[kSpecMaxQueryEdges];
};

struct DevTokList64 {
  int count;
  int32_t ids[kSpecMaxQueryEdges];
};

struct DevSparseSub64 {
  int count;
  int32_t ids[kSpecMaxSparseSub];
  float probs[kSpecMaxSparseSub];
};

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float spec_apply_logit(float raw, float mult, float softcap) {
  float v = raw * mult;
  if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
  return v;
}

__device__ __forceinline__ bool spec_mask_allowed(const uint64_t* row_mask, int mask_words, int tok) {
  if (!row_mask) return true;
  const int w = tok >> 6;
  if (w >= mask_words) return false;
  return ((__ldg(row_mask + w) >> (tok & 63)) & 1ull) != 0ull;
}

// Single-pass online safe softmax (`min_p <= 0`): computes `(chunk_max, chunk_sum_f64)` in 1 coalesced HBM read!
static __global__ void __launch_bounds__(256) k_spec_softmax_online_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    float* __restrict__ part_max, double* __restrict__ part_sum) {
  __shared__ float s_max[8];
  __shared__ double s_sum[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const int stride = kSpecProbChunks * 256;

  float l_max = -1e38f;
  double l_sum = 0.0;
  auto push_val = [&](float raw, int idx) {
    if (!spec_mask_allowed(row_mask, mask_words, idx)) return;
    const float v = spec_apply_logit(raw, mult, softcap);
    if (v <= -1e30f || !isfinite(v)) return;
    const float s = v * inv_t;
    if (l_sum == 0.0) {
      l_max = s;
      l_sum = 1.0;
    } else if (s > l_max) {
      l_sum = l_sum * exp(static_cast<double>(l_max - s)) + 1.0;
      l_max = s;
    } else {
      l_sum += static_cast<double>(expf(s - l_max));
    }
  };

  if (!row_mask && (n_vocab & 3) == 0) {
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int b = i4 << 2;
      push_val(v4.x, b + 0);
      push_val(v4.y, b + 1);
      push_val(v4.z, b + 2);
      push_val(v4.w, b + 3);
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      push_val(__ldg(row + i), i);
    }
  }

  float w_max = warp_reduce_max(l_max);
  double adj = (l_sum > 0.0) ? (l_sum * exp(static_cast<double>(l_max - w_max))) : 0.0;
  double w_sum = warp_reduce_sum_f64(adj);
  if (lane == 0) {
    s_max[warp] = w_max;
    s_sum[warp] = w_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float bm = (lane < 8) ? s_max[lane] : -1e38f;
    double bs = (lane < 8) ? s_sum[lane] : 0.0;
    float c_max = bm;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) c_max = fmaxf(c_max, __shfl_xor_sync(0xFFFFFFFFu, c_max, mask));
    double cs = (bs > 0.0) ? (bs * exp(static_cast<double>(bm - c_max))) : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cs += __shfl_xor_sync(0xFFFFFFFFu, cs, mask);
    if (lane == 0) {
      const size_t off = static_cast<size_t>(m) * kSpecProbChunks + chunk_id;
      part_max[off] = c_max;
      part_sum[off] = cs;
    }
  }
}

// Pass 1 for `min_p > 0`: find exact per-chunk max of scaled logits (`v * inv_t`).
static __global__ void __launch_bounds__(256) k_spec_softmax_max_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    float* __restrict__ part_max) {
  __shared__ float s_max[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const int stride = kSpecProbChunks * 256;

  float l_max = -1e38f;
  for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(row + i), mult, softcap);
    if (v > -1e30f && isfinite(v)) l_max = fmaxf(l_max, v * inv_t);
  }
  l_max = warp_reduce_max(l_max);
  if (lane == 0) s_max[warp] = l_max;
  __syncthreads();
  if (warp == 0) {
    float cm = (lane < 8) ? s_max[lane] : -1e38f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, mask));
    if (lane == 0) part_max[static_cast<size_t>(m) * kSpecProbChunks + chunk_id] = cm;
  }
}

static __global__ void __launch_bounds__(64) k_spec_softmax_reduce_max(
    const float* __restrict__ part_max, float* __restrict__ row_max) {
  __shared__ float s_max[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = warp_reduce_max(part_max[static_cast<size_t>(m) * kSpecProbChunks + tid]);
  if (lane == 0) s_max[warp] = v;
  __syncthreads();
  if (tid == 0) {
    const float gm = fmaxf(s_max[0], s_max[1]);
    row_max[m] = (gm <= -1e30f) ? 0.0f : gm;
  }
}

// Pass 2 for `min_p > 0`: accumulate `exp(v * inv_t - row_max)` keeping only elements with `e >= min_p`.
static __global__ void __launch_bounds__(256) k_spec_softmax_minp_sum_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    const float* __restrict__ row_max, double* __restrict__ part_sum) {
  __shared__ double s_sum[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const float mx = row_max[m];
  const int stride = kSpecProbChunks * 256;

  double l_sum = 0.0;
  for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(row + i), mult, softcap);
    if (v <= -1e30f || !isfinite(v)) continue;
    const float e = expf(v * inv_t - mx);
    if (e >= min_p) l_sum += static_cast<double>(e);
  }
  l_sum = warp_reduce_sum_f64(l_sum);
  if (lane == 0) s_sum[warp] = l_sum;
  __syncthreads();
  if (warp == 0) {
    double cs = (lane < 8) ? s_sum[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cs += __shfl_xor_sync(0xFFFFFFFFu, cs, mask);
    if (lane == 0) part_sum[static_cast<size_t>(m) * kSpecProbChunks + chunk_id] = cs;
  }
}

// Stage 2: reduce 64 chunks per row into `(row_max[m], row_Z[m])` (supports both online & min_p modes).
static __global__ void __launch_bounds__(64) k_spec_softmax_reduce_s2(
    const float* __restrict__ part_max, const double* __restrict__ part_sum,
    bool online_mode,
    float* __restrict__ row_max, double* __restrict__ row_Z) {
  __shared__ float s_max[2];
  __shared__ double s_sum[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t off = static_cast<size_t>(m) * kSpecProbChunks + tid;

  if (online_mode) {
    const float lm = part_max[off];
    const double ls = part_sum[off];
    const float wm = warp_reduce_max(lm);
    const double ws = warp_reduce_sum_f64((ls > 0.0) ? (ls * exp(static_cast<double>(lm - wm))) : 0.0);
    if (lane == 0) {
      s_max[warp] = wm;
      s_sum[warp] = ws;
    }
    __syncthreads();
    if (tid == 0) {
      const float gm = fmaxf(s_max[0], s_max[1]);
      double gz = 0.0;
      if (s_sum[0] > 0.0) gz += s_sum[0] * exp(static_cast<double>(s_max[0] - gm));
      if (s_sum[1] > 0.0) gz += s_sum[1] * exp(static_cast<double>(s_max[1] - gm));
      row_max[m] = (gz > 0.0 && gm > -1e30f) ? gm : 0.0f;
      row_Z[m] = gz;
    }
  } else {
    const double ws = warp_reduce_sum_f64(part_sum[off]);
    if (lane == 0) s_sum[warp] = ws;
    __syncthreads();
    if (tid == 0) {
      row_Z[m] = s_sum[0] + s_sum[1];
    }
  }
}

// Gather exact probabilities for up to 64 `(row[i], tok[i])` tree edges in 1 CTA (`~3 us`).
static __global__ void __launch_bounds__(64) k_spec_gather_edge_probs(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    const float* __restrict__ row_max, const double* __restrict__ row_Z,
    DevEdgeQuery64 q, float* __restrict__ edge_probs_out) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= q.count) return;
  const int r = q.row[i];
  const int tk = q.tok[i];
  if (tk < 0 || tk >= n_vocab) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const double Z = row_Z[r];
  if (Z <= 1e-30) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const uint64_t* rmask = allowed_masks ? (allowed_masks + static_cast<size_t>(r) * mask_words) : nullptr;
  if (!spec_mask_allowed(rmask, mask_words, tk)) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const float v = spec_apply_logit(logits[static_cast<size_t>(r) * n_vocab + tk], mult, softcap);
  if (v <= -1e30f || !isfinite(v)) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const float e = expf(v * inv_t - row_max[r]);
  if (min_p > 0.0f && min_p < 1.0f && e < min_p) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  edge_probs_out[i] = static_cast<float>(static_cast<double>(e) / Z);
}

// Gather exact probabilities for up to 64 token IDs on one row (for multi-branch SpecInfer residual Z).
static __global__ void __launch_bounds__(64) k_spec_gather_row_tok_probs(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ row_mask, int mask_words,
    float row_max, double row_Z,
    DevTokList64 toks, float* __restrict__ probs_out) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= toks.count) return;
  const int tk = toks.ids[i];
  if (tk < 0 || tk >= n_vocab || row_Z <= 1e-30 || !spec_mask_allowed(row_mask, mask_words, tk)) {
    probs_out[i] = 0.0f;
    return;
  }
  const float v = spec_apply_logit(logits_row[tk], mult, softcap);
  if (v <= -1e30f || !isfinite(v)) {
    probs_out[i] = 0.0f;
    return;
  }
  const float e = expf(v * inv_t - row_max);
  if (min_p > 0.0f && min_p < 1.0f && e < min_p) {
    probs_out[i] = 0.0f;
    return;
  }
  probs_out[i] = static_cast<float>(static_cast<double>(e) / row_Z);
}

// Single-row non-destructive multiplier + softcap copy helper for `copy_logit_row`.
static __global__ void __launch_bounds__(256) k_spec_scale_softcap_copy_row(
    const float* __restrict__ src, int n_vocab, float mult, float softcap,
    float* __restrict__ dst) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i < n_vocab) {
    dst[i] = spec_apply_logit(__ldg(src + i), mult, softcap);
  }
}

// Residual Sampler Stage 1 (`<<<64, 256>>>`): contiguous chunks `[c*cs, min(V, (c+1)*cs))` -> FP64 `(rem_sum, orig_sum)`.
static __global__ void __launch_bounds__(256) k_spec_residual_chunk_sums(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    float row_max, double inv_Z,
    const uint64_t* __restrict__ row_mask, int mask_words,
    DevSparseSub64 sub,
    double* __restrict__ chunk_rem, double* __restrict__ chunk_orig) {
  __shared__ int32_t s_sub_id[kSpecMaxSparseSub];
  __shared__ float s_sub_p[kSpecMaxSparseSub];
  __shared__ int s_sub_cnt;
  __shared__ double s_rem[8];
  __shared__ double s_orig[8];

  const int c = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;
  const int lo = c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);

  if (tid == 0) {
    int cnt = 0;
    for (int k = 0; k < sub.count; ++k) {
      const int32_t id = sub.ids[k];
      if (id >= lo && id < hi) {
        s_sub_id[cnt] = id;
        s_sub_p[cnt] = sub.probs[k];
        ++cnt;
      }
    }
    s_sub_cnt = cnt;
  }
  __syncthreads();

  const int nsub = s_sub_cnt;
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  double r_sum = 0.0;
  double o_sum = 0.0;

  for (int i = lo + tid; i < hi; i += 256) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(logits_row + i), mult, softcap);
    if (v <= -1e30f || !isfinite(v)) continue;
    const float e = expf(v * inv_t - row_max);
    if (use_min_p && e < min_p) continue;
    const float p0 = static_cast<float>(static_cast<double>(e) * inv_Z);
    o_sum += static_cast<double>(p0);
    float rem = p0;
    if (nsub > 0) {
      for (int k = 0; k < nsub; ++k) {
        if (s_sub_id[k] == i) {
          rem = fmaxf(0.0f, p0 - s_sub_p[k]);
          break;
        }
      }
    }
    r_sum += static_cast<double>(rem);
  }

  r_sum = warp_reduce_sum_f64(r_sum);
  o_sum = warp_reduce_sum_f64(o_sum);
  if (lane == 0) {
    s_rem[warp] = r_sum;
    s_orig[warp] = o_sum;
  }
  __syncthreads();

  if (warp == 0) {
    double br = (lane < 8) ? s_rem[lane] : 0.0;
    double bo = (lane < 8) ? s_orig[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      br += __shfl_xor_sync(0xFFFFFFFFu, br, mask);
      bo += __shfl_xor_sync(0xFFFFFFFFu, bo, mask);
    }
    if (lane == 0) {
      chunk_rem[c] = br;
      chunk_orig[c] = bo;
    }
  }
}

// Residual Sampler Stage 2 (`<<<1, 256>>>`): exact cumulative CDF pick in token-index order `0 .. V-1` (`4 B` output!).
static __global__ void __launch_bounds__(256) k_spec_residual_pick_token(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    float row_max, double inv_Z,
    const uint64_t* __restrict__ row_mask, int mask_words,
    DevSparseSub64 sub,
    const double* __restrict__ chunk_rem, const double* __restrict__ chunk_orig,
    double u_rand, int32_t* __restrict__ out_tok) {
  __shared__ int s_win_chunk;
  __shared__ int s_use_rem;
  __shared__ double s_rem_target;
  __shared__ int32_t s_sub_id[kSpecMaxSparseSub];
  __shared__ float s_sub_p[kSpecMaxSparseSub];
  __shared__ int s_sub_cnt;
  __shared__ double s_warp_tot[8];
  __shared__ int s_win_tid;
  __shared__ int s_last_nz;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;

  if (tid == 0) {
    double tot_rem = 0.0;
    double tot_orig = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      tot_rem += chunk_rem[c];
      tot_orig += chunk_orig[c];
    }
    const bool use_rem = (tot_rem > 1e-12);
    const double tot = use_rem ? tot_rem : tot_orig;
    const double* arr = use_rem ? chunk_rem : chunk_orig;
    const double target = u_rand * tot;

    int win_c = -1;
    int last_c = 0;
    double cum = 0.0;
    double pref_before = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      const double w = arr[c];
      if (w > 0.0) last_c = c;
      if (win_c < 0 && w > 0.0 && (cum + w) >= target) {
        win_c = c;
        pref_before = cum;
      }
      cum += w;
    }
    if (win_c < 0) {
      win_c = last_c;
      pref_before = 0.0;
      for (int c = 0; c < win_c; ++c) pref_before += arr[c];
    }
    s_win_chunk = win_c;
    s_use_rem = use_rem ? 1 : 0;
    s_rem_target = target - pref_before;

    const int lo = win_c * chunk_sz;
    const int hi = min(n_vocab, lo + chunk_sz);
    int cnt = 0;
    if (use_rem) {
      for (int k = 0; k < sub.count; ++k) {
        const int32_t id = sub.ids[k];
        if (id >= lo && id < hi) {
          s_sub_id[cnt] = id;
          s_sub_p[cnt] = sub.probs[k];
          ++cnt;
        }
      }
    }
    s_sub_cnt = cnt;
    s_last_nz = 0;
  }
  __syncthreads();

  const int win_c = s_win_chunk;
  const bool use_rem = (s_use_rem != 0);
  const int nsub = s_sub_cnt;
  const int lo = win_c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  double rem_target = s_rem_target;
  int32_t last_nz = 0;

  for (int base = lo; base < hi; base += 256) {
    const int idx = base + tid;
    double w = 0.0;
    if (idx < hi && spec_mask_allowed(row_mask, mask_words, idx)) {
      const float v = spec_apply_logit(__ldg(logits_row + idx), mult, softcap);
      if (v > -1e30f && isfinite(v)) {
        const float e = expf(v * inv_t - row_max);
        if (!use_min_p || e >= min_p) {
          const float p0 = static_cast<float>(static_cast<double>(e) * inv_Z);
          float pv = p0;
          if (use_rem && nsub > 0) {
            for (int k = 0; k < nsub; ++k) {
              if (s_sub_id[k] == idx) {
                pv = fmaxf(0.0f, p0 - s_sub_p[k]);
                break;
              }
            }
          }
          w = static_cast<double>(pv);
        }
      }
    }

    // Exact warp-level inclusive prefix sum in FP64
    double scan = w;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const double prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
      if (lane >= off) scan += prev;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();

    // Prefix sum across 8 warp totals on Warp 0
    if (warp == 0) {
      double wt = (lane < 8) ? s_warp_tot[lane] : 0.0;
#pragma unroll
      for (int off = 1; off <= 4; off <<= 1) {
        const double prev = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) wt += prev;
      }
      if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();

    const double warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0.0;
    const double inc = warp_base + scan;
    const double slice_tot = s_warp_tot[7];

    // Track last non-zero index and first winning thread in this 256-element slice (0 races!)
    const bool is_nz = (w > 0.0);
    const bool is_win = is_nz && (inc >= rem_target);
    const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, is_nz);
    const unsigned win_mask = __ballot_sync(0xFFFFFFFFu, is_win);
    if (tid == 0) {
      s_win_tid = 256;
      s_last_nz = -1;
    }
    __syncthreads();
    if (lane == 0) {
      if (win_mask != 0u) {
        atomicMin(&s_win_tid, warp * 32 + (__ffs(static_cast<int>(win_mask)) - 1));
      }
      if (nz_mask != 0u) {
        atomicMax(&s_last_nz, warp * 32 + (31 - __clz(nz_mask)));
      }
    }
    __syncthreads();

    if (s_win_tid < 256) {
      if (tid == 0) *out_tok = base + s_win_tid;
      return;
    }
    if (s_last_nz >= 0) last_nz = base + s_last_nz;
    rem_target -= slice_tot;
  }

  if (tid == 0) *out_tok = last_nz;
}

// Reusable device + pinned-host scratch state for exact GPU SpecInfer verification (`~26 KiB` static VRAM).
struct GpuSpecSamplerState {
  float* d_row_max = nullptr;
  double* d_row_Z = nullptr;
  float* d_part_max = nullptr;
  double* d_part_sum = nullptr;
  float* d_edge_probs = nullptr;
  double* d_chunk_rem = nullptr;
  double* d_chunk_orig = nullptr;
  int32_t* d_sampled_tok = nullptr;

  uint64_t* d_masks = nullptr;
  uint64_t* h_masks_pin = nullptr;
  size_t mask_words_cap = 0;

  float* d_logit_row_tmp = nullptr;
  float* h_logit_row_pin = nullptr;
  size_t logit_row_cap = 0;

  float* d_lp_s1_val = nullptr;
  int32_t* d_lp_s1_idx = nullptr;
  float* d_lp_out_val = nullptr;
  int32_t* d_lp_out_idx = nullptr;
  float* h_lp_out_val = nullptr;
  int32_t* h_lp_out_idx = nullptr;

  float* h_row_max_pin = nullptr;
  double* h_row_Z_pin = nullptr;
  float* h_edge_probs_pin = nullptr;
  int32_t* h_sampled_tok_pin = nullptr;

  cudaError_t init() {
    cudaError_t st = cudaSuccess;
    auto ck = [&](cudaError_t e) { if (st == cudaSuccess && e != cudaSuccess) st = e; };
    ck(cudaMalloc(&d_row_max, static_cast<size_t>(kSpecMaxRows) * sizeof(float)));
    ck(cudaMalloc(&d_row_Z, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMalloc(&d_part_max, static_cast<size_t>(kSpecMaxRows * kSpecProbChunks) * sizeof(float)));
    ck(cudaMalloc(&d_part_sum, static_cast<size_t>(kSpecMaxRows * kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_edge_probs, static_cast<size_t>(kSpecMaxQueryEdges) * sizeof(float)));
    ck(cudaMalloc(&d_chunk_rem, static_cast<size_t>(kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_chunk_orig, static_cast<size_t>(kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_sampled_tok, sizeof(int32_t)));
    ck(cudaMallocHost(&h_row_max_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(float)));
    ck(cudaMallocHost(&h_row_Z_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMallocHost(&h_edge_probs_pin, static_cast<size_t>(kSpecMaxQueryEdges) * sizeof(float)));
    ck(cudaMallocHost(&h_sampled_tok_pin, sizeof(int32_t)));
    if (st != cudaSuccess) free_all();
    return st;
  }

  cudaError_t ensure_masks(size_t total_words) {
    if (total_words <= mask_words_cap) return cudaSuccess;
    if (d_masks) { (void)cudaFree(d_masks); d_masks = nullptr; }
    if (h_masks_pin) { (void)cudaFreeHost(h_masks_pin); h_masks_pin = nullptr; }
    mask_words_cap = 0;
    const size_t alloc_words = std::max<size_t>(total_words, 1);
    cudaError_t st = cudaMalloc(&d_masks, alloc_words * sizeof(uint64_t));
    if (st != cudaSuccess) return st;
    st = cudaMallocHost(&h_masks_pin, alloc_words * sizeof(uint64_t));
    if (st != cudaSuccess) {
      (void)cudaFree(d_masks);
      d_masks = nullptr;
      return st;
    }
    mask_words_cap = alloc_words;
    return cudaSuccess;
  }

  cudaError_t ensure_logit_row(size_t n_vocab, bool need_dev_tmp) {
    if (n_vocab > logit_row_cap) {
      if (h_logit_row_pin) { (void)cudaFreeHost(h_logit_row_pin); h_logit_row_pin = nullptr; }
      if (d_logit_row_tmp) { (void)cudaFree(d_logit_row_tmp); d_logit_row_tmp = nullptr; }
      logit_row_cap = 0;
      cudaError_t st = cudaMallocHost(&h_logit_row_pin, n_vocab * sizeof(float));
      if (st != cudaSuccess) return st;
      logit_row_cap = n_vocab;
    }
    if (need_dev_tmp && !d_logit_row_tmp) {
      cudaError_t st = cudaMalloc(&d_logit_row_tmp, logit_row_cap * sizeof(float));
      if (st != cudaSuccess) return st;
    }
    return cudaSuccess;
  }

  void free_all() noexcept {
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    cf(d_row_max); cf(d_row_Z); cf(d_part_max); cf(d_part_sum);
    cf(d_edge_probs); cf(d_chunk_rem); cf(d_chunk_orig); cf(d_sampled_tok);
    cf(d_masks); chf(h_masks_pin); mask_words_cap = 0;
    cf(d_logit_row_tmp); chf(h_logit_row_pin); logit_row_cap = 0;
    cf(d_lp_s1_val); cf(d_lp_s1_idx); cf(d_lp_out_val); cf(d_lp_out_idx);
    chf(h_lp_out_val); chf(h_lp_out_idx);
    chf(h_row_max_pin); chf(h_row_Z_pin); chf(h_edge_probs_pin); chf(h_sampled_tok_pin);
  }
};

inline cudaError_t gpu_copy_logit_row(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float* dst_host) {
  const bool need_xform = (eff_mult != 1.0f) || (eff_softcap > 0.0f);
  cudaError_t err = st.ensure_logit_row(static_cast<size_t>(n_vocab), need_xform);
  if (err != cudaSuccess) return err;
  const float* src = d_logits + static_cast<size_t>(row) * n_vocab;
  const float* copy_src = src;
  if (need_xform) {
    k_spec_scale_softcap_copy_row<<<static_cast<unsigned>((n_vocab + 255) / 256), 256, 0, stream>>>(
        src, n_vocab, eff_mult, eff_softcap, st.d_logit_row_tmp);
    copy_src = st.d_logit_row_tmp;
  }
  err = cudaMemcpyAsync(st.h_logit_row_pin, copy_src, static_cast<size_t>(n_vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(dst_host, st.h_logit_row_pin, static_cast<size_t>(n_vocab) * sizeof(float));
  return cudaSuccess;
}

inline cudaError_t gpu_query_tree_probs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int M, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    const DevEdgeQuery64& q,
    float* out_row_max, double* out_row_Z, float* out_edge_prob,
    const uint64_t* const* row_masks = nullptr, int mask_words = 0) {
  const uint64_t* d_mask_ptr = nullptr;
  if (row_masks && mask_words > 0) {
    const size_t total_w = static_cast<size_t>(M) * static_cast<size_t>(mask_words);
    cudaError_t err = st.ensure_masks(total_w);
    if (err != cudaSuccess) return err;
    for (int m = 0; m < M; ++m) {
      uint64_t* dst = st.h_masks_pin + static_cast<size_t>(m) * mask_words;
      if (row_masks[m]) {
        std::memcpy(dst, row_masks[m], static_cast<size_t>(mask_words) * sizeof(uint64_t));
      } else {
        std::memset(dst, 0xFF, static_cast<size_t>(mask_words) * sizeof(uint64_t));
      }
    }
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, total_w * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }

  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  const dim3 g1(static_cast<unsigned>(kSpecProbChunks), static_cast<unsigned>(M));

  if (!use_min_p) {
    k_spec_softmax_online_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max, st.d_part_sum);
    k_spec_softmax_reduce_s2<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_part_sum, /*online_mode=*/true, st.d_row_max, st.d_row_Z);
  } else {
    k_spec_softmax_max_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max);
    k_spec_softmax_reduce_max<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_row_max);
    k_spec_softmax_minp_sum_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
        d_mask_ptr, mask_words, st.d_row_max, st.d_part_sum);
    k_spec_softmax_reduce_s2<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_part_sum, /*online_mode=*/false, st.d_row_max, st.d_row_Z);
  }

  if (q.count > 0) {
    k_spec_gather_edge_probs<<<1, 64, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
        d_mask_ptr, mask_words, st.d_row_max, st.d_row_Z, q, st.d_edge_probs);
  }

  cudaError_t err = cudaMemcpyAsync(st.h_row_max_pin, st.d_row_max,
                                    static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_row_Z_pin, st.d_row_Z,
                        static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  if (q.count > 0) {
    err = cudaMemcpyAsync(st.h_edge_probs_pin, st.d_edge_probs,
                          static_cast<size_t>(q.count) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
  }
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(out_row_max, st.h_row_max_pin, static_cast<size_t>(M) * sizeof(float));
  std::memcpy(out_row_Z, st.h_row_Z_pin, static_cast<size_t>(M) * sizeof(double));
  if (q.count > 0 && out_edge_prob) {
    std::memcpy(out_edge_prob, st.h_edge_probs_pin, static_cast<size_t>(q.count) * sizeof(float));
  }
  return cudaSuccess;
}

inline cudaError_t gpu_query_row_tok_probs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    float row_max, double row_Z,
    const DevTokList64& toks, float* probs_out,
    const uint64_t* row_mask = nullptr, int mask_words = 0) {
  if (toks.count <= 0) return cudaSuccess;
  const uint64_t* d_mask_ptr = nullptr;
  if (row_mask && mask_words > 0) {
    cudaError_t err = st.ensure_masks(static_cast<size_t>(mask_words));
    if (err != cudaSuccess) return err;
    std::memcpy(st.h_masks_pin, row_mask, static_cast<size_t>(mask_words) * sizeof(uint64_t));
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, static_cast<size_t>(mask_words) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }
  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  k_spec_gather_row_tok_probs<<<1, 64, 0, stream>>>(
      d_logits + static_cast<size_t>(row) * n_vocab, n_vocab,
      eff_mult, eff_softcap, inv_t, min_p, d_mask_ptr, mask_words,
      row_max, row_Z, toks, st.d_edge_probs);
  cudaError_t err = cudaMemcpyAsync(st.h_edge_probs_pin, st.d_edge_probs,
                                    static_cast<size_t>(toks.count) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(probs_out, st.h_edge_probs_pin, static_cast<size_t>(toks.count) * sizeof(float));
  return cudaSuccess;
}

inline cudaError_t gpu_sample_residual_row(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    float row_max, double row_Z,
    const DevSparseSub64& sub, double u_rand, int32_t& out_tok,
    const uint64_t* row_mask = nullptr, int mask_words = 0) {
  const uint64_t* d_mask_ptr = nullptr;
  if (row_mask && mask_words > 0) {
    cudaError_t err = st.ensure_masks(static_cast<size_t>(mask_words));
    if (err != cudaSuccess) return err;
    std::memcpy(st.h_masks_pin, row_mask, static_cast<size_t>(mask_words) * sizeof(uint64_t));
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, static_cast<size_t>(mask_words) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }
  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  const double inv_Z = (row_Z > 1e-30) ? (1.0 / row_Z) : 0.0;
  const float* logits_row = d_logits + static_cast<size_t>(row) * n_vocab;

  k_spec_residual_chunk_sums<<<kSpecProbChunks, 256, 0, stream>>>(
      logits_row, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
      row_max, inv_Z, d_mask_ptr, mask_words, sub,
      st.d_chunk_rem, st.d_chunk_orig);
  k_spec_residual_pick_token<<<1, 256, 0, stream>>>(
      logits_row, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
      row_max, inv_Z, d_mask_ptr, mask_words, sub,
      st.d_chunk_rem, st.d_chunk_orig, u_rand, st.d_sampled_tok);

  cudaError_t err = cudaMemcpyAsync(st.h_sampled_tok_pin, st.d_sampled_tok,
                                    sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  out_tok = st.h_sampled_tok_pin[0];
  return cudaSuccess;
}

inline cudaError_t gpu_query_row_top_logprobs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap,
    int32_t chosen_tok, int top_k,
    float& out_chosen_logprob,
    int32_t* out_top_ids, float* out_top_logprobs, int& out_top_count) {
  out_chosen_logprob = -100.0f;
  out_top_count = 0;
  DevEdgeQuery64 dq{};
  dq.count = (chosen_tok >= 0 && chosen_tok < n_vocab) ? 1 : 0;
  dq.row[0] = 0;
  dq.tok[0] = chosen_tok;
  float rmax = 0.0f;
  double rZ = 1.0;
  float eprob = 0.0f;
  float* d_row = d_logits + static_cast<size_t>(row) * n_vocab;
  cudaError_t err = gpu_query_tree_probs(
      stream, st, d_row, 1, n_vocab, eff_mult, eff_softcap, 1.0f, 0.0f, dq, &rmax, &rZ, &eprob);
  if (err != cudaSuccess) return err;
  const double log_Z = static_cast<double>(rmax) + std::log(std::max(1e-300, rZ));
  out_chosen_logprob = static_cast<float>(std::log(std::max(1e-45, static_cast<double>(eprob))));
  const int k = std::clamp(top_k, 0, kTopK20);
  if (k <= 0 || !out_top_ids || !out_top_logprobs) return cudaSuccess;
  if (!st.d_lp_s1_val) {
    cudaError_t a = cudaSuccess;
    auto ck = [&](cudaError_t e) { if (a == cudaSuccess && e != cudaSuccess) a = e; };
    ck(cudaMalloc(&st.d_lp_s1_val, static_cast<size_t>(kTopK20Chunks * kTopK20) * sizeof(float)));
    ck(cudaMalloc(&st.d_lp_s1_idx, static_cast<size_t>(kTopK20Chunks * kTopK20) * sizeof(int32_t)));
    ck(cudaMalloc(&st.d_lp_out_val, static_cast<size_t>(kTopK20) * sizeof(float)));
    ck(cudaMalloc(&st.d_lp_out_idx, static_cast<size_t>(kTopK20) * sizeof(int32_t)));
    ck(cudaMallocHost(&st.h_lp_out_val, static_cast<size_t>(kTopK20) * sizeof(float)));
    ck(cudaMallocHost(&st.h_lp_out_idx, static_cast<size_t>(kTopK20) * sizeof(int32_t)));
    if (a != cudaSuccess) return a;
  }
  launch_logit_softcap_and_topk20(
      stream, d_row, 1, n_vocab, eff_softcap, eff_mult, /*need_scaled_logits=*/false,
      st.d_lp_s1_val, st.d_lp_s1_idx, st.d_lp_out_val, st.d_lp_out_idx, nullptr);
  err = cudaMemcpyAsync(st.h_lp_out_val, st.d_lp_out_val, static_cast<size_t>(k) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_lp_out_idx, st.d_lp_out_idx, static_cast<size_t>(k) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  out_top_count = k;
  for (int i = 0; i < k; ++i) {
    out_top_ids[i] = st.h_lp_out_idx[i];
    out_top_logprobs[i] = static_cast<float>(static_cast<double>(st.h_lp_out_val[i]) - log_Z);
    if (st.h_lp_out_idx[i] == chosen_tok) {
      out_chosen_logprob = out_top_logprobs[i];
    }
  }
  return cudaSuccess;
}

// ---- 8. NVFP4-E2M1 + FWHT-32 4-bit KV Cache (`--kv-mode fp4`: -44.6% VRAM vs INT8, -71.9% vs FP16!) ----
__device__ __forceinline__ float fwht32_lane(float v, int lane) {
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    v = ((lane & mask) == 0) ? (v + o) : (o - v);
  }
  return v * 0.17677669529663688f;
}

__device__ __forceinline__ uint8_t fp4_e2m1_quant_val(float x_norm) {
  const uint8_t sign = (x_norm < 0.0f) ? 8u : 0u;
  const float a = fabsf(x_norm);
  uint8_t mag = 0u;
  if (a >= 5.0f) mag = 7u;       // 6.0
  else if (a >= 3.5f) mag = 6u;  // 4.0
  else if (a >= 2.5f) mag = 5u;  // 3.0
  else if (a >= 1.75f) mag = 4u; // 2.0
  else if (a >= 1.25f) mag = 3u; // 1.5
  else if (a >= 0.75f) mag = 2u; // 1.0
  else if (a >= 0.25f) mag = 1u; // 0.5
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float fp4_e2m1_dequant_nibble(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}

// Applies orthogonal FWHT-32 in-place to every 32-dim group of `[M, n_head, head_dim]` (`head_dim % 32 == 0`).
static __global__ void __launch_bounds__(256) k_fwht32_heads_inplace(
    float* __restrict__ data, int total_heads, int head_dim) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h_idx = static_cast<int>(blockIdx.x) * 8 + warp;
  if (h_idx >= total_heads) return;
  float* row = data + static_cast<size_t>(h_idx) * head_dim;
  const int n_g = head_dim >> 5;
  for (int g = 0; g < n_g; ++g) {
    float v = row[(g << 5) + lane];
    v = fwht32_lane(v, lane);
    row[(g << 5) + lane] = v;
  }
}

// Packs FP16 KV rows written by `launch_qkv_prep_and_cache_write<false>` into
// `NVFP4-E2M1 + FWHT-32` (`d_k_fp4`: `[rows, kv_dim/2]` bytes, `d_k_sc`: `[rows, n_head_kv*(head_dim/32)]` fp16 scales)
// and rotates `d_q` (`[M, n_head, head_dim]`) by `FWHT-32` so `Q_rot . K_rot == Q . K`!
static __global__ void __launch_bounds__(256) k_quantize_kv_fp4_fwht32_and_rot_q(
    float* __restrict__ d_q,
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    int M, int n_head, int n_head_kv, int head_dim,
    bool is_sliding, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    uint8_t* __restrict__ d_k_fp4,
    uint8_t* __restrict__ d_v_fp4,
    __half* __restrict__ d_k_sc,
    __half* __restrict__ d_v_sc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_g = head_dim >> 5;
  const int q_heads = M * n_head;
  const int kv_heads = M * n_head_kv;
  const int total_items = q_heads + kv_heads;
  const int kv_dim = n_head_kv * head_dim;
  const int kv_groups_per_row = n_head_kv * n_g;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    if (item < q_heads) {
      float* qh = d_q + static_cast<size_t>(item) * head_dim;
      for (int g = 0; g < n_g; ++g) {
        const float vr = fwht32_lane(qh[(g << 5) + lane], lane);
        qh[(g << 5) + lane] = vr;
      }
    } else {
      const int kvi = item - q_heads;
      const int m = kvi / n_head_kv;
      const int hkv = kvi - m * n_head_kv;
      const int pos = positions[m];
      const int dst_slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_ring_cap) : pos);
      const __half* kh_in = d_k_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const __half* vh_in = d_v_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      uint8_t* kh_dst = d_k_fp4 + static_cast<size_t>(dst_slot) * (kv_dim >> 1) + static_cast<size_t>(hkv) * (head_dim >> 1);
      uint8_t* vh_dst = d_v_fp4 + static_cast<size_t>(dst_slot) * (kv_dim >> 1) + static_cast<size_t>(hkv) * (head_dim >> 1);
      __half* ks_dst = d_k_sc + static_cast<size_t>(dst_slot) * kv_groups_per_row + static_cast<size_t>(hkv) * n_g;
      __half* vs_dst = d_v_sc + static_cast<size_t>(dst_slot) * kv_groups_per_row + static_cast<size_t>(hkv) * n_g;

      for (int g = 0; g < n_g; ++g) {
        const float kr = fwht32_lane(__half2float(kh_in[(g << 5) + lane]), lane);
        float kamax = fabsf(kr);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, mask));
        const float ksc = (kamax > 1e-12f) ? (kamax / 6.0f) : 0.0f;
        const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
        const uint8_t kq = fp4_e2m1_quant_val(kr * kinv);
        const uint8_t kq_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(kq), 1));
        if ((lane & 1) == 0) kh_dst[(g << 4) + (lane >> 1)] = static_cast<uint8_t>(kq | (kq_hi << 4));
        if (lane == 0) ks_dst[g] = __float2half_rn(ksc);

        const float vr = fwht32_lane(__half2float(vh_in[(g << 5) + lane]), lane);
        float vamax = fabsf(vr);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, mask));
        const float vsc = (vamax > 1e-12f) ? (vamax / 6.0f) : 0.0f;
        const float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
        const uint8_t vq = fp4_e2m1_quant_val(vr * vinv);
        const uint8_t vq_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(vq), 1));
        if ((lane & 1) == 0) vh_dst[(g << 4) + (lane >> 1)] = static_cast<uint8_t>(vq | (vq_hi << 4));
        if (lane == 0) vs_dst[g] = __float2half_rn(vsc);
      }
    }
  }
}

// Universal NVFP4-E2M1 + FWHT-32 FlashAttention (supports single-seq prefill/decode/tree AND multi-seq batched/paged!).
static __global__ void __launch_bounds__(256) k_flash_attention_fp4(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp4,
    const uint8_t* __restrict__ v_fp4,
    const __half* __restrict__ k_sc,
    const __half* __restrict__ v_sc,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ prefix_len_ptr = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int n_g = head_dim >> 5;
  const int kv_dim_bytes = (n_head_kv * head_dim) >> 1;
  const int kv_groups_row = n_head_kv * n_g;

  const int eff_pref = (seqs == nullptr && prefix_len_ptr != nullptr) ? prefix_len_ptr[0] : prefix_len;
  const BatchSeqDesc sd = seqs ? seqs[tok_seq_id[m]] : BatchSeqDesc{0, M, 0, eff_pref};
  const int m_local = m - sd.tok_offset;
  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;

  if (head_dim == 128) {
    // Register-pinned fast path for head_dim == 128 (n_g == 4): zero local-memory spills!
    const float q0 = s_q[lane];
    const float q1 = s_q[32 + lane];
    const float q2 = s_q[64 + lane];
    const float q3 = s_q[96 + lane];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int half_lane = lane >> 1;
    const int odd_lane = lane & 1;

    auto attend_slot_128 = [&](int slot) {
      const uint8_t* kh = k_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * 64;
      const uint8_t* vh = v_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * 64;
      const __half* ks = k_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * 4;
      const __half* vs = v_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * 4;

      const uint8_t pk0 = __ldg(&kh[half_lane]);
      const uint8_t pk1 = __ldg(&kh[16 + half_lane]);
      const uint8_t pk2 = __ldg(&kh[32 + half_lane]);
      const uint8_t pk3 = __ldg(&kh[48 + half_lane]);
      float dot =
          q0 * (fp4_e2m1_dequant_nibble(odd_lane ? (pk0 >> 4) : (pk0 & 15u)) * __half2float(__ldg(&ks[0]))) +
          q1 * (fp4_e2m1_dequant_nibble(odd_lane ? (pk1 >> 4) : (pk1 & 15u)) * __half2float(__ldg(&ks[1]))) +
          q2 * (fp4_e2m1_dequant_nibble(odd_lane ? (pk2 >> 4) : (pk2 & 15u)) * __half2float(__ldg(&ks[2]))) +
          q3 * (fp4_e2m1_dequant_nibble(odd_lane ? (pk3 >> 4) : (pk3 & 15u)) * __half2float(__ldg(&ks[3])));
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;

      const uint8_t pv0 = __ldg(&vh[half_lane]);
      const uint8_t pv1 = __ldg(&vh[16 + half_lane]);
      const uint8_t pv2 = __ldg(&vh[32 + half_lane]);
      const uint8_t pv3 = __ldg(&vh[48 + half_lane]);
      o0 = o0 * alpha + beta * (fp4_e2m1_dequant_nibble(odd_lane ? (pv0 >> 4) : (pv0 & 15u)) * __half2float(__ldg(&vs[0])));
      o1 = o1 * alpha + beta * (fp4_e2m1_dequant_nibble(odd_lane ? (pv1 >> 4) : (pv1 & 15u)) * __half2float(__ldg(&vs[1])));
      o2 = o2 * alpha + beta * (fp4_e2m1_dequant_nibble(odd_lane ? (pv2 >> 4) : (pv2 & 15u)) * __half2float(__ldg(&vs[2])));
      o3 = o3 * alpha + beta * (fp4_e2m1_dequant_nibble(odd_lane ? (pv3 >> 4) : (pv3 & 15u)) * __half2float(__ldg(&vs[3])));
      m_max = m_new;
    };

    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
      if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (t & 15);
      }
      attend_slot_128(slot);
    }
    const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
    for (int j = warp; j < sd.tok_count; j += kWarps) {
      const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
      const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
      if (visible && pos_j >= min_pos) {
        int slot;
        if (kv_slots) {
          slot = kv_slots[sd.tok_offset + j];
        } else if (block_table_stride > 0 && block_tables != nullptr) {
          const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
          if (bid < 0) continue;
          slot = (bid << 4) + (pos_j & 15);
        } else {
          slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
        }
        attend_slot_128(slot);
      }
    }

    if (lane == 0) {
      s_max[warp] = m_max;
      s_sum[warp] = l_sum;
    }
    s_out[warp][lane] = o0;
    s_out[warp][32 + lane] = o1;
    s_out[warp][64 + lane] = o2;
    s_out[warp][96 + lane] = o3;
    __syncthreads();

    if (warp == 0) {
      float g_max = -1e30f;
      for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
      float g_sum = 0.0f;
      float w_scale[kWarps];
      for (int w = 0; w < kWarps; ++w) {
        w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
        g_sum += s_sum[w] * w_scale[w];
      }
      const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
      float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      for (int w = 0; w < kWarps; ++w) {
        const float ws = w_scale[w];
        v0 += s_out[w][lane] * ws;
        v1 += s_out[w][32 + lane] * ws;
        v2 += s_out[w][64 + lane] * ws;
        v3 += s_out[w][96 + lane] * ws;
      }
      dst[lane] = fwht32_lane(v0 * inv_sum, lane);
      dst[32 + lane] = fwht32_lane(v1 * inv_sum, lane);
      dst[64 + lane] = fwht32_lane(v2 * inv_sum, lane);
      dst[96 + lane] = fwht32_lane(v3 * inv_sum, lane);
    }
    return;
  }

  float o_acc[16] = {};

  auto attend_slot = [&](int slot) {
    const uint8_t* kh = k_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (head_dim >> 1);
    const uint8_t* vh = v_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (head_dim >> 1);
    const __half* ks = k_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * n_g;
    const __half* vs = v_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * n_g;

    float dot = 0.0f;
    for (int g = 0; g < n_g; ++g) {
      const float kscale = __half2float(__ldg(&ks[g]));
      const uint8_t pk = __ldg(&kh[(g << 4) + (lane >> 1)]);
      const uint8_t knib = (lane & 1) ? (pk >> 4) : (pk & 15u);
      const float kval = fp4_e2m1_dequant_nibble(knib) * kscale;
      dot += s_q[(g << 5) + lane] * kval;
    }
    dot = warp_reduce_sum(dot) * attn_scale;
    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = expf(m_max - m_new);
    const float beta = expf(dot - m_new);
    l_sum = l_sum * alpha + beta;
    for (int g = 0; g < n_g; ++g) {
      const float vscale = __half2float(__ldg(&vs[g]));
      const uint8_t pv = __ldg(&vh[(g << 4) + (lane >> 1)]);
      const uint8_t vnib = (lane & 1) ? (pv >> 4) : (pv & 15u);
      const float vval = fp4_e2m1_dequant_nibble(vnib) * vscale;
      o_acc[g] = o_acc[g] * alpha + beta * vval;
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    if (visible && pos_j >= min_pos) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  for (int g = 0; g < n_g; ++g) s_out[warp][(g << 5) + lane] = o_acc[g];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int g = 0; g < n_g; ++g) {
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val += s_out[w][(g << 5) + lane] * w_scale[w];
      dst[(g << 5) + lane] = fwht32_lane(val * inv_sum, lane);
    }
  }
}

// ---- 9. Runtime LoRA Adapter Kernels (`y += scale * (x @ A^T) @ B^T`) ----
static __global__ void __launch_bounds__(256) k_lora_proj_a(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ A,
    int M, int rank, int in_dim, float scale,
    float* __restrict__ tmp,
    int lda = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + warp;
  const int m = static_cast<int>(blockIdx.y);
  if (m >= M || r >= rank) return;
  const int eff_lda = (lda > 0) ? lda : in_dim;
  const float* xm = x + static_cast<size_t>(m) * ldx;
  const float* ar = A + static_cast<size_t>(r) * eff_lda;
  float acc = 0.0f;
  for (int k = lane; k < in_dim; k += 32) {
    acc = __fmaf_rn(xm[k], ar[k], acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) tmp[static_cast<size_t>(m) * rank + r] = acc * scale;
}

static __global__ void __launch_bounds__(256) k_lora_proj_b_add(
    const float* __restrict__ tmp,
    const float* __restrict__ B,
    int M, int rank, int out_dim,
    float* __restrict__ y, int ldy) {
  const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (m >= M || n >= out_dim) return;
  const float* tm = tmp + static_cast<size_t>(m) * rank;
  const float* bn = B + static_cast<size_t>(n) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = __fmaf_rn(tm[r], bn[r], acc);
  }
  y[static_cast<size_t>(m) * ldy + n] += acc;
}

inline void launch_lora_add(
    cudaStream_t stream,
    const float* d_x, int ldx,
    const float* d_A, const float* d_B,
    float* d_tmp,
    int M, int rank, int in_dim, int out_dim, float scale,
    float* d_y, int ldy,
    int lda = 0) {
  if (M <= 0 || rank <= 0 || scale == 0.0f) return;
  const dim3 ga(static_cast<unsigned>((rank + 7) / 8), static_cast<unsigned>(M));
  k_lora_proj_a<<<ga, 256, 0, stream>>>(d_x, ldx, d_A, M, rank, in_dim, scale, d_tmp, lda);
  const dim3 gb(static_cast<unsigned>((out_dim + 255) / 256), static_cast<unsigned>(M));
  k_lora_proj_b_add<<<gb, 256, 0, stream>>>(d_tmp, d_B, M, rank, out_dim, d_y, ldy);
}

// ---- 10. Gemma 4 E2B/E4B Per-Layer Embeddings (PLE) Kernels ----
static __global__ void __launch_bounds__(256) k_ple_combine_layers(
    const float* __restrict__ ple_proj,
    const float* __restrict__ ple_tok,
    const float* __restrict__ proj_norm_w,
    int M, int n_layer, int ple_dim,
    float proj_scale, float tok_scale, float rms_eps, bool add_unit,
    float* __restrict__ ple_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int ml = static_cast<int>(blockIdx.x);
  if (ml >= M * n_layer) return;
  const int m = ml / n_layer;
  const int l = ml - m * n_layer;
  const size_t off = (static_cast<size_t>(m) * n_layer + l) * ple_dim;
  const float* p_in = ple_proj + off;
  const float* t_in = ple_tok + off;
  float* o_dst = ple_out + off;

  __shared__ float s_sq[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float sq = 0.0f;
  for (int d = tid; d < ple_dim; d += 256) {
    const float v = p_in[d] * proj_scale;
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(ple_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = proj_norm_w ? s_sq[0] : 1.0f;
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  for (int d = tid; d < ple_dim; d += 256) {
    float pv = p_in[d] * proj_scale;
    if (proj_norm_w) {
      const float w = add_unit ? (1.0f + proj_norm_w[d]) : proj_norm_w[d];
      pv = pv * inv_rms * w;
    }
    o_dst[d] = (pv + t_in[d] * tok_scale) * kInvSqrt2;
  }
}

static __global__ void __launch_bounds__(256) k_ple_gelu_mul_slice(
    float* __restrict__ gate,
    const float* __restrict__ ple_all,
    int M, int n_layer, int l, int ple_dim) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= M * ple_dim) return;
  const int m = idx / ple_dim;
  const int d = idx - m * ple_dim;
  const float x = gate[idx];
  const float g = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
  gate[idx] = g * ple_all[(static_cast<size_t>(m) * n_layer + l) * ple_dim + d];
}

// ---- 11. Embedding Pooling + Optional L2 Normalization (`POST /v1/embeddings`) ----
static __global__ void __launch_bounds__(256) k_pool_embedding_rows(
    const float* __restrict__ x, int M, int D, bool mean_pool,
    float* __restrict__ out_accum) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  if (!mean_pool) {
    out_accum[d] = x[static_cast<size_t>(M - 1) * D + d];
  } else {
    float s = 0.0f;
    for (int m = 0; m < M; ++m) s += x[static_cast<size_t>(m) * D + d];
    out_accum[d] += s;
  }
}

// ============================================================================================================
// Wave 3B (Pillar 3C): Zero-Spill Bounded Top-64 + Online Exact FP64 LSE LM-Head
// ============================================================================================================
inline constexpr int kTopK64 = axd::spec::ds::kTopK64MaxK;
inline constexpr int kTopK64Chunks = 64;

__device__ __forceinline__ bool gpu_topk64_better(float sa, int32_t ia, float sb, int32_t ib) {
  if (ia == 0x7FFFFFFF) return false;
  if (ib == 0x7FFFFFFF) return true;
  return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ void gpu_bitonic_sort_512_desc(float* s_v, int32_t* s_i, int tid) {
  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int mask = stride - 1;
      const int lo = ((tid & ~mask) << 1) | (tid & mask);
      const int hi = lo | stride;
      const bool desc = ((lo & size) == 0);
      const float va = s_v[lo];
      const int32_t ia = s_i[lo];
      const float vb = s_v[hi];
      const int32_t ib = s_i[hi];
      const bool a_better = gpu_topk64_better(va, ia, vb, ib);
      if (desc ? (!a_better) : a_better) {
        s_v[lo] = vb; s_i[lo] = ib;
        s_v[hi] = va; s_i[hi] = ia;
      }
      __syncthreads();
    }
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk64_lse_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx,
    float* __restrict__ s1_max, double* __restrict__ s1_sum_exp) {
  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];
  __shared__ double s_wmax[8];
  __shared__ double s_wsum[8];

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kTopK64) {
    s_v[tid] = -1e38f;
    s_i[tid] = 0x7FFFFFFF;
  }
  __syncthreads();

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  const bool modify = (output_multiplier != 1.0f) || (softcap > 0.0f);
  const int chunk_sz = (n_vocab + kTopK64Chunks - 1) / kTopK64Chunks;
  const int beg = chunk_id * chunk_sz;
  const int end = (beg + chunk_sz < n_vocab) ? (beg + chunk_sz) : n_vocab;

  double t_max = -1e300;
  double t_sum = 0.0;

  for (int base = beg; base < end; base += 256) {
    const int idx = base + tid;
    float v = -1e38f;
    bool valid = false;
    if (idx < end) {
      float raw = row[idx] * output_multiplier;
      if (softcap > 0.0f) raw = softcap * tanhf(raw / softcap);
      if (need_scaled_logits && modify) row[idx] = raw;
      if (isfinite(raw)) {
        v = raw;
        valid = true;
        const double dv = static_cast<double>(raw);
        if (t_sum == 0.0) {
          t_max = dv;
          t_sum = 1.0;
        } else if (dv > t_max) {
          t_sum = t_sum * exp(t_max - dv) + 1.0;
          t_max = dv;
        } else {
          t_sum += exp(dv - t_max);
        }
      }
    }
    const float cut_v = s_v[kTopK64 - 1];
    const int32_t cut_i = s_i[kTopK64 - 1];
    const bool take = valid && gpu_topk64_better(v, idx, cut_v, cut_i);
    if (__syncthreads_or(take)) {
      s_v[kTopK64 + tid] = take ? v : -1e38f;
      s_i[kTopK64 + tid] = take ? idx : 0x7FFFFFFF;
      if (tid < 192) {
        s_v[320 + tid] = -1e38f;
        s_i[320 + tid] = 0x7FFFFFFF;
      }
      __syncthreads();
      gpu_bitonic_sort_512_desc(s_v, s_i, tid);
    }
  }

  double wm = t_max;
  double ws = t_sum;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const double om = __shfl_xor_sync(0xFFFFFFFFu, wm, mask);
    const double os = __shfl_xor_sync(0xFFFFFFFFu, ws, mask);
    if (os > 0.0) {
      if (ws == 0.0) {
        wm = om; ws = os;
      } else if (om > wm) {
        ws = ws * exp(wm - om) + os;
        wm = om;
      } else {
        ws += os * exp(om - wm);
      }
    }
  }
  if (lane == 0) {
    s_wmax[warp] = wm;
    s_wsum[warp] = ws;
  }
  __syncthreads();

  const size_t out_base = (static_cast<size_t>(m) * kTopK64Chunks + chunk_id) * kTopK64;
  if (tid < kTopK64) {
    s1_val[out_base + tid] = s_v[tid];
    s1_idx[out_base + tid] = s_i[tid];
  }
  if (tid == 0) {
    double gm = -1e300;
    double gs = 0.0;
    for (int w = 0; w < 8; ++w) {
      const double m_w = s_wmax[w];
      const double s_w = s_wsum[w];
      if (s_w > 0.0) {
        if (gs == 0.0) {
          gm = m_w; gs = s_w;
        } else if (m_w > gm) {
          gs = gs * exp(gm - m_w) + s_w;
          gm = m_w;
        } else {
          gs += s_w * exp(m_w - gm);
        }
      }
    }
    const size_t c_idx = static_cast<size_t>(m) * kTopK64Chunks + chunk_id;
    s1_max[c_idx] = (gs > 0.0) ? static_cast<float>(gm) : -1e38f;
    s1_sum_exp[c_idx] = gs;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk64_lse_stage2(
    const float* __restrict__ s1_val, const int32_t* __restrict__ s1_idx,
    const float* __restrict__ s1_max, const double* __restrict__ s1_sum_exp,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_max, double* __restrict__ out_sum_exp,
    double* __restrict__ out_lse, int32_t* __restrict__ argmax_out) {
  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kTopK64) {
    s_v[tid] = -1e38f;
    s_i[tid] = 0x7FFFFFFF;
  }
  __syncthreads();

  constexpr int kTotal = kTopK64Chunks * kTopK64;
  const size_t in_base = static_cast<size_t>(m) * kTotal;
  for (int base = 0; base < kTotal; base += 256) {
    const float v = s1_val[in_base + base + tid];
    const int32_t idx = s1_idx[in_base + base + tid];
    const bool take = (idx != 0x7FFFFFFF) && gpu_topk64_better(v, idx, s_v[kTopK64 - 1], s_i[kTopK64 - 1]);
    if (__syncthreads_or(take)) {
      s_v[kTopK64 + tid] = take ? v : -1e38f;
      s_i[kTopK64 + tid] = take ? idx : 0x7FFFFFFF;
      if (tid < 192) {
        s_v[320 + tid] = -1e38f;
        s_i[320 + tid] = 0x7FFFFFFF;
      }
      __syncthreads();
      gpu_bitonic_sort_512_desc(s_v, s_i, tid);
    }
  }

  if (tid < kTopK64) {
    const size_t out_base = static_cast<size_t>(m) * kTopK64;
    out_val[out_base + tid] = s_v[tid];
    out_idx[out_base + tid] = (s_i[tid] == 0x7FFFFFFF) ? -1 : s_i[tid];
  }
  if (tid == 0) {
    const size_t c_base = static_cast<size_t>(m) * kTopK64Chunks;
    double gm = -1e300;
    double gs = 0.0;
    for (int c = 0; c < kTopK64Chunks; ++c) {
      const double sc = s1_sum_exp[c_base + c];
      if (sc <= 0.0) continue;
      const double mc = static_cast<double>(s1_max[c_base + c]);
      if (gs == 0.0) {
        gm = mc; gs = sc;
      } else if (mc > gm) {
        gs = gs * exp(gm - mc) + sc;
        gm = mc;
      } else {
        gs += sc * exp(mc - gm);
      }
    }
    if (out_max) out_max[m] = (gs > 0.0) ? static_cast<float>(gm) : -1e38f;
    if (out_sum_exp) out_sum_exp[m] = gs;
    if (out_lse) out_lse[m] = (gs > 0.0) ? (gm + log(gs)) : gm;
    if (argmax_out) argmax_out[m] = (s_i[0] == 0x7FFFFFFF) ? 0 : s_i[0];
  }
}

inline void launch_logit_softcap_and_topk64_lse(
    cudaStream_t stream,
    float* d_logits, int logit_rows, int n_vocab,
    float softcap, float output_multiplier, bool need_scaled_logits,
    float* d_s1_val, int32_t* d_s1_idx, float* d_s1_max, double* d_s1_sum_exp,
    float* d_out_val, int32_t* d_out_idx,
    float* d_out_max, double* d_out_sum_exp, double* d_out_lse, int32_t* d_argmax) {
  if (logit_rows <= 0 || n_vocab <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK64Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk64_lse_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits,
      d_s1_val, d_s1_idx, d_s1_max, d_s1_sum_exp);
  k_logit_softcap_topk64_lse_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_s1_max, d_s1_sum_exp,
      d_out_val, d_out_idx, d_out_max, d_out_sum_exp, d_out_lse, d_argmax);
}

// ============================================================================================================
// Wave 3B (Pillar 5B): Zero-Spill SM-Adaptive Split-K PagedAttn (`S = min(R, 4)`) + Decode Context Parallelism
// ============================================================================================================
template <int ROW_GROUP>
static __global__ void __launch_bounds__(128, 4) k_flash_paged_splitk_d128_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    int M, int prefix_len, int n_head, int n_head_kv,
    int n_splits, float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_block_table,
    int page_size, int dcp_rank, int dcp_world,
    const int32_t* __restrict__ d_cur_kv_slots,
    const uint32_t* __restrict__ d_tree_mask,
    float* __restrict__ d_part_o,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_attn_out_direct,
    float* __restrict__ d_lse_out_direct) {
  static_assert(ROW_GROUP >= 1 && ROW_GROUP <= 4, "ROW_GROUP in [1, 4]");
  constexpr int kWarps = 4;
  __shared__ float s_q[ROW_GROUP][128];
  __shared__ float s_m[ROW_GROUP][kWarps];
  __shared__ float s_l[ROW_GROUP][kWarps];
  __shared__ float s_o[ROW_GROUP][kWarps][128];
  __shared__ int s_pos_r[ROW_GROUP];
  __shared__ int s_min_p_r[ROW_GROUP];
  __shared__ int s_hist_bounds[2];

  const int h = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * ROW_GROUP;
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int active_r = ((M - m0) < ROW_GROUP) ? (M - m0) : ROW_GROUP;
  if (active_r <= 0) return;

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      const float* qs = q + (static_cast<size_t>(m0 + r) * n_head + h) * 128;
      s_q[r][tid] = __ldg(qs + tid);
    } else {
      s_q[r][tid] = 0.0f;
    }
  }
  if (tid == 0) {
    int h_lo = prefix_len;
    int h_hi = 0;
#pragma unroll
    for (int r = 0; r < ROW_GROUP; ++r) {
      const int p = (r < active_r) ? (d_positions ? d_positions[m0 + r] : (prefix_len + m0 + r)) : 0;
      const int mp = is_sliding ? max(0, p - sliding_window + 1) : 0;
      s_pos_r[r] = p;
      s_min_p_r[r] = mp;
      if (r < active_r) {
        if (mp < h_lo) h_lo = mp;
        const int hi_r = min(prefix_len, p + 1);
        if (hi_r > h_hi) h_hi = hi_r;
      }
    }
    if (h_lo > h_hi) h_lo = h_hi;
    s_hist_bounds[0] = h_lo;
    s_hist_bounds[1] = h_hi;
  }
  __syncthreads();

  const int hist_lo = s_hist_bounds[0];
  const int hist_hi = s_hist_bounds[1];

  const int span = hist_hi - hist_lo;
  const int sp_beg = hist_lo + (span * sp) / n_splits;
  const int sp_end = hist_lo + (span * (sp + 1)) / n_splits;

  float o_acc[ROW_GROUP][4];
  float m_max[ROW_GROUP];
  float l_sum[ROW_GROUP];
#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) o_acc[r][u] = 0.0f;
  }

  const bool pow2_ring = (kv_ring_cap > 0) && ((kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int eff_ps = (page_size > 0) ? page_size : 16;

  for (int t = sp_beg + warp; t < sp_end; t += kWarps) {
    const int log_page = t / eff_ps;
    if (dcp_world > 1 && (log_page % dcp_world) != dcp_rank) continue;

    int phys_tok = t;
    if (d_block_table != nullptr) {
      const int pb = d_block_table[log_page];
      if (pb < 0) continue;
      phys_tok = pb * eff_ps + (t - log_page * eff_ps);
    } else if (is_sliding && kv_ring_cap > 0) {
      phys_tok = pow2_ring ? (t & (kv_ring_cap - 1)) : (t % kv_ring_cap);
    }

    const size_t elem_off = (static_cast<size_t>(phys_tok) * n_head_kv + hkv) * 128;
    const __half* kh = k_cache + elem_off;
    const __half* vh = v_cache + elem_off;
    const float k0 = __half2float(__ldg(kh + lane));
    const float k1 = __half2float(__ldg(kh + 32 + lane));
    const float k2 = __half2float(__ldg(kh + 64 + lane));
    const float k3 = __half2float(__ldg(kh + 96 + lane));
    const float v0 = __half2float(__ldg(vh + lane));
    const float v1 = __half2float(__ldg(vh + 32 + lane));
    const float v2 = __half2float(__ldg(vh + 64 + lane));
    const float v3 = __half2float(__ldg(vh + 96 + lane));

#pragma unroll
    for (int r = 0; r < ROW_GROUP; ++r) {
      if (r < active_r && t >= s_min_p_r[r] && t <= s_pos_r[r]) {
        float dot = __fmaf_rn(s_q[r][lane], k0,
                    __fmaf_rn(s_q[r][32 + lane], k1,
                    __fmaf_rn(s_q[r][64 + lane], k2, s_q[r][96 + lane] * k3)));
        dot = warp_reduce_sum(dot) * attn_scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        const float mn = fmaxf(m_max[r], dot);
        const float a = __expf(m_max[r] - mn);
        const float b = __expf(dot - mn);
        l_sum[r] = l_sum[r] * a + b;
        o_acc[r][0] = __fmaf_rn(b, v0, o_acc[r][0] * a);
        o_acc[r][1] = __fmaf_rn(b, v1, o_acc[r][1] * a);
        o_acc[r][2] = __fmaf_rn(b, v2, o_acc[r][2] * a);
        o_acc[r][3] = __fmaf_rn(b, v3, o_acc[r][3] * a);
        m_max[r] = mn;
      }
    }
  }

  // Current speculative/verify block tokens j = 0 .. M-1 (included exactly once across splits & DCP ranks!).
  if (sp == 0) {
    for (int j = warp; j < M; j += kWarps) {
      const int pos_j = d_positions ? d_positions[j] : (prefix_len + j);
      if (pos_j < prefix_len) continue;  // Already covered by history loop `[0, prefix_len)`.
      // Tree mode (`d_tree_mask != nullptr`) stores sibling nodes at distinct sequential KV addresses
      // `prefix_len + j` even when siblings share the same RoPE position `pos_j` (P1-5).
      const int store_tok_j = (d_tree_mask != nullptr) ? (prefix_len + j) : pos_j;
      const int log_p = store_tok_j / eff_ps;
      // Uniform DCP logical-page ownership across history, block_table, and explicit `d_cur_kv_slots` (P1-3).
      if (dcp_world > 1 && (log_p % dcp_world) != dcp_rank) continue;

      int phys_j = store_tok_j;
      if (d_cur_kv_slots != nullptr) {
        phys_j = d_cur_kv_slots[j];
        if (phys_j < 0) continue;
      } else if (d_block_table != nullptr) {
        const int pb = d_block_table[log_p];
        if (pb < 0) continue;
        phys_j = pb * eff_ps + (store_tok_j - log_p * eff_ps);
      } else if (is_sliding && kv_ring_cap > 0) {
        phys_j = pow2_ring ? (store_tok_j & (kv_ring_cap - 1)) : (store_tok_j % kv_ring_cap);
      }

      const size_t elem_off = (static_cast<size_t>(phys_j) * n_head_kv + hkv) * 128;
      const __half* kh = k_cache + elem_off;
      const __half* vh = v_cache + elem_off;
      const float k0 = __half2float(__ldg(kh + lane));
      const float k1 = __half2float(__ldg(kh + 32 + lane));
      const float k2 = __half2float(__ldg(kh + 64 + lane));
      const float k3 = __half2float(__ldg(kh + 96 + lane));
      const float v0 = __half2float(__ldg(vh + lane));
      const float v1 = __half2float(__ldg(vh + 32 + lane));
      const float v2 = __half2float(__ldg(vh + 64 + lane));
      const float v3 = __half2float(__ldg(vh + 96 + lane));

#pragma unroll
      for (int r = 0; r < ROW_GROUP; ++r) {
        if (r < active_r && pos_j >= s_min_p_r[r]) {
          const int row_id = m0 + r;
          const bool vis = d_tree_mask ? ((j < 32) && (((d_tree_mask[row_id] >> j) & 1u) != 0u)) : (j <= row_id);
          if (vis) {
            float dot = __fmaf_rn(s_q[r][lane], k0,
                        __fmaf_rn(s_q[r][32 + lane], k1,
                        __fmaf_rn(s_q[r][64 + lane], k2, s_q[r][96 + lane] * k3)));
            dot = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
            const float mn = fmaxf(m_max[r], dot);
            const float a = __expf(m_max[r] - mn);
            const float b = __expf(dot - mn);
            l_sum[r] = l_sum[r] * a + b;
            o_acc[r][0] = __fmaf_rn(b, v0, o_acc[r][0] * a);
            o_acc[r][1] = __fmaf_rn(b, v1, o_acc[r][1] * a);
            o_acc[r][2] = __fmaf_rn(b, v2, o_acc[r][2] * a);
            o_acc[r][3] = __fmaf_rn(b, v3, o_acc[r][3] * a);
            m_max[r] = mn;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      if (lane == 0) {
        s_m[r][warp] = m_max[r];
        s_l[r][warp] = l_sum[r];
      }
      s_o[r][warp][lane] = o_acc[r][0];
      s_o[r][warp][32 + lane] = o_acc[r][1];
      s_o[r][warp][64 + lane] = o_acc[r][2];
      s_o[r][warp][96 + lane] = o_acc[r][3];
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      float gm = -1e30f;
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[r][w] > 0.0f) gm = fmaxf(gm, s_m[r][w]);
      }
      float gl = 0.0f;
      float acc = 0.0f;
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[r][w] > 0.0f) {
          const float sc = __expf(s_m[r][w] - gm);
          gl += s_l[r][w] * sc;
          acc += s_o[r][w][tid] * sc;
        }
      }
      const int row_id = m0 + r;
      if (n_splits == 1 && d_attn_out_direct != nullptr) {
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        d_attn_out_direct[(static_cast<size_t>(row_id) * n_head + h) * 128 + tid] = acc * inv;
        if (tid == 0 && d_lse_out_direct != nullptr) {
          d_lse_out_direct[static_cast<size_t>(row_id) * n_head + h] =
              (gl > 0.0f) ? (gm + logf(gl)) : -1e30f;
        }
      } else {
        const size_t slot_idx = (static_cast<size_t>(sp) * M + row_id) * n_head + h;
        d_part_o[slot_idx * 128 + tid] = acc;
        if (tid == 0) {
          d_part_m[slot_idx] = gm;
          d_part_l[slot_idx] = gl;
        }
      }
    }
  }
}

static __global__ void __launch_bounds__(128) k_flash_paged_splitk_reduce_d128(
    const float* __restrict__ d_part_o,
    const float* __restrict__ d_part_m,
    const float* __restrict__ d_part_l,
    int M, int n_head, int n_splits,
    float* __restrict__ d_attn_out,
    float* __restrict__ d_lse_out) {
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);

  float gm = -1e30f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const size_t idx = (static_cast<size_t>(sp) * M + m) * n_head + h;
    if (d_part_l[idx] > 0.0f) gm = fmaxf(gm, d_part_m[idx]);
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const size_t idx = (static_cast<size_t>(sp) * M + m) * n_head + h;
    const float lp = d_part_l[idx];
    if (lp > 0.0f) {
      const float sc = __expf(d_part_m[idx] - gm);
      gl += lp * sc;
      acc += d_part_o[idx * 128 + d] * sc;
    }
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  d_attn_out[(static_cast<size_t>(m) * n_head + h) * 128 + d] = acc * inv;
  if (d == 0 && d_lse_out != nullptr) {
    d_lse_out[static_cast<size_t>(m) * n_head + h] = (gl > 0.0f) ? (gm + logf(gl)) : -1e30f;
  }
}

static __global__ void __launch_bounds__(128) k_dcp_merge_lse_shards(
    const float* __restrict__ d_shard_o,
    const float* __restrict__ d_shard_lse,
    int dcp_world, int M, int n_head, int head_dim,
    float* __restrict__ d_out) {
  __shared__ double sh_w[4];
  __shared__ double sh_inv_w;
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t mh = static_cast<size_t>(m) * n_head + h;
  const size_t stride_mh = static_cast<size_t>(M) * n_head;

  if (tid == 0) {
    double max_lse = -1e300;
    for (int r = 0; r < dcp_world; ++r) {
      const double lse = static_cast<double>(d_shard_lse[static_cast<size_t>(r) * stride_mh + mh]);
      if (lse > -1e20 && lse > max_lse) max_lse = lse;
    }
    double sum_w = 0.0;
    for (int r = 0; r < 4; ++r) {
      double w = 0.0;
      if (r < dcp_world) {
        const double lse = static_cast<double>(d_shard_lse[static_cast<size_t>(r) * stride_mh + mh]);
        if (lse > -1e20) {
          w = exp(lse - max_lse);
          sum_w += w;
        }
      }
      sh_w[r] = w;
    }
    sh_inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  }
  __syncthreads();

  const double inv_w = sh_inv_w;
  for (int d = tid; d < head_dim; d += 128) {
    double acc = 0.0;
    for (int r = 0; r < dcp_world; ++r) {
      const double wr = sh_w[r];
      if (wr > 0.0) {
        const size_t off = (static_cast<size_t>(r) * stride_mh + mh) * head_dim + d;
        acc += (wr * inv_w) * static_cast<double>(d_shard_o[off]);
      }
    }
    d_out[mh * head_dim + d] = static_cast<float>(acc);
  }
}

inline void launch_flash_paged_splitk_d128(
    cudaStream_t stream, int sm_count,
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    int M, int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_block_table, int page_size,
    int dcp_rank, int dcp_world,
    float* d_part_o, float* d_part_m, float* d_part_l,
    float* d_attn_out, float* d_lse_out_opt = nullptr,
    bool exact_repro = false,
    const int32_t* d_cur_kv_slots = nullptr,
    const uint32_t* d_tree_mask = nullptr) {
  if (M <= 0 || n_head <= 0 || n_head_kv <= 0 || !d_q || !d_k_cache || !d_v_cache || !d_attn_out) return;
  if (!axd::spec::paged_attn_swa_tree_ring_safe(
          d_tree_mask != nullptr, d_cur_kv_slots != nullptr, d_block_table != nullptr,
          is_sliding, sliding_window, kv_ring_cap, M, prefix_len)) {
    throw std::invalid_argument(
        "launch_flash_paged_splitk_d128: direct SWA ring verify (M>1) without d_cur_kv_slots requires "
        "kv_ring_cap >= min(prefix_len, sliding_window - 1) + M to avoid overwriting live history");
  }
  const int eff_ctx = is_sliding && sliding_window > 0 ? std::min(prefix_len, sliding_window) : prefix_len;
  axd::multi::ExecTopologyDesc topo{};
  topo.sm_count = sm_count;
  const auto plan = axd::spec::plan_paged_attn_splitk(
      topo, M, n_head_kv, eff_ctx, /*max_chunks=*/16, /*default_mode=*/true,
      /*lossless_preset=*/true, /*require_batch_invariance=*/exact_repro, /*verify=*/false, /*env_fused_on=*/true);
  const bool have_partials = (d_part_o != nullptr && d_part_m != nullptr && d_part_l != nullptr);
  const int n_splits = have_partials ? std::max(1, plan.n_splits) : 1;
  const int row_group = (plan.row_group >= 4 && M >= 4) ? 4 : ((plan.row_group >= 2 && M >= 2) ? 2 : 1);
  const int n_rg = (M + row_group - 1) / row_group;
  const dim3 g1(static_cast<unsigned>(n_head), static_cast<unsigned>(n_rg), static_cast<unsigned>(n_splits));
  if (row_group == 4) {
    k_flash_paged_splitk_d128_s1<4><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  } else if (row_group == 2) {
    k_flash_paged_splitk_d128_s1<2><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  } else {
    k_flash_paged_splitk_d128_s1<1><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  }
  if (n_splits > 1) {
    const dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
    k_flash_paged_splitk_reduce_d128<<<g2, 128, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, M, n_head, n_splits, d_attn_out, d_lse_out_opt);
  }
}

inline void launch_dcp_merge_lse_shards(
    cudaStream_t stream,
    const float* d_shard_o, const float* d_shard_lse,
    int dcp_world, int M, int n_head, int head_dim, float* d_out) {
  if (dcp_world < 2 || dcp_world > 4 || M <= 0 || n_head <= 0 || head_dim <= 0) return;
  const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_dcp_merge_lse_shards<<<grid, 128, 0, stream>>>(
      d_shard_o, d_shard_lse, dcp_world, M, n_head, head_dim, d_out);
}

}  // namespace axd::kern::gpu
