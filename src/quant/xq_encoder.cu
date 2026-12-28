// CUDA GPU Encoder for XQ v2.2 (VXQ v2.1 IDs 80..92, ATXQ v2 IDs 96..108, TXQ v1 IDs 112..117).
// Strictly RAII (zero global/static CUDA pointers for vx-no-global-cuda-static compliance) and 0 B stack spills.
#include "quant/xq_encoder.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/ggml_types.h"
#include "quant/xq/atxq.h"
#include "quant/xq/txq.h"
#include "quant/xq/vxq.h"

namespace {

using namespace xq;

template <int TIER_IDX>
__device__ __forceinline__ constexpr float tier_rms_div_ce() {
  constexpr float kRmsDiv[13] = {
      6.30f,  6.30f,  6.30f,  6.30f,
      6.48f,  9.52f,  7.56f,  8.64f,
      12.32f, 12.32f, 24.00f, 28.80f, 7.56f,
  };
  return kRmsDiv[TIER_IDX];
}

template <int TIER_IDX>
__device__ __forceinline__ constexpr float tier_amax_div_ce() {
  constexpr float kAmaxDiv[13] = {
      0.00f,  0.00f,  0.00f,  0.00f,
      0.00f,  22.50f, 19.95f, 23.50f,
      29.00f, 32.00f, 66.00f, 86.40f, 19.95f,
  };
  return kAmaxDiv[TIER_IDX];
}

__device__ __forceinline__ void rot128_in_reg_f32(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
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
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

__device__ __forceinline__ void warp_bitonic_sort_32(float& key, uint32_t& val, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) == 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float ok = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
      const bool lo = ((lane & stride) == 0);
      const bool swap = (dir == lo) ? (ok < key || (ok == key && ov < val))
                                    : (ok > key || (ok == key && ov > val));
      if (swap) {
        key = ok;
        val = ov;
      }
    }
  }
}

__device__ __forceinline__ void warp_merge_top32(float& k0, uint32_t& m0, float k1, uint32_t m1, int lane) {
  const float rk1 = __shfl_sync(0xFFFFFFFFu, k1, 31 - lane);
  const uint32_t rm1 = __shfl_sync(0xFFFFFFFFu, m1, 31 - lane);
  if (rk1 < k0 || (rk1 == k0 && rm1 < m0)) {
    k0 = rk1;
    m0 = rm1;
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const float ok = __shfl_xor_sync(0xFFFFFFFFu, k0, stride);
    const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, m0, stride);
    const bool lo = ((lane & stride) == 0);
    const bool swap = lo ? (ok < k0 || (ok == k0 && ov < m0))
                         : (ok > k0 || (ok == k0 && ov > m0));
    if (swap) {
      k0 = ok;
      m0 = ov;
    }
  }
}

template <int TIER_IDX>
__device__ __forceinline__ float eval_step_norm_fast(uint32_t st_raw, uint32_t k0m, uint32_t k1m,
                                                     float y0, float y1, float y2, float y3) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);

  uint32_t cv;
  if constexpr (sp.coarse == CoarseKind::Q2) {
    const uint32_t A = ev * k0m;
    cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  } else {
    const uint32_t A = ev * k0m;
    const uint32_t B = ev * k1m;
    cv = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  }

  constexpr float cmid = (sp.coarse == CoarseKind::Q2) ? 15.0f : 30.0f;
  constexpr float sc_f = static_cast<float>(sp.sc);
  const float c0 = (static_cast<float>(cv & 0xFFu) - cmid) * sc_f;
  const float c1 = (static_cast<float>((cv >> 8) & 0xFFu) - cmid) * sc_f;
  const float c2 = (static_cast<float>((cv >> 16) & 0xFFu) - cmid) * sc_f;
  const float c3 = (static_cast<float>((cv >> 24) & 0xFFu) - cmid) * sc_f;

  if constexpr (sp.f_bits == 0) {
    const float d0 = c0 - y0, d1 = c1 - y1, d2 = c2 - y2, d3 = c3 - y3;
    return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
  } else {
    constexpr int f_max = (1 << sp.f_bits) - 1;
    constexpr float f_ctr = 0.5f * static_cast<float>(f_max);
    constexpr float dl = static_cast<float>(sp.delta);
    constexpr float inv_dl = 1.0f / dl;
    auto err1 = [&](float c, float y) -> float {
      const float r = y - c;
      int fi = __float2int_rn(fmaf(r, inv_dl, f_ctr));
      fi = fi < 0 ? 0 : (fi > f_max ? f_max : fi);
      const float d = fmaf(dl, static_cast<float>(fi) - f_ctr, -r);
      return d * d;
    };
    return err1(c0, y0) + err1(c1, y1) + err1(c2, y2) + err1(c3, y3);
  }
}

template <int TIER_IDX>
__device__ __forceinline__ void eval_step_reconstruct(uint32_t st_raw, int phase,
                                                      float y0, float y1, float y2, float y3,
                                                      uint8_t f_out[4], float qint_out[4]) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);

  const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(ev, phase) : decode_coarse_q4(ev, phase);
  constexpr float cmid = (sp.coarse == CoarseKind::Q2) ? 15.0f : 30.0f;
  constexpr float sc_f = static_cast<float>(sp.sc);
  const float c[4] = {
      (static_cast<float>(cv & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 8) & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 16) & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 24) & 0xFFu) - cmid) * sc_f,
  };
  if constexpr (sp.f_bits == 0) {
    (void)y0; (void)y1; (void)y2; (void)y3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      f_out[k] = 0u;
      qint_out[k] = c[k];
    }
  } else {
    const float y[4] = {y0, y1, y2, y3};
    constexpr int f_max = (1 << sp.f_bits) - 1;
    constexpr float f_ctr = 0.5f * static_cast<float>(f_max);
    constexpr float dl = static_cast<float>(sp.delta);
    constexpr float inv_dl = 1.0f / dl;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int fi = __float2int_rn(fmaf(y[k] - c[k], inv_dl, f_ctr));
      fi = fi < 0 ? 0 : (fi > f_max ? f_max : fi);
      f_out[k] = static_cast<uint8_t>(fi);
      qint_out[k] = fmaf(dl, static_cast<float>(fi) - f_ctr, c[k]);
    }
  }
}

__device__ __forceinline__ void pack_qtr_coarse_dev(const uint8_t s[8], int kS_c, uint8_t* dst) {
  if (kS_c == 8) {
    for (int i = 0; i < 8; ++i) dst[i] = s[i];
  } else if (kS_c == 4) {
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<uint8_t>(((s[2 * i] & 0xFu) << 4) | (s[2 * i + 1] & 0xFu));
  } else if (kS_c == 2) {
    dst[0] = static_cast<uint8_t>(((s[0] & 3u) << 6) | ((s[1] & 3u) << 4) | ((s[2] & 3u) << 2) | (s[3] & 3u));
    dst[1] = static_cast<uint8_t>(((s[4] & 3u) << 6) | ((s[5] & 3u) << 4) | ((s[6] & 3u) << 2) | (s[7] & 3u));
  } else {
    uint64_t v = 0ull;
    for (int i = 0; i < 8; ++i) v = (v << 6) | (static_cast<uint64_t>(s[i]) & 63ull);
    for (int i = 0; i < 6; ++i) dst[i] = static_cast<uint8_t>((v >> (40 - 8 * i)) & 0xFFull);
  }
}

__device__ __forceinline__ void pack_qtr_fine_dev(const uint8_t f[8][4], int f_bits, uint8_t* dst) {
  if (f_bits == 0) return;
  auto pack4 = [&](int st) -> uint32_t {
    return static_cast<uint32_t>(f[st][0]) | (static_cast<uint32_t>(f[st][1]) << 8) |
           (static_cast<uint32_t>(f[st][2]) << 16) | (static_cast<uint32_t>(f[st][3]) << 24);
  };
  if (f_bits == 1) {
    uint32_t u0 = 0u;
    for (int st = 0; st < 8; ++st) u0 |= pack4(st) << st;
    wr_u32_le(dst, u0);
  } else if (f_bits == 2) {
    uint32_t w[2] = {0u, 0u};
    for (int st = 0; st < 8; ++st) w[st >> 2] |= pack4(st) << (2 * (st & 3));
    wr_u32_le(dst, w[0]);
    wr_u32_le(dst + 4, w[1]);
  } else if (f_bits == 3) {
    uint32_t u0 = pack4(0) | (pack4(1) << 3);
    uint32_t u1 = pack4(2) | (pack4(3) << 3);
    uint32_t u2 = pack4(4) | (pack4(5) << 3);
    const uint32_t f6 = pack4(6), f7 = pack4(7);
    u0 |= (f6 & 0x03030303u) << 6;
    u1 |= (f6 & 0x04040404u) << 4;
    u1 |= (f7 & 0x01010101u) << 7;
    u2 |= (f7 & 0x06060606u) << 5;
    wr_u32_le(dst, u0);
    wr_u32_le(dst + 4, u1);
    wr_u32_le(dst + 8, u2);
  } else {
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    for (int st = 0; st < 8; ++st) w[st >> 1] |= pack4(st) << (4 * (st & 1));
    for (int i = 0; i < 4; ++i) wr_u32_le(dst + 4 * i, w[i]);
  }
}

inline constexpr int kWarpsPerCta = 4;

template <int TIER_IDX>
__global__ void __launch_bounds__(128, 6) k_encode_xq128_blk(
    const float* __restrict__ W, int n_blocks, int family_id,
    uint8_t* __restrict__ out_blocks, float* __restrict__ out_sig_err) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  constexpr int kS = sp.kS_c;
  constexpr int n_br = 1 << kS;
  constexpr uint32_t mask = (sp.L < 32) ? ((1u << sp.L) - 1u) : 0xFFFFFFFFu;
  constexpr int kWin = sp.L / kS;
  constexpr int kBeam = (n_br >= 32) ? 16 : 32;
  constexpr int kSubLanes = 32 / kBeam;
  constexpr int kChunk = (n_br >= kSubLanes) ? (n_br / kSubLanes) : 1;
  constexpr int bb = 2 + 4 * sp.qtr_bytes;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk_id = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp;
  if (blk_id >= n_blocks) return;

  __shared__ float sm_t[kWarpsPerCta][128];
  __shared__ float sm_y[kWarpsPerCta][128];
  __shared__ uint8_t sm_prev[kWarpsPerCta][32][kBeam];
  __shared__ uint8_t sm_sym[kWarpsPerCta][32][kBeam];
  __shared__ uint8_t sm_path[kWarpsPerCta][32];
  __shared__ uint8_t sm_f[kWarpsPerCta][32][4];

  float* stgt = sm_t[warp];
  float* sy = sm_y[warp];
  auto& s_prev = sm_prev[warp];
  auto& s_sym = sm_sym[warp];

  const float4 v = __ldg(reinterpret_cast<const float4*>(W + static_cast<size_t>(blk_id) * 128 + lane * 4));
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  rot128_in_reg_f32(v0, v1, v2, v3, lane);

  float lsq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsq += __shfl_xor_sync(0xFFFFFFFFu, lsq, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const float rms = sqrtf(lsq * (1.0f / 128.0f));

  uint8_t* dst = out_blocks + static_cast<size_t>(blk_id) * bb;
  if (!(rms > 1e-12f && isfinite(rms) && isfinite(amax))) {
    for (int i = lane; i < bb; i += 32) dst[i] = 0u;
    if (out_sig_err && lane == 0) {
      out_sig_err[static_cast<size_t>(blk_id) * 2 + 0] = 0.0f;
      out_sig_err[static_cast<size_t>(blk_id) * 2 + 1] = 0.0f;
    }
    return;
  }

  constexpr float kAmaxDiv = tier_amax_div_ce<TIER_IDX>();
  float unit = rms / tier_rms_div_ce<TIER_IDX>();
  if constexpr (kAmaxDiv > 0.0f) unit = fmaxf(unit, amax / kAmaxDiv);
  const float inv_unit = 1.0f / unit;

  int step_id;
  if (family_id == 0) {
    const int hi = lane >> 4;
    const int q = (lane >> 2) & 3;
    const int st = (hi << 2) | (lane & 3);
    step_id = (q << 3) | st;
  } else {
    const int q = lane & 3;
    const int st = lane >> 2;
    step_id = (q << 3) | st;
  }
  stgt[step_id * 4 + 0] = v0;
  stgt[step_id * 4 + 1] = v1;
  stgt[step_id * 4 + 2] = v2;
  stgt[step_id * 4 + 3] = v3;
  sy[step_id * 4 + 0] = v0 * inv_unit;
  sy[step_id * 4 + 1] = v1 * inv_unit;
  sy[step_id * 4 + 2] = v2 * inv_unit;
  sy[step_id * 4 + 3] = v3 * inv_unit;
  __syncwarp();

  const int parent_id = lane / kSubLanes;
  const int sub_id = lane % kSubLanes;
  uint32_t b_state = 0u;
  float b_cost = (lane == 0) ? 0.0f : 1e30f;

  for (int t = 0; t < 32; ++t) {
    const int phase = t & 3;
    const uint32_t k0m = k0_const(phase);
    const uint32_t k1m = k1_const(phase);
    const float y0 = sy[t * 4 + 0], y1 = sy[t * 4 + 1], y2 = sy[t * 4 + 2], y3 = sy[t * 4 + 3];

    if (t == 0) {
      float k0 = 1e30f;
      uint32_t m0 = 0u;
      if constexpr (n_br <= 32) {
        if (lane < n_br) {
          const uint32_t sym = static_cast<uint32_t>(lane);
          k0 = eval_step_norm_fast<TIER_IDX>(sym & mask, k0m, k1m, y0, y1, y2, y3);
          m0 = sym;
        }
        warp_bitonic_sort_32(k0, m0, lane);
      } else {
        float k1 = 1e30f;
        uint32_t m1 = 0u;
        constexpr int kPerLane = n_br / 32;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
          const uint32_t sym = static_cast<uint32_t>(lane * kPerLane + i);
          const float e = eval_step_norm_fast<TIER_IDX>(sym & mask, k0m, k1m, y0, y1, y2, y3);
          if (e < k0) { k1 = k0; m1 = m0; k0 = e; m0 = sym; }
          else if (e < k1) { k1 = e; m1 = sym; }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);
      }
      b_cost = (lane < kBeam) ? k0 : 1e30f;
      b_state = (m0 & 0xFFu) & mask;
      if (lane < kBeam) {
        s_prev[0][lane] = 0u;
        s_sym[0][lane] = static_cast<uint8_t>(m0 & 0xFFu);
      }
    } else {
      const uint32_t p_state = (kSubLanes == 1) ? b_state : __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
      const float p_cost = (kSubLanes == 1) ? b_cost : __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);
      float k0 = 1e30f, k1 = 1e30f;
      uint32_t m0 = 0u, m1 = 0u;
      if (p_cost < 1e29f) {
        const uint32_t base_s = p_state << kS;
        const uint32_t p_hi = static_cast<uint32_t>(parent_id) << 8;
        const uint32_t sb = static_cast<uint32_t>(sub_id * kChunk);
        const uint32_t se = sb + static_cast<uint32_t>(kChunk);
        for (uint32_t sym = sb; sym < se; ++sym) {
          const float tot = p_cost + eval_step_norm_fast<TIER_IDX>((base_s | sym) & mask, k0m, k1m, y0, y1, y2, y3);
          if (tot < k0) { k1 = k0; m1 = m0; k0 = tot; m0 = p_hi | sym; }
          else if (tot < k1) { k1 = tot; m1 = p_hi | sym; }
        }
      }
      warp_bitonic_sort_32(k0, m0, lane);
      warp_bitonic_sort_32(k1, m1, lane);
      warp_merge_top32(k0, m0, k1, m1, lane);

      const int parent = static_cast<int>(m0 >> 8);
      const uint32_t sym = m0 & 0xFFu;
      const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
      b_state = ((ps << kS) | sym) & mask;
      b_cost = (lane < kBeam) ? k0 : 1e30f;
      if (lane < kBeam) {
        s_prev[t][lane] = static_cast<uint8_t>(parent);
        s_sym[t][lane] = static_cast<uint8_t>(sym);
      }
    }
  }

  if (lane == 0) {
    int cur = 0;
    for (int t = 31; t >= 0; --t) {
      sm_path[warp][t] = s_sym[t][cur];
      cur = static_cast<int>(s_prev[t][cur]);
    }
  }
  __syncwarp();

  uint32_t my_state = 0u;
  const int w0 = (lane >= kWin) ? (lane - (kWin - 1)) : 0;
  for (int s = w0; s <= lane; ++s) {
    my_state = ((my_state << kS) | static_cast<uint32_t>(sm_path[warp][s])) & mask;
  }

  uint8_t f4[4];
  float qi4[4];
  eval_step_reconstruct<TIER_IDX>(my_state, lane & 7,
                                  sy[lane * 4 + 0], sy[lane * 4 + 1], sy[lane * 4 + 2], sy[lane * 4 + 3],
                                  f4, qi4);
  sm_f[warp][lane][0] = f4[0];
  sm_f[warp][lane][1] = f4[1];
  sm_f[warp][lane][2] = f4[2];
  sm_f[warp][lane][3] = f4[3];

  const float t0 = stgt[lane * 4 + 0], t1 = stgt[lane * 4 + 1], t2 = stgt[lane * 4 + 2], t3 = stgt[lane * 4 + 3];
  float num = fmaf(t0, qi4[0], fmaf(t1, qi4[1], fmaf(t2, qi4[2], t3 * qi4[3])));
  float den = fmaf(qi4[0], qi4[0], fmaf(qi4[1], qi4[1], fmaf(qi4[2], qi4[2], qi4[3] * qi4[3])));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
  }
  float best_d = num / (den + 1e-30f);
  if (!isfinite(best_d)) best_d = 0.0f;
  best_d = fminf(fmaxf(best_d, -65504.0f), 65504.0f);
  const uint16_t d_h = f32_to_f16(best_d);
  const float d_q = f16_to_f32(d_h);

  if (out_sig_err) {
    const float e0 = t0 - qi4[0] * d_q, e1 = t1 - qi4[1] * d_q;
    const float e2 = t2 - qi4[2] * d_q, e3 = t3 - qi4[3] * d_q;
    float err_sq = fmaf(e0, e0, fmaf(e1, e1, fmaf(e2, e2, e3 * e3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) err_sq += __shfl_xor_sync(0xFFFFFFFFu, err_sq, off);
    if (lane == 0) {
      out_sig_err[static_cast<size_t>(blk_id) * 2 + 0] = lsq;
      out_sig_err[static_cast<size_t>(blk_id) * 2 + 1] = err_sq;
    }
  }
  __syncwarp();

  if (lane == 0) wr_u16_le(dst, d_h);
  uint8_t* pay = dst + 2;
  if (lane < 4) {
    const int q = lane;
    uint8_t* qp = pay + q * sp.qtr_bytes;
    uint8_t sq[8];
    for (int st = 0; st < 8; ++st) sq[st] = sm_path[warp][8 * q + st];
    pack_qtr_coarse_dev(sq, kS, qp);
    uint8_t fq[8][4];
    for (int st = 0; st < 8; ++st)
      for (int k = 0; k < 4; ++k) fq[st][k] = sm_f[warp][8 * q + st][k];
    pack_qtr_fine_dev(fq, sp.f_bits, qp + sp.qtr_coarse_b);
  }
}

// ============================================================================================================
// TXQ v1 GPU Preprocessing (1D R_128 + Per-Row RMS Scale + [M/16, K/16] Tile Gathering) & W=16 Tail-Biting DP
// ============================================================================================================

__global__ void __launch_bounds__(256) k_txq_rot128_rows_and_rms(
    const float* __restrict__ W_in,
    float* __restrict__ W_rot,
    float* __restrict__ row_scales,
    int nrows, int ncols) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= nrows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = ncols >> 7;

  float sq = 0.0f;
  for (int b = warp; b < nb; b += 8) {
    const size_t off = static_cast<size_t>(row) * ncols + b * 128 + lane * 4;
    const float4 v = __ldg(reinterpret_cast<const float4*>(W_in + off));
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    rot128_in_reg_f32(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(W_rot + off) = make_float4(v0, v1, v2, v3);
    sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  __shared__ float sm_sq[8];
  if (lane == 0) sm_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += sm_sq[w];
    const float rms = sqrtf(tot / static_cast<float>(ncols));
    row_scales[row] = (rms > 1e-12f && isfinite(rms)) ? (rms / txq::kTxqIh4Std) : 0.0f;
  }
}

__global__ void __launch_bounds__(256) k_txq_gather_tiles16x16(
    const float* __restrict__ W_rot,
    const float* __restrict__ row_scales,
    float* __restrict__ W_tiles_norm,
    int nrows, int ncols) {
  const int n_mt = nrows >> 4;
  const int n_kt = ncols >> 4;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= n_mt * n_kt) return;
  const int mt = tile / n_kt;
  const int kt = tile - mt * n_kt;
  const int tid = static_cast<int>(threadIdx.x);
  const int r_loc = tid >> 4;
  const int c_loc = tid & 15;
  const int r = mt * 16 + r_loc;
  const int c = kt * 16 + c_loc;
  const float rs = row_scales[r];
  const float inv = (rs > 1e-12f) ? (1.0f / rs) : 0.0f;
  W_tiles_norm[static_cast<size_t>(tile) * 256 + tid] = W_rot[static_cast<size_t>(r) * ncols + c] * inv;
}

__global__ void k_build_txq_cb_h2(__half2* __restrict__ cb_h2) {
  const int cw = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (cw < 65536) {
    int i0, i1;
    txq::decode_pair_s8(static_cast<uint32_t>(cw), i0, i1);
    cb_h2[cw] = __floats2half2_rn(static_cast<float>(i0), static_cast<float>(i1));
  }
}

template <int KS, bool USE_SMEM>
__global__ void __launch_bounds__(256) k_encode_txq_w16_unit(
    const float* __restrict__ W_tiles_norm,  // [n_tiles, 256] already normalized by row_scales
    const __half2* __restrict__ cb_h2,
    uint8_t* __restrict__ bp_buf,
    float* __restrict__ c_glb,
    int n_tiles,
    uint32_t* __restrict__ dst_tiles,
    float* __restrict__ Q_int_out) {
  constexpr int M_BITS = 16 - KS;
  constexpr int S = 1 << M_BITS;
  constexpr int P = 1 << KS;
  constexpr int N_WORDS = 4 * KS;
  constexpr int WARM = (KS <= 4) ? 16 : 12;

  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= n_tiles) return;
  const int tid = static_cast<int>(threadIdx.x);

  const float wv = W_tiles_norm[static_cast<size_t>(tile) * 256 + tid];
  __shared__ float sm_W[256];
  __shared__ int sm_bad;
  if (tid == 0) sm_bad = 0;
  __syncthreads();
  if (!isfinite(wv)) atomicOr(&sm_bad, 1);
  sm_W[tid] = isfinite(wv) ? wv : 0.0f;
  __syncthreads();

  if (sm_bad != 0) {
    if (Q_int_out) Q_int_out[static_cast<size_t>(tile) * 256 + tid] = 0.0f;
    if (dst_tiles && tid < N_WORDS) dst_tiles[static_cast<size_t>(tile) * N_WORDS + tid] = 0u;
    return;
  }

  extern __shared__ float sm_dyn[];
  float* c_prev = USE_SMEM ? sm_dyn : (c_glb + static_cast<size_t>(tile) * 2 * S);
  float* c_curr = c_prev + S;

  for (int s = tid; s < S; s += 256) c_prev[s] = 0.0f;
  __syncthreads();

  for (int j = 128 - WARM; j < 128; ++j) {
    const float t0 = sm_W[2 * j], t1 = sm_W[2 * j + 1];
    for (int s_dst = tid; s_dst < S; s_dst += 256) {
      float best = 1e30f;
#pragma unroll 4
      for (int p = 0; p < P; ++p) {
        const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(s_dst);
        const float2 q = __half22float2(__ldg(cb_h2 + cw));
        const float e0 = q.x - t0, e1 = q.y - t1;
        const float c = c_prev[cw >> KS] + fmaf(e0, e0, e1 * e1);
        if (c < best) best = c;
      }
      c_curr[s_dst] = best;
    }
    __syncthreads();
    const float ref = c_curr[0];
    __syncthreads();
    for (int s = tid; s < S; s += 256) c_curr[s] -= ref;
    __syncthreads();
    float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
  }

  __shared__ float sm_bv[256];
  __shared__ int sm_bi[256];
  __shared__ int sm_pin;
  float bc = 1e30f;
  int bi = 0;
  for (int s = tid; s < S; s += 256) {
    if (c_prev[s] < bc) { bc = c_prev[s]; bi = s; }
  }
  sm_bv[tid] = bc;
  sm_bi[tid] = bi;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off && sm_bv[tid + off] < sm_bv[tid]) {
      sm_bv[tid] = sm_bv[tid + off];
      sm_bi[tid] = sm_bi[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) sm_pin = sm_bi[0];
  __syncthreads();

  const int pin = sm_pin;
  for (int s = tid; s < S; s += 256) c_prev[s] = (s == pin) ? 0.0f : 1e20f;
  __syncthreads();

  uint8_t* bp_tile = bp_buf + static_cast<size_t>(tile) * 128 * S;
  for (int j = 0; j < 128; ++j) {
    const float t0 = sm_W[2 * j], t1 = sm_W[2 * j + 1];
    uint8_t* bp_row = bp_tile + static_cast<size_t>(j) * S;
    for (int s_dst = tid; s_dst < S; s_dst += 256) {
      float best = 1e30f;
      uint8_t bp = 0u;
#pragma unroll 4
      for (int p = 0; p < P; ++p) {
        const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(s_dst);
        const float2 q = __half22float2(__ldg(cb_h2 + cw));
        const float e0 = q.x - t0, e1 = q.y - t1;
        const float c = c_prev[cw >> KS] + fmaf(e0, e0, e1 * e1);
        if (c < best) { best = c; bp = static_cast<uint8_t>(p); }
      }
      c_curr[s_dst] = best;
      bp_row[s_dst] = bp;
    }
    __syncthreads();
    if ((j & 7) == 7) {
      const float ref = c_curr[0];
      __syncthreads();
      for (int s = tid; s < S; s += 256) c_curr[s] -= ref;
      __syncthreads();
    }
    float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
  }

  __shared__ uint8_t sm_syms[128];
  __shared__ uint32_t sm_words[N_WORDS];
  if (tid == 0) {
    int cur = pin;
    constexpr uint32_t smask = (1u << KS) - 1u;
    for (int j = 127; j >= 0; --j) {
      const uint8_t p = bp_tile[static_cast<size_t>(j) * S + cur];
      const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(cur);
      sm_syms[j] = static_cast<uint8_t>(cw & smask);
      if (Q_int_out) {
        int i0, i1;
        txq::decode_pair_s8(cw, i0, i1);
        Q_int_out[static_cast<size_t>(tile) * 256 + 2 * j + 0] = static_cast<float>(i0);
        Q_int_out[static_cast<size_t>(tile) * 256 + 2 * j + 1] = static_cast<float>(i1);
      }
      cur = static_cast<int>(cw >> KS);
    }
    for (int w = 0; w < N_WORDS; ++w) sm_words[w] = 0u;
    for (int j = 0; j < 128; ++j) {
      const int bit_pos = (127 - j) * KS;
      const int w = bit_pos >> 5;
      const int sh = bit_pos & 31;
      const uint32_t v = static_cast<uint32_t>(sm_syms[j]) & smask;
      sm_words[w] |= (v << sh);
      if (sh + KS > 32) sm_words[w + 1] |= (v >> (32 - sh));
    }
    uint32_t* out_w = dst_tiles + static_cast<size_t>(tile) * N_WORDS;
    for (int w = 0; w < N_WORDS; ++w) out_w[w] = sm_words[w];
  }
}

__global__ void __launch_bounds__(256) k_txq_refine_row_scales(
    const float* __restrict__ W_rot,
    const float* __restrict__ Q_int_tiles,
    float* __restrict__ row_scales,
    float* __restrict__ out_sig_err,
    int nrows, int ncols) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= nrows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mt = row >> 4;
  const int r_loc = row & 15;
  const int n_kt = ncols >> 4;

  float num = 0.0f, den = 0.0f, sig = 0.0f;
  for (int c = tid; c < ncols; c += 256) {
    const int kt = c >> 4;
    const int c_loc = c & 15;
    const float wv = W_rot[static_cast<size_t>(row) * ncols + c];
    const float qv = Q_int_tiles[static_cast<size_t>(mt * n_kt + kt) * 256 + r_loc * 16 + c_loc];
    num = fmaf(wv, qv, num);
    den = fmaf(qv, qv, den);
    sig = fmaf(wv, wv, sig);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
    sig += __shfl_xor_sync(0xFFFFFFFFu, sig, off);
  }
  __shared__ float sm_n[8], sm_d[8], sm_s[8];
  if (lane == 0) { sm_n[warp] = num; sm_d[warp] = den; sm_s[warp] = sig; }
  __syncthreads();
  if (tid == 0) {
    float tn = 0.0f, td = 0.0f, ts = 0.0f;
    for (int w = 0; w < 8; ++w) { tn += sm_n[w]; td += sm_d[w]; ts += sm_s[w]; }
    const float best_d = (td > 1e-30f && isfinite(tn)) ? (tn / td) : 0.0f;
    row_scales[row] = best_d;
    if (out_sig_err) {
      const float err = fmaxf(0.0f, ts - tn * best_d);
      out_sig_err[static_cast<size_t>(row) * 2 + 0] = ts;
      out_sig_err[static_cast<size_t>(row) * 2 + 1] = err;
    }
  }
}

template <int KS>
int run_txq_dp_batched(int dev_id, const float* d_W_tiles_norm, const __half2* d_cb,
                       int n_tiles, uint32_t* d_dst_tiles, float* d_Qint) {
  constexpr int S = 1 << (16 - KS);
  constexpr int N_WORDS = 4 * KS;
  constexpr size_t SMEM = static_cast<size_t>(2) * S * sizeof(float);
  int max_optin = 49152;
  cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id);
  const bool use_smem = (static_cast<int>(SMEM) + 4608 <= max_optin);
  if (use_smem && SMEM >= 32768) {
    if (cudaFuncSetAttribute(k_encode_txq_w16_unit<KS, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(SMEM)) != cudaSuccess) {
      return -2;
    }
  }
  const int B_MAX = (KS == 3) ? 256 : ((KS == 4) ? 512 : 2048);
  const int batch_cap = std::min(n_tiles, B_MAX);
  uint8_t* d_bp = nullptr;
  float* d_cg = nullptr;
  if (cudaMalloc(&d_bp, static_cast<size_t>(batch_cap) * 128 * S) != cudaSuccess) return -2;
  if (!use_smem) {
    if (cudaMalloc(&d_cg, static_cast<size_t>(batch_cap) * 2 * S * sizeof(float)) != cudaSuccess) {
      cudaFree(d_bp);
      return -2;
    }
  }
  int rc = 0;
  for (int t0 = 0; t0 < n_tiles; t0 += B_MAX) {
    const int bt = std::min(B_MAX, n_tiles - t0);
    if (use_smem) {
      k_encode_txq_w16_unit<KS, true><<<bt, 256, SMEM>>>(
          d_W_tiles_norm + static_cast<size_t>(t0) * 256, d_cb, d_bp, nullptr, bt,
          d_dst_tiles + static_cast<size_t>(t0) * N_WORDS,
          d_Qint ? (d_Qint + static_cast<size_t>(t0) * 256) : nullptr);
    } else {
      k_encode_txq_w16_unit<KS, false><<<bt, 256>>>(
          d_W_tiles_norm + static_cast<size_t>(t0) * 256, d_cb, d_bp, d_cg, bt,
          d_dst_tiles + static_cast<size_t>(t0) * N_WORDS,
          d_Qint ? (d_Qint + static_cast<size_t>(t0) * 256) : nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) { rc = -3; break; }
  }
  if (rc == 0 && cudaDeviceSynchronize() != cudaSuccess) rc = -3;
  if (d_cg) cudaFree(d_cg);
  cudaFree(d_bp);
  return rc;
}

}  // namespace

extern "C" {

int xq_v22_encode_trellis128_f32(int device, int type, const float* f32_host, int64_t n_blocks,
                                 uint8_t* out_host, double* out_sqnr_db) {
  const bool is_vxq = vx::ggml_is_vxq2(static_cast<uint32_t>(type));
  const bool is_atxq = vx::ggml_is_atxq(static_cast<uint32_t>(type));
  if ((!is_vxq && !is_atxq) || !f32_host || !out_host || n_blocks <= 0) return -1;
  const int tier_idx = is_vxq ? (type - 80) : (type - 96);
  const int family_id = is_vxq ? 0 : 1;
  const int bb = 2 + 4 * trellis_tier_spec(tier_idx).qtr_bytes;

  if (cudaSetDevice(device) != cudaSuccess) return -2;

  const int64_t kChunkBlks = 131072;
  const int64_t alloc_blks = std::min(n_blocks, kChunkBlks);
  float* d_W = nullptr;
  uint8_t* d_out = nullptr;
  float* d_se = nullptr;
  if (cudaMalloc(&d_W, static_cast<size_t>(alloc_blks) * 128 * sizeof(float)) != cudaSuccess) return -2;
  if (cudaMalloc(&d_out, static_cast<size_t>(alloc_blks) * bb) != cudaSuccess) { cudaFree(d_W); return -2; }
  if (out_sqnr_db && cudaMalloc(&d_se, static_cast<size_t>(alloc_blks) * 2 * sizeof(float)) != cudaSuccess) {
    cudaFree(d_out); cudaFree(d_W); return -2;
  }

  std::vector<float> h_se;
  if (out_sqnr_db) h_se.resize(static_cast<size_t>(alloc_blks) * 2);
  double tot_sig = 0.0, tot_err = 0.0;
  int rc = 0;

  for (int64_t b0 = 0; b0 < n_blocks; b0 += kChunkBlks) {
    const int nb = static_cast<int>(std::min(kChunkBlks, n_blocks - b0));
    if (cudaMemcpy(d_W, f32_host + static_cast<size_t>(b0) * 128,
                   static_cast<size_t>(nb) * 128 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
      rc = -3; break;
    }
    const int grid = (nb + kWarpsPerCta - 1) / kWarpsPerCta;
    switch (tier_idx) {
      case  0: k_encode_xq128_blk< 0><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  1: k_encode_xq128_blk< 1><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  2: k_encode_xq128_blk< 2><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  3: k_encode_xq128_blk< 3><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  4: k_encode_xq128_blk< 4><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  5: k_encode_xq128_blk< 5><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  6: k_encode_xq128_blk< 6><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  7: k_encode_xq128_blk< 7><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  8: k_encode_xq128_blk< 8><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case  9: k_encode_xq128_blk< 9><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case 10: k_encode_xq128_blk<10><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      case 11: k_encode_xq128_blk<11><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
      default: k_encode_xq128_blk<12><<<grid, 128>>>(d_W, nb, family_id, d_out, d_se); break;
    }
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) { rc = -3; break; }
    if (cudaMemcpy(out_host + static_cast<size_t>(b0) * bb, d_out,
                   static_cast<size_t>(nb) * bb, cudaMemcpyDeviceToHost) != cudaSuccess) {
      rc = -3; break;
    }
    if (d_se) {
      if (cudaMemcpy(h_se.data(), d_se, static_cast<size_t>(nb) * 2 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = -3; break;
      }
      for (int i = 0; i < nb; ++i) {
        tot_sig += static_cast<double>(h_se[static_cast<size_t>(i) * 2 + 0]);
        tot_err += static_cast<double>(h_se[static_cast<size_t>(i) * 2 + 1]);
      }
    }
  }
  if (rc == 0 && out_sqnr_db) {
    *out_sqnr_db = (tot_sig > 0.0) ? (10.0 * std::log10(tot_sig / std::max(tot_err, 1e-30))) : 0.0;
  }
  if (d_se) cudaFree(d_se);
  cudaFree(d_out);
  cudaFree(d_W);
  return rc;
}

int xq_v22_encode_txq_f32(int device, int type, const float* f32_host, int nrows, int ncols,
                          uint8_t* out_tiles_host, float* out_row_scales_host, double* out_sqnr_db) {
  if (!vx::ggml_is_txq(static_cast<uint32_t>(type)) || !f32_host || !out_tiles_host || !out_row_scales_host) return -1;
  if (nrows <= 0 || (nrows % 16) != 0 || ncols <= 0 || (ncols % 128) != 0) return -1;
  const int ks = txq::txq_ks_from_id(type);
  const int n_words = 4 * ks;
  const int n_mt = nrows >> 4;
  const int n_kt = ncols >> 4;
  const int n_tiles = n_mt * n_kt;
  const size_t n_elems = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);

  if (cudaSetDevice(device) != cudaSuccess) return -2;

  float *d_W = nullptr, *d_Wrot = nullptr, *d_Wtiles = nullptr, *d_Qint = nullptr, *d_rs = nullptr, *d_se = nullptr;
  uint32_t* d_dst = nullptr;
  __half2* d_cb = nullptr;

  auto cleanup = [&]() {
    if (d_cb) cudaFree(d_cb);
    if (d_dst) cudaFree(d_dst);
    if (d_se) cudaFree(d_se);
    if (d_rs) cudaFree(d_rs);
    if (d_Qint) cudaFree(d_Qint);
    if (d_Wtiles) cudaFree(d_Wtiles);
    if (d_Wrot) cudaFree(d_Wrot);
    if (d_W) cudaFree(d_W);
  };

  if (cudaMalloc(&d_W, n_elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_Wrot, n_elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_Wtiles, n_elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_Qint, n_elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_rs, static_cast<size_t>(nrows) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_dst, static_cast<size_t>(n_tiles) * n_words * sizeof(uint32_t)) != cudaSuccess ||
      cudaMalloc(&d_cb, 65536 * sizeof(__half2)) != cudaSuccess) {
    cleanup();
    return -2;
  }
  if (out_sqnr_db && cudaMalloc(&d_se, static_cast<size_t>(nrows) * 2 * sizeof(float)) != cudaSuccess) {
    cleanup();
    return -2;
  }

  if (cudaMemcpy(d_W, f32_host, n_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    cleanup();
    return -3;
  }
  k_build_txq_cb_h2<<<256, 256>>>(d_cb);
  k_txq_rot128_rows_and_rms<<<nrows, 256>>>(d_W, d_Wrot, d_rs, nrows, ncols);
  k_txq_gather_tiles16x16<<<n_tiles, 256>>>(d_Wrot, d_rs, d_Wtiles, nrows, ncols);
  if (cudaGetLastError() != cudaSuccess) { cleanup(); return -3; }

  int rc = 0;
  switch (ks) {
    case 3: rc = run_txq_dp_batched<3>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
    case 4: rc = run_txq_dp_batched<4>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
    case 5: rc = run_txq_dp_batched<5>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
    case 6: rc = run_txq_dp_batched<6>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
    case 7: rc = run_txq_dp_batched<7>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
    default: rc = run_txq_dp_batched<8>(device, d_Wtiles, d_cb, n_tiles, d_dst, d_Qint); break;
  }
  if (rc == 0) {
    k_txq_refine_row_scales<<<nrows, 256>>>(d_Wrot, d_Qint, d_rs, d_se, nrows, ncols);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) rc = -3;
  }
  if (rc == 0) {
    if (cudaMemcpy(out_tiles_host, d_dst, static_cast<size_t>(n_tiles) * n_words * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_row_scales_host, d_rs, static_cast<size_t>(nrows) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
      rc = -3;
    }
  }
  if (rc == 0 && out_sqnr_db) {
    std::vector<float> h_se(static_cast<size_t>(nrows) * 2);
    if (cudaMemcpy(h_se.data(), d_se, h_se.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
      rc = -3;
    } else {
      double tot_sig = 0.0, tot_err = 0.0;
      for (int r = 0; r < nrows; ++r) {
        tot_sig += static_cast<double>(h_se[static_cast<size_t>(r) * 2 + 0]);
        tot_err += static_cast<double>(h_se[static_cast<size_t>(r) * 2 + 1]);
      }
      *out_sqnr_db = (tot_sig > 0.0) ? (10.0 * std::log10(tot_sig / std::max(tot_err, 1e-30))) : 0.0;
    }
  }
  cleanup();
  return rc;
}

}  // extern "C"
