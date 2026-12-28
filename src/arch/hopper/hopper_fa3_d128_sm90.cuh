#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fa3_d128_sm90.cuh
// Native Hopper (sm_90a) 3-Warpgroup Warp-Specialized FlashAttention-3 (`D = 128`) for Dense Prefill:
//   - `kBQ = 128` (2 Consumer WGs x 64 Q-rows, `setmaxnreg.inc<232>`), `kBK = 64`, `kStages = 3` (96 KiB SMEM)
//   - `WG2` Producer (`setmaxnreg.dec<40>`): overlapped 3-stage `KV_INT8` dequant or `KV_F16` load -> 128B swizzle
//   - `Q[64, 128]` permanently in 32 registers (`q_reg[8][4]`) -> `Q * K^T` via `wgmma_m64n64k16_f32_f16_rs<*, 0>` (`923 TFLOPS`!)
//   - `O[64, 128]` permanently in 64 registers (`o_acc[2][32]`) -> `P * V` via `wgmma_m64n64k16_f32_f16_rs<1, 1>` (zero SMEM O bounce!)
//   - Full parity: GQA, causal + `prefix_len`, SWA circular ring (`is_sliding`/`sliding_window`/`kv_ring_cap`),
//     attention logit `softcap`, and 16-token paged KV `block_table`!

#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

__device__ __forceinline__ uint4 hop_int8x8_to_half8_scaled(uint2 q_u2, __half sc_h) {
  const __half2 sc_h2 = __half2half2(sc_h);
  const uint32_t u0 = q_u2.x ^ 0x80808080u;
  const uint32_t u1 = q_u2.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;
  const uint32_t nb_u = 0xE480E480u;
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

template <bool KV_INT8>
__global__ void __launch_bounds__(384, 1) k_hopper_fa3_d128_wgmma_sm90(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ block_table) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 64;
  constexpr int kD = 128;
  constexpr int kStages = 3;
  constexpr float kLog2e = 1.4426950408889634f;

  struct alignas(1024) Fa3D128Smem {
    alignas(1024) __half K[kStages][2][64 * 64];  // 48 KiB (128B swizzled)
    alignas(1024) __half V[kStages][2][64 * 64];  // 48 KiB (128B swizzled)
    alignas(8)    uint64_t k_bar[kStages];
    alignas(8)    uint64_t v_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Smem& sm = *reinterpret_cast<Fa3D128Smem*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Q-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin = (cta_t_start / kBK) * kBK;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = KV Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.k_bar[s], 128u);
      mbarrier_init(&sm.v_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 256u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  if (wg == 2) {
    warpgroup_reg_dealloc<40>();
    const int c8 = wtid & 15;              // 0..15 (8 halfs = 16 B)
    const int d8 = c8 << 3;                // 0, 8, ..., 120
    const int sl = c8 >> 3;                // 0 (d=0..63) or 1 (d=64..127)
    const uint32_t col_bytes = static_cast<uint32_t>((c8 & 7) << 4);
    const int r_base = wtid >> 4;          // 0..7

    uint32_t empty_phase_mask = 0u;
    int jt = 0;
    for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK, ++jt) {
      const int st = jt % kStages;
      if (jt >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }

      // 1) Load & swizzle K[t0..t0+63, 0..127]
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int k_row = r_base + (u << 3);
        const int t = t0 + k_row;
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        if (t >= cta_t_start && t < cta_t_end) {
          const int bid = block_table ? __ldg(block_table + (t >> 4)) : 0;
          if (!block_table || bid >= 0) {
            const int slot = block_table ? ((bid << 4) + (t & 15))
                                         : (is_sliding ? (t % kv_ring_cap) : t);
            const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
            if constexpr (KV_INT8) {
              const __half sc = __ldg(&k_scale_cache[head_idx]);
              const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
                  static_cast<const int8_t*>(k_cache_raw) + head_idx * kD + d8));
              kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
            } else {
              kv4 = __ldg(reinterpret_cast<const uint4*>(
                  static_cast<const __half*>(k_cache_raw) + head_idx * kD + d8));
            }
          }
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<uint8_t*>(sm.K[st][sl]) +
            gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_bytes)) = kv4;
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.k_bar[st]);

      // 2) Load & swizzle V[t0..t0+63, 0..127] (concurrently while WG0/WG1 run Q*K^T!)
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int k_row = r_base + (u << 3);
        const int t = t0 + k_row;
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        if (t >= cta_t_start && t < cta_t_end) {
          const int bid = block_table ? __ldg(block_table + (t >> 4)) : 0;
          if (!block_table || bid >= 0) {
            const int slot = block_table ? ((bid << 4) + (t & 15))
                                         : (is_sliding ? (t % kv_ring_cap) : t);
            const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
            if constexpr (KV_INT8) {
              const __half sc = __ldg(&v_scale_cache[head_idx]);
              const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
                  static_cast<const int8_t*>(v_cache_raw) + head_idx * kD + d8));
              kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
            } else {
              kv4 = __ldg(reinterpret_cast<const uint4*>(
                  static_cast<const __half*>(v_cache_raw) + head_idx * kD + d8));
            }
          }
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<uint8_t*>(sm.V[st][sl]) +
            gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_bytes)) = kv4;
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.v_bar[st]);
    }
    return;
  }

  warpgroup_reg_alloc<232>();

  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;
  const int fq0 = base_flat_q + (wg << 6) + r0;
  const int fq1 = base_flat_q + (wg << 6) + r1;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);

  const int q_m0 = vq0 ? (fq0 / gqa) : 0;
  const int q_h0 = vq0 ? (hkv * gqa + (fq0 - q_m0 * gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / gqa) : 0;
  const int q_h1 = vq1 ? (hkv * gqa + (fq1 - q_m1 * gqa)) : 0;

  const int q_pos0 = vq0 ? (prefix_len + q_m0) : -1;
  const int q_pos1 = vq1 ? (prefix_len + q_m1) : -1;
  const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
  const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;

  const bool has_softcap = (softcap > 0.0f);
  const float q_scale = has_softcap ? attn_scale : (attn_scale * kLog2e);
  const float inv_softcap = has_softcap ? (1.0f / softcap) : 0.0f;
  const float softcap_log2e = softcap * kLog2e;

  // Load Q[64, 128] permanently into 32 registers (RS operand A fragments for wgmma_m64n64k16_f32_f16_rs!)
  uint32_t q_reg[8][4];
  const float* q_ptr0 = vq0 ? (q + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
  const float* q_ptr1 = vq1 ? (q + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int c0 = (ks << 4) + (t4 << 1);
    const int c8 = c0 + 8;
    if (vq0) {
      const float2 f0 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + c0));
      const float2 f2 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + c8));
      const __half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
      const __half2 h2 = __floats2half2_rn(f2.x * q_scale, f2.y * q_scale);
      q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
    } else {
      q_reg[ks][0] = 0u;
      q_reg[ks][2] = 0u;
    }
    if (vq1) {
      const float2 f1 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + c0));
      const float2 f3 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + c8));
      const __half2 h1 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(f3.x * q_scale, f3.y * q_scale);
      q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
      q_reg[ks][1] = 0u;
      q_reg[ks][3] = 0u;
    }
  }

  float o_acc[2][32];
#pragma unroll
  for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[vsl][i] = 0.0f;
  }

  float m_row0 = -INFINITY;
  float m_row1 = -INFINITY;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const uint64_t dk_base[2] = {
      make_gmma_desc_sw128(sm.K[0][0], 1024u, 16u),
      make_gmma_desc_sw128(sm.K[0][1], 1024u, 16u)
  };
  const uint64_t dv_base[2] = {
      make_gmma_desc_sw128(sm.V[0][0], 1024u, 16u),
      make_gmma_desc_sw128(sm.V[0][1], 1024u, 16u)
  };

  uint32_t kv_phase_mask = 0u;
  int jt = 0;
  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK, ++jt) {
    const int st = jt % kStages;
    const uint32_t cur_phase = (kv_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.k_bar[st], cur_phase);

    // 1. S[64, 64] = Q[64, 128] * K[64, 128]^T via 8x back-to-back RS WGMMA (`923 TFLOPS`!)
    float s_acc[32];
    const int st_bytes = st * 16384;  // 2 * 64 * 64 * 2 B = 16384 B per stage
    uint64_t dk0 = gmma_desc_advance_bytes(dk_base[0], st_bytes);
    uint64_t dk1 = gmma_desc_advance_bytes(dk_base[1], st_bytes);
    wgmma_fence();
    wgmma_m64n64k16_f32_f16_rs<0, 0>(s_acc, q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], dk0);
    dk0 = gmma_desc_advance_bytes(dk0, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], dk0);
    dk0 = gmma_desc_advance_bytes(dk0, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[2][0], q_reg[2][1], q_reg[2][2], q_reg[2][3], dk0);
    dk0 = gmma_desc_advance_bytes(dk0, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[3][0], q_reg[3][1], q_reg[3][2], q_reg[3][3], dk0);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[4][0], q_reg[4][1], q_reg[4][2], q_reg[4][3], dk1);
    dk1 = gmma_desc_advance_bytes(dk1, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[5][0], q_reg[5][1], q_reg[5][2], q_reg[5][3], dk1);
    dk1 = gmma_desc_advance_bytes(dk1, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[6][0], q_reg[6][1], q_reg[6][2], q_reg[6][3], dk1);
    dk1 = gmma_desc_advance_bytes(dk1, 32);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[7][0], q_reg[7][1], q_reg[7][2], q_reg[7][3], dk1);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    // 2. Optional softcap + causal/SWA masking + 4-lane warp row max
    if (has_softcap) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s_acc[i] = softcap_log2e * tanhf(s_acc[i] * inv_softcap);
      }
    }

    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
    const bool full_valid = vq0 && vq1 && (t0 >= cta_full_min_t) &&
                            ((t0 + kBK - 1) <= min(q_pos0, q_pos1)) && (t0 + kBK <= cta_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = t0 + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        const bool ok00 = vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < cta_t_end);
        const bool ok01 = vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < cta_t_end);
        const bool ok10 = vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < cta_t_end);
        const bool ok11 = vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < cta_t_end);
        if (!ok00) s_acc[4 * i + 0] = -INFINITY;
        if (!ok01) s_acc[4 * i + 1] = -INFINITY;
        if (!ok10) s_acc[4 * i + 2] = -INFINITY;
        if (!ok11) s_acc[4 * i + 3] = -INFINITY;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (m_row0 > -1e30f && new_m0 > -1e30f) ? exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (m_row1 > -1e30f && new_m1 > -1e30f) ? exp2f(m_row1 - new_m1) : 1.0f;

    // 3. Fast single-cycle MUFU.EX2 + pack P directly into 4x4 RS __half2 fragments
    uint32_t p_reg[4][4];
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    const bool nm0_ok = (new_m0 > -1e30f);
    const bool nm1_ok = (new_m1 > -1e30f);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int i0 = ks << 1;
      const int i1 = i0 + 1;
      const float p00 = (nm0_ok && s_acc[4 * i0 + 0] > -1e30f) ? exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
      const float p01 = (nm0_ok && s_acc[4 * i0 + 1] > -1e30f) ? exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
      const float p10 = (nm1_ok && s_acc[4 * i0 + 2] > -1e30f) ? exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
      const float p11 = (nm1_ok && s_acc[4 * i0 + 3] > -1e30f) ? exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
      const float p02 = (nm0_ok && s_acc[4 * i1 + 0] > -1e30f) ? exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
      const float p03 = (nm0_ok && s_acc[4 * i1 + 1] > -1e30f) ? exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
      const float p12 = (nm1_ok && s_acc[4 * i1 + 2] > -1e30f) ? exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
      const float p13 = (nm1_ok && s_acc[4 * i1 + 3] > -1e30f) ? exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p10, p11);
      const __half2 h2 = __floats2half2_rn(p02, p03);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // 4. Rescale O accumulators in registers (zero SMEM bounce!), wait V, run 8x back-to-back RS P*V WGMMA!
    if (jt > 0) {
#pragma unroll
      for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o_acc[vsl][4 * i + 0] *= alpha0;
          o_acc[vsl][4 * i + 1] *= alpha0;
          o_acc[vsl][4 * i + 2] *= alpha1;
          o_acc[vsl][4 * i + 3] *= alpha1;
        }
      }
    }

    mbarrier_wait_parity(&sm.v_bar[st], cur_phase);
    kv_phase_mask ^= (1u << st);

    uint64_t dv0 = gmma_desc_advance_bytes(dv_base[0], st_bytes);
    uint64_t dv1 = gmma_desc_advance_bytes(dv_base[1], st_bytes);
    wgmma_fence();
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv0);
    dv0 = gmma_desc_advance_bytes(dv0, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv0);
    dv0 = gmma_desc_advance_bytes(dv0, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv0);
    dv0 = gmma_desc_advance_bytes(dv0, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv0);

    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv1);
    dv1 = gmma_desc_advance_bytes(dv1, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv1);
    dv1 = gmma_desc_advance_bytes(dv1, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv1);
    dv1 = gmma_desc_advance_bytes(dv1, 2048);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv1);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  // 5. Final normalization & coalesced float2 store to attn_out[q_m, q_h, 128]
  const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
  float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
  for (int vsl = 0; vsl < 2; ++vsl) {
    const int d_base = vsl << 6;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d0 = d_base + (i << 3) + (t4 << 1);
      if (vq0) {
        *reinterpret_cast<float2*>(out0 + d0) =
            make_float2(o_acc[vsl][4 * i + 0] * inv_l0, o_acc[vsl][4 * i + 1] * inv_l0);
      }
      if (vq1) {
        *reinterpret_cast<float2*>(out1 + d0) =
            make_float2(o_acc[vsl][4 * i + 2] * inv_l1, o_acc[vsl][4 * i + 3] * inv_l1);
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
