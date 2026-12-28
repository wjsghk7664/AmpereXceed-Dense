#pragma once
// src/arch/blackwell/bxq_xq_mxfp8_sm120.cuh
// Blackwell Consumer & Workstation (sm_120a / sm_121a: RTX 5060..5090, RTX PRO 4000..6000, GB10)
// FULL-RATE 2.00x MXFP8 Prefill Bridge for ALL 32 XQ v2.2 formats (13 VXQ + 13 ATXQ + 6 TXQ)
// + BXQ-FP6-E2M3 Workstation Full-Rate Kernel with Automatic Consumer 0.50x Fuse Bypass.
//
// 40-GPU Silicon Atlas Laws Enforced:
//   1. GeForce sm_120a (RTX 5090..5060): plain FP8 accF32 & FP6 are 0.50x fused (1,023 F/SM/c),
//      whereas MXFP8 blk32 UE8M0 accF32 runs FULL 1.00x (2,046 F/SM/c = 822.2 TFLOPS on RTX 5090 = 2.00x FREE!).
//   2. Workstation sm_120a (RTX PRO 6000..4000): BOTH MXFP8 and MXFP6 E2M3 run 1.00x (2,046 F/SM/c).
//   3. Zero-overhead strip unpackers emit contiguous linear-R128 MXFP8 `[n_rows, K]` + UE8M0 `[n_rows, K/32]`,
//      feeding the silicon-verified `axd::kern::mxfp8_gpu::launch_mxfp8_gemm_core_sm120<OutSegT, false>`
//      (49.5 KiB SMEM = 2 CTAs/SM inside sm_120a's 99 KiB SMEM limit!).
//
// Copyright 2026 CUDAXceed Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "arch/blackwell/gpu_mxfp8_gemm_sm120.cuh"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "quant/xq/atxq.h"
#include "quant/xq/txq.h"
#include "quant/xq/vxq.h"

namespace axd::kern::bxq_sm120 {

// Quantize linear-R128 INT8 `ActT` (`FitqAct128`) directly to MXFP8 (`a_codes[M, K]`, `a_scales[M, K/32]`).
// 1 warp processes 128 elems (4 x 32-elem MXFP8 blocks; 8 lanes per 32-elem block, 4 elems/lane).
template <typename ActT>
__global__ void __launch_bounds__(256, 4) k_quantize_fitq_act128_mxfp8_sm120(
    const ActT* __restrict__ xq, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const ActT* xb = xq + static_cast<size_t>(r) * nb + b;
    const float sc = __ldg(&xb->scale);
    const uint32_t q4 = static_cast<uint32_t>(__ldg(&xb->qs[lane]));
    const int i0 = static_cast<int>(static_cast<int8_t>(q4 & 0xFFu));
    const int i1 = static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
    const int i2 = static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
    const int i3 = static_cast<int>(static_cast<int8_t>((q4 >> 24) & 0xFFu));

    int qmax = max(max(abs(i0), abs(i1)), max(abs(i2), abs(i3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(sc) * static_cast<float>(qmax);
    uint8_t sb = 0u;
    float inv = 0.0f;
    mxfp8_gpu::mxfp8_scale_from_amax(amax, sb, inv);
    const float mult = sc * inv;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i0) * mult, static_cast<float>(i1) * mult);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i2) * mult, static_cast<float>(i3) * mult);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + (b << 7) + (lane << 2)) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 24);
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(a_scales + static_cast<size_t>(r) * (K >> 5) + (b << 2)) =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
#else
  (void)xq; (void)M; (void)K; (void)a_codes; (void)a_scales;
#endif
}

// VXQ v2.1 (IDs 80..92) -> Linear-R128 MXFP8 Strip Unpacker (0 SMEM, 2 XOR shuffles, coalesced uint4 writes!).
// q=0,1 form blk32 #0 ([0..31]) & #2 ([64..95]); q=2,3 form blk32 #1 ([32..63]) & #3 ([96..127]).
template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_vxq2_strip_mxfp8_sm120(
    const uint8_t* __restrict__ W_qp, int N_total, int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, uint8_t* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int nb = K >> 7;
  const int m_tiles_total = N_total >> 3;
  const int m_tiles = n_strip >> 3;
  const int total_tiles = m_tiles * nb;
  const int warp = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const int mt0 = r_start >> 3;
  const uint16_t* sc_plane = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles_total) * nb * PB);

  for (int ti = warp; ti < total_tiles; ti += static_cast<int>(gridDim.x) * 8) {
    const int mt_loc = ti / nb;
    const int b = ti - mt_loc * nb;
    const int mt_g = mt0 + mt_loc;
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        W_qp + (static_cast<size_t>(mt_g) * nb + b) * PB, lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
    uint32_t max_lo = 0u, max_hi = 0u;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      max_lo = __vmaxu4(max_lo, __vabsdiffu4(qw[st] ^ 0x80808080u, 0x80808080u));
    }
#pragma unroll
    for (int st = 4; st < 8; ++st) {
      qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      max_hi = __vmaxu4(max_hi, __vabsdiffu4(qw[st] ^ 0x80808080u, 0x80808080u));
    }
    auto byte_max = [](uint32_t v) {
      return max(max(v & 0xFFu, (v >> 8) & 0xFFu), max((v >> 16) & 0xFFu, (v >> 24) & 0xFFu));
    };
    uint32_t qm_lo = byte_max(max_lo);
    uint32_t qm_hi = byte_max(max_hi);
    // XOR lane by 4 pairs q=0<->q=1 (blk 0 & blk 2) and q=2<->q=3 (blk 1 & blk 3) in the SAME row j!
    qm_lo = max(qm_lo, __shfl_xor_sync(0xFFFFFFFFu, qm_lo, 4));
    qm_hi = max(qm_hi, __shfl_xor_sync(0xFFFFFFFFu, qm_hi, 4));

    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    uint8_t sb_lo = 0u, sb_hi = 0u;
    float inv_lo = 0.0f, inv_hi = 0.0f;
    mxfp8_gpu::mxfp8_scale_from_amax(fabsf(d) * static_cast<float>(qm_lo), sb_lo, inv_lo);
    mxfp8_gpu::mxfp8_scale_from_amax(fabsf(d) * static_cast<float>(qm_hi), sb_hi, inv_hi);
    const float mult_lo = d * inv_lo;
    const float mult_hi = d * inv_hi;

    auto cvt4 = [](uint32_t s4, float m) -> uint32_t {
      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * m,
          static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * m);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * m,
          static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * m);
      return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    };
    const int r_loc = mt_loc * 8 + j;
    uint8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7);
    *reinterpret_cast<uint4*>(dst + 16 * q) =
        make_uint4(cvt4(qw[0], mult_lo), cvt4(qw[1], mult_lo), cvt4(qw[2], mult_lo), cvt4(qw[3], mult_lo));
    *reinterpret_cast<uint4*>(dst + 64 + 16 * q) =
        make_uint4(cvt4(qw[4], mult_hi), cvt4(qw[5], mult_hi), cvt4(qw[6], mult_hi), cvt4(qw[7], mult_hi));

    // Pack all 4 UE8M0 bytes `[blk0, blk1, blk2, blk3]` into one 32-bit write on `q == 0`!
    const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_lo), 8);
    const uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb_hi), 8);
    if (q == 0) {
      *reinterpret_cast<uint32_t*>(w_scales_out + static_cast<size_t>(r_loc) * (K >> 5) + (b << 2)) =
          static_cast<uint32_t>(sb_lo) | (s1 << 8) | (static_cast<uint32_t>(sb_hi) << 16) | (s3 << 24);
    }
  }
#else
  (void)W_qp; (void)N_total; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// ATXQ v2 (IDs 96..108) -> Linear-R128 MXFP8 Strip Unpacker (coalesced 128B full-sector burst stores!).
// Steps (2*k32, 2*k32+1) cover exact 32-elem block `k32` across lanes q=0..3!
template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_atxq_strip_mxfp8_sm120(
    const uint8_t* __restrict__ W_aligned, int N_total, int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, uint8_t* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  __shared__ uint32_t sm_out[8][8][32];  // 8 warps x 8 rows x 128 B = 8.0 KiB
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const int nb = K >> 7;
  const int m_tiles_total = N_total >> 3;
  const int m_tiles = n_strip >> 3;
  const int total_tiles = m_tiles * nb;
  const int mt0 = r_start >> 3;
  const uint16_t* sc_plane = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles_total) * nb * PB);
  const int r_quarter = lane >> 3;
  const int u4_col = lane & 7;

  for (int ti = static_cast<int>(blockIdx.x) * 8 + warp; ti < total_tiles; ti += static_cast<int>(gridDim.x) * 8) {
    const int mt_loc = ti / nb;
    const int b = ti - mt_loc * nb;
    const int mt_g = mt0 + mt_loc;
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        W_aligned + (static_cast<size_t>(mt_g) * nb + b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));

    uint32_t packed_sb = 0u;
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
      const uint32_t s0 = xq::u8x4_to_s8x4(TIER_IDX, qw[2 * k32 + 0]);
      const uint32_t s1 = xq::u8x4_to_s8x4(TIER_IDX, qw[2 * k32 + 1]);
      const uint32_t m4 = __vmaxu4(__vabsdiffu4(s0 ^ 0x80808080u, 0x80808080u),
                                   __vabsdiffu4(s1 ^ 0x80808080u, 0x80808080u));
      uint32_t qm = max(max(m4 & 0xFFu, (m4 >> 8) & 0xFFu), max((m4 >> 16) & 0xFFu, (m4 >> 24) & 0xFFu));
      qm = max(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 1));
      qm = max(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 2));

      uint8_t sb = 0u;
      float inv = 0.0f;
      mxfp8_gpu::mxfp8_scale_from_amax(fabsf(d) * static_cast<float>(qm), sb, inv);
      const float mult = d * inv;
      packed_sb |= static_cast<uint32_t>(sb) << (k32 * 8);

      auto cvt4 = [](uint32_t s4, float m) -> uint32_t {
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * m,
            static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * m);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * m,
            static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * m);
        return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      };
      sm_out[warp][j][k32 * 8 + q]     = cvt4(s0, mult);
      sm_out[warp][j][k32 * 8 + 4 + q] = cvt4(s1, mult);
    }
    if (q == 0) {
      *reinterpret_cast<uint32_t*>(w_scales_out + static_cast<size_t>(mt_loc * 8 + j) * (K >> 5) + (b << 2)) = packed_sb;
    }
    __syncwarp();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_sub = p * 4 + r_quarter;
      const int r_loc = mt_loc * 8 + r_sub;
      reinterpret_cast<uint4*>(w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7))[u4_col] =
          reinterpret_cast<const uint4*>(sm_out[warp][r_sub])[u4_col];
    }
    __syncwarp();
  }
#else
  (void)W_aligned; (void)N_total; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// TXQ v1 (IDs 112..117) -> Linear-R128 MXFP8 Strip Unpacker (exact 16x32 pair = 1 MXFP8 block per row!).
template <int KS>
__global__ void __launch_bounds__(256, 4) k_unpack_txq_strip_mxfp8_sm120(
    const uint32_t* __restrict__ W_tiles,
    const float* __restrict__ row_scales,
    int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, uint8_t* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int N_WORDS = 4 * KS;
  constexpr int PAIR_WORDS = 2 * N_WORDS;
  __shared__ alignas(16) uint32_t sm_w[8][PAIR_WORDS];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nb32 = K >> 5;
  const int s_start = r_start >> 4;
  const int n_strips = n_strip >> 4;
  const int total_jobs = n_strips * nb32;

  const int bs_a = (126 - (g * 8 + t * 2)) * KS;
  const int w0_a = bs_a >> 5;
  const int sh_a = bs_a & 31;
  const int w1_a = (w0_a + 1 == N_WORDS) ? 0 : (w0_a + 1);
  const bool need1_a = (sh_a > 16 - KS);

  const int bs_b = (126 - ((g + 8) * 8 + t * 2)) * KS;
  const int w0_b = bs_b >> 5;
  const int sh_b = bs_b & 31;
  const int w1_b = (w0_b + 1 == N_WORDS) ? 0 : (w0_b + 1);
  const bool need1_b = (sh_b > 16 - KS);

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int s_loc = job / nb32;
    const int k32 = job - s_loc * nb32;
    const int s_g = s_start + s_loc;
    const uint32_t* sp = W_tiles + (static_cast<size_t>(s_g) * nb32 + k32) * PAIR_WORDS;
    if (lane < PAIR_WORDS) sm_w[warp][lane] = __ldcs(sp + lane);
    if constexpr (PAIR_WORDS > 32) {
      if (lane + 32 < PAIR_WORDS) sm_w[warp][32 + lane] = __ldcs(sp + 32 + lane);
    }
    __syncwarp();

    auto dec = [&](int off, int w0, int w1, int sh, bool n1) -> uint32_t {
      const uint32_t* tp = sm_w[warp] + off;
      const uint32_t bits = __funnelshift_r(tp[w0], n1 ? tp[w1] : 0u, sh);
      return xq::txq::decode_4wt_s8((bits >> KS) & 0xFFFFu, bits & 0xFFFFu);
    };
    const uint32_t a0 = dec(0,       w0_a, w1_a, sh_a, need1_a);
    const uint32_t a2 = dec(N_WORDS, w0_a, w1_a, sh_a, need1_a);
    const uint32_t a1 = dec(0,       w0_b, w1_b, sh_b, need1_b);
    const uint32_t a3 = dec(N_WORDS, w0_b, w1_b, sh_b, need1_b);
    __syncwarp();

    auto emit_row32 = [&](int r_loc, int r_g, uint32_t lo4, uint32_t hi4) {
      const uint32_t m4 = __vmaxu4(__vabsdiffu4(lo4 ^ 0x80808080u, 0x80808080u),
                                   __vabsdiffu4(hi4 ^ 0x80808080u, 0x80808080u));
      uint32_t qm = max(max(m4 & 0xFFu, (m4 >> 8) & 0xFFu), max((m4 >> 16) & 0xFFu, (m4 >> 24) & 0xFFu));
      qm = max(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 1));
      qm = max(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 2));
      const float rs = row_scales ? __ldg(row_scales + r_g) : 1.0f;
      uint8_t sb = 0u;
      float inv = 0.0f;
      mxfp8_gpu::mxfp8_scale_from_amax(fabsf(rs) * static_cast<float>(qm), sb, inv);
      const float mult = rs * inv;
      auto cvt4 = [](uint32_t s4, float m) -> uint32_t {
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * m,
            static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * m);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * m,
            static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * m);
        return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      };
      uint8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * K + (k32 << 5);
      *reinterpret_cast<uint32_t*>(dst + t * 4)      = cvt4(lo4, mult);
      *reinterpret_cast<uint32_t*>(dst + 16 + t * 4) = cvt4(hi4, mult);
      if (t == 0) w_scales_out[static_cast<size_t>(r_loc) * nb32 + k32] = sb;
    };

    emit_row32(s_loc * 16 + g,     s_g * 16 + g,     a0, a2);
    emit_row32(s_loc * 16 + g + 8, s_g * 16 + g + 8, a1, a3);
  }
#else
  (void)W_tiles; (void)row_scales; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// Generic Blackwell sm_120a/sm_121a Full-Rate 2.00x MXFP8 Strip Prefill Driver for XQ v2.2 (`VXQ`, `ATXQ`, `TXQ`).
template <typename ActT, typename OutSegT, typename UnpackStripFn>
inline bool launch_xq_mxfp8_prefill_sm120(
    cudaStream_t stream,
    int N_total, int K, int row_align,
    const __half* d_x_rot_f16, const ActT* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    UnpackStripFn&& unpack_strip_fn) {
  if (!vx::gpu::compiled_binary_has_sm120a_fp4(stream)) return false;
  if (!d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || (N_total % row_align) != 0) return false;
  if (!d_x_rot_f16 && !d_xq) return false;

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t row_w_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5);
  const int align_strip = std::max(128, row_align);
  const size_t min_w_bytes = al256(static_cast<size_t>(align_strip) * K) +
                             al256(static_cast<size_t>(align_strip) * (K >> 5)) + 512ull;
  if (scratch_bytes <= min_w_bytes + 4096ull) return false;

  const size_t want_w_rows = static_cast<size_t>(std::min(N_total, 1024));
  const size_t want_w_bytes = std::max<size_t>(
      min_w_bytes,
      std::min<size_t>(scratch_bytes / 2ull,
                       al256(want_w_rows * K) + al256(want_w_rows * (K >> 5)) + 512ull));

  const size_t all_ac_b = al256(static_cast<size_t>(M) * K);
  const size_t all_as_b = al256(static_cast<size_t>(M) * (K >> 5));
  int m_chunk = M;
  if (all_ac_b + all_as_b + want_w_bytes > scratch_bytes) {
    const size_t act_budget = (scratch_bytes > want_w_bytes + 512ull) ? (scratch_bytes - want_w_bytes - 512ull) : 0ull;
    m_chunk = static_cast<int>(act_budget / row_w_bytes);
    if (m_chunk >= 128) m_chunk &= ~127;
    else if (m_chunk >= 64) m_chunk &= ~63;
    else m_chunk &= ~31;
    if (m_chunk < 32 || M < 32) return false;
    m_chunk = std::min(m_chunk, M);
  }
  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * (K >> 5));
  const size_t act_total = ac_b + as_b;
  if (scratch_bytes <= act_total + min_w_bytes) return false;

  const size_t w_avail = scratch_bytes - act_total;
  const int max_strip_rows = static_cast<int>((w_avail - 512ull) / row_w_bytes) & ~(align_strip - 1);
  if (max_strip_rows < align_strip) return false;
  if (N_total > max_strip_rows && ((M + m_chunk - 1) / m_chunk) > 2) return false;

  uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
  uint8_t* d_a_scales = d_a_codes + ac_b;
  uint8_t* d_w_base = d_a_codes + act_total;

  auto quant_act_chunk = [&](int m0, int mc) {
    const int q_grid = std::min(2048, (mc * nb + 7) / 8);
    if (d_x_rot_f16) {
      mxfp8_gpu::k_quantize_act_mxfp8_sm120<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_x_rot_f16 + static_cast<size_t>(m0) * K, K, mc, K, d_a_codes, d_a_scales);
    } else {
      k_quantize_fitq_act128_mxfp8_sm120<ActT><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_xq + static_cast<size_t>(m0) * nb, mc, K, d_a_codes, d_a_scales);
    }
  };

  auto run_strip_gemm = [&](int r0, int n_strip, int m0, int mc,
                            const uint8_t* d_w_codes, const uint8_t* d_w_scales) {
    OutSegT strip_segs;
    strip_segs.nseg = 0;
    int prev_end = 0;
    for (int s = 0; s < out_segs.nseg; ++s) {
      const int seg_lo = prev_end;
      const int seg_hi = out_segs.end_row[s];
      prev_end = seg_hi;
      const int ov_lo = std::max(seg_lo, r0);
      const int ov_hi = std::min(seg_hi, r0 + n_strip);
      if (ov_lo < ov_hi && out_segs.y[s] != nullptr) {
        const int idx = strip_segs.nseg++;
        strip_segs.y[idx] = out_segs.y[s] + static_cast<size_t>(m0) * out_segs.ldy[s] + (ov_lo - seg_lo);
        strip_segs.end_row[idx] = ov_hi - r0;
        strip_segs.ldy[idx] = out_segs.ldy[s];
        strip_segs.scale[idx] = out_segs.scale[s];
      }
    }
    if (strip_segs.nseg > 0) {
      mxfp8_gpu::launch_mxfp8_gemm_core_sm120<OutSegT, false>(
          stream, d_w_codes, d_w_scales, 0, n_strip, K, d_a_codes, d_a_scales, mc, strip_segs, accumulate);
    }
  };

  if (N_total <= max_strip_rows) {
    const size_t wc_b = al256(static_cast<size_t>(N_total) * K);
    uint8_t* d_w_codes = d_w_base;
    uint8_t* d_w_scales = d_w_base + wc_b;
    unpack_strip_fn(0, N_total, d_w_codes, d_w_scales);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      run_strip_gemm(0, N_total, m0, mc, d_w_codes, d_w_scales);
    }
  } else {
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      for (int r0 = 0; r0 < N_total; r0 += max_strip_rows) {
        const int n_strip = std::min(max_strip_rows, N_total - r0);
        const size_t wc_b = al256(static_cast<size_t>(n_strip) * K);
        uint8_t* d_w_codes = d_w_base;
        uint8_t* d_w_scales = d_w_base + wc_b;
        unpack_strip_fn(r0, n_strip, d_w_codes, d_w_scales);
        run_strip_gemm(r0, n_strip, m0, mc, d_w_codes, d_w_scales);
      }
    }
  }
  return true;
}

// =================================================================================================
// BXQ-FP6-E2M3 (Workstation sm_120a Full-Rate 2,046 F/SM/c + Automatic Consumer 0.50x Fuse Probe!)
// =================================================================================================
static __global__ void k_probe_sm120_fp6_vs_mxfp8(uint64_t* __restrict__ out_cycles) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
  const uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
  const uint32_t sf = 0x7F7F7F7Fu;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
  __syncthreads();
  const uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < 64; ++i) {
    vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<0>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<1>(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<2>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<3>(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sf, sf);
  }
  __syncthreads();
  const uint64_t t1 = clock64();

  vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<0>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
  __syncthreads();
  const uint64_t t2 = clock64();
#pragma unroll 1
  for (int i = 0; i < 64; ++i) {
    vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<0>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<1>(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<2>(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1, sf, sf);
    vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<3>(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sf, sf);
  }
  __syncthreads();
  const uint64_t t3 = clock64();
  if (tid == 0) {
    const uint64_t sink = static_cast<uint64_t>((f0 + f1 + f2 + f3 + g0 + g1 + g2 + g3) < -1e30f);
    out_cycles[0] = (t1 - t0) + sink;
    out_cycles[1] = (t3 - t2) + sink;
  }
#else
  if (threadIdx.x == 0) { out_cycles[0] = 0; out_cycles[1] = 0; }
#endif
}

// Per-device query: returns true ONLY when live sm_120a silicon runs MXFP6 E2M3 at full 1.00x rate (RTX PRO 6000..4000).
// Returns false on GeForce RTX 5090..5060 (0.50x FP6 fuse -> route to MXFP8 1.00x instead!).
inline bool device_has_full_rate_mxfp6_sm120(cudaStream_t stream = nullptr) {
  static std::atomic<int8_t> cached[vx::gpu::kMaxDeviceContexts]{};
  int dev = vx::gpu::current_device_ordinal();
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) return false;
  const int8_t c = cached[dev].load(std::memory_order_acquire);
  if (c != 0) return c > 0;
  if (!vx::gpu::compiled_binary_has_sm120a_fp4(stream)) {
    cached[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  uint64_t* d_cyc = nullptr;
  bool full_rate = false;
  if (cudaMalloc(&d_cyc, 2 * sizeof(uint64_t)) == cudaSuccess) {
    k_probe_sm120_fp6_vs_mxfp8<<<1, 128, 0, stream>>>(d_cyc);
    uint64_t h_cyc[2] = {0, 0};
    if (cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess && h_cyc[0] > 0 && h_cyc[1] > 0) {
      // Full-rate WS ratio ~1.00; GeForce 0.50x fuse ratio ~2.00!
      full_rate = (static_cast<double>(h_cyc[1]) / static_cast<double>(h_cyc[0])) < 1.35;
    } else {
      (void)cudaGetLastError();
    }
    (void)cudaFree(d_cyc);
  } else {
    (void)cudaGetLastError();
  }
  cached[dev].store(full_rate ? 1 : -1, std::memory_order_release);
  return full_rate;
}

// BXQ-FP6-E2M3 Block-Scaled GEMM (`mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e2m3.e2m3.f32.ue8m0`):
// Consumes pre-expanded 8-bit container E2M3 codes (`[5:0]` valid E2M3 bits, `[7:6] = 0`) + UE8M0 block-32 scales.
template <typename OutSegT, int BM = 64, int BN = 64>
__global__ void __launch_bounds__(256, 2) k_bxq_mxfp6_e2m3_gemm_sm120(
    const uint8_t* __restrict__ b_codes, const uint8_t* __restrict__ b_scales,
    int N, int K,
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWM = BM / 2;
  static constexpr int kWN = BN / 4;
  static constexpr int kMmaM = kWM / 16;
  static constexpr int kMmaN = kWN / 8;
  static constexpr int kAStage = BM * kBK + BM * 4;
  static constexpr int kBStage = BN * kBK + BN * 4;
  extern __shared__ __align__(128) uint8_t smem[];

  const int tok_tiles = (M + BM - 1) / BM;
  const int row_tiles = (N + BN - 1) / BN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;
  const int tok_tile = cta_id % tok_tiles;
  const int row_tile = cta_id / tok_tiles;
  const int token_begin = tok_tile * BM;
  const int row_begin = row_tile * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int nkt = K >> 7;
  const int nb32 = K >> 5;

  auto issue_stage = [&](int stage, int kt) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kStages * kAStage + stage * kBStage;
    for (int i = tid; i < BM * 8; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      vx::gpu::cp_async_cg_16B_pred(
          as + mxfp8_gpu::sw128_byte(r, q16 << 4),
          a_codes + static_cast<size_t>(pred ? gt : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4), pred);
    }
    if (tid < BM) {
      const int gt = token_begin + tid;
      const bool pred = (gt < M);
      vx::gpu::cp_async_ca_4B_pred(
          as + BM * kBK + tid * 4,
          a_scales + static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4, pred);
    }
    for (int i = tid; i < BN * 8; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int gr = row_begin + r;
      const bool pred = (gr < N);
      vx::gpu::cp_async_cg_16B_pred(
          bs + mxfp8_gpu::sw128_byte(r, q16 << 4),
          b_codes + static_cast<size_t>(pred ? gr : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4), pred);
    }
    if (tid < BN) {
      const int gr = row_begin + tid;
      const bool pred = (gr < N);
      vx::gpu::cp_async_ca_4B_pred(
          bs + BN * kBK + tid * 4,
          b_scales + static_cast<size_t>(pred ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4, pred);
    }
    vx::gpu::cp_async_commit();
  };

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  float acc[kMmaM][kMmaN][4] = {};
  if (nkt > 0) issue_stage(0, 0);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) { issue_stage((kt + 1) & 1, kt + 1); vx::gpu::cp_async_wait<1>(); }
    else { vx::gpu::cp_async_wait<0>(); }
    __syncthreads();
    const int st = kt & 1;
    const uint8_t* as = smem + st * kAStage;
    const uint8_t* bs = smem + kStages * kAStage + st * kBStage;
    const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + BM * kBK);
    const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + BN * kBK);

    uint32_t sfa[kMmaM], sfb[kMmaN];
#pragma unroll
    for (int mt = 0; mt < kMmaM; ++mt) {
      const uint32_t v = asc[warp_m * kWM + mt * 16 + sfa_row];
      sfa[mt] = v & ~__vcmpeq4(v, 0xFFFFFFFFu);
    }
#pragma unroll
    for (int mn = 0; mn < kMmaN; ++mn) {
      const uint32_t v = bsc[warp_n * kWN + mn * 8 + group];
      sfb[mn] = v & ~__vcmpeq4(v, 0xFFFFFFFFu);
    }

    auto mma_step = [&]<int KS>() {
      uint32_t af[kMmaM][4];
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mt], as + mxfp8_gpu::sw128_byte(warp_m * kWM + mt * 16 + a_row, KS * 32 + a_col));
      }
      uint32_t bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(bf, bs + mxfp8_gpu::sw128_byte(warp_n * kWN + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<KS>(
            acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sfa[mt], sfb[0]);
        vx::gpu::mma_m16n8k32_mxfp6_e2m3_ue8m0_sel<KS>(
            acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
            af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[2], bf[3], sfa[mt], sfb[1]);
      }
    };
    mma_step.template operator()<0>();
    mma_step.template operator()<1>();
    mma_step.template operator()<2>();
    mma_step.template operator()<3>();
    __syncthreads();
  }
  vx::gpu::cp_async_wait<0>();

#pragma unroll
  for (int mt = 0; mt < kMmaM; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = token_begin + warp_m * kWM + mt * 16 + group + h * 8;
      if (t >= M) continue;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int r0 = row_begin + warp_n * kWN + mn * 8 + 2 * tig;
        if (r0 < N) {
          const float v0 = acc[mt][mn][2 * h + 0] * out_segs.scale_at(r0);
          float* dst0 = out_segs.ptr(t, r0);
          *dst0 = accumulate ? (*dst0 + v0) : v0;
        }
        if (r0 + 1 < N) {
          const float v1 = acc[mt][mn][2 * h + 1] * out_segs.scale_at(r0 + 1);
          float* dst1 = out_segs.ptr(t, r0 + 1);
          *dst1 = accumulate ? (*dst1 + v1) : v1;
        }
      }
    }
  }
#else
  (void)b_codes; (void)b_scales; (void)N; (void)K; (void)a_codes; (void)a_scales;
  (void)M; (void)out_segs; (void)accumulate;
#endif
}

}  // namespace axd::kern::bxq_sm120

#endif  // defined(__CUDACC__)
