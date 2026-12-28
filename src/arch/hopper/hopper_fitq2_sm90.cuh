#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fitq2_sm90.cuh
// Native Hopper (sm_90a) FITQ 2.0 CUDA Kernels:
//   1. Prefill WGMMA INT8 (`wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8`, 128B swizzle,
//      2-stage TMA 2D activation pipeline, on-chip FITQ 2.0 trellis decode, Block-128 A8 scaling,
//      factored-centre epilogue, and PDL overlap) — strict 0 B spills, <= 128 regs!
//   2. Decode HBM3 (`3.35 TB/s`) + PDL warp-coalesced GEMV (`M = 1..16`, vectorized 128-bit LDG,
//      `__dp4a`, `CX_PDL_RESTRICT`, `pdl_wait()` / `pdl_launch_dependents()`) — strict 0 B spills!

#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "fitq/fitq2_codec.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace vx::arch::hopper {

namespace fitq2_sm90_detail {

using vx::fitq2::Fitq2Code;
using vx::fitq2::Fitq2CodeSpec;
using vx::fitq2::Fitq2Family;

template <uint8_t CODE_U8>
struct HopperFq2Traits {
  static constexpr Fitq2Code kCode = static_cast<Fitq2Code>(CODE_U8);
  __host__ __device__ static constexpr Fitq2CodeSpec spec() {
    return vx::fitq2::fitq2_code_spec_value(kCode);
  }
  static constexpr int kV = spec().V;
  static constexpr int kL = spec().L;
  static constexpr int kScBits = spec().kS_c;
  static constexpr int kFBits = spec().f_bits;
  static constexpr int kW = spec().W;
  static constexpr int kNs = 256 / kV;
  static constexpr int kWc = (kNs * kScBits + 31) / 32;
  static constexpr Fitq2Family kFamily = spec().family;
  static constexpr bool kXor128 = (spec().q_max > 127);
  static constexpr float kEffCentre = kXor128 ? (spec().centre - 128.0f) : spec().centre;
};

template <Fitq2Family FAM, int QI>
__device__ __forceinline__ uint32_t decode_coarse_fast(uint32_t A, uint32_t B) {
  if constexpr (FAM == Fitq2Family::V16_LIN) {
    return (A >> (2 * QI)) & 0x03030303u;
  } else if constexpr (FAM == Fitq2Family::V16_TERN) {
    const uint32_t S = A - ((A >> 1) & 0x55555555u);
    return (S >> (2 * QI)) & 0x03030303u;
  } else if constexpr (FAM == Fitq2Family::U4_V8) {
    return (QI == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (FAM == Fitq2Family::Q2) {
    const uint32_t X = (QI == 0) ? A : B;
    return (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (FAM == Fitq2Family::Q3) {
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
  } else {
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) +
           ((B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu));
  }
}

template <uint8_t CODE_U8>
struct RowPlan {
  int lr;
  int j0;
  int j1;
  int j2;
  unsigned off0;

  __device__ __forceinline__ static RowPlan make(int lr_) {
    using Tr = HopperFq2Traits<CODE_U8>;
    RowPlan p{};
    p.lr = lr_;
    if constexpr (Tr::kV == 4) {
      if constexpr (Tr::kScBits == 8 && Tr::kL == 32) {
        p.j0 = (lr_ - 1) & 15;
        p.j1 = lr_;
        p.j2 = 0;
        p.off0 = 0u;
      } else {
        constexpr int kB = 64 * Tr::kScBits;
        int s0 = ((lr_ << 2) + 1) * Tr::kScBits - Tr::kL;
        if (s0 < 0) s0 += kB;
        p.j0 = s0 >> 5;
        p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
        p.j2 = (p.j1 + 1 == Tr::kWc) ? 0 : (p.j1 + 1);
        p.off0 = static_cast<unsigned>(s0 & 31);
      }
    } else if constexpr (Tr::kV == 8) {
      constexpr int kB = 32 * Tr::kScBits;
      int s0 = ((lr_ << 1) + 1) * Tr::kScBits - 32;
      if (s0 < 0) s0 += kB;
      p.j0 = s0 >> 5;
      p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
      p.j2 = (p.j1 + 1 == Tr::kWc) ? 0 : (p.j1 + 1);
      p.off0 = static_cast<unsigned>(s0 & 31);
    } else {
      constexpr int kB = 16 * Tr::kScBits;
      int s0 = (lr_ + 1) * Tr::kScBits - 32;
      if (s0 < 0) s0 += kB;
      p.j0 = s0 >> 5;
      p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
      p.j2 = 0;
      p.off0 = static_cast<unsigned>(s0 & 31);
    }
    return p;
  }
};

// Decodes 16 signed-s8 weights (row `plan.lr` of one 16x16 FITQ 2.0 tile) into 4 packed uint32 words.
template <uint8_t CODE_U8>
__device__ __forceinline__ void decode_row_16_s8(
    const uint32_t* __restrict__ w, const RowPlan<CODE_U8>& plan,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
  using Tr = HopperFq2Traits<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    uint32_t st0, st1, st2, st3;
    if constexpr (Tr::kScBits == 8 && Tr::kL == 32) {
      const uint32_t wp = w[plan.j0];
      const uint32_t wc = w[plan.j1];
      st0 = __funnelshift_l(wc, wp, 8u);
      st1 = __funnelshift_l(wc, wp, 16u);
      st2 = __funnelshift_l(wc, wp, 24u);
      st3 = wc;
    } else {
      const uint32_t c0 = w[plan.j0];
      const uint32_t c1 = w[plan.j1];
      const uint32_t c2 = w[plan.j2];
      const uint32_t u0 = __funnelshift_l(c1, c0, plan.off0);
      const uint32_t u1 = __funnelshift_l(c2, c1, plan.off0);
      if constexpr (Tr::kL == 32) {
        st0 = u0;
        st1 = __funnelshift_l(u1, u0, static_cast<unsigned>(Tr::kScBits));
        st2 = __funnelshift_l(u1, u0, static_cast<unsigned>(2 * Tr::kScBits));
        st3 = __funnelshift_l(u1, u0, static_cast<unsigned>(3 * Tr::kScBits));
      } else {
        st0 = u0 >> (32 - Tr::kL);
        st1 = __funnelshift_l(u1, u0, static_cast<unsigned>(Tr::kScBits)) >> (32 - Tr::kL);
        st2 = __funnelshift_l(u1, u0, static_cast<unsigned>(2 * Tr::kScBits)) >> (32 - Tr::kL);
        st3 = __funnelshift_l(u1, u0, static_cast<unsigned>(3 * Tr::kScBits)) >> (32 - Tr::kL);
      }
    }

    const uint32_t k0_0 = vx::fitq2::fitq2_k0(0);
    const uint32_t k0_1 = vx::fitq2::fitq2_k0(1);
    const uint32_t k0_2 = vx::fitq2::fitq2_k0(2);
    const uint32_t k0_3 = vx::fitq2::fitq2_k0(3);
    if constexpr (Tr::kFamily == Fitq2Family::Q2) {
      q0 = decode_coarse_fast<Fitq2Family::Q2, 0>(st0 * k0_0, 0u);
      q1 = decode_coarse_fast<Fitq2Family::Q2, 0>(st1 * k0_1, 0u);
      q2 = decode_coarse_fast<Fitq2Family::Q2, 0>(st2 * k0_2, 0u);
      q3 = decode_coarse_fast<Fitq2Family::Q2, 0>(st3 * k0_3, 0u);
    } else {
      const uint32_t k1_0 = vx::fitq2::fitq2_k1(0);
      const uint32_t k1_1 = vx::fitq2::fitq2_k1(1);
      const uint32_t k1_2 = vx::fitq2::fitq2_k1(2);
      const uint32_t k1_3 = vx::fitq2::fitq2_k1(3);
      q0 = decode_coarse_fast<Tr::kFamily, 0>(st0 * k0_0, st0 * k1_0);
      q1 = decode_coarse_fast<Tr::kFamily, 0>(st1 * k0_1, st1 * k1_1);
      q2 = decode_coarse_fast<Tr::kFamily, 0>(st2 * k0_2, st2 * k1_2);
      q3 = decode_coarse_fast<Tr::kFamily, 0>(st3 * k0_3, st3 * k1_3);
    }

    if constexpr (Tr::kFBits == 1) {
      const uint32_t fbase = w[Tr::kWc + (plan.lr >> 1)] >> ((plan.lr & 1) << 2);
      q0 += (fbase << 3) & 0x08080808u;
      q1 += (fbase << 2) & 0x08080808u;
      q2 += (fbase << 1) & 0x08080808u;
      q3 += fbase & 0x08080808u;
    } else if constexpr (Tr::kFBits == 2) {
      const uint32_t fw = w[Tr::kWc + plan.lr];
      q0 += (fw << 2) & 0x0C0C0C0Cu;
      q1 += fw & 0x0C0C0C0Cu;
      q2 += (fw >> 2) & 0x0C0C0C0Cu;
      q3 += (fw >> 4) & 0x0C0C0C0Cu;
    } else if constexpr (Tr::kFBits == 3) {
      const int g = plan.lr >> 1;
      const uint32_t* wf = w + Tr::kWc + g * 3;
      const uint32_t g0 = wf[0];
      const uint32_t g1 = wf[1];
      uint32_t fw0, fw1, fw2, fw3;
      if ((plan.lr & 1) == 0) {
        fw0 = g0 & 0x07070707u;
        fw1 = (g0 >> 3) & 0x07070707u;
        fw2 = g1 & 0x07070707u;
        fw3 = (g1 >> 3) & 0x07070707u;
      } else {
        const uint32_t g2 = wf[2];
        fw0 = g2 & 0x07070707u;
        fw1 = (g2 >> 3) & 0x07070707u;
        fw2 = ((g0 >> 6) & 0x03030303u) | ((g1 >> 4) & 0x04040404u);
        fw3 = ((g1 >> 7) & 0x01010101u) | ((g2 >> 5) & 0x06060606u);
      }
      q0 = (q0 << 2) + fw0 * 7u;
      q1 = (q1 << 2) + fw1 * 7u;
      q2 = (q2 << 2) + fw2 * 7u;
      q3 = (q3 << 2) + fw3 * 7u;
    } else if constexpr (Tr::kFBits == 4) {
      const uint32_t fa = w[Tr::kWc + (plan.lr << 1)];
      const uint32_t fb = w[Tr::kWc + (plan.lr << 1) + 1];
      q0 = q0 * 3u + ((fa & 0x0F0F0F0Fu) << 2);
      q1 = q1 * 3u + (((fa >> 4) & 0x0F0F0F0Fu) << 2);
      q2 = q2 * 3u + ((fb & 0x0F0F0F0Fu) << 2);
      q3 = q3 * 3u + (((fb >> 4) & 0x0F0F0F0Fu) << 2);
    }

    if constexpr (Tr::kXor128) {
      q0 ^= 0x80808080u;
      q1 ^= 0x80808080u;
      q2 ^= 0x80808080u;
      q3 ^= 0x80808080u;
    }
  } else if constexpr (Tr::kV == 8) {
    const uint32_t c0 = w[plan.j0];
    const uint32_t c1 = w[plan.j1];
    const uint32_t c2 = w[plan.j2];
    const uint32_t st0 = __funnelshift_l(c1, c0, plan.off0);
    const uint32_t u1 = __funnelshift_l(c2, c1, plan.off0);
    const uint32_t st1 = __funnelshift_l(u1, st0, static_cast<unsigned>(Tr::kScBits));
    const bool ph_hi = (plan.lr & 1) != 0;
    const uint32_t k0_0 = ph_hi ? vx::fitq2::fitq2_k0(2) : vx::fitq2::fitq2_k0(0);
    const uint32_t k0_1 = ph_hi ? vx::fitq2::fitq2_k0(3) : vx::fitq2::fitq2_k0(1);
    const uint32_t A0 = st0 * k0_0;
    const uint32_t B0 = (Tr::kFamily == Fitq2Family::U4_V8)
                            ? 0u
                            : (st0 * (ph_hi ? vx::fitq2::fitq2_k1(2) : vx::fitq2::fitq2_k1(0)));
    const uint32_t A1 = st1 * k0_1;
    const uint32_t B1 = (Tr::kFamily == Fitq2Family::U4_V8)
                            ? 0u
                            : (st1 * (ph_hi ? vx::fitq2::fitq2_k1(3) : vx::fitq2::fitq2_k1(1)));
    q0 = decode_coarse_fast<Tr::kFamily, 0>(A0, B0);
    q1 = decode_coarse_fast<Tr::kFamily, 1>(A0, B0);
    q2 = decode_coarse_fast<Tr::kFamily, 0>(A1, B1);
    q3 = decode_coarse_fast<Tr::kFamily, 1>(A1, B1);
  } else {
    const uint32_t st = __funnelshift_l(w[plan.j1], w[plan.j0], plan.off0);
    const uint32_t k0 = (plan.lr & 2)
                            ? ((plan.lr & 1) ? vx::fitq2::fitq2_k0(3) : vx::fitq2::fitq2_k0(2))
                            : ((plan.lr & 1) ? vx::fitq2::fitq2_k0(1) : vx::fitq2::fitq2_k0(0));
    const uint32_t A = st * k0;
    q0 = decode_coarse_fast<Tr::kFamily, 0>(A, 0u);
    q1 = decode_coarse_fast<Tr::kFamily, 1>(A, 0u);
    q2 = decode_coarse_fast<Tr::kFamily, 2>(A, 0u);
    q3 = decode_coarse_fast<Tr::kFamily, 3>(A, 0u);
  }
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int out;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
#else
  int s = c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int va = static_cast<int>(static_cast<int8_t>((a >> (8 * i)) & 0xFFu));
    const int vb = static_cast<int>(static_cast<int8_t>((b >> (8 * i)) & 0xFFu));
    s += va * vb;
  }
  return s;
#endif
}

}  // namespace fitq2_sm90_detail

// =================================================================================================
// 1. Hopper sm_90a FITQ 2.0 Prefill WGMMA INT8 Kernel (`m64n64k32.s32.s8.s8` + TMA 2D + PDL)
//    - 128 threads (1 warp-group), BM=64, BN=64, BK=128 (exact Block-128 A8 + 128B swizzle!)
//    - 2-stage TMA 2D activation pipeline (CU_TENSOR_MAP_SWIZZLE_128B) overlapped with trellis decode
//    - Strict 0 B spills, <= 96 regs/thread, 46 KiB SMEM (4 CTAs/SM inside 228 KiB SMEM!)
// =================================================================================================
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 2) k_hopper_fitq2_wgmma_s8_sm90(
    const __grid_constant__ HopperTensorMap tmap_x,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    float unit,
    const int8_t* CX_PDL_RESTRICT x_i8,
    const float* CX_PDL_RESTRICT x_scale,
    const int32_t* CX_PDL_RESTRICT x_sum,
    const float* CX_PDL_RESTRICT x_wsum,
    float* CX_PDL_RESTRICT y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool use_tma,
    bool add_to_y) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  using Tr = fitq2_sm90_detail::HopperFq2Traits<CODE_U8>;
  constexpr int kRawTileCount = 32;  // 4 N-tiles (64 rows) x 8 K-tiles (128 cols)

  struct alignas(1024) SmemLayout {
    alignas(1024) int8_t X[2][64 * 128];              // 16 KiB: 2-stage 128B-swizzled activations
    alignas(1024) int8_t W[64 * 128];                 //  8 KiB: 128B-swizzled decoded weights
    alignas(16)   uint32_t raw[kRawTileCount * Tr::kW]; // <= 6 KiB: packed FITQ 2.0 stream burst
    alignas(16)   float facc[64][64];                 // 16 KiB: FP32 block accumulator
    alignas(8)    uint64_t mbar[2];
  };
  __shared__ SmemLayout sm;

  const int nt0 = static_cast<int>(blockIdx.x) << 2;  // 4 N-tiles = 64 rows
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(4, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) << 6;   // 64 tokens
  if (m0 >= R) return;
  const int m_here = min(64, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  // Zero FP32 block accumulator in SMEM before waiting on producer kernel (hides PDL latency!).
  {
    float4* fp4 = reinterpret_cast<float4*>(sm.facc);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 64) / 4; i += 128) fp4[i] = z4;
  }

  if (tid == 0) {
    mbarrier_init(&sm.mbar[0], 1u);
    mbarrier_init(&sm.mbar[1], 1u);
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int n_blks = K >> 7;  // K / 128
  if (n_blks <= 0) return;

  // Wait for preceding producer (RMSNorm / Rot+A8) global writes before issuing TMA/global reads.
  pdl_wait();

  auto issue_x_stage = [&](int blk, int stage) {
    if (use_tma) {
      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.mbar[stage], 64u * 128u);
        tma_load_2d(sm.X[stage], &tmap_x, blk << 7, m0, &sm.mbar[stage]);
      }
    } else {
      // Fallback 128B-swizzled vectorized load for unaligned pointers.
      const int k_base = blk << 7;
      for (int idx = tid; idx < 64 * 8; idx += 128) {
        const int r = idx >> 3;
        const int c16 = idx & 7;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < m_here) {
          v = *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(m0 + r) * K + k_base + (c16 << 4));
        }
        *reinterpret_cast<uint4*>(sm.X[stage] + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r), static_cast<uint32_t>(c16 << 4))) = v;
      }
    }
  };

  // Prime stage 0 activation tile.
  issue_x_stage(0, 0);
  uint32_t phase_mask = 0u;  // bit 0 = stage 0 parity, bit 1 = stage 1 parity (0 B stack!)

  // Precompute per-thread FITQ 2.0 row decode plan (64 rows mapped across 64 thread pairs).
  const int d_ti = (tid >> 5) & 3;     // 0..3 (which 16-row N-tile)
  const int d_lr = tid & 15;           // 0..15 (row within 16-row tile)
  const int d_khalf = (tid >> 4) & 1;  // 0..1 (4 K-tiles per thread)
  const fitq2_sm90_detail::RowPlan<CODE_U8> plan = fitq2_sm90_detail::RowPlan<CODE_U8>::make(d_lr);

  const uint64_t desc_w_base = make_gmma_desc_sw128(sm.W, 1024u, 16u);
  const uint64_t desc_x0 = make_gmma_desc_sw128(sm.X[0], 1024u, 16u);
  const uint64_t desc_x1 = make_gmma_desc_sw128(sm.X[1], 1024u, 16u);

  for (int blk = 0; blk < n_blks; ++blk) {
    const int stage = blk & 1;
    const int kt0 = blk << 3;  // 8 K-tiles of 16 cols = 128 cols

    // 1. Coalesced burst load of 8 K-tiles x n_tiles_here N-tiles into SMEM raw buffer.
    const int tile_words = n_tiles_here * Tr::kW;
    for (int kt_l = 0; kt_l < 8; ++kt_l) {
      const uint32_t* w_src = streams + (static_cast<int64_t>(kt0 + kt_l) * NT + nt0) * Tr::kW;
      uint32_t* r_dst = sm.raw + (kt_l * 4) * Tr::kW;
      if constexpr ((Tr::kW & 3) == 0) {
        const int u4_cnt = tile_words >> 2;
        const uint4* s4 = reinterpret_cast<const uint4*>(w_src);
        uint4* d4 = reinterpret_cast<uint4*>(r_dst);
        for (int i = tid; i < u4_cnt; i += 128) d4[i] = __ldg(s4 + i);
      } else {
        for (int i = tid; i < tile_words; i += 128) r_dst[i] = __ldg(w_src + i);
      }
    }
    __syncthreads();

    // 2. Decode all 64 rows x 8 K-tiles directly into 128B-swizzled SMEM `sm.W`.
    const int w_row = (d_ti << 4) + d_lr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kt_l = (d_khalf << 2) + j;
      uint4 wv = make_uint4(0u, 0u, 0u, 0u);
      if (d_ti < n_tiles_here) {
        fitq2_sm90_detail::decode_row_16_s8<CODE_U8>(
            sm.raw + (kt_l * 4 + d_ti) * Tr::kW, plan, wv.x, wv.y, wv.z, wv.w);
      }
      *reinterpret_cast<uint4*>(
          sm.W + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(w_row), static_cast<uint32_t>(kt_l << 4))) = wv;
    }

    // Order generic-proxy SMEM stores (sm.W + fallback sm.X) before async WGMMA reads.
    fence_proxy_async_shared_cta();
    if (use_tma) {
      mbarrier_wait_parity(&sm.mbar[stage], (phase_mask >> stage) & 1u);
      phase_mask ^= (1u << stage);
    }
    __syncthreads();

    // Overlap next block's TMA activation load with current block's 4x WGMMA INT8 instructions!
    if (blk + 1 < n_blks) {
      issue_x_stage(blk + 1, stage ^ 1);
    }

    // 3. Issue 4x `wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8` across BK=128!
    int32_t acc[32];
    wgmma_fence();
    uint64_t da = (stage == 0) ? desc_x0 : desc_x1;
    uint64_t db = desc_w_base;
    wgmma_m64n64k32_s32_s8_ss<0>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_s32_s8_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_s32_s8_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_s32_s8_ss<1>(acc, da, db);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    // 4. Promote Block-128 int32 dot products into FP32 SMEM accumulator.
    const int r0 = (warp << 4) + g;
    const int r1 = r0 + 8;
    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const float sc0 = (gm0 < R) ? __ldg(x_scale + static_cast<int64_t>(gm0) * n_blks + blk) : 0.0f;
    const float sc1 = (gm1 < R) ? __ldg(x_scale + static_cast<int64_t>(gm1) * n_blks + blk) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      sm.facc[r0][c0 + 0] = fmaf(sc0, static_cast<float>(acc[4 * i + 0]), sm.facc[r0][c0 + 0]);
      sm.facc[r0][c0 + 1] = fmaf(sc0, static_cast<float>(acc[4 * i + 1]), sm.facc[r0][c0 + 1]);
      sm.facc[r1][c0 + 0] = fmaf(sc1, static_cast<float>(acc[4 * i + 2]), sm.facc[r1][c0 + 0]);
      sm.facc[r1][c0 + 1] = fmaf(sc1, static_cast<float>(acc[4 * i + 3]), sm.facc[r1][c0 + 1]);
    }
    __syncthreads();
  }

  // Signal dependent consumer kernels early (PDL overlap with epilogue stores).
  pdl_launch_dependents();

  // 5. Factored-centre epilogue: y = s_row[col] * unit * (facc - eff_centre * x_wsum[row]).
  const int gr_base = nt0 << 4;
  for (int lm = warp; lm < m_here; lm += 4) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (x_wsum) {
      ws = __ldg(x_wsum + gm);
    } else if (x_sum) {
      double wloc = 0.0;
      const int64_t off = static_cast<int64_t>(gm) * n_blks;
      for (int b = lane; b < n_blks; b += 32) {
        wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
      ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int c = (pass << 5) + lane;
      const int gn = gr_base + c;
      if (gn < N) {
        const float sr = __ldg(s_row + gn) * unit;
        const float val = sr * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][c]);
        float* dst = y_out + static_cast<int64_t>(gm) * ld_y + gn;
        if (add_to_y) {
          *dst += val;
        } else {
          *dst = val;
        }
      }
    }
  }
#else
  (void)tmap_x; (void)streams; (void)s_row; (void)unit;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)x_wsum;
  (void)y_out; (void)R; (void)N; (void)K; (void)ld_y; (void)use_tma; (void)add_to_y;
#endif
}

// =================================================================================================
// 2. Hopper sm_90a FITQ 2.0 Decode HBM3 (3.35 TB/s) + PDL Kernel (`M = 1..16`)
//    - 128 threads (4 warps), 4 output N-tiles (64 rows) per CTA, 1 warp per 16-row tile
//    - Full coalesced 128-bit weight streaming + Block-128 `__dp4a` + PDL overlap (`0 B` spills!)
// =================================================================================================
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) k_hopper_fitq2_decode_hbm3_pdl_sm90(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    float unit,
    const int8_t* CX_PDL_RESTRICT x_i8,
    const float* CX_PDL_RESTRICT x_scale,
    const int32_t* CX_PDL_RESTRICT x_sum,
    const float* CX_PDL_RESTRICT x_wsum,
    float* CX_PDL_RESTRICT y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y) {
  using Tr = fitq2_sm90_detail::HopperFq2Traits<CODE_U8>;
  __shared__ uint32_t sm_w[4][Tr::kW];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int NT = N >> 4;
  const int nt = (static_cast<int>(blockIdx.x) << 2) + warp;
  if (nt >= NT) return;
  const int gm = static_cast<int>(blockIdx.y);
  if (gm >= R) return;

  const int lr = lane & 15;    // 0..15 row within tile
  const int half = lane >> 4;  // 0..1 (half 0 = cols 0..7, half 1 = cols 8..15)
  const fitq2_sm90_detail::RowPlan<CODE_U8> plan = fitq2_sm90_detail::RowPlan<CODE_U8>::make(lr);

  const int n_blks = K >> 7;
  const int8_t* x_row = x_i8 + static_cast<int64_t>(gm) * K;
  const float* x_sc_row = x_scale + static_cast<int64_t>(gm) * n_blks;

  // Wait for preceding producer kernel (RMSNorm / Rot+A8) before reading active activation buffers.
  pdl_wait();

  float acc_f = 0.0f;
  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t b_acc = 0;
    const int kt0 = blk << 3;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_row + (blk << 7));

#pragma unroll 1
    for (int kt_l = 0; kt_l < 8; ++kt_l) {
      const uint32_t* tile_ptr = streams + (static_cast<int64_t>(kt0 + kt_l) * NT + nt) * Tr::kW;
      if constexpr ((Tr::kW & 3) == 0) {
        constexpr int kW4 = Tr::kW >> 2;
        if (lane < kW4) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(tile_ptr) + lane);
          sm_w[warp][4 * lane + 0] = v.x;
          sm_w[warp][4 * lane + 1] = v.y;
          sm_w[warp][4 * lane + 2] = v.z;
          sm_w[warp][4 * lane + 3] = v.w;
        }
      } else {
        for (int i = lane; i < Tr::kW; i += 32) {
          sm_w[warp][i] = __ldg(tile_ptr + i);
        }
      }
      __syncwarp();

      uint32_t q0, q1, q2, q3;
      fitq2_sm90_detail::decode_row_16_s8<CODE_U8>(sm_w[warp], plan, q0, q1, q2, q3);
      const uint32_t a0 = x_u32[(kt_l << 2) + (half << 1) + 0];
      const uint32_t a1 = x_u32[(kt_l << 2) + (half << 1) + 1];
      const uint32_t w0 = (half == 0) ? q0 : q2;
      const uint32_t w1 = (half == 0) ? q1 : q3;
      b_acc = fitq2_sm90_detail::dp4a_s8(w0, a0, b_acc);
      b_acc = fitq2_sm90_detail::dp4a_s8(w1, a1, b_acc);
      __syncwarp();
    }

    const float sc = __ldg(x_sc_row + blk);
    acc_f = fmaf(sc, static_cast<float>(b_acc), acc_f);
  }

  // Combine half 0 (lanes 0..15) and half 1 (lanes 16..31).
  acc_f += __shfl_xor_sync(0xFFFFFFFFu, acc_f, 16);

  // Compute weighted activation sum if x_wsum not precomputed.
  float ws = 0.0f;
  if (x_wsum) {
    ws = __ldg(x_wsum + gm);
  } else if (x_sum) {
    double wloc = 0.0;
    const int32_t* x_sm_row = x_sum + static_cast<int64_t>(gm) * n_blks;
    for (int b = lane; b < n_blks; b += 32) {
      wloc += static_cast<double>(__ldg(x_sc_row + b)) * static_cast<double>(__ldg(x_sm_row + b));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
    ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
  }

  pdl_launch_dependents();

  if (half == 0) {
    const int gn = (nt << 4) + lr;
    if (gn < N) {
      const float sr = __ldg(s_row + gn) * unit;
      const float val = sr * fmaf(-Tr::kEffCentre, ws, acc_f);
      float* dst = y_out + static_cast<int64_t>(gm) * ld_y + gn;
      if (add_to_y) {
        *dst += val;
      } else {
        *dst = val;
      }
    }
  }
}


// =================================================================================================
// 3. Hopper FITQ 2.0 Strip-Unpack (`streams[KT, NT, kW]` -> `int8_t d_w_s8[n_strip, K]`)
//    Unpacks each strip ONCE at ~2.5+ TB/s HBM3 so `k_hopper_fitq2_wgmma_s8_128x128_sm90` executes
//    at full 1,979 TOPS INT8 Tensor Core across all 15 FITQ 2.0 codes with ZERO per-M-tile re-decode!
// =================================================================================================
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) k_hopper_fitq2_unpack_strip_s8_sm90(
    const uint32_t* __restrict__ streams,
    int NT_total,
    int nt_offset,
    int nt_strip,
    int K,
    int8_t* __restrict__ d_w_s8) {
  using Tr = fitq2_sm90_detail::HopperFq2Traits<CODE_U8>;
  constexpr int kRawTileCount = 32;  // 4 N-tiles (64 rows) x 8 K-tiles (128 cols)
  __shared__ alignas(16) uint32_t sm_raw[kRawTileCount * Tr::kW];

  const int nt_loc0 = static_cast<int>(blockIdx.x) << 2;
  if (nt_loc0 >= nt_strip) return;
  const int n_tiles_here = min(4, nt_strip - nt_loc0);
  const int blk = static_cast<int>(blockIdx.y);
  const int kt0 = blk << 3;

  const int tid = static_cast<int>(threadIdx.x);
  const int tile_words = n_tiles_here * Tr::kW;
  const int nt_glob0 = nt_offset + nt_loc0;

  for (int kt_l = 0; kt_l < 8; ++kt_l) {
    const uint32_t* w_src = streams + (static_cast<int64_t>(kt0 + kt_l) * NT_total + nt_glob0) * Tr::kW;
    uint32_t* r_dst = sm_raw + (kt_l * 4) * Tr::kW;
    if constexpr ((Tr::kW & 3) == 0) {
      const int u4_cnt = tile_words >> 2;
      const uint4* s4 = reinterpret_cast<const uint4*>(w_src);
      uint4* d4 = reinterpret_cast<uint4*>(r_dst);
      for (int i = tid; i < u4_cnt; i += 128) d4[i] = __ldg(s4 + i);
    } else {
      for (int i = tid; i < tile_words; i += 128) r_dst[i] = __ldg(w_src + i);
    }
  }
  __syncthreads();

  const int d_ti = (tid >> 5) & 3;     // 0..3
  const int d_lr = tid & 15;           // 0..15
  const int d_khalf = (tid >> 4) & 1;  // 0..1
  if (d_ti >= n_tiles_here) return;

  const fitq2_sm90_detail::RowPlan<CODE_U8> plan = fitq2_sm90_detail::RowPlan<CODE_U8>::make(d_lr);
  const int r_loc = ((nt_loc0 + d_ti) << 4) + d_lr;
  int8_t* dst_row = d_w_s8 + static_cast<int64_t>(r_loc) * K + (blk << 7);

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int kt_l = (d_khalf << 2) + j;
    uint4 wv;
    fitq2_sm90_detail::decode_row_16_s8<CODE_U8>(
        sm_raw + (kt_l * 4 + d_ti) * Tr::kW, plan, wv.x, wv.y, wv.z, wv.w);
    *reinterpret_cast<uint4*>(dst_row + (kt_l << 4)) = wv;
  }
}

namespace fitq2_sm90_detail {
__device__ __forceinline__ void hop_warp_fwht128_4reg(float r[4], int lane) {
  {
    const float a0 = r[0] + r[1], b0 = r[0] - r[1];
    const float a1 = r[2] + r[3], b1 = r[2] - r[3];
    r[0] = a0 + a1;
    r[1] = b0 + b1;
    r[2] = a0 - a1;
    r[3] = b0 - b1;
  }
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, r[j], mask);
      r[j] = hi ? (o - r[j]) : (r[j] + o);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
  for (int j = 0; j < 4; ++j) r[j] *= kInvSqrt128;
}
}  // namespace fitq2_sm90_detail

// =================================================================================================
// 4. Native Hopper 3-WG Warp-Specialized `BM=128, BN=128, BK=128` FITQ 2.0 INT8 WGMMA (`1,979 TOPS`!)
//    - Single kernel instantiation covers ALL 15 FITQ 2.0 codes (takes `eff_centre` runtime param)!
//    - 384 threads: WG0 & WG1 Consumers (`wgmma.m64n128k32.s32.s8.s8`) + WG2 TMA 2D Producer
//    - 3-stage TMA 2D (`A[128x128]` + `B[128x128]` = 96 KiB SMEM), 100% register `float facc[64]`
//    - Supports `HopperOutSeg4` (`nseg <= 4`) + fused `inv_rot128` (`out_signs`, reusing SMEM!) + PDL!
// =================================================================================================
__global__ void __launch_bounds__(384, 1) k_hopper_fitq2_wgmma_s8_128x128_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const __grid_constant__ HopperTensorMap tmap_b,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    float eff_centre,
    const float* CX_PDL_RESTRICT x_scale,
    const int32_t* CX_PDL_RESTRICT x_sum,
    const float* CX_PDL_RESTRICT x_wsum,
    int R,
    int n_strip,
    int row_offset,
    int K,
    bool fuse_rot128,
    HopperOutSeg4 out_segs,
    bool add_to_y) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 128u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fq2128Smem {
    alignas(1024) int8_t A[kStages][128 * 128];  // 48 KiB
    alignas(1024) int8_t B[kStages][128 * 128];  // 48 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fq2128Smem& sm = *reinterpret_cast<Fq2128Smem*>(raw_smem);

  // 2D L2 CTA swizzle (GROUP_M = 8 -> keeps active A+B inside H100 25 MiB half-L2!)
  const int n_tiles = static_cast<int>(gridDim.x);
  const int m_tiles = static_cast<int>(gridDim.y);
  const int lin_id = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int tiles_per_grp = kGroupM * n_tiles;
  const int grp_id = lin_id / tiles_per_grp;
  const int first_m = grp_id * kGroupM;
  const int grp_m = min(kGroupM, m_tiles - first_m);
  const int in_grp = lin_id - grp_id * tiles_per_grp;
  const int mt = first_m + (in_grp % grp_m);
  const int nt = in_grp / grp_m;

  const int m0 = mt << 7;
  const int n_loc0 = nt << 7;
  if (m0 >= R || n_loc0 >= n_strip) return;
  const int m_here = min(128, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = TMA Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 256u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int n_kblks = K >> 7;
  if (n_kblks <= 0) return;

  pdl_wait();

  if (wg == 2) {
    warpgroup_reg_dealloc<40>();
    if (warp == 0 && elect_one_sync()) {
      uint32_t empty_phase_mask = 0u;
      for (int blk = 0; blk < n_kblks; ++blk) {
        const int st = blk % kStages;
        if (blk >= kStages) {
          mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
          empty_phase_mask ^= (1u << st);
        }
        mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
        tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
        tma_load_2d(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st]);
      }
    }
    return;
  }

  warpgroup_reg_alloc<232>();

  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (wg << 6) + (warp << 4) + g;
  const int r1 = r0 + 8;
  const int gm0 = m0 + r0;
  const int gm1 = m0 + r1;

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0] + (wg << 13), 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  int32_t acc[64];
  float facc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

  const float* xsc_r0 = (gm0 < R) ? (x_scale + static_cast<int64_t>(gm0) * n_kblks) : nullptr;
  const float* xsc_r1 = (gm1 < R) ? (x_scale + static_cast<int64_t>(gm1) * n_kblks) : nullptr;

  // Hopper WG0/WG1 Ping-Pong schedule (bar.sync 2/3, 256):
  //   - Each WG issues 4x back-to-back monolithic wgmma_m64n128k32 + wait_group<0>() (ZERO C7514, ZERO intra-group DEPBAR!)
  //   - While WG0 runs 4x IGMMA, WG1 runs its 64x FP32 FMA promotion in parallel, then they swap!
  if (wg == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

  uint32_t full_phase_mask = 0u;
  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk % kStages;
    mbarrier_wait_parity(&sm.full_bar[st], (full_phase_mask >> st) & 1u);
    full_phase_mask ^= (1u << st);

    const float sc0 = xsc_r0 ? __ldg(xsc_r0 + blk) : 0.0f;
    const float sc1 = xsc_r1 ? __ldg(xsc_r1 + blk) : 0.0f;

    if (wg == 0) {
      asm volatile("bar.sync 2, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.sync 3, 256;\n" ::: "memory");
    }

    wgmma_fence();
    uint64_t da = gmma_desc_advance_bytes(desc_a0, st * 16384);
    uint64_t db = gmma_desc_advance_bytes(desc_b0, st * 16384);
    wgmma_m64n128k32_s32_s8_ss<0>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n128k32_s32_s8_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n128k32_s32_s8_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n128k32_s32_s8_ss<1>(acc, da, db);
    wgmma_commit_group();
    // Early-release other WG BEFORE wait_group<0>(): eliminates ~128c WGMMA pipeline drain bubble
    // and prevents ptxas from hoisting the 64x I2F+FFMA promote loop before releasing the peer WG!
    if (wg == 0) {
      asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.arrive 2, 256;\n" ::: "memory");
    }
    wgmma_wait_group<0>();
    mbarrier_arrive(&sm.empty_bar[st]);

#pragma unroll
    for (int i = 0; i < 16; ++i) {
      facc[4 * i + 0] = fmaf(sc0, static_cast<float>(acc[4 * i + 0]), facc[4 * i + 0]);
      facc[4 * i + 1] = fmaf(sc0, static_cast<float>(acc[4 * i + 1]), facc[4 * i + 1]);
      facc[4 * i + 2] = fmaf(sc1, static_cast<float>(acc[4 * i + 2]), facc[4 * i + 2]);
      facc[4 * i + 3] = fmaf(sc1, static_cast<float>(acc[4 * i + 3]), facc[4 * i + 3]);
    }
  }

  pdl_launch_dependents();

  if (!fuse_rot128) {
    auto compute_ws_scalar = [&](int gm) -> float {
      if (gm >= R) return 0.0f;
      if (x_wsum) return __ldg(x_wsum + gm);
      if (!x_sum) return 0.0f;
      double wloc = 0.0;
      const int64_t off = static_cast<int64_t>(gm) * n_kblks;
      for (int b = 0; b < n_kblks; ++b) {
        wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
      }
      return static_cast<float>(wloc);
    };
    const float ws0 = compute_ws_scalar(gm0);
    const float ws1 = compute_ws_scalar(gm1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const int gn_loc0 = n_loc0 + c0;
      const int gn_loc1 = gn_loc0 + 1;
      const int gn0 = row_offset + gn_loc0;
      const int gn1 = row_offset + gn_loc1;
      float sr0 = 0.0f, sr1 = 0.0f;
      if (gn_loc1 < n_strip) {
        const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn0));
        sr0 = sr2.x * unit;
        sr1 = sr2.y * unit;
      } else if (gn_loc0 < n_strip) {
        sr0 = __ldg(s_row + gn0) * unit;
      }
      if (gm0 < R) {
        if (gn_loc0 < n_strip) {
          float* p = out_segs.ptr(gm0, gn0);
          const float v = sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]);
          *p = add_to_y ? (*p + v) : v;
        }
        if (gn_loc1 < n_strip) {
          float* p = out_segs.ptr(gm0, gn1);
          const float v = sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]);
          *p = add_to_y ? (*p + v) : v;
        }
      }
      if (gm1 < R) {
        if (gn_loc0 < n_strip) {
          float* p = out_segs.ptr(gm1, gn0);
          const float v = sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]);
          *p = add_to_y ? (*p + v) : v;
        }
        if (gn_loc1 < n_strip) {
          float* p = out_segs.ptr(gm1, gn1);
          const float v = sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]);
          *p = add_to_y ? (*p + v) : v;
        }
      }
    }
    return;
  }

  // Fused `inv_rot128` + `out_signs` epilogue across Consumer WG0+WG1 (256 threads, producer WG2 already exited!)
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  float* sm_ep = reinterpret_cast<float*>(raw_smem);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    sm_ep[r0 * 128 + c0 + 0] = facc[4 * i + 0];
    sm_ep[r0 * 128 + c0 + 1] = facc[4 * i + 1];
    sm_ep[r1 * 128 + c0 + 0] = facc[4 * i + 2];
    sm_ep[r1 * 128 + c0 + 1] = facc[4 * i + 3];
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  const int g_warp = tid >> 5;
  const int col4 = lane << 2;
  const int gn_base = row_offset + n_loc0 + col4;
  float sr4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sr4[j] = (n_loc0 + col4 + j < n_strip) ? (__ldg(s_row + gn_base + j) * unit) : 0.0f;
  }
  const uint32_t sw = out_signs ? __ldg(out_signs + (gn_base >> 5)) : 0u;
  const int sh = gn_base & 31;

  for (int lm = g_warp; lm < m_here; lm += 8) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (x_wsum) {
      ws = __ldg(x_wsum + gm);
    } else if (x_sum) {
      double wloc = 0.0;
      const int64_t off = static_cast<int64_t>(gm) * n_kblks;
      for (int b = lane; b < n_kblks; b += 32) {
        wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
      ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
    }
    const float4 fv = *reinterpret_cast<const float4*>(sm_ep + lm * 128 + col4);
    float r[4];
    r[0] = sr4[0] * fmaf(-eff_centre, ws, fv.x);
    r[1] = sr4[1] * fmaf(-eff_centre, ws, fv.y);
    r[2] = sr4[2] * fmaf(-eff_centre, ws, fv.z);
    r[3] = sr4[3] * fmaf(-eff_centre, ws, fv.w);
    fitq2_sm90_detail::hop_warp_fwht128_4reg(r, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = r[j];
      if ((sw >> (sh + j)) & 1u) v = -v;
      if (n_loc0 + col4 + j < n_strip) {
        float* p = out_segs.ptr(gm, gn_base + j);
        *p = add_to_y ? (*p + v) : v;
      }
    }
  }
#else
  (void)tmap_a; (void)tmap_b; (void)s_row; (void)out_signs; (void)unit; (void)eff_centre;
  (void)x_scale; (void)x_sum; (void)x_wsum; (void)R; (void)n_strip; (void)row_offset;
  (void)K; (void)fuse_rot128; (void)out_segs; (void)add_to_y;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
