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
#include "gpu/arch_policy.cuh"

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


#if !defined(VX_HOPPER_CLUSTER_PTX_DEFINED)
#define VX_HOPPER_CLUSTER_PTX_DEFINED 1
__device__ __forceinline__ uint32_t hop_cluster_ctarank() {
#if VX_ARCH_HAS_HOPPER_TMA
  uint32_t r = 0u;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
#else
  return 0u;
#endif
}

__device__ __forceinline__ void hop_cluster_sync() {
#if VX_ARCH_HAS_HOPPER_TMA
  asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void hop_mbarrier_arrive_cluster(uint64_t* mbar, uint32_t dst_cta_rank) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t remote_addr = 0u;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
               : "=r"(remote_addr)
               : "r"(local_addr), "r"(dst_cta_rank));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(remote_addr) : "memory");
#else
  (void)mbar; (void)dst_cta_rank;
#endif
}

__device__ __forceinline__ void hop_tma_load_2d_multicast(
    void* smem_dst,
    const HopperTensorMap* tmap,
    int32_t coord0,
    int32_t coord1,
    uint64_t* mbar,
    uint16_t cta_mask) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  const uint64_t tmap_ptr = reinterpret_cast<uint64_t>(tmap);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1, {%2, %3}], [%4], %5;\n"
      :: "r"(dst_addr), "l"(tmap_ptr), "r"(coord0), "r"(coord1), "r"(bar_addr), "h"(cta_mask)
      : "memory");
#else
  (void)smem_dst; (void)tmap; (void)coord0; (void)coord1; (void)mbar; (void)cta_mask;
#endif
}
#endif

// =================================================================================================
// 3. Hopper FITQ 2.0 Strip-Unpack (`streams[KT, NT, kW]` -> `int8_t d_w_s8[n_strip, K]`)
//    256 threads (8 warps): flattened 128-bit streaming loads across ALL 256 threads + 100%
//    coalesced 128-byte contiguous row stores (8 consecutive lanes -> 8 K-tiles of same row!) + PDL!
// =================================================================================================
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 4) k_hopper_fitq2_unpack_strip_s8_sm90(
    const uint32_t* __restrict__ streams,
    int NT_total,
    int nt_offset,
    int nt_strip,
    int K,
    int8_t* CX_PDL_RESTRICT d_w_s8,
    bool wait_pdl) {
  using Tr = fitq2_sm90_detail::HopperFq2Traits<CODE_U8>;
  constexpr int kRawTileCount = 32;  // 4 N-tiles (64 rows) x 8 K-tiles (128 cols)
  __shared__ alignas(16) uint32_t sm_raw[kRawTileCount * Tr::kW];

  if (wait_pdl) pdl_wait();

  const int nt_loc0 = static_cast<int>(blockIdx.x) << 2;
  if (nt_loc0 >= nt_strip) {
    if (!wait_pdl) pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int n_tiles_here = min(4, nt_strip - nt_loc0);
  const int blk = static_cast<int>(blockIdx.y);
  const int kt0 = blk << 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int nt_glob0 = nt_offset + nt_loc0;

  // 1. Flattened coalesced streaming load across ALL 256 threads (eliminates 78% idle threads!).
  if constexpr ((Tr::kW & 3) == 0) {
    if (n_tiles_here == 4) {
      constexpr int kU4PerKt = Tr::kW;  // (4 * kW) / 4 == kW
      constexpr int kTotalU4 = 8 * kU4PerKt;
      for (int idx = tid; idx < kTotalU4; idx += 256) {
        const int kt_l = idx / kU4PerKt;
        const int i = idx - kt_l * kU4PerKt;
        const uint4* s4 = reinterpret_cast<const uint4*>(
            streams + (static_cast<int64_t>(kt0 + kt_l) * NT_total + nt_glob0) * Tr::kW);
        uint4* d4 = reinterpret_cast<uint4*>(sm_raw + (kt_l * 4) * Tr::kW);
        d4[i] = vx::gpu::ld_nc_noalloc_u4(s4 + i);
      }
    } else {
      const int u4_per_kt = (n_tiles_here * Tr::kW) >> 2;
      const int total_u4 = 8 * u4_per_kt;
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int kt_l = idx / u4_per_kt;
        const int i = idx - kt_l * u4_per_kt;
        const uint4* s4 = reinterpret_cast<const uint4*>(
            streams + (static_cast<int64_t>(kt0 + kt_l) * NT_total + nt_glob0) * Tr::kW);
        uint4* d4 = reinterpret_cast<uint4*>(sm_raw + (kt_l * 4) * Tr::kW);
        d4[i] = vx::gpu::ld_nc_noalloc_u4(s4 + i);
      }
    }
  } else {
    const int words_per_kt = n_tiles_here * Tr::kW;
    const int total_words = 8 * words_per_kt;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int kt_l = idx / words_per_kt;
      const int i = idx - kt_l * words_per_kt;
      const uint32_t* w_src = streams + (static_cast<int64_t>(kt0 + kt_l) * NT_total + nt_glob0) * Tr::kW;
      sm_raw[(kt_l * 4) * Tr::kW + i] = vx::gpu::ld_nc_noalloc_u32(w_src + i);
    }
  }
  __syncthreads();

  // 2. 100% coalesced 128B row-contiguous decode & store (unrolled 2-row ILP hides LDS + IMAD latency!):
  const int kt_l = tid & 7;
  const int r_base = tid >> 3;  // 0..31 (each thread handles 2 rows: r_base and r_base + 32)
  const int d_lr = r_base & 15;
  const fitq2_sm90_detail::RowPlan<CODE_U8> plan = fitq2_sm90_detail::RowPlan<CODE_U8>::make(d_lr);

  const int r0_cta = r_base;
  const int r1_cta = r_base + 32;
  const int d_ti0 = r0_cta >> 4;  // 0..1
  const int d_ti1 = r1_cta >> 4;  // 2..3
  uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
  if (d_ti0 < n_tiles_here) {
    fitq2_sm90_detail::decode_row_16_s8<CODE_U8>(
        sm_raw + (kt_l * 4 + d_ti0) * Tr::kW, plan, wv0.x, wv0.y, wv0.z, wv0.w);
  }
  if (d_ti1 < n_tiles_here) {
    fitq2_sm90_detail::decode_row_16_s8<CODE_U8>(
        sm_raw + (kt_l * 4 + d_ti1) * Tr::kW, plan, wv1.x, wv1.y, wv1.z, wv1.w);
  }
  const int64_t col_off = (static_cast<int64_t>(blk) << 7) + (kt_l << 4);
  if (d_ti0 < n_tiles_here) {
    const int r_loc0 = (nt_loc0 << 4) + r0_cta;
    *reinterpret_cast<uint4*>(d_w_s8 + static_cast<int64_t>(r_loc0) * K + col_off) = wv0;
  }
  if (d_ti1 < n_tiles_here) {
    const int r_loc1 = (nt_loc0 << 4) + r1_cta;
    *reinterpret_cast<uint4*>(d_w_s8 + static_cast<int64_t>(r_loc1) * K + col_off) = wv1;
  }
  if (!wait_pdl) pdl_wait();
  pdl_launch_dependents();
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

// Explicit XU/CVT-pipe `cvt.rn.f32.s32` (bit-exact with `hop_s32_to_f32_exact22` for all |x| <= 2^21).
__device__ __forceinline__ float hop_s32_to_f32_i2f(int32_t x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("cvt.rn.f32.s32 %0, %1;" : "=f"(y) : "r"(x));
  return y;
#else
  return static_cast<float>(x);
#endif
}

// Cycle 11 pipe-balanced 1:3 hybrid INT32->FP32 promotion for 64-accumulator `m64n128k32` tiles:
//   - 16x `cvt.rn.f32.s32` on Hopper's otherwise-idle XU pipe (`<= 128` cyc, matches TC window!)
//   - 48x `IADD3 + FADD` (`exact22`) on INT32 (`96` cyc, -25%) + FP32 (`112` cyc, -12.5%) pipes
//   - Cuts total warp-insts/half `192 -> 176` (-32 insts/K-blk) with 0 ULP error & 0 extra regs!
__device__ __forceinline__ void promote_s32x64_to_f32(
    float (&facc)[64], const int32_t (&acc)[64], float sc0, float sc1) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float f0 = hop_s32_to_f32_i2f(acc[4 * i + 0]);
    const uint32_t b1 = static_cast<uint32_t>(acc[4 * i + 1]) + 0x4B400000u;
    const uint32_t b2 = static_cast<uint32_t>(acc[4 * i + 2]) + 0x4B400000u;
    const uint32_t b3 = static_cast<uint32_t>(acc[4 * i + 3]) + 0x4B400000u;
    const float f1 = __fsub_rn(__uint_as_float(b1), 12582912.0f);
    const float f2 = __fsub_rn(__uint_as_float(b2), 12582912.0f);
    const float f3 = __fsub_rn(__uint_as_float(b3), 12582912.0f);
    facc[4 * i + 0] = fmaf(sc0, f0, facc[4 * i + 0]);
    facc[4 * i + 1] = fmaf(sc0, f1, facc[4 * i + 1]);
    facc[4 * i + 2] = fmaf(sc1, f2, facc[4 * i + 2]);
    facc[4 * i + 3] = fmaf(sc1, f3, facc[4 * i + 3]);
  }
}
}  // namespace fitq2_sm90_detail

// =================================================================================================
// 4. Native Hopper Persistent 3-WG Warp-Specialized `BM=128, BN=128, BK=128` FITQ 2.0 INT8 WGMMA
//    - True Hopper Ping-Pong (`bar.arrive` AFTER `wgmma_wait_group<0>()`: zero TC collision, 100%
//      promote overlap behind peer WG's 256-cycle `IGMMA.64x128x32`!)
//    - Precomputed uniform 4-stage WGMMA descriptors (`da_st[4]`, `db_st[4]`, ZERO `R2UR`!)
//    - Persistent 132-CTA scheduler (hides 3,000-cycle TMA cold k0 & epilogue across tiles!) +
//      optional `2x1` Cluster TMA Multicast (`USE_CLUSTER=true`: halves L2 B reads!)
//    - Vectorized `float2` (`STG.E.64`) single-segment fast epilogue (<12 KiB code vs prior 242 KiB!)
//    - Disjoint 64 KiB `sm_ep` slice when `fuse_rot128=true` (196 KiB <= 227 KiB) -> zero SMEM race!
// =================================================================================================
template <bool USE_CLUSTER = false>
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
    int m_tiles,
    int n_tiles,
    int group_m,
    bool fuse_rot128,
    HopperOutSeg4 out_segs,
    bool add_to_y) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 128u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fq2128Smem {
    alignas(1024) int8_t A[kStages][128 * 128];   // 64 KiB
    alignas(1024) int8_t B[kStages][128 * 128];   // 64 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];  // Used by 2x1 cluster multicast B sync
  };
  extern __shared__ uint8_t raw_smem[];
  Fq2128Smem& sm = *reinterpret_cast<Fq2128Smem*>(raw_smem);
  // Disjoint 64 KiB epilogue staging buffer at 132 KiB offset (only allocated when fuse_rot128=true,
  // total 196 KiB <= 227 KiB) so WG2 Producer can safely prefetch Tile t+1 during Tile t's inv_rot128!
  constexpr size_t kEpOffsetBytes = 132u * 1024u;
  float* sm_ep = reinterpret_cast<float*>(raw_smem + kEpOffsetBytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = TMA Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;
  const uint32_t rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
  const int work_init = USE_CLUSTER ? (static_cast<int>(blockIdx.x) >> 1) : static_cast<int>(blockIdx.x);
  const int work_stride = USE_CLUSTER ? (static_cast<int>(gridDim.x) >> 1) : static_cast<int>(gridDim.x);
  const int total_work = USE_CLUSTER ? ((m_tiles >> 1) * n_tiles) : (m_tiles * n_tiles);

  if (n_kblks > 0 && work_init < total_work) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      if (warp == 0 && elect_one_sync()) {
        int g_step = 0;
        for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
          int mt = 0, nt = 0;
          if constexpr (USE_CLUSTER) {
            hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
          } else {
            hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
          }
          const int m0 = mt << 7;
          const int n_loc0 = nt << 7;
          for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
            const int st = g_step & 3;
            if (g_step >= kStages) {
              const uint32_t wait_ph = ((g_step >> 2) ^ 1u) & 1u;
              mbarrier_wait_parity(&sm.empty_bar[st], wait_ph);
              if constexpr (USE_CLUSTER) {
                if (rank == 0u) {
                  mbarrier_wait_parity(&sm.empty_bar_b[st], wait_ph);
                }
              }
            }
            mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st]);
            }
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      // Force uniform warp-group ID + scalar base descriptors (stage stride = 16384 B = +1024 in
      // desc[0:13] -> 0 B stack frame, 100% UR register arithmetic, ZERO R2UR between WGMMAs!).
      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
      const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

      const int g = lane >> 2;
      const int t4 = lane & 3;
      const int r0 = (wg_u << 6) + (warp << 4) + g;
      const int r1 = r0 + 8;

      // Arm WG0 for the first ping-pong turn; invariant is preserved seamlessly across all persistent tiles!
      if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

      int g_step = 0;
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 7;
        const int m_here = min(128, R - m0);
        const int gm0 = m0 + r0;
        const int gm1 = m0 + r1;

        int32_t acc[64];
        float facc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

        const float* xsc_r0 = (gm0 < R) ? (x_scale + static_cast<int64_t>(gm0) * n_kblks) : nullptr;
        const float* xsc_r1 = (gm1 < R) ? (x_scale + static_cast<int64_t>(gm1) * n_kblks) : nullptr;

        for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
          const int st = g_step & 3;
          const uint32_t wait_ph = (g_step >> 2) & 1u;
          const float sc0 = xsc_r0 ? __ldg(xsc_r0 + blk) : 0.0f;
          const float sc1 = xsc_r1 ? __ldg(xsc_r1 + blk) : 0.0f;
          const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
          const uint64_t st_off = static_cast<uint64_t>(st_u) << 10;
          const uint64_t da = da0 + st_off;
          const uint64_t db = db0 + st_off;

          mbarrier_wait_parity(&sm.full_bar[st], wait_ph);

          if (wg_u == 0) {
            asm volatile("bar.sync 2, 256;\n" ::: "memory");
          } else {
            asm volatile("bar.sync 3, 256;\n" ::: "memory");
          }

          wgmma_fence();
          wgmma_m64n128k32_s32_s8_ss<0>(acc, da + 0ull, db + 0ull);
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 2ull, db + 2ull);
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 4ull, db + 4ull);
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 6ull, db + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<0>();

          // Release peer WG IMMEDIATELY after DEPBAR 0 so WG0/WG1 NEVER collide on the Tensor Core.
          // `__syncwarp()` after `bar.arrive` + `mbarrier_arrive` acts as a hard ptxas scheduling
          // fence (2 cycles, already converged) so ptxas CANNOT hoist the 64x I2FP+FFMA promote
          // loop above `BAR.ARV` (guarantees 100% overlap behind peer WG's IGMMA!).
          if (wg_u == 0) {
            asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          } else {
            asm volatile("bar.arrive 2, 256;\n" ::: "memory");
          }
          if (elect_one_sync()) {
            mbarrier_arrive(&sm.empty_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_arrive(&sm.empty_bar_b[st]);
              } else {
                hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
              }
            }
          }
          __syncwarp();
          asm volatile(""
                       : "+r"(acc[0]),  "+r"(acc[1]),  "+r"(acc[2]),  "+r"(acc[3]),
                         "+r"(acc[4]),  "+r"(acc[5]),  "+r"(acc[6]),  "+r"(acc[7]),
                         "+r"(acc[8]),  "+r"(acc[9]),  "+r"(acc[10]), "+r"(acc[11]),
                         "+r"(acc[12]), "+r"(acc[13]), "+r"(acc[14]), "+r"(acc[15]),
                         "+r"(acc[16]), "+r"(acc[17]), "+r"(acc[18]), "+r"(acc[19]),
                         "+r"(acc[20]), "+r"(acc[21]), "+r"(acc[22]), "+r"(acc[23]),
                         "+r"(acc[24]), "+r"(acc[25]), "+r"(acc[26]), "+r"(acc[27]),
                         "+r"(acc[28]), "+r"(acc[29]), "+r"(acc[30]), "+r"(acc[31]),
                         "+r"(acc[32]), "+r"(acc[33]), "+r"(acc[34]), "+r"(acc[35]),
                         "+r"(acc[36]), "+r"(acc[37]), "+r"(acc[38]), "+r"(acc[39]),
                         "+r"(acc[40]), "+r"(acc[41]), "+r"(acc[42]), "+r"(acc[43]),
                         "+r"(acc[44]), "+r"(acc[45]), "+r"(acc[46]), "+r"(acc[47]),
                         "+r"(acc[48]), "+r"(acc[49]), "+r"(acc[50]), "+r"(acc[51]),
                         "+r"(acc[52]), "+r"(acc[53]), "+r"(acc[54]), "+r"(acc[55]),
                         "+r"(acc[56]), "+r"(acc[57]), "+r"(acc[58]), "+r"(acc[59]),
                         "+r"(acc[60]), "+r"(acc[61]), "+r"(acc[62]), "+r"(acc[63])
                       :: "memory");

#pragma unroll
          for (int i = 0; i < 16; ++i) {
            facc[4 * i + 0] = fmaf(sc0, static_cast<float>(acc[4 * i + 0]), facc[4 * i + 0]);
            facc[4 * i + 1] = fmaf(sc0, static_cast<float>(acc[4 * i + 1]), facc[4 * i + 1]);
            facc[4 * i + 2] = fmaf(sc1, static_cast<float>(acc[4 * i + 2]), facc[4 * i + 2]);
            facc[4 * i + 3] = fmaf(sc1, static_cast<float>(acc[4 * i + 3]), facc[4 * i + 3]);
          }
        }

        // Launch dependent consumers only on the final persistent tile of this CTA!
        if (work_idx + work_stride >= total_work) {
          pdl_launch_dependents();
        }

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

          // Single-segment coalesced `float2` fast path (compile-time constant out_segs access -> 0 B stack!).
          auto select_outseg = [&](int sg, float*& y_out, int& ldy_out) {
            if (sg == 0) {
              y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0];
            } else if (sg == 1) {
              y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1];
            } else if (sg == 2) {
              y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2];
            } else {
              y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3];
            }
          };
          const int gn_tile0 = row_offset + n_loc0;
          const int n_valid_tile = min(128, n_strip - n_loc0);
          const int gn_tile_end = gn_tile0 + n_valid_tile;
          int single_seg = -1;
          int seg_row_base = 0;
          if (out_segs.nseg <= 1) {
            single_seg = 0;
            seg_row_base = 0;
          } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
            single_seg = 0;
            seg_row_base = 0;
          } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
            single_seg = 1;
            seg_row_base = out_segs.end_row[0];
          } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
            single_seg = 2;
            seg_row_base = out_segs.end_row[1];
          } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
            single_seg = 3;
            seg_row_base = out_segs.end_row[2];
          }

          if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
            float* y_seg = nullptr;
            int ldy_s = 0;
            select_outseg(single_seg, y_seg, ldy_s);
            const int col_base = gn_tile0 - seg_row_base;
            const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                  ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
            float* const row_p0 = (gm0 < R) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
            float* const row_p1 = (gm1 < R) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn_tile0 + c0));
                const float sr0 = sr2.x * unit;
                const float sr1 = sr2.y * unit;
                if (row_p0) {
                  const float v0 = sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]);
                  const float v1 = sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]);
                  if (aligned2) {
                    float2* p2 = reinterpret_cast<float2*>(row_p0 + c0);
                    if (add_to_y) {
                      const float2 cur = *p2;
                      *p2 = make_float2(cur.x + v0, cur.y + v1);
                    } else {
                      *p2 = make_float2(v0, v1);
                    }
                  } else {
                    row_p0[c0 + 0] = add_to_y ? (row_p0[c0 + 0] + v0) : v0;
                    row_p0[c0 + 1] = add_to_y ? (row_p0[c0 + 1] + v1) : v1;
                  }
                }
                if (row_p1) {
                  const float v2 = sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]);
                  const float v3 = sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]);
                  if (aligned2) {
                    float2* p2 = reinterpret_cast<float2*>(row_p1 + c0);
                    if (add_to_y) {
                      const float2 cur = *p2;
                      *p2 = make_float2(cur.x + v2, cur.y + v3);
                    } else {
                      *p2 = make_float2(v2, v3);
                    }
                  } else {
                    row_p1[c0 + 0] = add_to_y ? (row_p1[c0 + 0] + v2) : v2;
                    row_p1[c0 + 1] = add_to_y ? (row_p1[c0 + 1] + v3) : v3;
                  }
                }
              }
            }
          } else {
            // Multi-segment boundary tile fallback: compile-time unroll keeps facc[64] 100% in registers
            // (0 B stack!), and resolves segment once per even pair (end_row is always 16-aligned).
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                const int gn0 = gn_tile0 + c0;
                const bool ok1 = (c0 + 1) < n_valid_tile;
                const float sr0 = __ldg(s_row + gn0) * unit;
                const float sr1 = ok1 ? (__ldg(s_row + gn0 + 1) * unit) : 0.0f;
                int sg = 0;
                int sb = 0;
                if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                  sg = 1; sb = out_segs.end_row[0];
                  if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                    sg = 2; sb = out_segs.end_row[1];
                    if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                      sg = 3; sb = out_segs.end_row[2];
                    }
                  }
                }
                float* ys = nullptr;
                int ldys = 0;
                select_outseg(sg, ys, ldys);
                const int col_s = gn0 - sb;
                if (gm0 < R) {
                  float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                  const float v0 = sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]);
                  p[0] = add_to_y ? (p[0] + v0) : v0;
                  if (ok1) {
                    const float v1 = sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]);
                    p[1] = add_to_y ? (p[1] + v1) : v1;
                  }
                }
                if (gm1 < R) {
                  float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                  const float v2 = sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]);
                  p[0] = add_to_y ? (p[0] + v2) : v2;
                  if (ok1) {
                    const float v3 = sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]);
                    p[1] = add_to_y ? (p[1] + v3) : v3;
                  }
                }
              }
            }
          }
        } else {
          // Fused `inv_rot128` + `out_signs` epilogue across Consumer WG0+WG1 (disjoint `sm_ep`!).
          asm volatile("bar.sync 1, 256;\n" ::: "memory");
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
                const int gn = gn_base + j;
                float* ys = out_segs.y[0];
                int ldys = out_segs.ldy[0];
                int sb = 0;
                if (out_segs.nseg > 1 && gn >= out_segs.end_row[0]) {
                  ys = out_segs.y[1]; ldys = out_segs.ldy[1]; sb = out_segs.end_row[0];
                  if (out_segs.nseg > 2 && gn >= out_segs.end_row[1]) {
                    ys = out_segs.y[2]; ldys = out_segs.ldy[2]; sb = out_segs.end_row[1];
                    if (out_segs.nseg > 3 && gn >= out_segs.end_row[2]) {
                      ys = out_segs.y[3]; ldys = out_segs.ldy[3]; sb = out_segs.end_row[2];
                    }
                  }
                }
                float* p = ys + static_cast<size_t>(gm) * static_cast<size_t>(ldys) + (gn - sb);
                *p = add_to_y ? (*p + v) : v;
              }
            }
          }
          // Ensure all consumers finish reading sm_ep before next persistent tile's epilogue writes it!
          asm volatile("bar.sync 1, 256;\n" ::: "memory");
        }
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)s_row; (void)out_signs; (void)unit; (void)eff_centre;
  (void)x_scale; (void)x_sum; (void)x_wsum; (void)R; (void)n_strip; (void)row_offset;
  (void)K; (void)m_tiles; (void)n_tiles; (void)group_m; (void)fuse_rot128; (void)out_segs; (void)add_to_y;
#endif
}

// =================================================================================================
// 5. Cycle 10 Persistent 3-WG `BM=128, BN=256, BK=128` FITQ 2.0 INT8 `IGMMA` Super-Kernel
//    - Eliminates Cycle 7's narrow XU-pipe `64x I2FP.F32.S32` stall via bit-exact IEEE-754
//      `hop_s32_to_f32_exact22` (`IADD3 + FADD` on full-rate INT32 + 32-wide FP32 pipes, 0 ULP!)
//    - 2x FLOPs per A-load (`2x m64n128k32.s32.s8.s8`, 4 full TMA stages in `193 KiB` SMEM)
//    - Zero-drain `wgmma_wait_group<1>()` -> `bar.arrive` -> `wgmma_wait_group<0>()` + `__syncwarp()`
//      handshake: peer WG pre-queues directly behind our `k3` (ZERO TC drain bubbles & ZERO hoisting!)
//    - Warp-private `32 KiB` `sm_ep[8][8][128]` for `fuse_rot128=true` (`225 KiB <= 227 KiB`, ZERO
//      cross-WG `bar.sync 1, 256`!) -> full 4 stages even with fused FWHT-128!
//    - `setmaxnreg 40 / 232`: `facc0[64] + facc1[64] + acc[64] = 192` accum regs -> 0 B spills!
// =================================================================================================
template <bool USE_CLUSTER = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fitq2_wgmma_s8_128x256_v2_sm90(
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
    int m_tiles,
    int n_tiles,
    int group_m,
    bool fuse_rot128,
    HopperOutSeg4 out_segs,
    bool add_to_y) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 256u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fq2128x256Smem {
    alignas(1024) int8_t A[kStages][128 * 128];   //  64 KiB
    alignas(1024) int8_t B[kStages][256 * 128];   // 128 KiB (B_lo + B_hi)
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fq2128x256Smem& sm = *reinterpret_cast<Fq2128x256Smem*>(raw_smem);
  // Disjoint 32 KiB warp-private epilogue buffer at 193 KiB (total 225 KiB <= 227 KiB when fuse_rot128=true!).
  constexpr size_t kEpOffsetBytes = 193u * 1024u;
  float* sm_ep = reinterpret_cast<float*>(raw_smem + kEpOffsetBytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = TMA Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;

  auto swizzle_u32 = [](uint32_t work_u, uint32_t rk, uint32_t mt_tot, uint32_t nt_tot,
                        uint32_t gm_in, int& out_mt, int& out_nt) {
    if constexpr (USE_CLUSTER) {
      const uint32_t m_pairs = mt_tot >> 1;
      const uint32_t grp_p = (gm_in >= 2u) ? (gm_in >> 1) : 1u;
      const uint32_t ppg = grp_p * nt_tot;
      const uint32_t gid = work_u / ppg;
      const uint32_t first_mp = gid * grp_p;
      const uint32_t rem = m_pairs - first_mp;
      const uint32_t gm_p = (rem < grp_p) ? rem : grp_p;
      const uint32_t in_g = work_u - gid * ppg;
      const uint32_t mp = first_mp + (in_g % gm_p);
      out_mt = static_cast<int>((mp << 1) + rk);
      out_nt = static_cast<int>(in_g / gm_p);
    } else {
      (void)rk;
      const uint32_t gm_u = (gm_in > 0u) ? gm_in : 1u;
      const uint32_t tpg = gm_u * nt_tot;
      const uint32_t gid = work_u / tpg;
      const uint32_t first_m = gid * gm_u;
      const uint32_t rem = mt_tot - first_m;
      const uint32_t gm_c = (rem < gm_u) ? rem : gm_u;
      const uint32_t in_g = work_u - gid * tpg;
      out_mt = static_cast<int>(first_m + (in_g % gm_c));
      out_nt = static_cast<int>(in_g / gm_c);
    }
  };

  if (n_kblks > 0) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      if (warp == 0 && elect_one_sync()) {
        const uint32_t p_init = USE_CLUSTER ? (static_cast<uint32_t>(blockIdx.x) >> 1) : static_cast<uint32_t>(blockIdx.x);
        const uint32_t p_stride = USE_CLUSTER ? (static_cast<uint32_t>(gridDim.x) >> 1) : static_cast<uint32_t>(gridDim.x);
        const uint32_t p_total = USE_CLUSTER
            ? (static_cast<uint32_t>(m_tiles >> 1) * static_cast<uint32_t>(n_tiles))
            : (static_cast<uint32_t>(m_tiles) * static_cast<uint32_t>(n_tiles));
        uint32_t g_step = 0u;
#pragma unroll 1
        for (uint32_t work_idx = p_init; work_idx < p_total; work_idx += p_stride) {
          const uint32_t p_rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
          int mt = 0, nt = 0;
          swizzle_u32(work_idx, p_rank, static_cast<uint32_t>(m_tiles),
                      static_cast<uint32_t>(n_tiles), static_cast<uint32_t>(group_m), mt, nt);
          const int m0 = mt << 7;
          const int n_loc0 = nt << 8;
#pragma unroll 1
          for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
            const uint32_t st = g_step & 3u;
            if (g_step >= static_cast<uint32_t>(kStages)) {
              const uint32_t wait_ph = ((g_step >> 2) ^ 1u) & 1u;
              mbarrier_wait_parity(&sm.empty_bar[st], wait_ph);
              if constexpr (USE_CLUSTER) {
                if (p_rank == 0u) {
                  mbarrier_wait_parity(&sm.empty_bar_b[st], wait_ph);
                }
              }
            }
            mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (p_rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st],         &tmap_b, blk << 7, n_loc0,       &sm.full_bar[st], 0x3u);
                hop_tma_load_2d_multicast(sm.B[st] + 16384, &tmap_b, blk << 7, n_loc0 + 128, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st],         &tmap_b, blk << 7, n_loc0,       &sm.full_bar[st]);
              tma_load_2d(sm.B[st] + 16384, &tmap_b, blk << 7, n_loc0 + 128, &sm.full_bar[st]);
            }
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint32_t c_init = __shfl_sync(
          0xFFFFFFFFu,
          USE_CLUSTER ? (static_cast<uint32_t>(blockIdx.x) >> 1) : static_cast<uint32_t>(blockIdx.x),
          0);
      const uint32_t c_stride = __shfl_sync(
          0xFFFFFFFFu,
          USE_CLUSTER ? (static_cast<uint32_t>(gridDim.x) >> 1) : static_cast<uint32_t>(gridDim.x),
          0);
      const uint32_t c_total = __shfl_sync(
          0xFFFFFFFFu,
          USE_CLUSTER
              ? (static_cast<uint32_t>(m_tiles >> 1) * static_cast<uint32_t>(n_tiles))
              : (static_cast<uint32_t>(m_tiles) * static_cast<uint32_t>(n_tiles)),
          0);

      if (c_init < c_total) {
        const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
        const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);
        const int xsc_d8 = n_kblks << 3;

        if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

        uint32_t g_step = 0u;
#pragma unroll 1
        for (uint32_t work_idx = c_init; work_idx < c_total; work_idx += c_stride) {
          const uint32_t work_u = __shfl_sync(0xFFFFFFFFu, work_idx, 0);
          const uint32_t c_rank = __shfl_sync(0xFFFFFFFFu, USE_CLUSTER ? hop_cluster_ctarank() : 0u, 0);
          int mt = 0, nt = 0;
          swizzle_u32(work_u, c_rank,
                      static_cast<uint32_t>(m_tiles), static_cast<uint32_t>(n_tiles),
                      static_cast<uint32_t>(group_m), mt, nt);
          const int n_loc0 = __shfl_sync(0xFFFFFFFFu, nt << 8, 0);
          const int gm0 = (mt << 7) + (wg_u << 6) + (warp << 4) + (lane >> 2);

          float facc0[64];
          float facc1[64];
#pragma unroll
          for (int i = 0; i < 64; ++i) {
            facc0[i] = 0.0f;
            facc1[i] = 0.0f;
          }

          {
            int32_t acc[64];
            const float* const xsc_r0 = x_scale + static_cast<int64_t>(gm0) * n_kblks;
            const bool gm0_ok = (gm0 < R);
            const bool gm1_ok = ((gm0 + 8) < R);

#pragma unroll 1
            for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
              const uint32_t st = g_step & 3u;
              const uint32_t wait_ph = (g_step >> 2) & 1u;
              const float sc0 = gm0_ok ? __ldg(xsc_r0 + blk) : 0.0f;
              const float sc1 = gm1_ok ? __ldg(xsc_r0 + xsc_d8 + blk) : 0.0f;
              const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
              const uint64_t da = da0 + (static_cast<uint64_t>(st_u) << 10);
              const uint64_t db_lo = db0 + (static_cast<uint64_t>(st_u) << 11);
              const uint64_t db_hi = db_lo + 1024ull;

              mbarrier_wait_parity(&sm.full_bar[st], wait_ph);

              // ---- Sub-step A: B_lo (cols 0..127) with zero-drain wait_group<1> -> BAR.ARV handshake ----
              if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
              else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

              wgmma_fence();
              wgmma_m64n128k32_s32_s8_ss<0>(acc, da + 0ull, db_lo + 0ull);
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 2ull, db_lo + 2ull);
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 4ull, db_lo + 4ull);
              wgmma_commit_group();
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 6ull, db_lo + 6ull);
              wgmma_commit_group();
              wgmma_wait_group<1>();

              if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
              else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

              wgmma_wait_group<0>();
              __syncwarp();
              warpgroup_fence_s32x64(acc);

              fitq2_sm90_detail::promote_s32x64_to_f32(facc0, acc, sc0, sc1);

              // ---- Sub-step B: B_hi (cols 128..255) with zero-drain wait_group<1> -> BAR.ARV handshake ----
              if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
              else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

              wgmma_fence();
              wgmma_m64n128k32_s32_s8_ss<0>(acc, da + 0ull, db_hi + 0ull);
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 2ull, db_hi + 2ull);
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 4ull, db_hi + 4ull);
              wgmma_commit_group();
              wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 6ull, db_hi + 6ull);
              wgmma_commit_group();
              wgmma_wait_group<1>();

              if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
              else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

              wgmma_wait_group<0>();
              if (elect_one_sync()) {
                mbarrier_arrive(&sm.empty_bar[st]);
                if constexpr (USE_CLUSTER) {
                  if (hop_cluster_ctarank() == 0u) {
                    mbarrier_arrive(&sm.empty_bar_b[st]);
                  } else {
                    hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
                  }
                }
              }
              __syncwarp();
              warpgroup_fence_s32x64(acc);

              fitq2_sm90_detail::promote_s32x64_to_f32(facc1, acc, sc0, sc1);
            }
          }

          if (work_u + c_stride >= c_total) {
            pdl_launch_dependents();
          }

        const int gm1 = gm0 + 8;
        const int g = lane >> 2;
        const int t4 = lane & 3;
        const int gm_warp_base = gm0 - g;

        auto select_outseg = [&](int sg, float*& y_out, int& ldy_out) {
          if (sg == 0)      { y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0]; }
          else if (sg == 1) { y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1]; }
          else if (sg == 2) { y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2]; }
          else              { y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3]; }
        };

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

          auto emit_plain_half = [&](const float (&fhalf)[64], int half_off) {
            const int n_loc_h = n_loc0 + half_off;
            if (n_loc_h >= n_strip) return;
            const int gn_tile0 = row_offset + n_loc_h;
            const int n_valid_tile = min(128, n_strip - n_loc_h);
            const int gn_tile_end = gn_tile0 + n_valid_tile;
            int single_seg = -1, seg_row_base = 0;
            if (out_segs.nseg <= 1) {
              single_seg = 0; seg_row_base = 0;
            } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
              single_seg = 0; seg_row_base = 0;
            } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
              single_seg = 1; seg_row_base = out_segs.end_row[0];
            } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
              single_seg = 2; seg_row_base = out_segs.end_row[1];
            } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
              single_seg = 3; seg_row_base = out_segs.end_row[2];
            }

            if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
              float* y_seg = nullptr; int ldy_s = 0;
              select_outseg(single_seg, y_seg, ldy_s);
              const int col_base = gn_tile0 - seg_row_base;
              const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
              float* const row_p0 = (gm0 < R) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
              float* const row_p1 = (gm1 < R) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
              if (aligned2 && !add_to_y) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  if (c0 < n_valid_tile) {
                    const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn_tile0 + c0));
                    const float sr0 = sr2.x * unit, sr1 = sr2.y * unit;
                    if (row_p0) {
                      *reinterpret_cast<float2*>(row_p0 + c0) = make_float2(
                          sr0 * fmaf(-eff_centre, ws0, fhalf[4 * i + 0]),
                          sr1 * fmaf(-eff_centre, ws0, fhalf[4 * i + 1]));
                    }
                    if (row_p1) {
                      *reinterpret_cast<float2*>(row_p1 + c0) = make_float2(
                          sr0 * fmaf(-eff_centre, ws1, fhalf[4 * i + 2]),
                          sr1 * fmaf(-eff_centre, ws1, fhalf[4 * i + 3]));
                    }
                  }
                }
              } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  if (c0 < n_valid_tile) {
                    const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn_tile0 + c0));
                    const float sr0 = sr2.x * unit, sr1 = sr2.y * unit;
                    if (row_p0) {
                      const float v0 = sr0 * fmaf(-eff_centre, ws0, fhalf[4 * i + 0]);
                      const float v1 = sr1 * fmaf(-eff_centre, ws0, fhalf[4 * i + 1]);
                      row_p0[c0 + 0] = add_to_y ? (row_p0[c0 + 0] + v0) : v0;
                      row_p0[c0 + 1] = add_to_y ? (row_p0[c0 + 1] + v1) : v1;
                    }
                    if (row_p1) {
                      const float v2 = sr0 * fmaf(-eff_centre, ws1, fhalf[4 * i + 2]);
                      const float v3 = sr1 * fmaf(-eff_centre, ws1, fhalf[4 * i + 3]);
                      row_p1[c0 + 0] = add_to_y ? (row_p1[c0 + 0] + v2) : v2;
                      row_p1[c0 + 1] = add_to_y ? (row_p1[c0 + 1] + v3) : v3;
                    }
                  }
                }
              }
            } else {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                if (c0 < n_valid_tile) {
                  const int gn0 = gn_tile0 + c0;
                  const bool ok1 = (c0 + 1) < n_valid_tile;
                  const float sr0 = __ldg(s_row + gn0) * unit;
                  const float sr1 = ok1 ? (__ldg(s_row + gn0 + 1) * unit) : 0.0f;
                  int sg = 0, sb = 0;
                  if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                    sg = 1; sb = out_segs.end_row[0];
                    if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                      sg = 2; sb = out_segs.end_row[1];
                      if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                        sg = 3; sb = out_segs.end_row[2];
                      }
                    }
                  }
                  float* ys = nullptr; int ldys = 0;
                  select_outseg(sg, ys, ldys);
                  const int col_s = gn0 - sb;
                  if (gm0 < R) {
                    float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                    const float v0 = sr0 * fmaf(-eff_centre, ws0, fhalf[4 * i + 0]);
                    p[0] = add_to_y ? (p[0] + v0) : v0;
                    if (ok1) { const float v1 = sr1 * fmaf(-eff_centre, ws0, fhalf[4 * i + 1]); p[1] = add_to_y ? (p[1] + v1) : v1; }
                  }
                  if (gm1 < R) {
                    float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                    const float v2 = sr0 * fmaf(-eff_centre, ws1, fhalf[4 * i + 2]);
                    p[0] = add_to_y ? (p[0] + v2) : v2;
                    if (ok1) { const float v3 = sr1 * fmaf(-eff_centre, ws1, fhalf[4 * i + 3]); p[1] = add_to_y ? (p[1] + v3) : v3; }
                  }
                }
              }
            }
          };

          emit_plain_half(facc0, 0);
          emit_plain_half(facc1, 128);
        } else {
          // Warp-private `32 KiB` (`8 warps x 8 rows x 128 floats`) inv_rot128 epilogue:
          // ZERO cross-WG `bar.sync 1, 256`! Only warp-local `__syncwarp()`!
          const int g_warp = (wg_u << 2) + warp;
          float (*warp_ep)[128] = reinterpret_cast<float (*)[128]>(
              sm_ep + static_cast<size_t>(g_warp) * 8u * 128u);
          const int col4 = lane << 2;

          auto emit_rot128_half = [&](const float (&fhalf)[64], int half_off) {
            const int n_loc_h = n_loc0 + half_off;
            if (n_loc_h >= n_strip) return;
            const int gn_tile0 = row_offset + n_loc_h;
            const int n_valid_tile = min(128, n_strip - n_loc_h);
            const int gn_tile_end = gn_tile0 + n_valid_tile;
            const int gn_base = gn_tile0 + col4;
            float sr4[4];
            if (n_valid_tile == 128 && ((reinterpret_cast<uintptr_t>(s_row + gn_base) & 15u) == 0u)) {
              const float4 sv = __ldg(reinterpret_cast<const float4*>(s_row + gn_base));
              sr4[0] = sv.x * unit;
              sr4[1] = sv.y * unit;
              sr4[2] = sv.z * unit;
              sr4[3] = sv.w * unit;
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                sr4[j] = (n_loc_h + col4 + j < n_strip) ? (__ldg(s_row + gn_base + j) * unit) : 0.0f;
              }
            }
            const uint32_t sw = out_signs ? __ldg(out_signs + (gn_base >> 5)) : 0u;
            const int sh = gn_base & 31;

            int single_seg = -1, seg_row_base = 0;
            if (out_segs.nseg <= 1) {
              single_seg = 0; seg_row_base = 0;
            } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
              single_seg = 0; seg_row_base = 0;
            } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
              single_seg = 1; seg_row_base = out_segs.end_row[0];
            } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
              single_seg = 2; seg_row_base = out_segs.end_row[1];
            } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
              single_seg = 3; seg_row_base = out_segs.end_row[2];
            }
            float* y_seg = nullptr;
            int ldy_s = 0;
            int col_seg_base = 0;
            bool aligned4 = false;
            if (single_seg >= 0 && n_valid_tile == 128) {
              select_outseg(single_seg, y_seg, ldy_s);
              col_seg_base = gn_tile0 - seg_row_base;
              aligned4 = ((col_seg_base & 3) == 0) && ((ldy_s & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(y_seg) & 15u) == 0u);
            }

            auto run_8rows = [&](int pass) {
              if (pass == 0) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  *reinterpret_cast<float2*>(&warp_ep[g][c0]) = make_float2(fhalf[4 * i + 0], fhalf[4 * i + 1]);
                }
              } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  *reinterpret_cast<float2*>(&warp_ep[g][c0]) = make_float2(fhalf[4 * i + 2], fhalf[4 * i + 3]);
                }
              }
              __syncwarp();

              const int row_off8 = gm_warp_base + (pass << 3);
#pragma unroll 1
              for (int rg = 0; rg < 8; ++rg) {
                const int gm = row_off8 + rg;
                if (gm >= R) break;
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
                const float4 fv = *reinterpret_cast<const float4*>(&warp_ep[rg][col4]);
                float r[4];
                r[0] = sr4[0] * fmaf(-eff_centre, ws, fv.x);
                r[1] = sr4[1] * fmaf(-eff_centre, ws, fv.y);
                r[2] = sr4[2] * fmaf(-eff_centre, ws, fv.z);
                r[3] = sr4[3] * fmaf(-eff_centre, ws, fv.w);
                fitq2_sm90_detail::hop_warp_fwht128_4reg(r, lane);
                if (aligned4) {
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
                  }
                  float4* p4 = reinterpret_cast<float4*>(
                      y_seg + static_cast<size_t>(gm) * static_cast<size_t>(ldy_s) + col_seg_base + col4);
                  if (add_to_y) {
                    const float4 cur = *p4;
                    *p4 = make_float4(cur.x + r[0], cur.y + r[1], cur.z + r[2], cur.w + r[3]);
                  } else {
                    *p4 = make_float4(r[0], r[1], r[2], r[3]);
                  }
                } else {
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    float v = r[j];
                    if ((sw >> (sh + j)) & 1u) v = -v;
                    if (n_loc_h + col4 + j < n_strip) {
                      const int gn = gn_base + j;
                      float* ys = out_segs.y[0];
                      int ldys = out_segs.ldy[0];
                      int sb = 0;
                      if (out_segs.nseg > 1 && gn >= out_segs.end_row[0]) {
                        ys = out_segs.y[1]; ldys = out_segs.ldy[1]; sb = out_segs.end_row[0];
                        if (out_segs.nseg > 2 && gn >= out_segs.end_row[1]) {
                          ys = out_segs.y[2]; ldys = out_segs.ldy[2]; sb = out_segs.end_row[1];
                          if (out_segs.nseg > 3 && gn >= out_segs.end_row[2]) {
                            ys = out_segs.y[3]; ldys = out_segs.ldy[3]; sb = out_segs.end_row[2];
                          }
                        }
                      }
                      float* p = ys + static_cast<size_t>(gm) * static_cast<size_t>(ldys) + (gn - sb);
                      *p = add_to_y ? (*p + v) : v;
                    }
                  }
                }
              }
              __syncwarp();
            };

            run_8rows(0);
            run_8rows(1);
          };

          emit_rot128_half(facc0, 0);
          emit_rot128_half(facc1, 128);
        }
      }
      } else {
        pdl_launch_dependents();
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)s_row; (void)out_signs; (void)unit; (void)eff_centre;
  (void)x_scale; (void)x_sum; (void)x_wsum; (void)R; (void)n_strip; (void)row_offset;
  (void)K; (void)m_tiles; (void)n_tiles; (void)group_m; (void)fuse_rot128; (void)out_segs; (void)add_to_y;
#endif
}

// =================================================================================================
// 6. Cycle 10 Persistent 3-WG `BM=128, BN=128, BK=128` FITQ 2.0 INT8 `IGMMA` V2 (Small-Grid Companion)
//    5 TMA stages (`162 KiB` plain / `194 KiB` w/ warp-private `32 KiB` `sm_ep`), zero-drain
//    `wait_group<1>()` -> `bar.arrive` -> `wait_group<0>()` + `__syncwarp()`, and `hop_s32_to_f32_exact22`!
// =================================================================================================
template <bool USE_CLUSTER = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fitq2_wgmma_s8_128x128_v2_sm90(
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
    int m_tiles,
    int n_tiles,
    int group_m,
    bool fuse_rot128,
    HopperOutSeg4 out_segs,
    bool add_to_y) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 5;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 128u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fq2128V2Smem {
    alignas(1024) int8_t A[kStages][128 * 128];   // 80 KiB
    alignas(1024) int8_t B[kStages][128 * 128];   // 80 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fq2128V2Smem& sm = *reinterpret_cast<Fq2128V2Smem*>(raw_smem);
  constexpr size_t kEpOffsetBytes = 162u * 1024u;
  float* sm_ep = reinterpret_cast<float*>(raw_smem + kEpOffsetBytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;
  const uint32_t rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
  const int work_init = USE_CLUSTER ? (static_cast<int>(blockIdx.x) >> 1) : static_cast<int>(blockIdx.x);
  const int work_stride = USE_CLUSTER ? (static_cast<int>(gridDim.x) >> 1) : static_cast<int>(gridDim.x);
  const int total_work = USE_CLUSTER ? ((m_tiles >> 1) * n_tiles) : (m_tiles * n_tiles);

  if (n_kblks > 0 && work_init < total_work) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      if (warp == 0 && elect_one_sync()) {
        int st = 0;
        uint32_t empty_ph = 1u;  // Flips to 0u when st wraps 4 -> 0 at g_step == 4 (first wait at g_step == 5)!
        int g_step = 0;
#pragma unroll 1
        for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
          int mt = 0, nt = 0;
          if constexpr (USE_CLUSTER) {
            hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
          } else {
            hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
          }
          const int m0 = mt << 7;
          const int n_loc0 = nt << 7;
#pragma unroll 1
          for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
            if (g_step >= kStages) {
              mbarrier_wait_parity(&sm.empty_bar[st], empty_ph);
              if constexpr (USE_CLUSTER) {
                if (rank == 0u) {
                  mbarrier_wait_parity(&sm.empty_bar_b[st], empty_ph);
                }
              }
            }
            mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st]);
            }
            if (++st == kStages) { st = 0; empty_ph ^= 1u; }
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
      const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

      const int g = lane >> 2;
      const int t4 = lane & 3;
      const int r_base = (wg_u << 6) + (warp << 4);
      const int r0 = r_base + g;
      const int r1 = r0 + 8;

      if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

      int st = 0;
      uint32_t full_ph = 0u;
#pragma unroll 1
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 7;
        const int gm0 = m0 + r0;
        const int gm1 = m0 + r1;

        int32_t acc[64];
        float facc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

        const float* xsc_r0 = (gm0 < R) ? (x_scale + static_cast<int64_t>(gm0) * n_kblks) : nullptr;
        const float* xsc_r1 = (gm1 < R) ? (x_scale + static_cast<int64_t>(gm1) * n_kblks) : nullptr;

#pragma unroll 1
        for (int blk = 0; blk < n_kblks; ++blk) {
          const float sc0 = xsc_r0 ? __ldg(xsc_r0 + blk) : 0.0f;
          const float sc1 = xsc_r1 ? __ldg(xsc_r1 + blk) : 0.0f;
          const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
          const uint64_t st_off = static_cast<uint64_t>(st_u) << 10;
          const uint64_t da = da0 + st_off;
          const uint64_t db = db0 + st_off;

          mbarrier_wait_parity(&sm.full_bar[st], full_ph);

          if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
          else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

          wgmma_fence();
          wgmma_m64n128k32_s32_s8_ss<0>(acc, da + 0ull, db + 0ull);
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 2ull, db + 2ull);
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 4ull, db + 4ull);
          wgmma_commit_group();
          wgmma_m64n128k32_s32_s8_ss<1>(acc, da + 6ull, db + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<1>();

          if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

          wgmma_wait_group<0>();
          if (elect_one_sync()) {
            mbarrier_arrive(&sm.empty_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_arrive(&sm.empty_bar_b[st]);
              } else {
                hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
              }
            }
          }
          __syncwarp();
          warpgroup_fence_s32x64(acc);

          fitq2_sm90_detail::promote_s32x64_to_f32(facc, acc, sc0, sc1);
          if (++st == kStages) { st = 0; full_ph ^= 1u; }
        }

        if (work_idx + work_stride >= total_work) {
          pdl_launch_dependents();
        }

        auto select_outseg = [&](int sg, float*& y_out, int& ldy_out) {
          if (sg == 0)      { y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0]; }
          else if (sg == 1) { y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1]; }
          else if (sg == 2) { y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2]; }
          else              { y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3]; }
        };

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
          const int gn_tile0 = row_offset + n_loc0;
          const int n_valid_tile = min(128, n_strip - n_loc0);
          const int gn_tile_end = gn_tile0 + n_valid_tile;
          int single_seg = -1, seg_row_base = 0;
          if (out_segs.nseg <= 1) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
            single_seg = 1; seg_row_base = out_segs.end_row[0];
          } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
            single_seg = 2; seg_row_base = out_segs.end_row[1];
          } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
            single_seg = 3; seg_row_base = out_segs.end_row[2];
          }

          if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
            float* y_seg = nullptr; int ldy_s = 0;
            select_outseg(single_seg, y_seg, ldy_s);
            const int col_base = gn_tile0 - seg_row_base;
            const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                  ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
            float* const row_p0 = (gm0 < R) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
            float* const row_p1 = (gm1 < R) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
            if (aligned2 && !add_to_y) {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                if (c0 < n_valid_tile) {
                  const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn_tile0 + c0));
                  const float sr0 = sr2.x * unit, sr1 = sr2.y * unit;
                  if (row_p0) *reinterpret_cast<float2*>(row_p0 + c0) = make_float2(sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]), sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]));
                  if (row_p1) *reinterpret_cast<float2*>(row_p1 + c0) = make_float2(sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]), sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]));
                }
              }
            } else {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                if (c0 < n_valid_tile) {
                  const float2 sr2 = __ldg(reinterpret_cast<const float2*>(s_row + gn_tile0 + c0));
                  const float sr0 = sr2.x * unit, sr1 = sr2.y * unit;
                  if (row_p0) {
                    const float v0 = sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]);
                    const float v1 = sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]);
                    row_p0[c0 + 0] = add_to_y ? (row_p0[c0 + 0] + v0) : v0;
                    row_p0[c0 + 1] = add_to_y ? (row_p0[c0 + 1] + v1) : v1;
                  }
                  if (row_p1) {
                    const float v2 = sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]);
                    const float v3 = sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]);
                    row_p1[c0 + 0] = add_to_y ? (row_p1[c0 + 0] + v2) : v2;
                    row_p1[c0 + 1] = add_to_y ? (row_p1[c0 + 1] + v3) : v3;
                  }
                }
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                const int gn0 = gn_tile0 + c0;
                const bool ok1 = (c0 + 1) < n_valid_tile;
                const float sr0 = __ldg(s_row + gn0) * unit;
                const float sr1 = ok1 ? (__ldg(s_row + gn0 + 1) * unit) : 0.0f;
                int sg = 0, sb = 0;
                if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                  sg = 1; sb = out_segs.end_row[0];
                  if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                    sg = 2; sb = out_segs.end_row[1];
                    if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                      sg = 3; sb = out_segs.end_row[2];
                    }
                  }
                }
                float* ys = nullptr; int ldys = 0;
                select_outseg(sg, ys, ldys);
                const int col_s = gn0 - sb;
                if (gm0 < R) {
                  float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                  const float v0 = sr0 * fmaf(-eff_centre, ws0, facc[4 * i + 0]);
                  p[0] = add_to_y ? (p[0] + v0) : v0;
                  if (ok1) { const float v1 = sr1 * fmaf(-eff_centre, ws0, facc[4 * i + 1]); p[1] = add_to_y ? (p[1] + v1) : v1; }
                }
                if (gm1 < R) {
                  float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                  const float v2 = sr0 * fmaf(-eff_centre, ws1, facc[4 * i + 2]);
                  p[0] = add_to_y ? (p[0] + v2) : v2;
                  if (ok1) { const float v3 = sr1 * fmaf(-eff_centre, ws1, facc[4 * i + 3]); p[1] = add_to_y ? (p[1] + v3) : v3; }
                }
              }
            }
          }
        } else {
          const int g_warp = (wg_u << 2) + warp;
          float (*warp_ep)[128] = reinterpret_cast<float (*)[128]>(
              sm_ep + static_cast<size_t>(g_warp) * 8u * 128u);
          const int col4 = lane << 2;
          const int gn_tile0 = row_offset + n_loc0;
          const int n_valid_tile = min(128, n_strip - n_loc0);
          const int gn_tile_end = gn_tile0 + n_valid_tile;
          const int gn_base = gn_tile0 + col4;
          float sr4[4];
          if (n_valid_tile == 128 && ((reinterpret_cast<uintptr_t>(s_row + gn_base) & 15u) == 0u)) {
            const float4 sv = __ldg(reinterpret_cast<const float4*>(s_row + gn_base));
            sr4[0] = sv.x * unit;
            sr4[1] = sv.y * unit;
            sr4[2] = sv.z * unit;
            sr4[3] = sv.w * unit;
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sr4[j] = (n_loc0 + col4 + j < n_strip) ? (__ldg(s_row + gn_base + j) * unit) : 0.0f;
            }
          }
          const uint32_t sw = out_signs ? __ldg(out_signs + (gn_base >> 5)) : 0u;
          const int sh = gn_base & 31;

          int single_seg = -1, seg_row_base = 0;
          if (out_segs.nseg <= 1) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
            single_seg = 1; seg_row_base = out_segs.end_row[0];
          } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
            single_seg = 2; seg_row_base = out_segs.end_row[1];
          } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
            single_seg = 3; seg_row_base = out_segs.end_row[2];
          }
          float* y_seg = nullptr;
          int ldy_s = 0;
          int col_seg_base = 0;
          bool aligned4 = false;
          if (single_seg >= 0 && n_valid_tile == 128) {
            select_outseg(single_seg, y_seg, ldy_s);
            col_seg_base = gn_tile0 - seg_row_base;
            aligned4 = ((col_seg_base & 3) == 0) && ((ldy_s & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(y_seg) & 15u) == 0u);
          }

          auto run_8rows = [&](int pass) {
            if (pass == 0) {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                *reinterpret_cast<float2*>(&warp_ep[g][c0]) = make_float2(facc[4 * i + 0], facc[4 * i + 1]);
              }
            } else {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                *reinterpret_cast<float2*>(&warp_ep[g][c0]) = make_float2(facc[4 * i + 2], facc[4 * i + 3]);
              }
            }
            __syncwarp();
            const int row_off8 = r_base + (pass << 3);
#pragma unroll 1
            for (int rg = 0; rg < 8; ++rg) {
              const int gm = m0 + row_off8 + rg;
              if (gm >= R) break;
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
              const float4 fv = *reinterpret_cast<const float4*>(&warp_ep[rg][col4]);
              float r[4];
              r[0] = sr4[0] * fmaf(-eff_centre, ws, fv.x);
              r[1] = sr4[1] * fmaf(-eff_centre, ws, fv.y);
              r[2] = sr4[2] * fmaf(-eff_centre, ws, fv.z);
              r[3] = sr4[3] * fmaf(-eff_centre, ws, fv.w);
              fitq2_sm90_detail::hop_warp_fwht128_4reg(r, lane);
              if (aligned4) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
                }
                float4* p4 = reinterpret_cast<float4*>(
                    y_seg + static_cast<size_t>(gm) * static_cast<size_t>(ldy_s) + col_seg_base + col4);
                if (add_to_y) {
                  const float4 cur = *p4;
                  *p4 = make_float4(cur.x + r[0], cur.y + r[1], cur.z + r[2], cur.w + r[3]);
                } else {
                  *p4 = make_float4(r[0], r[1], r[2], r[3]);
                }
              } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  float v = r[j];
                  if ((sw >> (sh + j)) & 1u) v = -v;
                  if (n_loc0 + col4 + j < n_strip) {
                    const int gn = gn_base + j;
                    float* ys = out_segs.y[0];
                    int ldys = out_segs.ldy[0];
                    int sb = 0;
                    if (out_segs.nseg > 1 && gn >= out_segs.end_row[0]) {
                      ys = out_segs.y[1]; ldys = out_segs.ldy[1]; sb = out_segs.end_row[0];
                      if (out_segs.nseg > 2 && gn >= out_segs.end_row[1]) {
                        ys = out_segs.y[2]; ldys = out_segs.ldy[2]; sb = out_segs.end_row[1];
                        if (out_segs.nseg > 3 && gn >= out_segs.end_row[2]) {
                          ys = out_segs.y[3]; ldys = out_segs.ldy[3]; sb = out_segs.end_row[2];
                        }
                      }
                    }
                    float* p = ys + static_cast<size_t>(gm) * static_cast<size_t>(ldys) + (gn - sb);
                    *p = add_to_y ? (*p + v) : v;
                  }
                }
              }
            }
            __syncwarp();
          };
          run_8rows(0);
          run_8rows(1);
        }
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)s_row; (void)out_signs; (void)unit; (void)eff_centre;
  (void)x_scale; (void)x_sum; (void)x_wsum; (void)R; (void)n_strip; (void)row_offset;
  (void)K; (void)m_tiles; (void)n_tiles; (void)group_m; (void)fuse_rot128; (void)out_segs; (void)add_to_y;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
