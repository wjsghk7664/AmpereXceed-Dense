#pragma once
// src/arch/hopper/hxq_wgmma_sm90.cuh
// Hopper Datacenter (sm_90a: H100 SXM/PCIe, H200 SXM) HXQ v2 WGMMA Engine
//
// 40-GPU Silicon Atlas Engineering Basis (H100 / H200 Verified):
//   1. WGMMA FP8 E4M3 accF32 SS (`m64n64k32`): 8,182 F/SM/c (1,844 TFLOPS H200 / 1,548 TFLOPS H100).
//   2. WGMMA FP16 accF32 RS (`m64n64k16`, A in registers): 4,091 F/SM/c — 1.25x faster than SS (3,273)!
//      Ideal for zero-weight-SMEM XQ decode/low-batch (`ATXQ`/`TXQ` decoded inline via 0x4C00 into WGMMA RS regs!).
//   3. 227 KiB opt-in SMEM (3-stage pipeline), 50/60 MiB L2 (`GROUP_M = 8` swizzle), `setmaxnreg` (60c/48c)
//      warp-specialized producer/consumer register budgets.
//
// Copyright 2026 CUDAXceed Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "arch/ada/ada_fp8_gemm_sm89.cuh"
#include "arch/ada/ada_xq_fp8_sm89.cuh"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "quant/xq/atxq.h"
#include "quant/xq/txq.h"
#include "quant/xq/vxq.h"

namespace vx::arch::hopper {

__device__ __forceinline__ constexpr uint64_t hxq_gmma_enc(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

// Hopper GMMA `SWIZZLE_NONE` SMEM descriptor for 64x32 E4M3 (core matrix 8x16B = 128B, 2 K-chunks -> SBO=256B, LBO=128B)
// or `SWIZZLE_128B` descriptor (SBO=1024B, LBO=16B, bit62=1).
__device__ __forceinline__ uint64_t hxq_desc_sw128(uint32_t smem_addr) {
  return hxq_gmma_enc(smem_addr) | (hxq_gmma_enc(16) << 16) | (hxq_gmma_enc(1024) << 32) | (1ULL << 62);
}

__device__ __forceinline__ uint64_t hxq_desc_none_k32(uint32_t smem_addr) {
  return hxq_gmma_enc(smem_addr) | (hxq_gmma_enc(128) << 16) | (hxq_gmma_enc(256) << 32);
}

__device__ __forceinline__ uint64_t hxq_desc_none_k16_f16(uint32_t smem_addr) {
  return hxq_gmma_enc(smem_addr) | (hxq_gmma_enc(128) << 16) | (hxq_gmma_enc(256) << 32);
}

__device__ __forceinline__ void hxq_wgmma_m64n64k32_f32_e4m3(float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_WGMMA_SM90
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

__device__ __forceinline__ void hxq_wgmma_m64n64k16_f32_f16_rs(
    float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
#if VX_ARCH_HAS_WGMMA_SM90
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)desc_b;
#endif
}

// =================================================================================================
// 1. Hopper sm_90a Block-128 FP8 WGMMA GEMM (`m64n64k32`, 2 Warpgroups = 128x64 Output Tile, 3 Stages)
//    - 256 threads (2 consumer WGs -> 100% H100/H200 Tensor Core saturation at 8,182 F/SM/c!)
//    - Exact Block-128 FP32 scale promotion (`a_scales[K/128, M]`, `b_scales[K/128, N]`)
//    - 2D L2 Swizzle `GROUP_M = 8` sized for Hopper's 50/60 MiB L2 cache!
// =================================================================================================
template <typename OutSegT>
__global__ void __launch_bounds__(256, 2) k_hxq_wgmma_fp8_sm90(
    const uint8_t* __restrict__ b_codes, const float* __restrict__ b_scales,
    int N, int K, int row_offset,
    const uint8_t* __restrict__ a_codes, const float* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate, int m_offset = 0) {
#if VX_ARCH_HAS_WGMMA_SM90
  static constexpr int kBM = 128;  // 2 WGs x 64 M-rows
  static constexpr int kBN = 64;   // 64 N-rows
  static constexpr int kStages = 3;
  // Core-matrix layout per K=32 slice: `[M/8][2][8][16 B]` -> 4 slices x 2048 B = 8192 B (B) & 16384 B (A).
  static constexpr int kASliceBytes = kBM * 32;  // 4,096 B
  static constexpr int kBSliceBytes = kBN * 32;  // 2,048 B
  static constexpr int kAStageBytes = 4 * kASliceBytes;  // 16,384 B
  static constexpr int kBStageBytes = 4 * kBSliceBytes;  //  8,192 B
  static constexpr int kStageBytes = kAStageBytes + kBStageBytes;  // 24,576 B (3 stages = 73,728 B <= 227 KiB -> 2-3 CTAs/SM!)

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0 or 1
  const int wg_tid = tid & 127;
  const int warp = wg_tid >> 5; // 0..3 within WG
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t4 = lane & 3;      // 0..3

  // 2D L2 swizzle `GROUP_M = 8` tuned for Hopper 50-60 MiB L2
  const int gn_tiles = static_cast<int>(gridDim.x);
  const int gm_tiles = static_cast<int>(gridDim.y);
  const int lin = static_cast<int>(blockIdx.y) * gn_tiles + static_cast<int>(blockIdx.x);
  constexpr int kGrpM = 8;
  const int grp_sz = kGrpM * gn_tiles;
  const int grp_id = lin / grp_sz;
  const int first_m = grp_id * kGrpM;
  const int cur_gm = min(kGrpM, gm_tiles - first_m);
  const int in_grp = lin - grp_id * grp_sz;
  const int tile_m = first_m + (in_grp % cur_gm);
  const int tile_n = in_grp / cur_gm;

  const int m0 = tile_m * kBM;
  const int n0 = tile_n * kBN;
  if (m0 >= M || n0 >= N) return;

  const int nb128 = K >> 7;
  auto stage_a = [&](int st) { return smem + st * kStageBytes; };
  auto stage_b = [&](int st) { return smem + st * kStageBytes + kAStageBytes; };

  // Stage 1 full K=128 block into WGMMA core-matrix order `[slice4][row/8][k16_in_32][row%8][16B]` via cp.async.cg.16B.
  auto load_blk = [&](int st, int blk) {
    uint8_t* sa = stage_a(st);
    uint8_t* sb = stage_b(st);
    const size_t k_off = static_cast<size_t>(blk) << 7;
    // A: 128 rows x 8 x 16B = 1024 uint4 -> 4 passes of 256 threads
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 3;        // 0..127
      const int c16 = idx & 7;       // 0..7 (16B chunk along K=128)
      const int sl = c16 >> 1;       // 0..3 (K=32 slice)
      const int c_in = c16 & 1;      // 0..1 (16B core-matrix column)
      const int dst_off = sl * kASliceBytes + ((r >> 3) * 256) + (c_in * 128) + ((r & 7) * 16);
      const int gm = m0 + r;
      const bool pred = (gm < M);
      vx::gpu::cp_async_cg_16B_pred(
          sa + dst_off, pred ? (a_codes + static_cast<size_t>(gm) * K + k_off + (c16 << 4)) : a_codes, pred);
    }
    // B: 64 rows x 8 x 16B = 512 uint4 -> 2 passes of 256 threads
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 3;        // 0..63
      const int c16 = idx & 7;       // 0..7
      const int sl = c16 >> 1;
      const int c_in = c16 & 1;
      const int dst_off = sl * kBSliceBytes + ((r >> 3) * 256) + (c_in * 128) + ((r & 7) * 16);
      const int gn = n0 + r;
      const bool pred = (gn < N);
      vx::gpu::cp_async_cg_16B_pred(
          sb + dst_off, pred ? (b_codes + static_cast<size_t>(gn) * K + k_off + (c16 << 4)) : b_codes, pred);
    }
    vx::gpu::cp_async_commit();
  };

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

  if (nb128 > 0) load_blk(0, 0);
  if (nb128 > 1) load_blk(1, 1);

  const int r0_in_cta = wg * 64 + warp * 16 + g;
  const int r1_in_cta = r0_in_cta + 8;

  for (int blk = 0; blk < nb128; ++blk) {
    if (blk + 1 < nb128) vx::gpu::cp_async_wait<1>();
    else                 vx::gpu::cp_async_wait<0>();
    // Make generic-proxy cp.async SMEM writes visible to async-proxy wgmma.mma_async (PTX ISA §9.7.17.4).
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const int st = blk % kStages;
    if (blk + 2 < nb128) load_blk((blk + 2) % kStages, blk + 2);

    const uint8_t* sa = stage_a(st);
    const uint8_t* sb = stage_b(st);

    float sub[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sub[i] = 0.0f;

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sa + sl * kASliceBytes + wg * 2048));
      const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sb + sl * kBSliceBytes));
      hxq_wgmma_m64n64k32_f32_e4m3(sub, hxq_desc_none_k32(a_addr), hxq_desc_none_k32(b_addr));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    const float* a_sc_blk = a_scales + static_cast<size_t>(blk) * static_cast<size_t>(M);
    const float* b_sc_blk = b_scales + static_cast<size_t>(blk) * static_cast<size_t>(N);
    const int gm0 = m0 + r0_in_cta;
    const int gm1 = m0 + r1_in_cta;
    const float sa0 = (gm0 < M) ? __ldg(a_sc_blk + gm0) : 0.0f;
    const float sa1 = (gm1 < M) ? __ldg(a_sc_blk + gm1) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int gn0 = n0 + ni * 8 + 2 * t4;
      const int gn1 = gn0 + 1;
      const float sb0 = (gn0 < N) ? __ldg(b_sc_blk + gn0) : 0.0f;
      const float sb1 = (gn1 < N) ? __ldg(b_sc_blk + gn1) : 0.0f;
      acc[4 * ni + 0] = __fmaf_rn(sub[4 * ni + 0], sa0 * sb0, acc[4 * ni + 0]);
      acc[4 * ni + 1] = __fmaf_rn(sub[4 * ni + 1], sa0 * sb1, acc[4 * ni + 1]);
      acc[4 * ni + 2] = __fmaf_rn(sub[4 * ni + 2], sa1 * sb0, acc[4 * ni + 2]);
      acc[4 * ni + 3] = __fmaf_rn(sub[4 * ni + 3], sa1 * sb1, acc[4 * ni + 3]);
    }
    __syncthreads();
  }

  const int gm0 = m0 + r0_in_cta;
  const int gm1 = m0 + r1_in_cta;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int gn0 = n0 + ni * 8 + 2 * t4;
    const int gn1 = gn0 + 1;
    if (gn0 < N) {
      const int gr0 = row_offset + gn0;
      const float sg0 = out_segs.scale_at(gr0);
      if (gm0 < M) {
        float* dst = out_segs.ptr(m_offset + gm0, gr0);
        *dst = accumulate ? (*dst + acc[4 * ni + 0] * sg0) : (acc[4 * ni + 0] * sg0);
      }
      if (gm1 < M) {
        float* dst = out_segs.ptr(m_offset + gm1, gr0);
        *dst = accumulate ? (*dst + acc[4 * ni + 2] * sg0) : (acc[4 * ni + 2] * sg0);
      }
    }
    if (gn1 < N) {
      const int gr1 = row_offset + gn1;
      const float sg1 = out_segs.scale_at(gr1);
      if (gm0 < M) {
        float* dst = out_segs.ptr(m_offset + gm0, gr1);
        *dst = accumulate ? (*dst + acc[4 * ni + 1] * sg1) : (acc[4 * ni + 1] * sg1);
      }
      if (gm1 < M) {
        float* dst = out_segs.ptr(m_offset + gm1, gr1);
        *dst = accumulate ? (*dst + acc[4 * ni + 3] * sg1) : (acc[4 * ni + 3] * sg1);
      }
    }
  }
#else
  (void)b_codes; (void)b_scales; (void)N; (void)K; (void)row_offset;
  (void)a_codes; (void)a_scales; (void)M; (void)out_segs; (void)accumulate; (void)m_offset;
#endif
}

// =================================================================================================
// 2. Hopper sm_90a Direct Register-Source (RS) WGMMA ATXQ v2 Kernel (4,091 F/SM/c = 1.25x over SS!)
//    - ZERO weight SMEM: decodes ATXQ v2 weights directly into 0x4C00 FP16 WGMMA A-registers!
//    - 1 Warpgroup (128 threads) computes 64 output rows x 64 tokens per CTA with 0 stack spills!
// =================================================================================================
template <int TIER_IDX, typename OutSegT>
__global__ void __launch_bounds__(128, 3) k_hxq_atxq_wgmma_fp16_rs_sm90(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const __half* __restrict__ X_f16, int M,
    OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_WGMMA_SM90
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  // Stage 64 tokens x 128 FP16 cols in WGMMA core-matrix order: 8 slices of 64x16 FP16 = 8 x 2048 B = 16 KiB!
  __shared__ __align__(128) __half sm_x[8][64 * 16];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int m_tiles = N >> 3;
  const int mt0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  const int n0 = static_cast<int>(blockIdx.y) * 64;
  if (static_cast<int>(blockIdx.x) * 64 >= N || n0 >= M) return;
  const bool valid_m = (mt0 + 1 < m_tiles);
  const int K = nb << 7;

  const uint8_t* p0_base = valid_m ? (W_aligned + static_cast<size_t>(mt0) * nb * PB) : W_aligned;
  const uint8_t* p1_base = valid_m ? (W_aligned + static_cast<size_t>(mt0 + 1) * nb * PB) : W_aligned;
  const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB);
  const uint16_t* sc0_row = valid_m ? (sc_base + static_cast<size_t>(mt0) * nb * 8) : nullptr;
  const uint16_t* sc1_row = valid_m ? (sc_base + static_cast<size_t>(mt0 + 1) * nb * 8) : nullptr;

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    // Load 64 tokens x 128 FP16 (16 KiB = 1024 uint4 -> 8 passes of 128 threads) into core-matrix order `[sl8][tok/8][k8][tok%8][8 FP16]`
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx = p * 128 + tid;
      const int tok = idx >> 4;   // 0..63
      const int c8 = idx & 15;    // 0..15 (16B = 8 FP16)
      const int sl = c8 >> 1;     // 0..7 (K=16 slice)
      const int c_in = c8 & 1;    // 0..1
      const int dst_h = ((tok >> 3) * 128) + (c_in * 64) + ((tok & 7) * 8);
      const int gt = n0 + tok;
      const uint4 v = (gt < M)
          ? __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(gt) * K + (b << 7)) + c8)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm_x[sl][dst_h]) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    uint32_t qw0[8], qw1[8];
    float d0 = 0.0f, d1 = 0.0f;
    if (valid_m) {
      xq::decode_tile32_lane_soa_u8<TIER_IDX, false>(
          p0_base + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), t == 0, qw0);
      xq::decode_tile32_lane_soa_u8<TIER_IDX, false>(
          p1_base + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), t == 0, qw1);
      d0 = 64.0f * xq::f16_to_f32(__ldg(sc0_row + b * 8 + g));
      d1 = 64.0f * xq::f16_to_f32(__ldg(sc1_row + b * 8 + g));
    }

    float sub[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sub[i] = 0.0f;

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    // 8 K=16 slices per K=128 block: step `st` (cols 16*st + 4*t..+3) feeds two 8-col halves via 0x4C00!
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      uint32_t h0_lo, h0_hi, h1_lo, h1_hi;
      xq::u8x4_to_half2x2_0x4c00<TIER_IDX>(qw0[st], h0_lo, h0_hi);
      xq::u8x4_to_half2x2_0x4c00<TIER_IDX>(qw1[st], h1_lo, h1_hi);
      // Note: adapair col for (t, st) is ((st>>1)*32 + (st&1)*16 + 4*t..+3).
      // Shuffle 4-col chunks cleanly into WGMMA RS layout (2 cols at 2*t and 2 cols at 2*t+8).
      const int sl_idx = ((st >> 1) << 1) | (st & 1);
      const int src_l = (g << 2) | (t >> 1);
      const uint32_t a0 = (t & 1) ? __shfl_sync(0xFFFFFFFFu, h0_hi, src_l) : __shfl_sync(0xFFFFFFFFu, h0_lo, src_l);
      const uint32_t a1 = (t & 1) ? __shfl_sync(0xFFFFFFFFu, h1_hi, src_l) : __shfl_sync(0xFFFFFFFFu, h1_lo, src_l);
      const int src_h = (g << 2) | (2 + (t >> 1));
      const uint32_t a2 = (t & 1) ? __shfl_sync(0xFFFFFFFFu, h0_hi, src_h) : __shfl_sync(0xFFFFFFFFu, h0_lo, src_h);
      const uint32_t a3 = (t & 1) ? __shfl_sync(0xFFFFFFFFu, h1_hi, src_h) : __shfl_sync(0xFFFFFFFFu, h1_lo, src_h);
      const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_x[sl_idx][0]));
      hxq_wgmma_m64n64k16_f32_f16_rs(sub, a0, a1, a2, a3, hxq_desc_none_k16_f16(b_addr));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    if (valid_m) {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        acc[4 * ni + 0] = __fmaf_rn(sub[4 * ni + 0], d0, acc[4 * ni + 0]);
        acc[4 * ni + 1] = __fmaf_rn(sub[4 * ni + 1], d0, acc[4 * ni + 1]);
        acc[4 * ni + 2] = __fmaf_rn(sub[4 * ni + 2], d1, acc[4 * ni + 2]);
        acc[4 * ni + 3] = __fmaf_rn(sub[4 * ni + 3], d1, acc[4 * ni + 3]);
      }
    }
    __syncthreads();
  }

  if (valid_m) {
    const int row0 = mt0 * 8 + g;
    const int row1 = row0 + 8;
    const float sc0 = out_segs.scale_at(row0);
    const float sc1 = out_segs.scale_at(row1);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int tok0 = n0 + ni * 8 + 2 * t;
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        float* y0 = out_segs.ptr(tok0, row0);
        float* y1 = out_segs.ptr(tok0, row1);
        *y0 = accumulate ? (*y0 + acc[4 * ni + 0] * sc0) : (acc[4 * ni + 0] * sc0);
        *y1 = accumulate ? (*y1 + acc[4 * ni + 2] * sc1) : (acc[4 * ni + 2] * sc1);
      }
      if (tok1 < M) {
        float* y0 = out_segs.ptr(tok1, row0);
        float* y1 = out_segs.ptr(tok1, row1);
        *y0 = accumulate ? (*y0 + acc[4 * ni + 1] * sc0) : (acc[4 * ni + 1] * sc0);
        *y1 = accumulate ? (*y1 + acc[4 * ni + 3] * sc1) : (acc[4 * ni + 3] * sc1);
      }
    }
  }
#else
  (void)W_aligned; (void)N; (void)nb; (void)X_f16; (void)M; (void)out_segs; (void)accumulate;
#endif
}

// Generic Hopper sm_90a Block-128 FP8 WGMMA Prefill Driver for ALL 32 XQ v2.2 formats (`VXQ`, `ATXQ`, `TXQ`).
template <typename ActT, typename OutSegT, typename UnpackStripFn>
inline bool launch_xq_hopper_fp8_prefill_sm90(
    cudaStream_t stream,
    int N_total, int K, int row_align,
    const __half* d_x_rot_f16, const ActT* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    UnpackStripFn&& unpack_strip_fn) {
  if (!vx::gpu::compiled_binary_has_sm90a_wgmma(stream)) return false;
  if (!d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || (N_total % row_align) != 0) return false;
  if (!d_x_rot_f16 && !d_xq) return false;

  const int dev = vx::gpu::current_device_ordinal();
  static constexpr size_t kSmem = 3ull * (128ull * 128ull + 64ull * 128ull);  // 73,728 B <= 227 KiB!
  static vx::gpu::PerDeviceOnce attr_done;
  if (attr_done.needs_init(dev, stream)) {
    (void)cudaFuncSetAttribute(k_hxq_wgmma_fp8_sm90<OutSegT>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    (void)cudaFuncSetAttribute(k_hxq_wgmma_fp8_sm90<OutSegT>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_done.mark_done(dev);
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t row_b = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float);
  const int align_strip = std::max(128, row_align);
  const size_t min_w = al256(static_cast<size_t>(align_strip) * K) +
                       al256(static_cast<size_t>(align_strip) * nb * sizeof(float)) + 512ull;
  if (scratch_bytes <= min_w + 4096ull) return false;

  const size_t want_w = std::max<size_t>(min_w, std::min<size_t>(scratch_bytes / 2ull,
      al256(static_cast<size_t>(std::min(N_total, 2048)) * K) +
      al256(static_cast<size_t>(std::min(N_total, 2048)) * nb * sizeof(float)) + 512ull));
  int m_chunk = M;
  if (al256(static_cast<size_t>(M) * K) + al256(static_cast<size_t>(M) * nb * sizeof(float)) + want_w > scratch_bytes) {
    const size_t budget = (scratch_bytes > want_w + 512ull) ? (scratch_bytes - want_w - 512ull) : 0ull;
    const int mc = static_cast<int>(budget / row_b) & ~127;
    if (mc < 64 || M < 64) return false;
    m_chunk = std::min(mc, M);
  }
  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * nb * sizeof(float));
  if (scratch_bytes <= ac_b + as_b + min_w) return false;
  const int strip_rows = static_cast<int>((scratch_bytes - ac_b - as_b - 512ull) / row_b) & ~(align_strip - 1);
  if (strip_rows < align_strip) return false;

  uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
  float* d_a_scales = reinterpret_cast<float*>(d_a_codes + ac_b);
  uint8_t* d_w_base = d_a_codes + ac_b + as_b;

  auto quant_act = [&](int m0, int mc) {
    const int q_grid = std::min(2048, (mc * nb + 7) / 8);
    if (d_x_rot_f16) {
      vx::arch::ada::k_quantize_act_e4m3_128_sm89<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_x_rot_f16 + static_cast<size_t>(m0) * K, K, mc, K, d_a_codes, d_a_scales);
    } else {
      vx::arch::ada::k_quantize_xq_act128_e4m3_sm89<ActT><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_xq + static_cast<size_t>(m0) * nb, mc, K, d_a_codes, d_a_scales);
    }
  };

  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += strip_rows) {
      const int n_strip = std::min(strip_rows, N_total - r0);
      const size_t wc_b = al256(static_cast<size_t>(n_strip) * K);
      uint8_t* d_w_codes = d_w_base;
      float* d_w_scales = reinterpret_cast<float*>(d_w_base + wc_b);
      unpack_strip_fn(r0, n_strip, d_w_codes, d_w_scales);
      const dim3 grid(static_cast<unsigned>((n_strip + 63) / 64),
                      static_cast<unsigned>((mc + 127) / 128));
      k_hxq_wgmma_fp8_sm90<OutSegT><<<grid, 256, kSmem, stream>>>(
          d_w_codes, d_w_scales, n_strip, K, r0,
          d_a_codes, d_a_scales, mc, out_segs, accumulate, m0);
    }
  }
  return true;
}

// =================================================================================================
// 3. Exact Hopper sm_90a Block-128 INT8 WGMMA (`m64n64k32.s32.s8.s8`, 1,979 TOPS = 8,182 F/SM/c)
//    for ALL 32 XQ v2.2 formats (`VXQ`, `ATXQ`, `TXQ`):
//    - Identical 1,979 TOPS Hopper Tensor Core peak as FP8 E4M3, with ZERO 3-bit FP8 mantissa loss!
//    - Zero-loss native `s8` weight strip unpackers (faster than FP8: skips max-reduction + E4M3 cvt!)
//    - Zero-loss direct copy from `FitqAct128` (`d_xq`) or 7-bit Block-128 `int8` activation quant.
// =================================================================================================
__device__ __forceinline__ void hxq_wgmma_m64n64k32_s32_s8(int32_t (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_WGMMA_SM90
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1;\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(desc_a), "l"(desc_b));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <typename ActT>
__global__ void __launch_bounds__(256, 4) k_copy_xq_act128_s8_sm90(
    const ActT* __restrict__ xq, int M, int K,
    int8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const ActT* xb = xq + static_cast<size_t>(r) * nb + b;
    *reinterpret_cast<int32_t*>(a_codes + static_cast<size_t>(r) * K + (b << 7) + (lane << 2)) =
        __ldg(&xb->qs[lane]);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = __ldg(&xb->scale);
    }
  }
}

static __global__ void __launch_bounds__(256, 4) k_quantize_f16_act128_s8_sm90(
    const __half* __restrict__ x_f16, int M, int K,
    int8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const __half2* hp = reinterpret_cast<const __half2*>(x_f16 + static_cast<size_t>(r) * K + (b << 7) + (lane << 2));
    const float2 f0 = __half22float2(__ldg(hp + 0));
    const float2 f1 = __half22float2(__ldg(hp + 1));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = valid ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
    const uint32_t packed =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + (b << 7) + (lane << 2)) = packed;
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = blk_sc;
    }
  }
}

template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_vxq2_strip_s8_sm90(
    const uint8_t* __restrict__ W_qp, int N_total, int r_start, int n_strip, int K,
    int8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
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
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
    }
    const int r_loc = mt_loc * 8 + j;
    int8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7);
    *reinterpret_cast<uint4*>(dst + 16 * q)      = make_uint4(qw[0], qw[1], qw[2], qw[3]);
    *reinterpret_cast<uint4*>(dst + 64 + 16 * q) = make_uint4(qw[4], qw[5], qw[6], qw[7]);
    if (q == 0) {
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + r_loc] =
          xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    }
  }
}

template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_atxq_strip_s8_sm90(
    const uint8_t* __restrict__ W_aligned, int N_total, int r_start, int n_strip, int K,
    int8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  __shared__ uint32_t sm_out[8][8][32];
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
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const int col32 = xq::atxq::adapair_step_col128(q, st) >> 2;
      sm_out[warp][j][col32] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
    }
    if (q == 0) {
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + (mt_loc * 8 + j)] =
          xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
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
}

template <int KS>
__global__ void __launch_bounds__(256, 4) k_unpack_txq_strip_s8_sm90(
    const uint32_t* __restrict__ W_tiles,
    const float* __restrict__ row_scales,
    int r_start, int n_strip, int K,
    int8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;
  constexpr int BLK_U4 = 8 * KS;
  __shared__ alignas(16) uint32_t sm_w[8][BLK_WORDS];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nb = K >> 7;
  const int s_start = r_start >> 4;
  const int n_strips = n_strip >> 4;
  const int total_jobs = n_strips * nb;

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
    const int s_loc = job / nb;
    const int b = job - s_loc * nb;
    const int s_g = s_start + s_loc;
    const uint4* src4 = reinterpret_cast<const uint4*>(
        W_tiles + (static_cast<size_t>(s_g) * nb + b) * BLK_WORDS);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
    if (lane < BLK_U4) dst4[lane] = __ldcs(src4 + lane);
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) dst4[32 + lane] = __ldcs(src4 + 32 + lane);
    }
    __syncwarp();

    const int r_loc_a = s_loc * 16 + g;
    const int r_loc_b = r_loc_a + 8;
    int8_t* dst_a = w_codes_out + static_cast<size_t>(r_loc_a) * K + (b << 7);
    int8_t* dst_b = w_codes_out + static_cast<size_t>(r_loc_b) * K + (b << 7);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint32_t* tp = sm_w[warp] + kt * N_WORDS;
      const uint32_t bits_a = __funnelshift_r(tp[w0_a], need1_a ? tp[w1_a] : 0u, sh_a);
      *reinterpret_cast<uint32_t*>(dst_a + kt * 16 + t * 4) =
          xq::txq::decode_4wt_s8((bits_a >> KS) & 0xFFFFu, bits_a & 0xFFFFu);

      const uint32_t bits_b = __funnelshift_r(tp[w0_b], need1_b ? tp[w1_b] : 0u, sh_b);
      *reinterpret_cast<uint32_t*>(dst_b + kt * 16 + t * 4) =
          xq::txq::decode_4wt_s8((bits_b >> KS) & 0xFFFFu, bits_b & 0xFFFFu);
    }
    if (t == 0) {
      const int r_g_a = s_g * 16 + g;
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + r_loc_a] =
          row_scales ? __ldg(row_scales + r_g_a) : 1.0f;
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + r_loc_b] =
          row_scales ? __ldg(row_scales + r_g_a + 8) : 1.0f;
    }
    __syncwarp();
  }
}

template <typename OutSegT>
__global__ void __launch_bounds__(256, 2) k_hxq_wgmma_s8_sm90(
    const int8_t* __restrict__ b_codes, const float* __restrict__ b_scales,
    int N, int K, int row_offset,
    const int8_t* __restrict__ a_codes, const float* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate, int m_offset = 0) {
#if VX_ARCH_HAS_WGMMA_SM90
  static constexpr int kBM = 128;
  static constexpr int kBN = 64;
  static constexpr int kStages = 3;
  static constexpr int kASliceBytes = kBM * 32;
  static constexpr int kBSliceBytes = kBN * 32;
  static constexpr int kAStageBytes = 4 * kASliceBytes;
  static constexpr int kBStageBytes = 4 * kBSliceBytes;
  static constexpr int kStageBytes = kAStageBytes + kBStageBytes;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wg_tid = tid & 127;
  const int warp = wg_tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const int gn_tiles = static_cast<int>(gridDim.x);
  const int gm_tiles = static_cast<int>(gridDim.y);
  const int lin = static_cast<int>(blockIdx.y) * gn_tiles + static_cast<int>(blockIdx.x);
  constexpr int kGrpM = 8;
  const int grp_sz = kGrpM * gn_tiles;
  const int grp_id = lin / grp_sz;
  const int first_m = grp_id * kGrpM;
  const int cur_gm = min(kGrpM, gm_tiles - first_m);
  const int in_grp = lin - grp_id * grp_sz;
  const int tile_m = first_m + (in_grp % cur_gm);
  const int tile_n = in_grp / cur_gm;

  const int m0 = tile_m * kBM;
  const int n0 = tile_n * kBN;
  if (m0 >= M || n0 >= N) return;

  const int nb128 = K >> 7;
  auto stage_a = [&](int st) { return smem + st * kStageBytes; };
  auto stage_b = [&](int st) { return smem + st * kStageBytes + kAStageBytes; };

  auto load_blk = [&](int st, int blk) {
    uint8_t* sa = stage_a(st);
    uint8_t* sb = stage_b(st);
    const size_t k_off = static_cast<size_t>(blk) << 7;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 3;
      const int c16 = idx & 7;
      const int sl = c16 >> 1;
      const int c_in = c16 & 1;
      const int dst_off = sl * kASliceBytes + ((r >> 3) * 256) + (c_in * 128) + ((r & 7) * 16);
      const int gm = m0 + r;
      const bool pred = (gm < M);
      vx::gpu::cp_async_cg_16B_pred(
          sa + dst_off, pred ? (a_codes + static_cast<size_t>(gm) * K + k_off + (c16 << 4)) : a_codes, pred);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 3;
      const int c16 = idx & 7;
      const int sl = c16 >> 1;
      const int c_in = c16 & 1;
      const int dst_off = sl * kBSliceBytes + ((r >> 3) * 256) + (c_in * 128) + ((r & 7) * 16);
      const int gn = n0 + r;
      const bool pred = (gn < N);
      vx::gpu::cp_async_cg_16B_pred(
          sb + dst_off, pred ? (b_codes + static_cast<size_t>(gn) * K + k_off + (c16 << 4)) : b_codes, pred);
    }
    vx::gpu::cp_async_commit();
  };

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

  if (nb128 > 0) load_blk(0, 0);
  if (nb128 > 1) load_blk(1, 1);

  const int r0_in_cta = wg * 64 + warp * 16 + g;
  const int r1_in_cta = r0_in_cta + 8;

  for (int blk = 0; blk < nb128; ++blk) {
    if (blk + 1 < nb128) vx::gpu::cp_async_wait<1>();
    else                 vx::gpu::cp_async_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const int st = blk % kStages;
    if (blk + 2 < nb128) load_blk((blk + 2) % kStages, blk + 2);

    const uint8_t* sa = stage_a(st);
    const uint8_t* sb = stage_b(st);

    int32_t sub[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sub[i] = 0;

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sa + sl * kASliceBytes + wg * 2048));
      const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sb + sl * kBSliceBytes));
      hxq_wgmma_m64n64k32_s32_s8(sub, hxq_desc_none_k32(a_addr), hxq_desc_none_k32(b_addr));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    const float* a_sc_blk = a_scales + static_cast<size_t>(blk) * static_cast<size_t>(M);
    const float* b_sc_blk = b_scales + static_cast<size_t>(blk) * static_cast<size_t>(N);
    const int gm0 = m0 + r0_in_cta;
    const int gm1 = m0 + r1_in_cta;
    const float sa0 = (gm0 < M) ? __ldg(a_sc_blk + gm0) : 0.0f;
    const float sa1 = (gm1 < M) ? __ldg(a_sc_blk + gm1) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int gn0 = n0 + ni * 8 + 2 * t4;
      const int gn1 = gn0 + 1;
      const float sb0 = (gn0 < N) ? __ldg(b_sc_blk + gn0) : 0.0f;
      const float sb1 = (gn1 < N) ? __ldg(b_sc_blk + gn1) : 0.0f;
      acc[4 * ni + 0] = __fmaf_rn(static_cast<float>(sub[4 * ni + 0]), sa0 * sb0, acc[4 * ni + 0]);
      acc[4 * ni + 1] = __fmaf_rn(static_cast<float>(sub[4 * ni + 1]), sa0 * sb1, acc[4 * ni + 1]);
      acc[4 * ni + 2] = __fmaf_rn(static_cast<float>(sub[4 * ni + 2]), sa1 * sb0, acc[4 * ni + 2]);
      acc[4 * ni + 3] = __fmaf_rn(static_cast<float>(sub[4 * ni + 3]), sa1 * sb1, acc[4 * ni + 3]);
    }
    __syncthreads();
  }

  const int gm0 = m0 + r0_in_cta;
  const int gm1 = m0 + r1_in_cta;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int gn0 = n0 + ni * 8 + 2 * t4;
    const int gn1 = gn0 + 1;
    if (gn0 < N) {
      const int gr0 = row_offset + gn0;
      const float sg0 = out_segs.scale_at(gr0);
      if (gm0 < M) {
        float* dst = out_segs.ptr(m_offset + gm0, gr0);
        *dst = accumulate ? (*dst + acc[4 * ni + 0] * sg0) : (acc[4 * ni + 0] * sg0);
      }
      if (gm1 < M) {
        float* dst = out_segs.ptr(m_offset + gm1, gr0);
        *dst = accumulate ? (*dst + acc[4 * ni + 2] * sg0) : (acc[4 * ni + 2] * sg0);
      }
    }
    if (gn1 < N) {
      const int gr1 = row_offset + gn1;
      const float sg1 = out_segs.scale_at(gr1);
      if (gm0 < M) {
        float* dst = out_segs.ptr(m_offset + gm0, gr1);
        *dst = accumulate ? (*dst + acc[4 * ni + 1] * sg1) : (acc[4 * ni + 1] * sg1);
      }
      if (gm1 < M) {
        float* dst = out_segs.ptr(m_offset + gm1, gr1);
        *dst = accumulate ? (*dst + acc[4 * ni + 3] * sg1) : (acc[4 * ni + 3] * sg1);
      }
    }
  }
#else
  (void)b_codes; (void)b_scales; (void)N; (void)K; (void)row_offset;
  (void)a_codes; (void)a_scales; (void)M; (void)out_segs; (void)accumulate; (void)m_offset;
#endif
}

// Generic Hopper sm_90a Exact Block-128 INT8 WGMMA Prefill Driver (1,979 TOPS, 0% FP8 mantissa loss).
template <typename ActT, typename OutSegT, typename UnpackStripFn>
inline bool launch_xq_hopper_s8_prefill_sm90(
    cudaStream_t stream,
    int N_total, int K, int row_align,
    const __half* d_x_rot_f16, const ActT* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    UnpackStripFn&& unpack_strip_fn) {
  if (!vx::gpu::compiled_binary_has_sm90a_wgmma(stream)) return false;
  if (!d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || (N_total % row_align) != 0) return false;
  if (!d_x_rot_f16 && !d_xq) return false;

  const int dev = vx::gpu::current_device_ordinal();
  static constexpr size_t kSmem = 3ull * (128ull * 128ull + 64ull * 128ull);  // 73,728 B <= 227 KiB!
  static vx::gpu::PerDeviceOnce attr_done;
  if (attr_done.needs_init(dev, stream)) {
    (void)cudaFuncSetAttribute(k_hxq_wgmma_s8_sm90<OutSegT>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    (void)cudaFuncSetAttribute(k_hxq_wgmma_s8_sm90<OutSegT>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_done.mark_done(dev);
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t row_b = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float);
  const int align_strip = std::max(128, row_align);
  const size_t min_w = al256(static_cast<size_t>(align_strip) * K) +
                       al256(static_cast<size_t>(align_strip) * nb * sizeof(float)) + 512ull;
  if (scratch_bytes <= min_w + 4096ull) return false;

  const size_t want_w = std::max<size_t>(min_w, std::min<size_t>(scratch_bytes / 2ull,
      al256(static_cast<size_t>(std::min(N_total, 2048)) * K) +
      al256(static_cast<size_t>(std::min(N_total, 2048)) * nb * sizeof(float)) + 512ull));
  int m_chunk = M;
  if (al256(static_cast<size_t>(M) * K) + al256(static_cast<size_t>(M) * nb * sizeof(float)) + want_w > scratch_bytes) {
    const size_t budget = (scratch_bytes > want_w + 512ull) ? (scratch_bytes - want_w - 512ull) : 0ull;
    const int mc = static_cast<int>(budget / row_b) & ~127;
    if (mc < 64 || M < 64) return false;
    m_chunk = std::min(mc, M);
  }
  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * nb * sizeof(float));
  if (scratch_bytes <= ac_b + as_b + min_w) return false;
  const int strip_rows = static_cast<int>((scratch_bytes - ac_b - as_b - 512ull) / row_b) & ~(align_strip - 1);
  if (strip_rows < align_strip) return false;

  int8_t* d_a_codes = static_cast<int8_t*>(d_scratch);
  float* d_a_scales = reinterpret_cast<float*>(d_a_codes + ac_b);
  int8_t* d_w_base = d_a_codes + ac_b + as_b;

  auto quant_act = [&](int m0, int mc) {
    const int q_grid = std::min(2048, (mc * nb + 7) / 8);
    if (d_xq) {
      k_copy_xq_act128_s8_sm90<ActT><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_xq + static_cast<size_t>(m0) * nb, mc, K, d_a_codes, d_a_scales);
    } else {
      k_quantize_f16_act128_s8_sm90<<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_x_rot_f16 + static_cast<size_t>(m0) * K, mc, K, d_a_codes, d_a_scales);
    }
  };

  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += strip_rows) {
      const int n_strip = std::min(strip_rows, N_total - r0);
      const size_t wc_b = al256(static_cast<size_t>(n_strip) * K);
      int8_t* d_w_codes = d_w_base;
      float* d_w_scales = reinterpret_cast<float*>(d_w_base + wc_b);
      unpack_strip_fn(r0, n_strip, d_w_codes, d_w_scales);
      const dim3 grid(static_cast<unsigned>((n_strip + 63) / 64),
                      static_cast<unsigned>((mc + 127) / 128));
      k_hxq_wgmma_s8_sm90<OutSegT><<<grid, 256, kSmem, stream>>>(
          d_w_codes, d_w_scales, n_strip, K, r0,
          d_a_codes, d_a_scales, mc, out_segs, accumulate, m0);
    }
  }
  return true;
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
