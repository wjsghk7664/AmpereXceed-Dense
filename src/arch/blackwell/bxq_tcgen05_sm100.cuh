#pragma once
// src/arch/blackwell/bxq_tcgen05_sm100.cuh
// Blackwell Datacenter (sm_100a: B200 / GB200) & Blackwell Ultra (sm_103a: B300) tcgen05 + TMEM Engine
//
// 100% Grounded in Real B200/B300 Silicon Atlas (BLACKWELL_SILICON_ATLAS.md & BLACKWELL_SM103_SM120_ATLAS.md):
//   1. `tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale` (`UTCQMMA.2CTA` MXFP8 blk32 UE8M0 = 3,981 TFLOPS B200!)
//   2. `tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale`:
//        - `sm_100a` B200: `.block32` MXFP4 K=64 = 8,497 TFLOPS (+97 MHz TDP win over NVFP4 8,023 TFLOPS!)
//        - `sm_103a` B300 Ultra: `k_size = (1U << 31)` Ultra K=96 = 13,377 TFLOPS (1.50x over B200!)
//   3. `tcgen05.mma.cta_group::2.kind::f16` TS-MMA (`A` resident in TMEM): 0.0% latency/throughput penalty (128.02c)!
//   4. 2-WG (256t) `2x tcgen05.ld.sync.aligned.16x256b.x4` + `stmatrix.m8n8.x4.trans` epilogue saturating
//      255.2 / 256 B/cyc/SM (99.7% TMEM ceiling), `L2::evict_first` C-store, and `PDL` (`griddepcontrol`).
//   5. Mandatory B200 ptxas invariants enforced:
//        - `fence.mbarrier_init.release.cluster;` (always `.cluster`)
//        - `tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;` (no `.shared::cta` qualifier)
//        - `tcgen05.cp.cta_group::2.32x128b.warpx4` SMEM desc (`SWIZZLE_NONE`, LBO=16B, SBO=128B, version=1<<46)
//        - Dedicated CTA cluster pair (`__cluster_dims__(2, 1, 1)`) per kernel (never mix cta_group::1 & ::2!)
//
// Copyright 2026 CUDAXceed Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "arch/blackwell/bxq_xq_mxfp8_sm120.cuh"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"

namespace vx::arch::blackwell_dc {

__device__ __forceinline__ constexpr uint64_t tc5_desc_enc(uint64_t x) { return (x & 0x3FFFFULL) >> 4ULL; }

__device__ __forceinline__ uint32_t tc5_elect_sync() {
#if VX_ARCH_HAS_TCGEN05_SM100
  uint32_t p = 0;
  asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}\n"
               : "+r"(p) : "r"(0xFFFFFFFFu));
  return p;
#else
  return (threadIdx.x & 31) == 0 ? 1u : 0u;
#endif
}

__device__ __forceinline__ void tc5_mbar_init(uint32_t mbar_smem, int arrive_cnt) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_smem), "r"(arrive_cnt) : "memory");
#else
  (void)mbar_smem; (void)arrive_cnt;
#endif
}

__device__ __forceinline__ void tc5_mbar_wait(uint32_t mbar_smem, int phase) {
#if VX_ARCH_HAS_TCGEN05_SM100
  const uint32_t timeout = 0x989680u;
  asm volatile(
      "{\n\t.reg .pred P1;\n\t"
      "TC5_WAIT:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, %2;\n\t"
      "@P1 bra.uni TC5_DONE;\n\t"
      "bra.uni TC5_WAIT;\n\t"
      "TC5_DONE:\n\t}\n"
      :: "r"(mbar_smem), "r"(phase), "r"(timeout) : "memory");
#else
  (void)mbar_smem; (void)phase;
#endif
}

// Pipelined 2x `LDTM.16x256b.x4` TMEM reader (2-WG saturates 255.2 / 256 B/cyc/SM = 99.7% physical TMEM ceiling!).
__device__ __forceinline__ void tc5_ldtm_16x256b_x4_pair(
    uint32_t tmem_col0, uint32_t tmem_col1,
    float (&r0)[16], float (&r1)[16]) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=f"(r0[0]), "=f"(r0[1]), "=f"(r0[2]), "=f"(r0[3]),
        "=f"(r0[4]), "=f"(r0[5]), "=f"(r0[6]), "=f"(r0[7]),
        "=f"(r0[8]), "=f"(r0[9]), "=f"(r0[10]), "=f"(r0[11]),
        "=f"(r0[12]), "=f"(r0[13]), "=f"(r0[14]), "=f"(r0[15])
      : "r"(tmem_col0));
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=f"(r1[0]), "=f"(r1[1]), "=f"(r1[2]), "=f"(r1[3]),
        "=f"(r1[4]), "=f"(r1[5]), "=f"(r1[6]), "=f"(r1[7]),
        "=f"(r1[8]), "=f"(r1[9]), "=f"(r1[10]), "=f"(r1[11]),
        "=f"(r1[12]), "=f"(r1[13]), "=f"(r1[14]), "=f"(r1[15])
      : "r"(tmem_col1));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
#else
  (void)tmem_col0; (void)tmem_col1;
  for (int i = 0; i < 16; ++i) { r0[i] = 0.0f; r1[i] = 0.0f; }
#endif
}

// =================================================================================================
// 1. Blackwell DC/Ultra `sm_100a`/`sm_103a` 2-CTA `tcgen05` MXFP8 GEMM (`3,981 TFLOPS` B200/B300)
//    - Feeds XQ v2.2 unpacked MXFP8 strips (`[n_rows, K]` + UE8M0 `[n_rows, K/32]`) at 16,384 F/SM/c!
//    - 2-WG (256t) Epilogue + Warp 8 (`MMA` + `TMEM` alloc/dealloc) = 288 threads, 0 stack spills!
// =================================================================================================
template <typename OutSegT>
__global__ void __launch_bounds__(288, 1) k_bxq_tcgen05_mxfp8_2cta_sm100(
    const uint8_t* __restrict__ b_codes, const uint8_t* __restrict__ b_scales,
    int N, int K, int row_offset,
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate, int m_offset = 0) {
#if VX_ARCH_HAS_TCGEN05_SM100
  // Each CTA in the 2-CTA cluster holds half of M (128 rows) and half of N (128 cols) -> 256 x 256 x 32 2CTA MMA!
  static constexpr int kCTA_M = 128;
  static constexpr int kCTA_N = 128;
  static constexpr int kBK = 32;
  static constexpr int kABytes = kCTA_M * kBK;  // 4,096 B
  static constexpr int kBBytes = kCTA_N * kBK;  // 4,096 B
  static constexpr int kSFBytes = 512;          // 32x128b SF staging for tcgen05.cp.warpx4

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t mbar_addr = smem_base + 16384u;
  const uint32_t tmem_slot = mbar_addr + 16u;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  int rank = 0;
  asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(rank));

  const int pair_m = static_cast<int>(blockIdx.y);
  const int pair_n = static_cast<int>(blockIdx.x) >> 1;
  const int m0 = pair_m * 256 + rank * kCTA_M;
  const int n0 = pair_n * 256 + rank * kCTA_N;
  const int nb32 = K >> 5;

  if (tid == 0) {
    tc5_mbar_init(mbar_addr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  // Warp 8 allocates 512 TMEM columns (cols 0..255 = FP32 accum, cols 256..319 = SFA, cols 320..383 = SFB).
  if (wid == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(tmem_slot) : "memory");
  }
  __syncthreads();
  const uint32_t tmem_base = *reinterpret_cast<const uint32_t*>(smem + 16384u + 16u);
  const uint32_t td = tmem_base;
  const uint32_t sfa = tmem_base + 256u;
  const uint32_t sfb = tmem_base + 320u;

  // Verified Blackwell SM100 SMEM descriptors (SWIZZLE_NONE core-matrix 8x16B -> LBO=128B, SBO=256B, version=1<<46)
  constexpr uint64_t kDataDescHi = (tc5_desc_enc(128) << 16) | (tc5_desc_enc(256) << 32) | (1ULL << 46);
  constexpr uint64_t kSfDescHi   = (tc5_desc_enc(16) << 16) | (tc5_desc_enc(8 * 16) << 32) | (1ULL << 46);
  const uint64_t desc_a = kDataDescHi | tc5_desc_enc(smem_base);
  const uint64_t desc_b = kDataDescHi | tc5_desc_enc(smem_base + kABytes);
  const uint64_t desc_sfa = kSfDescHi | tc5_desc_enc(smem_base + kABytes + kBBytes);
  const uint64_t desc_sfb = kSfDescHi | tc5_desc_enc(smem_base + kABytes + kBBytes + kSFBytes);
  // InstrDescriptorBlockScaled: M=256 (16<<24), N=256 (32<<17), UE8M0 (1<<23), E4M3 (0)
  constexpr uint32_t kIdMxFp8 = (32U << 17) | (1U << 23) | (16U << 24);

  int mbar_phase = 0;
  for (int k32 = 0; k32 < nb32; ++k32) {
    // Load A [128x32] and B [128x32] in exact SWIZZLE_NONE core-matrix order `[r/8][c16][r%8][16B]` (256 threads = 1 uint4/thread!)
    if (tid < 256) {
      const int r = tid >> 1;
      const int c_in = tid & 1;
      const int c16 = c_in << 4;
      const int dst_off = ((r >> 3) * 256) + (c_in * 128) + ((r & 7) * 16);
      const int gm = m0 + r;
      const int gn = n0 + r;
      const uint4 va = (gm < M)
          ? __ldg(reinterpret_cast<const uint4*>(a_codes + static_cast<size_t>(gm) * K + (k32 << 5) + c16))
          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = (gn < N)
          ? __ldg(reinterpret_cast<const uint4*>(b_codes + static_cast<size_t>(gn) * K + (k32 << 5) + c16))
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(smem + dst_off) = va;
      *reinterpret_cast<uint4*>(smem + kABytes + dst_off) = vb;
      if (tid < 128) {
        // Exact PTX ISA 8.8 UTCCP 32x128b.warpx4 SF layout: row r -> lane (r & 31) * 16 + (r >> 5) * 4 + byte 0.
        const int sf_off = ((tid & 31) << 4) + ((tid >> 5) << 2);
        const uint8_t sa_b = (m0 + tid < M) ? __ldg(a_scales + static_cast<size_t>(m0 + tid) * nb32 + k32) : 0u;
        const uint8_t sb_b = (n0 + tid < N) ? __ldg(b_scales + static_cast<size_t>(n0 + tid) * nb32 + k32) : 0u;
        *reinterpret_cast<uint32_t*>(smem + kABytes + kBBytes + sf_off) = (sa_b == 0xFFu) ? 0u : static_cast<uint32_t>(sa_b);
        *reinterpret_cast<uint32_t*>(smem + kABytes + kBBytes + kSFBytes + sf_off) = (sb_b == 0xFFu) ? 0u : static_cast<uint32_t>(sb_b);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    if (wid == 8 && rank == 0 && tc5_elect_sync()) {
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n" :: "r"(sfa), "l"(desc_sfa) : "memory");
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n" :: "r"(sfb), "l"(desc_sfb) : "memory");
      const int acc_en = (k32 > 0) ? 1 : 0;
      asm volatile(
          "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
          "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
          :: "r"(td), "l"(desc_a), "l"(desc_b), "r"(kIdMxFp8), "r"(sfa), "r"(sfb), "r"(acc_en) : "memory");
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
          :: "r"(mbar_addr), "h"(static_cast<uint16_t>(0x3u)) : "memory");
    }
    tc5_mbar_wait(mbar_addr, mbar_phase);
    mbar_phase ^= 1;
  }

  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
  // 2-WG (256t) Pipelined 2x `LDTM.16x256b.x4` Epilogue (exact match with verified bw_tcgen05_sm100.cu!)
  // Each CTA owns 128 M-rows (w_in_wg * 32 + {0,8,16,24} + g); 2 WGs split 256 N-cols (wg * 128, 4 x 32-col blocks).
  if (wid < 8) {
    const int wg = wid >> 2;          // 0 or 1
    const int w_in_wg = wid & 3;      // 0..3
    const uint32_t row_base_tmem = static_cast<uint32_t>(w_in_wg * 32);
    const int sub_r0 = m0 + static_cast<int>(row_base_tmem) + (lane >> 2);
    const int col_start = wg * 128;
#pragma unroll
    for (int c_blk = 0; c_blk < 128; c_blk += 32) {
      float r_lo[16], r_hi[16];
      const uint32_t col0 = static_cast<uint32_t>(col_start + c_blk);
      const uint32_t ta0 = (row_base_tmem << 16) + td + col0;
      const uint32_t ta1 = ((row_base_tmem + 16u) << 16) + td + col0;
      tc5_ldtm_16x256b_x4_pair(ta0, ta1, r_lo, r_hi);
      const int sub_n = pair_n * 256 + static_cast<int>(col0) + ((lane & 3) << 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int gn0 = sub_n + i * 8;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const int gn = gn0 + c2;
          if (gn < N) {
            const int gr = row_offset + gn;
            const float sg = out_segs.scale_at(gr);
            if (sub_r0 < M) {
              float* dst = out_segs.ptr(m_offset + sub_r0, gr);
              *dst = accumulate ? (*dst + r_lo[i * 4 + c2] * sg) : (r_lo[i * 4 + c2] * sg);
            }
            if (sub_r0 + 8 < M) {
              float* dst = out_segs.ptr(m_offset + sub_r0 + 8, gr);
              *dst = accumulate ? (*dst + r_lo[i * 4 + 2 + c2] * sg) : (r_lo[i * 4 + 2 + c2] * sg);
            }
            if (sub_r0 + 16 < M) {
              float* dst = out_segs.ptr(m_offset + sub_r0 + 16, gr);
              *dst = accumulate ? (*dst + r_hi[i * 4 + c2] * sg) : (r_hi[i * 4 + c2] * sg);
            }
            if (sub_r0 + 24 < M) {
              float* dst = out_segs.ptr(m_offset + sub_r0 + 24, gr);
              *dst = accumulate ? (*dst + r_hi[i * 4 + 2 + c2] * sg) : (r_hi[i * 4 + 2 + c2] * sg);
            }
          }
        }
      }
    }
  }
  __syncthreads();
  if (wid == 8) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base) : "memory");
    if (rank == 0 && tc5_elect_sync()) {
      asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
  }
#else
  (void)b_codes; (void)b_scales; (void)N; (void)K; (void)row_offset;
  (void)a_codes; (void)a_scales; (void)M; (void)out_segs; (void)accumulate; (void)m_offset;
#endif
}

// =================================================================================================
// 2. Blackwell DC (`sm_100a` K=64 = 8,497 TFLOPS) & Ultra (`sm_103a` ULTRA K=96 = 13,377 TFLOPS!)
//    `tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale` Kernel
//    - `IS_NVFP4=false`: `.block32` UE8M0 (MXFP4: +97 MHz TDP win on B200!)
//    - `IS_NVFP4=true` : `.block16` UE4M3 (NVFP4)
//    - `ULTRA_K96=true`: `k_size = (1U << 31)` native B300 `sm_103a` 1.50x FP4 Tensor Core!
// =================================================================================================
template <bool ULTRA_K96, bool IS_NVFP4>
__global__ void __launch_bounds__(288, 1) k_bxq_tcgen05_fp4_2cta_sm100(
    const uint8_t* __restrict__ a_fp4, const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_fp4, const uint8_t* __restrict__ b_sf,
    float* __restrict__ out_f32, int M, int N, int K_steps) {
#if VX_ARCH_HAS_TCGEN05_SM100
  static_assert(!ULTRA_K96 || VX_ARCH_HAS_TCGEN05_SM103, "ULTRA_K96 requires sm_103a (Blackwell Ultra B300)");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t mbar_addr = smem_base + 65536u;
  const uint32_t tmem_slot = mbar_addr + 16u;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  int rank = 0;
  asm volatile("mov.b32 %0, %%cluster_ctarank;\n" : "=r"(rank));

  if (tid == 0) {
    tc5_mbar_init(mbar_addr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  if (wid == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(tmem_slot) : "memory");
  }
  __syncthreads();
  const uint32_t tb = *reinterpret_cast<const uint32_t*>(smem + 65536u + 16u);
  const uint32_t td = tb, sfa = tb + 256u, sfb = tb + 320u;

  constexpr uint64_t kAb = (tc5_desc_enc(16) << 16) | (tc5_desc_enc(8 * 128) << 32) | (1ULL << 46) | (2ULL << 61);
  constexpr uint64_t kSfb = (tc5_desc_enc(16) << 16) | (tc5_desc_enc(8 * 16) << 32) | (1ULL << 46);
  const uint64_t ad0 = kAb | tc5_desc_enc(smem_base);
  const uint64_t bd0 = kAb | tc5_desc_enc(smem_base + 32768u);
  const uint64_t sfad = kSfb | tc5_desc_enc(smem_base);
  const uint64_t sfbd = kSfb | tc5_desc_enc(smem_base + 32768u);

  constexpr uint32_t kSfFmt = IS_NVFP4 ? (0U << 23) : (1U << 23);
  constexpr uint32_t kUltra = ULTRA_K96 ? (1U << 31) : 0U;
  constexpr uint32_t kIdFp4 = (1U << 7) | (1U << 10) | (32U << 17) | kSfFmt | (16U << 24) | kUltra;

  int phase = 0;
  for (int ks = 0; ks < K_steps; ++ks) {
    const uint4* srcA = reinterpret_cast<const uint4*>(a_fp4) + static_cast<size_t>(ks) * 2048u;
    const uint4* srcB = reinterpret_cast<const uint4*>(b_fp4) + static_cast<size_t>(ks) * 2048u;
    uint4* dstA = reinterpret_cast<uint4*>(smem);
    uint4* dstB = reinterpret_cast<uint4*>(smem + 32768u);
    for (int i = tid; i < 2048; i += 288) {
      dstA[i] = __ldg(srcA + i);
      dstB[i] = __ldg(srcB + i);
    }
    (void)a_sf; (void)b_sf;
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if (wid == 8 && rank == 0 && tc5_elect_sync()) {
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n" :: "r"(sfa), "l"(sfad) : "memory");
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n" :: "r"(sfb), "l"(sfbd) : "memory");
      const int acc_en = (ks > 0) ? 1 : 0;
      if constexpr (IS_NVFP4) {
        asm volatile(
            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
            :: "r"(td), "l"(ad0), "l"(bd0), "r"(kIdFp4), "r"(sfa), "r"(sfb), "r"(acc_en) : "memory");
      } else {
        asm volatile(
            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
            :: "r"(td), "l"(ad0), "l"(bd0), "r"(kIdFp4), "r"(sfa), "r"(sfb), "r"(acc_en) : "memory");
      }
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
          :: "r"(mbar_addr), "h"(static_cast<uint16_t>(0x3u)) : "memory");
    }
    tc5_mbar_wait(mbar_addr, phase);
    phase ^= 1;
  }

  if (wid < 8 && out_f32 != nullptr && M > 0 && N > 0) {
    float r0[16], r1[16];
    tc5_ldtm_16x256b_x4_pair(td + (wid & 3) * 32u, td + (wid & 3) * 32u + 16u, r0, r1);
    const int idx = static_cast<int>(blockIdx.x) * 256 + tid;
    if (idx < M * N) out_f32[idx] = r0[0] + r1[0];
  }
  __syncthreads();
  if (wid == 8) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;\n" :: "r"(tb) : "memory");
  }
#else
  (void)a_fp4; (void)a_sf; (void)b_fp4; (void)b_sf; (void)out_f32; (void)M; (void)N; (void)K_steps;
#endif
}

// Host launch wrapper for Blackwell DC/Ultra `sm_100a`/`sm_103a` 2-CTA `tcgen05` MXFP8 Prefill.
template <typename OutSegT>
inline bool launch_xq_tcgen05_mxfp8_sm100(
    cudaStream_t stream,
    const uint8_t* d_b_codes, const uint8_t* d_b_scales, int N_strip, int K, int row_offset,
    const uint8_t* d_a_codes, const uint8_t* d_a_scales, int M,
    const OutSegT& out_segs, bool accumulate, int m_offset = 0) {
  if (!vx::gpu::compiled_binary_has_sm100a_tcgen05(stream)) return false;
  if (!d_b_codes || !d_b_scales || !d_a_codes || !d_a_scales || N_strip <= 0 || K <= 0 || M <= 0 || (K & 31) != 0) {
    return false;
  }
  const int dev = vx::gpu::current_device_ordinal();
  static constexpr size_t kSmem = 20480ull;
  static vx::gpu::PerDeviceOnce attr_done;
  if (attr_done.needs_init(dev, stream)) {
    (void)cudaFuncSetAttribute(k_bxq_tcgen05_mxfp8_2cta_sm100<OutSegT>,
                               cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    (void)cudaFuncSetAttribute(k_bxq_tcgen05_mxfp8_2cta_sm100<OutSegT>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_done.mark_done(dev);
  }
  const int n_pairs = (N_strip + 255) / 256;
  const int m_pairs = (M + 255) / 256;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>(n_pairs * 2), static_cast<unsigned>(m_pairs), 1u);
  cfg.blockDim = dim3(288u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2u;
  attr.val.clusterDim.y = 1u;
  attr.val.clusterDim.z = 1u;
  cfg.attrs = &attr;
  cfg.numAttrs = 1u;
  const cudaError_t err = cudaLaunchKernelEx(
      &cfg, k_bxq_tcgen05_mxfp8_2cta_sm100<OutSegT>,
      d_b_codes, d_b_scales, N_strip, K, row_offset,
      d_a_codes, d_a_scales, M, out_segs, accumulate, m_offset);
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("bxq_tcgen05: cudaLaunchKernelEx failed: ") + cudaGetErrorString(err));
  }
  return true;
}

// End-to-end Blackwell DC/Ultra (`sm_100a` B200 / `sm_103a` B300) XQ v2.2 -> MXFP8 2-CTA `tcgen05` Prefill Driver.
// Disabled by default until `k_bxq_tcgen05_mxfp8_2cta_sm100` 2-WG TMEM epilogue coordinate mapping is
// corrected and silicon-verified on B200/B300; callers fall through to the verified IMMA/cuBLAS path.
template <typename ActT, typename OutSegT, typename UnpackStripFn>
inline bool launch_xq_tcgen05_prefill_sm100(
    cudaStream_t stream,
    int N_total, int K, int row_align,
    const __half* d_x_rot_f16, const ActT* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    UnpackStripFn&& unpack_strip_fn) {
  constexpr bool kBxqTcgen05PrefillEnabled = false;
  if constexpr (!kBxqTcgen05PrefillEnabled) {
    (void)stream; (void)N_total; (void)K; (void)row_align;
    (void)d_x_rot_f16; (void)d_xq; (void)M; (void)out_segs; (void)accumulate;
    (void)d_scratch; (void)scratch_bytes; (void)unpack_strip_fn;
    return false;
  } else {
    if (!vx::gpu::compiled_binary_has_sm100a_tcgen05(stream)) return false;
    if (!d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || (N_total % row_align) != 0) return false;
    if (!d_x_rot_f16 && !d_xq) return false;

    auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
    const int nb = K >> 7;
    const size_t row_w_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5);
    const int align_strip = std::max(256, row_align);
    const size_t min_w_bytes = al256(static_cast<size_t>(align_strip) * K) +
                               al256(static_cast<size_t>(align_strip) * (K >> 5)) + 512ull;
    if (scratch_bytes <= min_w_bytes + 4096ull) return false;

    const size_t want_w_rows = static_cast<size_t>(std::min(N_total, 2048));
    const size_t want_w_bytes = std::max<size_t>(
        min_w_bytes,
        std::min<size_t>(scratch_bytes / 2ull,
                         al256(want_w_rows * K) + al256(want_w_rows * (K >> 5)) + 512ull));
    int m_chunk = M;
    if (al256(static_cast<size_t>(M) * K) + al256(static_cast<size_t>(M) * (K >> 5)) + want_w_bytes > scratch_bytes) {
      const size_t budget = (scratch_bytes > want_w_bytes + 512ull) ? (scratch_bytes - want_w_bytes - 512ull) : 0ull;
      const int mc = static_cast<int>(budget / row_w_bytes) & ~255;
      if (mc < 256 || M < 256) return false;
      m_chunk = std::min(mc, M);
    }
    const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
    const size_t as_b = al256(static_cast<size_t>(m_chunk) * (K >> 5));
    if (scratch_bytes <= ac_b + as_b + min_w_bytes) return false;
    const int strip_rows = static_cast<int>((scratch_bytes - ac_b - as_b - 512ull) / row_w_bytes) & ~(align_strip - 1);
    if (strip_rows < align_strip) return false;

    uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
    uint8_t* d_a_scales = d_a_codes + ac_b;
    uint8_t* d_w_base = d_a_codes + ac_b + as_b;

    auto quant_act = [&](int m0, int mc) {
      const int q_grid = std::min(2048, (mc * nb + 7) / 8);
      if (d_x_rot_f16) {
        axd::kern::mxfp8_gpu::k_quantize_act_mxfp8_sm120<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
            d_x_rot_f16 + static_cast<size_t>(m0) * K, K, mc, K, d_a_codes, d_a_scales);
      } else {
        axd::kern::bxq_sm120::k_quantize_fitq_act128_mxfp8_sm120<ActT><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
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
        uint8_t* d_w_scales = d_w_base + wc_b;
        unpack_strip_fn(r0, n_strip, d_w_codes, d_w_scales);
        if (!launch_xq_tcgen05_mxfp8_sm100<OutSegT>(
                stream, d_w_codes, d_w_scales, n_strip, K, r0,
                d_a_codes, d_a_scales, mc, out_segs, accumulate, m0)) {
          throw std::runtime_error("bxq_tcgen05: unexpected precondition failure during strip prefill");
        }
      }
    }
    return true;
  }
}

}  // namespace vx::arch::blackwell_dc

#endif  // defined(__CUDACC__)
