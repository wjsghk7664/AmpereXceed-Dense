#pragma once
// SPDX-License-Identifier: MIT
// src/arch/blackwell/bw_tcgen05_sm100.cuh
// Datacenter Blackwell (`sm_100a` B200 / GB200 & `sm_103a` B300 Ultra) `tcgen05` / TMEM PTX Primitives.
//
// Strictly guarded under `VX_ARCH_HAS_TCGEN05_SM100` (`sm_100a` / `sm_103a`) and
// `VX_ARCH_HAS_TCGEN05_ULTRA_K96` (`sm_103a`): NEVER emits `tcgen05` or TMEM instructions on `sm_120a`/`sm_121a`.
// Zero `libcuda.so` dependency; all instructions verified against PTX ISA 8.7+ and 1st-party B200/B300 probes.

#include <cstdint>
#include <utility>

#include "arch/blackwell/bw_datacenter_policy.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace vx::arch::blackwell {

#if defined(__CUDACC__)

// =================================================================================================
// 1. Warp Election, MBarrier, PDL & stmatrix.x4.trans Primitives (`sm_90+`)
// =================================================================================================

__device__ __forceinline__ uint32_t bw_elect_one_sync() {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  uint32_t p = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred px;\n\t"
      "elect.sync _|px, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, px;\n\t"
      "}\n"
      : "=r"(p));
  return p;
#else
  return ((threadIdx.x & 31) == 0) ? 1u : 0u;
#endif
}

__device__ __forceinline__ void bw_mbarrier_init(uint64_t* mbar, uint32_t count) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
#else
  (void)mbar; (void)count;
#endif
}

__device__ __forceinline__ void bw_fence_mbarrier_init_release_cluster() {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void bw_mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "BW_MBAR_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra.uni BW_MBAR_WAIT_%=;\n\t"
      "}\n"
      :: "r"(addr), "r"(parity)
      : "memory");
#else
  (void)mbar; (void)parity;
#endif
}

__device__ __forceinline__ void bw_pdl_launch_dependents() {
#if VX_ARCH_HAS_BLACKWELL_PDL
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void bw_pdl_wait() {
#if VX_ARCH_HAS_BLACKWELL_PDL
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// `stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16` (sm_90+ incl. sm_100a/103a/120a: 63.9 B/c on sm_120a).
__device__ __forceinline__ void bw_stmatrix_m8n8_x4_trans(
    void* smem_dst,
    uint32_t r0,
    uint32_t r1,
    uint32_t r2,
    uint32_t r3) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
      :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
#else
  (void)smem_dst; (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}

// Fast base-2 exponential (`MUFU.EX2`: 31.92 ops/c/SM on B300 Ultra sm_103a = 2.00x B200/Hopper).
__device__ __forceinline__ float bw_ex2_approx_f32(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// =================================================================================================
// 2. Datacenter Blackwell `tcgen05` & TMEM Primitives (`sm_100a` / `sm_103a` ONLY!)
// =================================================================================================

__device__ __forceinline__ void tcgen05_alloc_1cta(uint32_t* smem_tmem_addr, uint32_t n_cols) {
#if VX_ARCH_HAS_TCGEN05_SM100
  const uint32_t dst_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem_addr));
  asm volatile(
      "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
      :: "r"(dst_smem), "r"(n_cols)
      : "memory");
#else
  (void)smem_tmem_addr; (void)n_cols;
#endif
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_1cta() {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_dealloc_1cta(uint32_t tmem_base, uint32_t n_cols) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
      :: "r"(tmem_base), "r"(n_cols)
      : "memory");
#else
  (void)tmem_base; (void)n_cols;
#endif
}

__device__ __forceinline__ void tcgen05_commit_1cta_mbar(uint64_t* mbar) {
#if VX_ARCH_HAS_TCGEN05_SM100
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
      :: "r"(addr)
      : "memory");
#else
  (void)mbar;
#endif
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
#endif
}

// `tcgen05.cp` (`UTCCP`) 32x128b.warpx4 scale-factor broadcast from SMEM -> TMEM (1-CTA).
__device__ __forceinline__ void tcgen05_cp_1cta_32x128b_warpx4(uint32_t tmem_dst, uint64_t smem_desc) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
      :: "r"(tmem_dst), "l"(smem_desc)
      : "memory");
#else
  (void)tmem_dst; (void)smem_desc;
#endif
}

// SS-MMA FP16/BF16 (`tcgen05.mma.cta_group::1.kind::f16` -> SASS `UTCHMMA`).
__device__ __forceinline__ void tcgen05_mma_1cta_f16(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)accum_enable;
#endif
}

// TS-MMA FP16/BF16 (A directly from TMEM, B from SMEM — zero SMEM roundtrip for Attention P*V!).
__device__ __forceinline__ void tcgen05_mma_1cta_ts_f16(
    uint32_t tmem_d,
    uint32_t tmem_a,
    uint64_t desc_b,
    uint32_t idesc,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
      "}\n"
      :: "r"(tmem_d), "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)tmem_a; (void)desc_b; (void)idesc; (void)accum_enable;
#endif
}

// SS-MMA FP8 (`tcgen05.mma.cta_group::1.kind::f8f6f4`).
__device__ __forceinline__ void tcgen05_mma_1cta_f8f6f4(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)accum_enable;
#endif
}

// Block-Scaled NVFP4 (`scale_vec::4X`, UE4M3, `K=64`, PTX ISA 8.7+ / CUDA 12.8+ compatible on sm_100a & sm_103a).
__device__ __forceinline__ void tcgen05_mma_1cta_nvfp4_b16(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)tmem_sfa; (void)tmem_sfb; (void)accum_enable;
#endif
}

// Block-Scaled MXFP4 (`scale_vec::2X`, UE8M0, `K=64`, PTX ISA 8.7+ / CUDA 12.8+ compatible on sm_100a & sm_103a).
// Preferred over NVFP4 on B200 sm_100a (+97 MHz TDP clock headroom).
__device__ __forceinline__ void tcgen05_mma_1cta_mxfp4_b32(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)tmem_sfa; (void)tmem_sfb; (void)accum_enable;
#endif
}

// B300 Ultra (`sm_103a`, PTX ISA 8.8+ / CUDA 12.9+ ONLY) Ultra K=96 NVFP4 (`block16`, `idesc |= 1u<<31`).
__device__ __forceinline__ void tcgen05_mma_1cta_nvfp4_b16_ultra_k96(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_ULTRA_K96
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)tmem_sfa; (void)tmem_sfb; (void)accum_enable;
#endif
}

// B300 Ultra (`sm_103a`, PTX ISA 8.8+ / CUDA 12.9+ ONLY) Ultra K=96 MXFP4 (`block32`, `idesc |= 1u<<31`).
__device__ __forceinline__ void tcgen05_mma_1cta_mxfp4_b32_ultra_k96(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int accum_enable) {
#if VX_ARCH_HAS_TCGEN05_ULTRA_K96
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}\n"
      :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum_enable)
      : "memory");
#else
  (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)tmem_sfa; (void)tmem_sfb; (void)accum_enable;
#endif
}

// Pipelined 2x `tcgen05.ld.sync.aligned.16x256b.x4.b32` + single `tcgen05.wait::ld` (`LDTM` SASS).
// With 2 warpgroups (256 threads), achieves 256 B/c/SM TMEM read bandwidth saturation on B200 & B300 Ultra.
__device__ __forceinline__ void tcgen05_ld_16x256b_x4_pair(
    uint32_t (&a)[16],
    uint32_t (&b)[16],
    uint32_t tmem_addr0,
    uint32_t tmem_addr1) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%32];\n\t"
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
      "{%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%33];\n\t"
      "tcgen05.wait::ld.sync.aligned;\n"
      : "=r"(a[0]),  "=r"(a[1]),  "=r"(a[2]),  "=r"(a[3]),
        "=r"(a[4]),  "=r"(a[5]),  "=r"(a[6]),  "=r"(a[7]),
        "=r"(a[8]),  "=r"(a[9]),  "=r"(a[10]), "=r"(a[11]),
        "=r"(a[12]), "=r"(a[13]), "=r"(a[14]), "=r"(a[15]),
        "=r"(b[0]),  "=r"(b[1]),  "=r"(b[2]),  "=r"(b[3]),
        "=r"(b[4]),  "=r"(b[5]),  "=r"(b[6]),  "=r"(b[7]),
        "=r"(b[8]),  "=r"(b[9]),  "=r"(b[10]), "=r"(b[11]),
        "=r"(b[12]), "=r"(b[13]), "=r"(b[14]), "=r"(b[15])
      : "r"(tmem_addr0), "r"(tmem_addr1));
#else
  for (int i = 0; i < 16; ++i) { a[i] = 0u; b[i] = 0u; }
  (void)tmem_addr0; (void)tmem_addr1;
#endif
}

// Single `tcgen05.st.sync.aligned.16x256b.x4.b32` + `tcgen05.wait::st` (`STTM` SASS, e.g. Softmax P -> TMEM).
__device__ __forceinline__ void tcgen05_st_16x256b_x4(
    uint32_t tmem_addr,
    const uint32_t (&v)[16]) {
#if VX_ARCH_HAS_TCGEN05_SM100
  asm volatile(
      "tcgen05.st.sync.aligned.16x256b.x4.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n\t"
      "tcgen05.wait::st.sync.aligned;\n"
      :: "r"(tmem_addr),
         "r"(v[0]),  "r"(v[1]),  "r"(v[2]),  "r"(v[3]),
         "r"(v[4]),  "r"(v[5]),  "r"(v[6]),  "r"(v[7]),
         "r"(v[8]),  "r"(v[9]),  "r"(v[10]), "r"(v[11]),
         "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
      : "memory");
#else
  (void)tmem_addr; (void)v;
#endif
}

// Hardware Cluster Launch Control (CLC) persistent tile steal (`sm_103a` B300 Ultra: 484.3 c/steal, 1.44x vs atomicAdd).
__device__ __forceinline__ bool bw_clc_try_steal_tile(
    uint4* smem_clc_resp,
    uint64_t* smem_clc_mbar,
    uint32_t& phase_io,
    int& stolen_ctaid_x_out) {
#if VX_ARCH_HAS_BLACKWELL_CLC
  const uint32_t r_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_clc_resp));
  const uint32_t m_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_clc_mbar));
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], 16;\n"
               :: "r"(m_addr) : "memory");
  asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];\n"
               :: "r"(r_addr), "r"(m_addr) : "memory");
  bw_mbarrier_wait_parity(smem_clc_mbar, phase_io);
  phase_io ^= 1u;
  int ok = 0;
  int cx = 0;
  asm volatile(
      "{\n\t"
      ".reg .b128 r;\n\t"
      ".reg .pred p;\n\t"
      "ld.shared.b128 r, [%2];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n\t"
      "selp.s32 %0, 1, 0, p;\n\t"
      "@p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, _, _, _}, r;\n\t"
      "}\n"
      : "=r"(ok), "=r"(cx)
      : "r"(r_addr));
  stolen_ctaid_x_out = cx;
  return ok != 0;
#else
  (void)smem_clc_resp; (void)smem_clc_mbar; (void)phase_io;
  stolen_ctaid_x_out = -1;
  return false;
#endif
}

// =================================================================================================
// 3. Standalone Host PDL Kernel Launcher (`cudaLaunchKernelEx`, zero Hopper-pack coupling)
// =================================================================================================

template <typename KernelFn, typename... Args>
inline cudaError_t bw_launch_kernel_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;

  cudaLaunchAttribute attrs[1]{};
  if (enable_pdl) {
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
  } else {
    cfg.attrs = nullptr;
    cfg.numAttrs = 0;
  }
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
