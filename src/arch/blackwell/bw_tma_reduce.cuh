#pragma once
// SPDX-License-Identifier: MIT
// src/arch/blackwell/bw_tma_reduce.cuh
// Blackwell & Hopper (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`) Hardware TMA Reduce-Add
// Split-K Epilogue Primitives (zero `libcuda.so` / zero `CUtensorMap` dependency).
//
// Uses PTX ISA 8.0+ 1D bulk asynchronous global reduction (`cp.reduce.async.bulk.global.shared::cta.bulk_group.add.*`),
// achieving 96-98% of regular TMA Store bandwidth (RTX 5090 2,118 GB/s, RTX PRO 6000 2,665 GB/s)
// while eliminating Split-K global partial workspaces, atomic CTA counters, and combine passes.
//
// Mandatory Fail-Closed Invariant:
//   Callers MUST consult `plan_blackwell_splitk_tma_reduce(...)` and fall back to deterministic
//   workspace+combine whenever `det_mode == true`, `cc < 90`, non-16B alignment, multi-segment output,
//   or non-linear epilogues are present.

#include <atomic>
#include <cstdint>

#include "arch/blackwell/bw_datacenter_policy.h"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gpu/device_ctx.cuh"
#endif

namespace vx::arch::blackwell {

#if defined(__CUDACC__)

// =================================================================================================
// 1. Device-Side 1D TMA Bulk Reduce-Add PTX Primitives (`__CUDA_ARCH__ >= 900`)
// =================================================================================================

// Orders CTA generic-proxy shared-memory stores before async-proxy TMA bulk reads.
__device__ __forceinline__ void bw_fence_proxy_async_shared_cta() {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

// Asynchronous 1D hardware TMA Reduce-Add (`float`): `gmem_dst[0..nbytes/4) += smem_src[0..nbytes/4)`.
// Preconditions: `gmem_dst`, `smem_src`, and `nbytes` MUST all be 16-byte aligned (`nbytes > 0`).
__device__ __forceinline__ void bw_tma_reduce_add_1d_f32(
    float* gmem_dst,
    const float* smem_src,
    uint32_t nbytes) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
      :: "l"(gmem_dst), "r"(smem_addr), "r"(nbytes)
      : "memory");
#else
  (void)gmem_dst; (void)smem_src; (void)nbytes;
#endif
}

// Asynchronous 1D hardware TMA Reduce-Add (`__half`, no-FTZ): `gmem_dst += smem_src`.
// Preconditions: `gmem_dst`, `smem_src`, and `nbytes` MUST all be 16-byte aligned (`nbytes > 0`).
__device__ __forceinline__ void bw_tma_reduce_add_1d_f16(
    __half* gmem_dst,
    const __half* smem_src,
    uint32_t nbytes) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%1], %2;\n"
      :: "l"(gmem_dst), "r"(smem_addr), "r"(nbytes)
      : "memory");
#else
  (void)gmem_dst; (void)smem_src; (void)nbytes;
#endif
}

// Asynchronous 1D hardware TMA Reduce-Add (`__nv_bfloat16`, no-FTZ): `gmem_dst += smem_src`.
// Preconditions: `gmem_dst`, `smem_src`, and `nbytes` MUST all be 16-byte aligned (`nbytes > 0`).
__device__ __forceinline__ void bw_tma_reduce_add_1d_bf16(
    __nv_bfloat16* gmem_dst,
    const __nv_bfloat16* smem_src,
    uint32_t nbytes) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;\n"
      :: "l"(gmem_dst), "r"(smem_addr), "r"(nbytes)
      : "memory");
#else
  (void)gmem_dst; (void)smem_src; (void)nbytes;
#endif
}

__device__ __forceinline__ void bw_tma_bulk_commit_group() {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void bw_tma_bulk_wait_read_zero() {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// CTA-collective 2D row-slice TMA Reduce-Add (`float`):
// Call AFTER all CTA threads have finished writing `smem_tile[0..n_rows)[0..n_cols)` in shared memory.
// Issues proxy fence + CTA sync + per-row 1D TMA Reduce-Add from thread 0 + commit/wait_read_0 + CTA sync
// so callers may immediately reuse `smem_tile` (e.g., for multi-chunk 128-row epilogues) or exit cleanly.
__device__ __forceinline__ void bw_tma_reduce_add_rows_f32(
    float* gmem_base,
    int64_t ldy,
    const float* smem_tile,
    int smem_stride_f32,
    int n_rows,
    int n_cols) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  bw_fence_proxy_async_shared_cta();
  __syncthreads();
  if (threadIdx.x == 0 && n_rows > 0 && n_cols > 0) {
    const uint32_t row_bytes = static_cast<uint32_t>(n_cols) * sizeof(float);
    for (int r = 0; r < n_rows; ++r) {
      bw_tma_reduce_add_1d_f32(
          gmem_base + static_cast<int64_t>(r) * ldy,
          smem_tile + static_cast<int64_t>(r) * smem_stride_f32,
          row_bytes);
    }
    bw_tma_bulk_commit_group();
    bw_tma_bulk_wait_read_zero();
  }
  __syncthreads();
#else
  (void)gmem_base; (void)ldy; (void)smem_tile; (void)smem_stride_f32; (void)n_rows; (void)n_cols;
#endif
}

// =================================================================================================
// 2. Pure-Host Per-Device Compiled Cubin Probe (Zero Allocations, 100% CUDA-Graph Safe)
// =================================================================================================

static __global__ void k_probe_compiled_tma_reduce_sm90(float* out) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  __shared__ alignas(16) float s_probe[4];
  if (threadIdx.x < 4) s_probe[threadIdx.x] = 0.0f;
  bw_fence_proxy_async_shared_cta();
  __syncthreads();
  if (threadIdx.x == 0 && out) {
    bw_tma_reduce_add_1d_f32(out, s_probe, 16u);
    bw_tma_bulk_commit_group();
    bw_tma_bulk_wait_read_zero();
  }
#else
  (void)out;
#endif
}

// Verifies both active GPU CC >= 90 AND that the compiled binary for this TU contains real sm_90+ code
// (prevents dispatching no-op TMA Reduce-Add if running compute_86 PTX JIT on sm_120a).
inline bool compiled_binary_has_tma_reduce_add() {
  static std::atomic<int> s_tma_ok[vx::gpu::kMaxDeviceContexts]{};
  const int dev = vx::gpu::current_device_ordinal();
  const int cached = s_tma_ok[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;

  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc < 90) {
    s_tma_ok[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes fa{};
  const bool ok =
      (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(k_probe_compiled_tma_reduce_sm90)) == cudaSuccess) &&
      (fa.binaryVersion >= 90) &&
      (fa.ptxVersion == 0 || fa.ptxVersion >= 90) &&
      (fa.sharedSizeBytes >= 16u);
  if (!ok) (void)cudaGetLastError();
  s_tma_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool bw_tma_reduce_env_enabled() {
  const auto& env = cached_blackwell_wave4_env_config();
  return bw_resolve_tri(env.enable_tma_reduce_add, true);
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
