#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_tma.cuh
// Zero-`libcuda.so` Dynamic Tensor Memory Accelerator (TMA) + MBarrier PTX primitives for Hopper (sm_90+).
//
// Resolves `cuTensorMapEncodeTiled` dynamically at runtime via `cudaGetDriverEntryPointByVersion`
// (works identically on portable glibc 2.35 Linux and Windows MSVC without linking `libcuda.so` or
// `cuda.lib` and without requiring `<cuda.h>` in minimal redistrib toolkits — concept reference:
// BASALT MIT driver entry-point pattern, see THIRD_PARTY_NOTICES.md).

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "arch/hopper/hopper_policy.h"

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace vx::arch::hopper {

// =================================================================================================
// 1. ABI-Identical 128-Byte `CUtensorMap` & Driver API Enum Mirror (Zero `<cuda.h>` Dependency)
// =================================================================================================
struct alignas(64) HopperTensorMap {
  uint64_t opaque[16];
};
static_assert(sizeof(HopperTensorMap) == 128, "HopperTensorMap must be 128 bytes (CUtensorMap ABI)");
static_assert(alignof(HopperTensorMap) == 64, "HopperTensorMap must be 64-byte aligned (CUtensorMap ABI)");

enum class HopperTmaDataType : int {
  Uint8 = 0,
  Uint16 = 1,
  Uint32 = 2,
  Int32 = 3,
  Uint64 = 4,
  Int64 = 5,
  Float16 = 6,
  Float32 = 7,
  Float64 = 8,
  BFloat16 = 9,
};

enum class HopperTmaInterleave : int {
  None = 0,
  Interleave16B = 1,
  Interleave32B = 2,
};

enum class HopperTmaSwizzle : int {
  None = 0,
  Swizzle32B = 1,
  Swizzle64B = 2,
  Swizzle128B = 3,
};

enum class HopperTmaL2Promotion : int {
  None = 0,
  L2_64B = 1,
  L2_128B = 2,
  L2_256B = 3,
};

enum class HopperTmaOobFill : int {
  Zero = 0,
  NanRequestZeroFma = 1,
};

inline constexpr HopperTmaSwizzle tma_swizzle_from_gmma(GmmaSwizzleMode swz) {
  switch (swz) {
    case GmmaSwizzleMode::Swizzle128B: return HopperTmaSwizzle::Swizzle128B;
    case GmmaSwizzleMode::Swizzle64B:  return HopperTmaSwizzle::Swizzle64B;
    case GmmaSwizzleMode::Swizzle32B:  return HopperTmaSwizzle::Swizzle32B;
    case GmmaSwizzleMode::None:        return HopperTmaSwizzle::None;
  }
  return HopperTmaSwizzle::None;
}

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

namespace detail {

#if defined(_WIN32)
#define VX_HOPPER_CUDAAPI __stdcall
#else
#define VX_HOPPER_CUDAAPI
#endif

using CuTensorMapEncodeTiledFn = int(VX_HOPPER_CUDAAPI*)(
    HopperTensorMap* tensor_map,
    int tensor_data_type,
    uint32_t tensor_rank,
    void* global_address,
    const uint64_t* global_dim,
    const uint64_t* global_strides,
    const uint32_t* box_dim,
    const uint32_t* element_strides,
    int interleave,
    int swizzle,
    int l2_promotion,
    int oob_fill);

#undef VX_HOPPER_CUDAAPI

// Process-wide immutable driver function pointer resolved once via `cudaGetDriverEntryPointByVersion`.
// Not device-specific (CUDA driver entry points are process-global).
inline CuTensorMapEncodeTiledFn resolve_tma_encode_tiled_fn() {
  static std::once_flag once_flag;
  static std::atomic<CuTensorMapEncodeTiledFn> fn_ptr{nullptr};
  std::call_once(once_flag, []() {
    void* raw = nullptr;
    cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
    // Request CUDA 12.0+ driver ABI for `cuTensorMapEncodeTiled` (introduced in CUDA 12.0 / Hopper).
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &raw, 12000u, cudaEnableDefault, &st);
    if (err == cudaSuccess && st == cudaDriverEntryPointSuccess && raw != nullptr) {
      fn_ptr.store(reinterpret_cast<CuTensorMapEncodeTiledFn>(raw), std::memory_order_release);
    } else {
      (void)cudaGetLastError();
    }
  });
  return fn_ptr.load(std::memory_order_acquire);
}

}  // namespace detail

inline bool hopper_tma_driver_available() {
  return detail::resolve_tma_encode_tiled_fn() != nullptr;
}

inline constexpr uint32_t tma_dtype_elem_bytes(HopperTmaDataType dt) {
  switch (dt) {
    case HopperTmaDataType::Uint8:    return 1u;
    case HopperTmaDataType::Uint16:
    case HopperTmaDataType::Float16:
    case HopperTmaDataType::BFloat16: return 2u;
    case HopperTmaDataType::Uint32:
    case HopperTmaDataType::Int32:
    case HopperTmaDataType::Float32:  return 4u;
    case HopperTmaDataType::Uint64:
    case HopperTmaDataType::Int64:
    case HopperTmaDataType::Float64:  return 8u;
  }
  return 1u;
}

// Encodes a 2D row-major TMA tensor map [dim1_rows, dim0_elems] (dim0 = innermost contiguous).
// Validates alignment & box bounds on host before invoking dynamic `cuTensorMapEncodeTiled`.
inline bool tma_encode_tiled_2d(
    HopperTensorMap& out_map,
    const void* global_ptr,
    HopperTmaDataType dtype,
    uint64_t dim0_elems,
    uint64_t dim1_rows,
    uint64_t row_stride_bytes,
    uint32_t box0_elems,
    uint32_t box1_rows,
    GmmaSwizzleMode swizzle = GmmaSwizzleMode::Swizzle128B,
    HopperTmaL2Promotion l2_promo = HopperTmaL2Promotion::L2_128B,
    HopperTmaOobFill oob_fill = HopperTmaOobFill::Zero) {
  std::memset(&out_map, 0, sizeof(out_map));
  const uint32_t eb = tma_dtype_elem_bytes(dtype);
  const auto chk = validate_tma_2d_params(
      reinterpret_cast<uintptr_t>(global_ptr),
      dim0_elems, dim1_rows, row_stride_bytes, box0_elems, box1_rows, eb, swizzle);
  if (!chk.valid) return false;

  auto fn = detail::resolve_tma_encode_tiled_fn();
  if (!fn) return false;

  const uint64_t gdim[2] = {dim0_elems, dim1_rows};
  const uint64_t gstride[1] = {row_stride_bytes};
  const uint32_t bdim[2] = {box0_elems, box1_rows};
  const uint32_t estride[2] = {1u, 1u};
  const int cu_rc = fn(
      &out_map,
      static_cast<int>(dtype),
      2u,
      const_cast<void*>(global_ptr),
      gdim,
      gstride,
      bdim,
      estride,
      static_cast<int>(HopperTmaInterleave::None),
      static_cast<int>(tma_swizzle_from_gmma(swizzle)),
      static_cast<int>(l2_promo),
      static_cast<int>(oob_fill));
  return cu_rc == 0;
}

#endif  // CUDA runtime available

// =================================================================================================
// 2. Device-Side Hopper PTX TMA, MBarrier, Async-Proxy Fence, & Warp-Election Primitives
// =================================================================================================
#if defined(__CUDACC__)

// Hardware single-lane election within an active warp (`elect.sync`, sm_90+).
__device__ __forceinline__ bool elect_one_sync() {
#if VX_ARCH_HAS_HOPPER_TMA
  uint32_t pred = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}\n"
      : "=r"(pred));
  return pred != 0u;
#else
  return (threadIdx.x & 31) == 0;
#endif
}

// Orders generic-proxy SMEM writes (STS, mbarrier.init) before async-proxy reads (TMA, WGMMA).
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if VX_ARCH_HAS_HOPPER_TMA
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
#else
  (void)mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_inval(uint64_t* mbar) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(addr) : "memory");
#else
  (void)mbar;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(addr), "r"(tx_bytes)
               : "memory");
#else
  (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
#else
  (void)mbar;
#endif
}

__device__ __forceinline__ bool mbarrier_try_wait_parity(uint64_t* mbar, uint32_t phase_parity) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t done = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}\n"
      : "=r"(done)
      : "r"(addr), "r"(phase_parity)
      : "memory");
  return done != 0u;
#else
  (void)mbar; (void)phase_parity;
  return true;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase_parity) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "MBAR_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n\t"
      "@!p bra MBAR_WAIT_%=;\n\t"
      "}\n"
      :: "r"(addr), "r"(phase_parity)
      : "memory");
#else
  (void)mbar; (void)phase_parity;
#endif
}

// Asynchronous 2D TMA tensor load (global -> shared::cluster) tracked by mbarrier transaction bytes.
__device__ __forceinline__ void tma_load_2d(
    void* smem_dst,
    const HopperTensorMap* tmap,
    int32_t coord0,
    int32_t coord1,
    uint64_t* mbar) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  const uint64_t tmap_ptr = reinterpret_cast<uint64_t>(tmap);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(dst_addr), "l"(tmap_ptr), "r"(coord0), "r"(coord1), "r"(bar_addr)
      : "memory");
#else
  (void)smem_dst; (void)tmap; (void)coord0; (void)coord1; (void)mbar;
#endif
}

// Asynchronous 1D bulk TMA copy (global -> shared::cluster, 16-byte aligned address & size).
__device__ __forceinline__ void tma_cp_async_bulk_1d(
    void* smem_dst,
    const void* gmem_src,
    uint32_t nbytes,
    uint64_t* mbar) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];\n"
      :: "r"(dst_addr), "l"(gmem_src), "r"(nbytes), "r"(bar_addr)
      : "memory");
#else
  (void)smem_dst; (void)gmem_src; (void)nbytes; (void)mbar;
#endif
}

// Asynchronous 2D TMA tensor store (shared::cta -> global) + bulk_group commit/wait.
__device__ __forceinline__ void tma_store_2d(
    const HopperTensorMap* tmap,
    const void* smem_src,
    int32_t coord0,
    int32_t coord1) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t src_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  const uint64_t tmap_ptr = reinterpret_cast<uint64_t>(tmap);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
      "[%0, {%1, %2}], [%3];\n"
      :: "l"(tmap_ptr), "r"(coord0), "r"(coord1), "r"(src_addr)
      : "memory");
#else
  (void)tmap; (void)smem_src; (void)coord0; (void)coord1;
#endif
}

__device__ __forceinline__ void tma_store_commit_group() {
#if VX_ARCH_HAS_HOPPER_TMA
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}

template <int KeepGroups>
__device__ __forceinline__ void tma_store_wait_group() {
#if VX_ARCH_HAS_HOPPER_TMA
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(KeepGroups) : "memory");
#endif
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::hopper
