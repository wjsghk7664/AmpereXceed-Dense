#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_wgmma.cuh
// Real NVIDIA Hopper (sm_90a) Warp-Group Matrix Multiply-Accumulate (WGMMA) PTX primitives.
//
// Implements:
//   - `wgmma.fence.sync.aligned`, `wgmma.commit_group.sync.aligned`, `wgmma.wait_group.sync.aligned`
//   - 128B / 64B swizzled SMEM descriptor constructors (`make_gmma_desc_sw128`, `make_gmma_desc_sw64`)
//   - FP16 WGMMA: `wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16` (SS & RS forms)
//   - FP8  WGMMA: `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3` & `m64n128k32.f32.e4m3.e4m3` (SS)
//   - INT8 WGMMA: `wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8` & `m64n32k32.s32.s8.s8` (SS)
//   - Warp-specialized register reallocation helpers (`setmaxnreg.inc` / `setmaxnreg.dec`)
//
// Accumulator Register Layout (128-thread warp-group: `warp = (tid >> 5) & 3`, `lane = tid & 31`,
// `g = lane >> 2`, `t4 = lane & 3`):
//   For sub-tile `i = 0 .. (N/8 - 1)` (4 registers `d[4*i + 0..3]`):
//     d[4*i + 0] = (row = warp*16 + g,     col = 8*i + 2*t4 + 0)
//     d[4*i + 1] = (row = warp*16 + g,     col = 8*i + 2*t4 + 1)
//     d[4*i + 2] = (row = warp*16 + g + 8, col = 8*i + 2*t4 + 0)
//     d[4*i + 3] = (row = warp*16 + g + 8, col = 8*i + 2*t4 + 1)

#include <cstdint>

#include "arch/hopper/hopper_policy.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

// =================================================================================================
// 1. WGMMA Synchronization, Fencing, & SMEM Descriptor Builders
// =================================================================================================
__device__ __forceinline__ void wgmma_fence() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_group() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int KeepGroups>
__device__ __forceinline__ void wgmma_wait_group() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(KeepGroups) : "memory");
#endif
}

template <int NRegs>
__device__ __forceinline__ void warpgroup_reg_alloc() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NRegs));
#endif
}

template <int NRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NRegs));
#endif
}

__device__ __forceinline__ void warpgroup_fence_f32(float& reg) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("" : "+f"(reg) :: "memory");
#else
  (void)reg;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32(int32_t& reg) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("" : "+r"(reg) :: "memory");
#else
  (void)reg;
#endif
}

// Builds a 128B-swizzled WGMMA SMEM descriptor (`8 rows x 128 B = 1024 B` atom, `SBO = 1024`, `LBO = 16`).
__device__ __forceinline__ uint64_t make_gmma_desc_sw128(
    const void* smem_ptr, uint32_t sbo_bytes = 1024u, uint32_t lbo_bytes = 16u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  return encode_gmma_desc_sw128(addr, sbo_bytes, lbo_bytes);
}

// Builds a 64B-swizzled WGMMA SMEM descriptor (`8 rows x 64 B = 512 B` atom, `SBO = 512`, `LBO = 16`).
__device__ __forceinline__ uint64_t make_gmma_desc_sw64(
    const void* smem_ptr, uint32_t sbo_bytes = 512u, uint32_t lbo_bytes = 16u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t mbo = gmma_swizzle_base_offset(addr, GmmaSwizzleMode::Swizzle64B);
  return encode_gmma_descriptor(addr, lbo_bytes, sbo_bytes, GmmaSwizzleMode::Swizzle64B, mbo);
}

// =================================================================================================
// 2. FP16 WGMMA (`m64n64k16.f32.f16.f16` SS & RS — FlashAttention-3 / MLA / FP16 GEMM)
// =================================================================================================
template <int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_ss_dyn(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1, %35, %36;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d),
        "n"(TransA), "n"(TransB));
#else
  (void)d; (void)desc_a; (void)desc_b; (void)scale_d;
#endif
}

template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  wgmma_m64n64k16_f32_f16_ss_dyn<TransA, TransB>(d, desc_a, desc_b, ScaleD);
}

// RS form: Operand A in 4 packed `__half2` registers (`a0..a3` matching m16n8k16 fragment layout),
// Operand B from SMEM descriptor (`TransB = 1` for N-major `V[Bc, D]` in FlashAttention-3 / MLA!).
template <int ScaleD = 1, int TransB = 1>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_rs(
    float (&d)[32],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %37, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, %38;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "l"(desc_b), "r"(static_cast<int>(ScaleD)), "n"(TransB));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)desc_b;
#endif
}

// =================================================================================================
// 3. FP8 E4M3 WGMMA (`m64n64k32.f32.e4m3.e4m3` & `m64n128k32.f32.e4m3.e4m3`, K-major SS)
// =================================================================================================
__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_ss_dyn(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
  (void)d; (void)desc_a; (void)desc_b; (void)scale_d;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  wgmma_m64n64k32_f32_e4m3_ss_dyn(d, desc_a, desc_b, ScaleD);
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n128k32_f32_e4m3_ss(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p, 1, 1;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

// =================================================================================================
// 4. INT8 WGMMA (`m64n64k32.s32.s8.s8` & `m64n32k32.s32.s8.s8`, K-major SS — FITQ 2.0 Prefill)
// =================================================================================================
template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n64k32_s32_s8_ss(
    int32_t (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
        "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n128k32_s32_s8_ss(
    int32_t (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
        "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
        "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]),
        "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
        "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]),
        "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
        "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]),
        "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
        "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
        "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n32k32_s32_s8_ss(
    int32_t (&d)[16], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %18, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n32k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
