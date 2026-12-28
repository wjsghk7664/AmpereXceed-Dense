#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_pdl.cuh
// Native Hopper (sm_90a+) Programmatic Dependent Launch (PDL) primitives & host launcher.
//
// Clean-room CUDAXceed MIT implementation following the PTX ISA 8.x `griddepcontrol` and
// CUDA 12 `cudaLaunchAttributeProgrammaticStreamSerialization` model (concept reference:
// Strata MIT `pdl.hpp` — see THIRD_PARTY_NOTICES.md).
//
// Safety invariant (`CX_PDL_RESTRICT` defined in `hopper_policy.h`):
//   Active buffers written by a producer kernel and read by a PDL consumer kernel MUST use
//   `CX_PDL_RESTRICT` (not raw `__restrict__`) so `ptxas` never hoists global loads across
//   `pdl_wait()` on sm_70+, while keeping `__restrict__` (`LDG.CI`) on sm_61 Pascal.

#include <cstdint>

#include "arch/hopper/hopper_policy.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include "gpu/device_ctx.cuh"
#endif

namespace vx::arch::hopper {

#if defined(__CUDACC__)

// Signals the CUDA stream scheduler that this CTA's prerequisite work is complete (or nearing
// completion) so dependent kernels launched with `cudaLaunchAttributeProgrammaticStreamSerialization`
// may begin executing their prologue immediately on idle SMs.
__device__ __forceinline__ void pdl_launch_dependents() {
#if VX_ARCH_HAS_HOPPER_PDL
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Blocks the executing warp/thread until all global memory writes from the preceding producer
// kernel in the stream are globally visible. Place immediately before reading producer outputs.
__device__ __forceinline__ void pdl_wait() {
#if VX_ARCH_HAS_HOPPER_PDL
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Per-device runtime check for PDL eligibility (sm_90+ and VX_HOPPER_PDL != 0).
// Heterogeneous multi-GPU safe: queries vx::gpu::query_device_exec_info(dev).
inline bool hopper_pdl_enabled(int dev = -1) {
  static const HopperEnvConfig kEnv = read_hopper_env_config();
  const auto info = vx::gpu::query_device_exec_info(dev);
  return hopper_feature_enabled(kEnv.enable_hopper_pack, kEnv.enable_pdl, info.cc >= 90);
}

// Launches a CUDA kernel with optional Hopper Programmatic Dependent Launch (PDL) stream
// serialization attribute via `cudaLaunchKernelEx`. Falls back cleanly to standard launch
// attributes when `enable_pdl == false` or on pre-Hopper GPUs (`cc < 90`).
template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl(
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

}  // namespace vx::arch::hopper
