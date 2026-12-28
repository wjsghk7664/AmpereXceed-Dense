#pragma once
// SPDX-License-Identifier: MIT
// src/arch/blackwell/bw_tcgen05_sm100.h
// Host-callable dispatch declarations for Datacenter Blackwell (`sm_100a` B200 / `sm_103a` B300 Ultra)
// `tcgen05`/TMEM kernels and Blackwell Wave 4 TMA Reduce-Add Split-K verification suite.
//
// Compiled into `vxcuda_blackwell_dc` whenever `TARGET vxcuda AND CX_BLACKWELL_CUDA_ARCHS`
// (active in BOTH MoE and Dense builds, plus `BlackwellXceed-Dense` standalone fork exports).

#include <cstdint>

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace vx::arch::blackwell {

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

// Launches Datacenter Blackwell (`sm_100a` / `sm_103a`) `tcgen05.mma.cta_group::1.kind::f16` GEMM
// with 2-WG pipelined `2x LDTM.16x256b.x4` TMEM drain (`256 B/c/SM`), PDL overlap, and optional
// Split-K TMA Reduce-Add (`!det_mode`). Returns false (fail-closed) on non-`sm_100a/103a` GPUs or
// when compiled binary lacks `sm_100a`/`sm_103a` cubin.
bool bw_tcgen05_launch_fp16_gemm(
    const void* a_f16,
    const void* b_f16,
    float* c_f32,
    int M,
    int N,
    int K,
    int ldc,
    bool is_bf16,
    bool accumulate,
    bool det_mode,
    cudaStream_t stream = nullptr);

// Launches Datacenter Blackwell (`sm_100a` / `sm_103a`) `tcgen05.mma.cta_group::1.kind::mxf4nvf4` GEMM
// with `UTCCP` scale factor load, 2-WG pipelined `LDTM.16x256b.x4` drain, PDL, and automatic
// `sm_103a` Ultra `K=96` (`k_size = 1<<31`, 1.50x) selection when `K % 96 == 0`.
// Returns false (fail-closed) on `sm_120a`/`sm_121a` or older GPUs.
bool bw_tcgen05_launch_fp4_gemm(
    const uint8_t* a_e2m1,
    const uint8_t* sfa,
    const uint8_t* b_e2m1,
    const uint8_t* sfb,
    float* c_f32,
    int M,
    int N,
    int K,
    int ldc,
    bool is_mxfp4,
    bool det_mode,
    cudaStream_t stream = nullptr);

// Launches Datacenter Blackwell (`sm_100a` / `sm_103a`) TMEM-resident Attention foundation kernel
// (`Q*K^T` SS-MMA -> overlapped `MUFU.EX2` softmax -> `STTM` -> TS-MMA `P*V` -> `LDTM`), exploiting
// `sm_103a` 2.00x `MUFU.EX2` (`32 ops/c/SM`) and optional `CLC` tile scheduling.
// Returns false (fail-closed) on `sm_120a`/`sm_121a` or older GPUs.
bool bw_tcgen05_launch_attn_score(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    float* o_f32,
    int seq_q,
    int seq_kv,
    int n_heads,
    int head_dim,
    float softmax_scale,
    bool det_mode,
    cudaStream_t stream = nullptr);

// Wave 4 Synthetic GPU Verification Suite (wired into `vx dense kcheck` and `vx gpu-kcheck`):
//   - On sm_90+ (Hopper / Blackwell): executes live hardware `TMA Reduce-Add` (`f32`, `f16`, `bf16`)
//     Split-K parity vs FP64 reference AND confirms `det_mode == true` fails closed to exact
//     bit-deterministic workspace+combine.
//   - On sm_100a / sm_103a (B200 / B300 Ultra): additionally exercises live `tcgen05` FP16/FP4/Attention
//     kernel execution.
//   - On sm_70..89 (e.g. V100 / RTX 3060): verifies fail-closed rejection of `TMA Reduce-Add` & `tcgen05`
//     AND executes the live deterministic Split-K workspace+combine fallback against FP64 reference.
// Returns count of failures (0 = PASS).
int run_blackwell_wave4_kcheck(int device);

#endif  // CUDA available

}  // namespace vx::arch::blackwell
