#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fp8_sm90.cuh
// Native Hopper (sm_90a) Warp-Specialized Producer/Consumer Kernels:
//   1. 50 MiB L2 Persistence RAII Guard & Per-Device Telemetry Probe (multi-GPU & CUDA-Graph safe)
//   2. FP8 E4M3 WGMMA GEMM (`m64n64k32.f32.e4m3.e4m3` + 4-stage TMA 2D + Block-128 scaling + PDL)
//   3. FlashAttention-3 (`D=128`) & MLA (`D_qk=192, D_v=128`) Warp-Specialized WGMMA (`m64n64k16` SS/RS,
//      3-stage TMA 2D harnessing Hopper's 228 KiB SMEM/SM, register-to-register online softmax + PDL)
//   4. MoE Grouped FP8 E4M3 WGMMA (+ fused SwiGLU option) across all 5 MoE families (Qwen4Exp,
//      Mistral5, Gemma4Moe, DeepSeekV41, HyV4Flash) + TMA expert slabs + 50 MiB L2 Persistence + PDL
//
// Strict compiler discipline: 0 B lmem/stack/spills and <= 128 registers across every kernel!

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

// =================================================================================================
// 1. Per-Device Hopper Telemetry Probe & 50 MiB L2 Persistence RAII Guard
// =================================================================================================
inline HopperDeviceTelemetry query_hopper_telemetry(int dev = -1) {
  if (dev < 0) dev = vx::gpu::current_device_ordinal();
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) dev = 0;

  struct Slot {
    std::mutex mu;
    std::atomic<bool> ready{false};
    HopperDeviceTelemetry tel{};
  };
  static Slot slots[vx::gpu::kMaxDeviceContexts]{};
  auto& slot = slots[dev];

  if (!slot.ready.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(slot.mu);
    if (!slot.ready.load(std::memory_order_relaxed)) {
      HopperDeviceTelemetry t{};
      t.device = dev;
      const auto base = vx::gpu::query_device_exec_info(dev);
      t.cc_major = base.cc_major;
      t.cc_minor = base.cc_minor;
      t.sm_count = base.sm_count;
      t.optin_smem_bytes = base.max_optin_smem;

      int l2 = 0, max_p = 0, clk = 0, tcc = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
        t.l2_bytes = static_cast<size_t>(l2);
      }
      if (cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess && max_p > 0) {
        t.max_persisting_l2_bytes = static_cast<size_t>(max_p);
      }
      if (cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev) == cudaSuccess && clk > 0) {
        t.sm_clock_khz = clk;
      }
      if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev) == cudaSuccess) {
#if defined(_WIN32)
        t.is_wddm = (tcc == 0);
#else
        t.is_wddm = false;
#endif
      }
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        t.total_vram_bytes = prop.totalGlobalMem;
      }
      t.compiled_has_wgmma = (t.cc() == 90);
      (void)cudaGetLastError();
      slot.tel = t;
      slot.ready.store(true, std::memory_order_release);
    }
  }

  HopperDeviceTelemetry out{};
  {
    std::lock_guard<std::mutex> lk(slot.mu);
    out = slot.tel;
  }
  const auto cur = vx::gpu::query_device_exec_info(dev);
  out.cc_major = cur.cc_major;
  out.cc_minor = cur.cc_minor;
  out.sm_count = cur.sm_count;
  return out;
}

inline const HopperEnvConfig& cached_hopper_env_config() {
  static const HopperEnvConfig kCfg = read_hopper_env_config();
  return kCfg;
}

inline bool ensure_hopper_l2_persist_limit(int dev, size_t limit_bytes, cudaStream_t stream) {
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts || limit_bytes == 0) return false;
  static vx::gpu::PerDeviceIntCache applied_kib;
  const int req_kib = static_cast<int>((limit_bytes + 1023ull) >> 10);
  if (applied_kib.load(dev) >= req_kib) return true;
  if (stream != nullptr) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return false;
    }
  }
  if (vx::gpu::current_device_ordinal() != dev) return false;
  if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes) == cudaSuccess) {
    applied_kib.store(dev, req_kib);
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

class HopperL2PersistGuard {
 public:
  HopperL2PersistGuard(cudaStream_t stream,
                       const HopperDeviceTelemetry& tel,
                       const HopperEnvConfig& env,
                       HopperWorkloadKind workload,
                       void* base_ptr,
                       size_t working_set_bytes)
      : stream_(stream) {
    if (!base_ptr || working_set_bytes == 0 || tel.cc() < 90) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return;
    }
    const HopperL2Plan plan = plan_hopper_l2_persistence(tel, env, workload, working_set_bytes);
    if (!plan.enable || plan.window_bytes == 0) return;
    if (!ensure_hopper_l2_persist_limit(tel.device, plan.limit_bytes, stream)) return;

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = plan.window_bytes;
    attr.accessPolicyWindow.hitRatio = plan.hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
      active_ = true;
    } else {
      (void)cudaGetLastError();
    }
  }

  ~HopperL2PersistGuard() {
    if (!active_) return;
    if (cudaPeekAtLastError() != cudaSuccess) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  HopperL2PersistGuard(const HopperL2PersistGuard&) = delete;
  HopperL2PersistGuard& operator=(const HopperL2PersistGuard&) = delete;
  bool active() const { return active_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

// =================================================================================================
// 2. Warp-Specialized FP8 E4M3 WGMMA GEMM (`m64n64k32.f32.e4m3.e4m3`, 4-Stage TMA 2D + PDL)
//    - 256 threads: WG0 (Consumer, tid 0..127) + WG1 (TMA Producer, tid 128..255)
//    - Supports both per-tensor scaling (`BLOCK_SCALE_128=false`) and Block-128 FP8 scaling
//      (`BLOCK_SCALE_128=true`: sfa[M, K/128] * sfb[N, K/128]).
//    - 4 stages x 16 KiB = 64 KiB SMEM (+ optional 16 KiB facc for block-scale -> 80 KiB, 2 CTAs/SM!)
// =================================================================================================
template <bool BLOCK_SCALE_128>
__global__ void __launch_bounds__(256, 2) k_hopper_fp8_wgmma_gemm_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const __grid_constant__ HopperTensorMap tmap_b,
    const float* CX_PDL_RESTRICT sfa,
    const float* CX_PDL_RESTRICT sfb,
    float scale_ab,
    float* CX_PDL_RESTRICT c_out,
    int M,
    int N,
    int K,
    int ldc) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 64u * 128u;
  constexpr uint32_t kTileBytesB = 64u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fp8Smem {
    alignas(1024) uint8_t A[kStages][64 * 128];  // 32 KiB
    alignas(1024) uint8_t B[kStages][64 * 128];  // 32 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fp8Smem& sm = *reinterpret_cast<Fp8Smem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.y) << 6;
  const int n0 = static_cast<int>(blockIdx.x) << 6;
  if (m0 >= M || n0 >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0 = Consumer, 1 = Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;   // 0..3 within WG
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int n_kblks = K >> 7;
  if (n_kblks <= 0) return;

  // Wait for preceding producer kernel before issuing TMA loads.
  pdl_wait();

  if (wg == 1) {
    // ---- Producer Warp-Group (TMA 2D 128B-swizzled ring loader) ----
    if (warp == 0 && elect_one_sync()) {
      uint32_t empty_phase_mask = 0u;
      for (int blk = 0; blk < n_kblks; ++blk) {
        const int st = blk & (kStages - 1);
        if (blk >= kStages) {
          mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
          empty_phase_mask ^= (1u << st);
        }
        mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
        tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
        tma_load_2d(sm.B[st], &tmap_b, blk << 7, n0, &sm.full_bar[st]);
      }
    }
    return;
  }

  // ---- Consumer Warp-Group (WGMMA FP8 E4M3 Tensor Core) ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0], 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  float acc[32];
  float facc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) facc[i] = 0.0f;
  uint32_t full_phase_mask = 0u;

  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk & (kStages - 1);
    mbarrier_wait_parity(&sm.full_bar[st], (full_phase_mask >> st) & 1u);
    full_phase_mask ^= (1u << st);

    wgmma_fence();
    uint64_t da = gmma_desc_advance_bytes(desc_a0, st * 8192);
    uint64_t db = gmma_desc_advance_bytes(desc_b0, st * 8192);
    wgmma_m64n64k32_f32_e4m3_ss<0>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    // Release stage back to TMA producer immediately after WGMMA consumes SMEM.
    mbarrier_arrive(&sm.empty_bar[st]);

    // Promote every K=128 (4x QGMMA) into true FP32 registers (eliminates Hopper 14-bit FP22 long-K drift!).
    if constexpr (BLOCK_SCALE_128) {
      const int gm0 = m0 + r0;
      const int gm1 = m0 + r1;
      const float sa0 = (sfa && gm0 < M) ? __ldg(sfa + static_cast<int64_t>(gm0) * n_kblks + blk) : 1.0f;
      const float sa1 = (sfa && gm1 < M) ? __ldg(sfa + static_cast<int64_t>(gm1) * n_kblks + blk) : 1.0f;
      const int gn_base = n0 + (t4 << 1);
      const float* sfb_p = sfb ? (sfb + static_cast<int64_t>(gn_base) * n_kblks + blk) : nullptr;
      const int64_t sfb_s1 = static_cast<int64_t>(n_kblks);
      const int64_t sfb_s8 = sfb_s1 << 3;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int gn0 = gn_base + (i << 3);
        const float sb0 = (sfb_p && gn0 < N) ? __ldg(sfb_p) : 1.0f;
        const float sb1 = (sfb_p && (gn0 + 1) < N) ? __ldg(sfb_p + sfb_s1) : 1.0f;
        facc[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc[4 * i + 0]);
        facc[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc[4 * i + 1]);
        facc[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc[4 * i + 2]);
        facc[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc[4 * i + 3]);
        if (sfb_p) sfb_p += sfb_s8;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) facc[i] += acc[i];
    }
  }

  pdl_launch_dependents();

  const int gm0 = m0 + r0;
  const int gm1 = m0 + r1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    const int gn0 = n0 + c0;
    const int gn1 = gn0 + 1;
    if (gm0 < M && gn0 < N) c_out[static_cast<int64_t>(gm0) * ldc + gn0] = facc[4 * i + 0] * scale_ab;
    if (gm0 < M && gn1 < N) c_out[static_cast<int64_t>(gm0) * ldc + gn1] = facc[4 * i + 1] * scale_ab;
    if (gm1 < M && gn0 < N) c_out[static_cast<int64_t>(gm1) * ldc + gn0] = facc[4 * i + 2] * scale_ab;
    if (gm1 < M && gn1 < N) c_out[static_cast<int64_t>(gm1) * ldc + gn1] = facc[4 * i + 3] * scale_ab;
  }
#else
  (void)tmap_a; (void)tmap_b; (void)sfa; (void)sfb; (void)scale_ab;
  (void)c_out; (void)M; (void)N; (void)K; (void)ldc;
#endif
}

// Fast PDL-aware scale transpose + 1.0f tail pad: `sfb[N, nb128]` -> `sfb_t[nb128, sfb_stride]`
// so native Block-128 FP8 GEMMs feed `k_hopper_fp8_wgmma_128x256_v2_sm90` via 1D TMA bulk loads.
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_hopper_transpose_sfb_pad_sm90(
    const float* CX_PDL_RESTRICT sfb_nk,
    float* CX_PDL_RESTRICT sfb_t,
    int N,
    int nb128,
    int sfb_stride) {
  pdl_wait();
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = nb128 * sfb_stride;
  for (int idx = tid; idx < total; idx += static_cast<int>(gridDim.x) * 256) {
    const int blk = idx / sfb_stride;
    const int n = idx - blk * sfb_stride;
    sfb_t[static_cast<size_t>(blk) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(n)] =
        (n < N) ? __ldg(sfb_nk + static_cast<size_t>(n) * static_cast<size_t>(nb128) + blk) : 1.0f;
  }
  pdl_launch_dependents();
}

// =================================================================================================
// 3. Warp-Specialized Hopper FlashAttention-3 (`D_QK=128, D_V=128`) & MLA (`D_QK=192, D_V=128`)
//    - 256 threads: WG0 Consumer (WGMMA f16 SS + RS online softmax) + WG1 TMA 2D Producer
//    - Harnesses Hopper's 228 KiB SMEM/SM: 3-stage K/V TMA ring + 128B swizzle + SMEM O buffer
//    - Zero-shuffle register-to-register `S -> P (__half2)` directly into `wgmma_m64n64k16_rs`!
//    - Strict 0 B spills, <= 96 regs/thread!
// =================================================================================================
template <int D_QK, int D_V, int KV_STAGES>
__global__ void __launch_bounds__(256, 1) k_hopper_fa3_mla_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_q,
    const __grid_constant__ HopperTensorMap tmap_k,
    const __grid_constant__ HopperTensorMap tmap_v,
    float* CX_PDL_RESTRICT o_out,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int q_pos_offset,
    float softmax_scale,
    bool causal) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert((D_QK % 64) == 0 && (D_V % 64) == 0, "FA3/MLA D_QK and D_V must be multiples of 64");
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kQkSlices = D_QK / 64;  // 2 for FA3 (128), 3 for MLA (192)
  constexpr int kVSlices = D_V / 64;    // 2 for D_V=128
  constexpr uint32_t kSliceBytes = kBr * 64u * 2u;  // 64 rows x 64 FP16 (128 B) = 8192 B

  struct alignas(1024) Fa3Smem {
    alignas(1024) __half Q[kQkSlices][kBr * 64];
    alignas(1024) __half K[KV_STAGES][kQkSlices][kBc * 64];
    alignas(1024) __half V[KV_STAGES][kVSlices][kBc * 64];
    alignas(16)   float O[kBr][D_V];
    alignas(8)    uint64_t q_bar;
    alignas(8)    uint64_t k_bar[KV_STAGES];
    alignas(8)    uint64_t v_bar[KV_STAGES];
    alignas(8)    uint64_t kv_empty_bar[KV_STAGES];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3Smem& sm = *reinterpret_cast<Fa3Smem*>(raw_smem);

  const int q_tile = static_cast<int>(blockIdx.x);
  const int head_q = static_cast<int>(blockIdx.y);
  const int q0 = q_tile * kBr;
  if (q0 >= seq_q || head_q >= n_heads_q) return;

  const int gqa_ratio = max(1, n_heads_q / max(1, n_heads_kv));
  const int head_kv = head_q / gqa_ratio;
  const int q_row_base = head_q * seq_q + q0;
  const int kv_row_base = head_kv * seq_kv;

  const int max_kv_pos = causal ? min(seq_kv, q_pos_offset + q0 + kBr) : seq_kv;
  const int n_kv_tiles = (max_kv_pos + kBc - 1) / kBc;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  // Zero SMEM output accumulator across all 256 threads during prologue.
  {
    float4* op4 = reinterpret_cast<float4*>(sm.O);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (kBr * D_V) / 4; i += 256) op4[i] = z4;
  }

  if (tid == 0) {
    mbarrier_init(&sm.q_bar, 1u);
#pragma unroll
    for (int s = 0; s < KV_STAGES; ++s) {
      mbarrier_init(&sm.k_bar[s], 1u);
      mbarrier_init(&sm.v_bar[s], 1u);
      mbarrier_init(&sm.kv_empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  if (wg == 1) {
    // ---- Producer Warp-Group: TMA 2D Q/K/V 128B-swizzled pipeline ----
    if (warp == 0 && elect_one_sync()) {
      mbarrier_arrive_expect_tx(&sm.q_bar, kSliceBytes * kQkSlices);
#pragma unroll
      for (int sl = 0; sl < kQkSlices; ++sl) {
        tma_load_2d(sm.Q[sl], &tmap_q, sl * 64, q_row_base, &sm.q_bar);
      }

      uint32_t empty_phase_mask = 0u;
      for (int jt = 0; jt < n_kv_tiles; ++jt) {
        const int st = jt % KV_STAGES;
        if (jt >= KV_STAGES) {
          mbarrier_wait_parity(&sm.kv_empty_bar[st], (empty_phase_mask >> st) & 1u);
          empty_phase_mask ^= (1u << st);
        }
        const int kv_row = kv_row_base + jt * kBc;
        mbarrier_arrive_expect_tx(&sm.k_bar[st], kSliceBytes * kQkSlices);
#pragma unroll
        for (int sl = 0; sl < kQkSlices; ++sl) {
          tma_load_2d(sm.K[st][sl], &tmap_k, sl * 64, kv_row, &sm.k_bar[st]);
        }
        mbarrier_arrive_expect_tx(&sm.v_bar[st], kSliceBytes * kVSlices);
#pragma unroll
        for (int sl = 0; sl < kVSlices; ++sl) {
          tma_load_2d(sm.V[st][sl], &tmap_v, sl * 64, kv_row, &sm.v_bar[st]);
        }
      }
    }
    return;
  }

  // ---- Consumer Warp-Group: WGMMA Q*K^T (SS) + Online Softmax + WGMMA P*V (RS, TransB=1) ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;
  const int abs_q0 = q_pos_offset + q0 + r0;
  const int abs_q1 = q_pos_offset + q0 + r1;

  float m_row0 = -INFINITY;
  float m_row1 = -INFINITY;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  mbarrier_wait_parity(&sm.q_bar, 0u);

  uint32_t kv_phase_mask = 0u;

  for (int jt = 0; jt < n_kv_tiles; ++jt) {
    const int st = jt % KV_STAGES;
    const int kv0 = jt * kBc;
    const uint32_t cur_phase = (kv_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.k_bar[st], cur_phase);

    // 1. S[64, 64] = Q[64, D_QK] * K[64, D_QK]^T via WGMMA FP16 SS (128B swizzle)
    float s_acc[32];
    wgmma_fence();
#pragma unroll
    for (int sl = 0; sl < kQkSlices; ++sl) {
      uint64_t dq = make_gmma_desc_sw128(sm.Q[sl], 1024u, 16u);
      uint64_t dk = make_gmma_desc_sw128(sm.K[st][sl], 1024u, 16u);
      wgmma_m64n64k16_f32_f16_ss_dyn<0, 0>(s_acc, dq, dk, sl != 0 ? 1 : 0);
#pragma unroll
      for (int ks = 1; ks < 4; ++ks) {
        dq = gmma_desc_advance_bytes(dq, 32);
        dk = gmma_desc_advance_bytes(dk, 32);
        wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq, dk);
      }
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();

    // 2. Apply scale, bounds + causal mask, and compute 4-lane warp row max!
    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = kv0 + (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      const bool ok00 = (c0 < seq_kv) && (!causal || c0 <= abs_q0);
      const bool ok01 = (c1 < seq_kv) && (!causal || c1 <= abs_q0);
      const bool ok10 = (c0 < seq_kv) && (!causal || c0 <= abs_q1);
      const bool ok11 = (c1 < seq_kv) && (!causal || c1 <= abs_q1);
      s_acc[4 * i + 0] = ok00 ? (s_acc[4 * i + 0] * softmax_scale) : -INFINITY;
      s_acc[4 * i + 1] = ok01 ? (s_acc[4 * i + 1] * softmax_scale) : -INFINITY;
      s_acc[4 * i + 2] = ok10 ? (s_acc[4 * i + 2] * softmax_scale) : -INFINITY;
      s_acc[4 * i + 3] = ok11 ? (s_acc[4 * i + 3] * softmax_scale) : -INFINITY;
      local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
      local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (m_row0 > -1e30f && new_m0 > -1e30f) ? __expf(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (m_row1 > -1e30f && new_m1 > -1e30f) ? __expf(m_row1 - new_m1) : 1.0f;

    // 3. Exponentiate & pack P directly into 4x4 RS __half2 operands (zero shuffles, zero SMEM!).
    uint32_t p_reg[4][4];
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int i0 = ks << 1;
      const int i1 = i0 + 1;
      const float p00 = (s_acc[4 * i0 + 0] > -1e30f) ? __expf(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
      const float p01 = (s_acc[4 * i0 + 1] > -1e30f) ? __expf(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
      const float p10 = (s_acc[4 * i0 + 2] > -1e30f) ? __expf(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
      const float p11 = (s_acc[4 * i0 + 3] > -1e30f) ? __expf(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
      const float p02 = (s_acc[4 * i1 + 0] > -1e30f) ? __expf(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
      const float p03 = (s_acc[4 * i1 + 1] > -1e30f) ? __expf(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
      const float p12 = (s_acc[4 * i1 + 2] > -1e30f) ? __expf(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
      const float p13 = (s_acc[4 * i1 + 3] > -1e30f) ? __expf(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p10, p11);
      const __half2 h2 = __floats2half2_rn(p02, p03);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // 4. Wait for V tile, then compute O += P * V via WGMMA FP16 RS (`TransB=1` N-major 128B swizzle).
    mbarrier_wait_parity(&sm.v_bar[st], cur_phase);
    kv_phase_mask ^= (1u << st);

#pragma unroll
    for (int vsl = 0; vsl < kVSlices; ++vsl) {
      wgmma_fence();
      uint64_t dv = make_gmma_desc_sw128(sm.V[st][vsl], 1024u, 16u);
      wgmma_m64n64k16_f32_f16_rs<0, 1>(s_acc, p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv);
      dv = gmma_desc_advance_bytes(dv, 2048);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(s_acc, p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv);
      dv = gmma_desc_advance_bytes(dv, 2048);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(s_acc, p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv);
      dv = gmma_desc_advance_bytes(dv, 2048);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(s_acc, p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv);
      wgmma_commit_group();
      wgmma_wait_group<0>();

      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        sm.O[r0][d0 + 0] = fmaf(sm.O[r0][d0 + 0], alpha0, s_acc[4 * i + 0]);
        sm.O[r0][d0 + 1] = fmaf(sm.O[r0][d0 + 1], alpha0, s_acc[4 * i + 1]);
        sm.O[r1][d0 + 0] = fmaf(sm.O[r1][d0 + 0], alpha1, s_acc[4 * i + 2]);
        sm.O[r1][d0 + 1] = fmaf(sm.O[r1][d0 + 1], alpha1, s_acc[4 * i + 3]);
      }
    }

    // Release K/V ring slot back to TMA producer.
    mbarrier_arrive(&sm.kv_empty_bar[st]);
  }

  pdl_launch_dependents();

  // 5. Final softmax normalization and store to o_out[head_q, q, d_v].
  const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int gq0 = q0 + r0;
  const int gq1 = q0 + r1;
  for (int vsl = 0; vsl < kVSlices; ++vsl) {
    const int d_base = vsl << 6;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d0 = d_base + (i << 3) + (t4 << 1);
      if (gq0 < seq_q) {
        const int64_t off0 = static_cast<int64_t>(head_q * seq_q + gq0) * D_V + d0;
        o_out[off0 + 0] = sm.O[r0][d0 + 0] * inv_l0;
        o_out[off0 + 1] = sm.O[r0][d0 + 1] * inv_l0;
      }
      if (gq1 < seq_q) {
        const int64_t off1 = static_cast<int64_t>(head_q * seq_q + gq1) * D_V + d0;
        o_out[off1 + 0] = sm.O[r1][d0 + 0] * inv_l1;
        o_out[off1 + 1] = sm.O[r1][d0 + 1] * inv_l1;
      }
    }
  }
#else
  (void)tmap_q; (void)tmap_k; (void)tmap_v; (void)o_out;
  (void)seq_q; (void)seq_kv; (void)n_heads_q; (void)n_heads_kv;
  (void)q_pos_offset; (void)softmax_scale; (void)causal;
#endif
}

// =================================================================================================
// 3b. Warp-Specialized Hopper FP8 E4M3 KV FlashAttention-3 (`D_QK=128, D_V=128`) &
//     MLA (`D_QK=192, D_V=128`) — Contiguous OR Paged KV via TMA 2D + `QGMMA.64x64x32.E4M3` + PDL
//     - Cuts KV bandwidth and SMEM footprint in half (FA3: 117 KiB, MLA: 133 KiB inside 228 KiB SMEM!)
//     - Supports per-head (`scale_block_tokens == 0`) or per-64-token block (`scale_block_tokens == 64`)
//       K/V dequantization scales and paged KV pools (`page_size % 64 == 0`).
//     - Strict 0 B stack / 0 B spills / <= 96 regs!
// =================================================================================================
template <int D_QK, int D_V, int KV_STAGES>
__global__ void __launch_bounds__(256, 1) k_hopper_fa3_mla_fp8kv_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_q,
    const __grid_constant__ HopperTensorMap tmap_k,
    const __grid_constant__ HopperTensorMap tmap_v,
    const int32_t* __restrict__ page_table,
    int page_size,
    const float* __restrict__ q_scales,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    int kv_scale_stride,
    int scale_block_tokens,
    float* CX_PDL_RESTRICT o_out,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int q_pos_offset,
    float softmax_scale,
    bool causal) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert((D_QK % 64) == 0 && (D_V == 128), "FP8-KV FA3/MLA specializes D_QK % 64 == 0, D_V == 128");
  constexpr int kBr = 64;
  constexpr int kBc = 64;
  constexpr int kQkSlices = D_QK / 64;   // 2 for FA3 (128), 3 for MLA (192)
  constexpr int kVSlices = D_V / 64;     // 2 for D_V=128
  constexpr uint32_t kSlice64Bytes = kBr * 64u;     // 4096 B (64B-swizzled E4M3)
  constexpr uint32_t kVRawBytes = kBc * 128u;       // 8192 B (128B-swizzled E4M3)

  struct alignas(1024) Fa3Fp8Smem {
    alignas(1024) uint8_t Q[kQkSlices][kBr * 64];
    alignas(1024) uint8_t K[KV_STAGES][kQkSlices][kBc * 64];
    alignas(1024) uint8_t V_raw[KV_STAGES][kBc * 128];
    alignas(1024) uint8_t V_t[KV_STAGES][kVSlices][kBc * 64];
    alignas(1024) uint8_t P[kBr * kBc];
    alignas(16)   float O[kBr][D_V];
    alignas(8)    uint64_t q_bar;
    alignas(8)    uint64_t k_bar[KV_STAGES];
    alignas(8)    uint64_t v_raw_bar[KV_STAGES];
    alignas(8)    uint64_t v_bar[KV_STAGES];
    alignas(8)    uint64_t kv_empty_bar[KV_STAGES];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3Fp8Smem& sm = *reinterpret_cast<Fa3Fp8Smem*>(raw_smem);

  const int q_tile = static_cast<int>(blockIdx.x);
  const int head_q = static_cast<int>(blockIdx.y);
  const int q0 = q_tile * kBr;
  if (q0 >= seq_q || head_q >= n_heads_q) return;

  const int gqa_ratio = max(1, n_heads_q / max(1, n_heads_kv));
  const int head_kv = head_q / gqa_ratio;
  const int q_row_base = head_q * seq_q + q0;

  const int max_kv_pos = causal ? min(seq_kv, q_pos_offset + q0 + kBr) : seq_kv;
  const int n_kv_tiles = (max_kv_pos + kBc - 1) / kBc;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  {
    float4* op4 = reinterpret_cast<float4*>(sm.O);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (kBr * D_V) / 4; i += 256) op4[i] = z4;
  }

  if (tid == 0) {
    mbarrier_init(&sm.q_bar, 1u);
#pragma unroll
    for (int s = 0; s < KV_STAGES; ++s) {
      mbarrier_init(&sm.k_bar[s], 1u);
      mbarrier_init(&sm.v_raw_bar[s], 1u);
      mbarrier_init(&sm.v_bar[s], 128u);
      mbarrier_init(&sm.kv_empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  if (wg == 1) {
    // ---- Producer WG1: TMA 2D Q/K/V_raw + in-SMEM V_raw[64, 128] -> V_t[2][64, 64] transpose ----
    if (warp == 0 && elect_one_sync()) {
      mbarrier_arrive_expect_tx(&sm.q_bar, kSlice64Bytes * kQkSlices);
#pragma unroll
      for (int sl = 0; sl < kQkSlices; ++sl) {
        tma_load_2d(sm.Q[sl], &tmap_q, sl * 64, q_row_base, &sm.q_bar);
      }
    }

    uint32_t empty_phase_mask = 0u;
    uint32_t vraw_phase_mask = 0u;
    const int d = wtid;
    const int vsl = d >> 6;
    const int d_loc = d & 63;

    for (int jt = 0; jt < n_kv_tiles; ++jt) {
      const int st = jt % KV_STAGES;
      if (jt >= KV_STAGES) {
        mbarrier_wait_parity(&sm.kv_empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }
      const int kv0 = jt * kBc;
      int kv_row = head_kv * seq_kv + kv0;
      if (page_table != nullptr && page_size >= kBc) {
        const int logical_page = kv0 / page_size;
        const int in_page = kv0 - logical_page * page_size;
        const int phys_page = __ldg(page_table + logical_page);
        kv_row = (phys_page * n_heads_kv + head_kv) * page_size + in_page;
      }

      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.k_bar[st], kSlice64Bytes * kQkSlices);
#pragma unroll
        for (int sl = 0; sl < kQkSlices; ++sl) {
          tma_load_2d(sm.K[st][sl], &tmap_k, sl * 64, kv_row, &sm.k_bar[st]);
        }
        mbarrier_arrive_expect_tx(&sm.v_raw_bar[st], kVRawBytes);
        tma_load_2d(sm.V_raw[st], &tmap_v, 0, kv_row, &sm.v_raw_bar[st]);
      }

      // Wait for TMA V_raw[st] and transpose into 64B-swizzled K-major V_t[st][vsl][d_loc, k].
      mbarrier_wait_parity(&sm.v_raw_bar[st], (vraw_phase_mask >> st) & 1u);
      vraw_phase_mask ^= (1u << st);

#pragma unroll
      for (int k = 0; k < kBc; k += 4) {
        const uint8_t b0 = (kv0 + k + 0 < seq_kv) ? sm.V_raw[st][gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k + 0), static_cast<uint32_t>(d))] : 0u;
        const uint8_t b1 = (kv0 + k + 1 < seq_kv) ? sm.V_raw[st][gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k + 1), static_cast<uint32_t>(d))] : 0u;
        const uint8_t b2 = (kv0 + k + 2 < seq_kv) ? sm.V_raw[st][gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k + 2), static_cast<uint32_t>(d))] : 0u;
        const uint8_t b3 = (kv0 + k + 3 < seq_kv) ? sm.V_raw[st][gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k + 3), static_cast<uint32_t>(d))] : 0u;
        const uint32_t packed4 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                 (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
        const uint32_t dst_off = gmma_swizzle_offset(static_cast<uint32_t>((d_loc << 6) | k),
                                                     GmmaSwizzleMode::Swizzle64B);
        *reinterpret_cast<uint32_t*>(sm.V_t[st][vsl] + dst_off) = packed4;
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.v_bar[st]);
    }
    return;
  }

  // ---- Consumer WG0: QGMMA.64x64x32.E4M3 for Q*K^T & P*V_t + Online Softmax ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;
  const int abs_q0 = q_pos_offset + q0 + r0;
  const int abs_q1 = q_pos_offset + q0 + r1;

  const float q_sc = q_scales ? __ldg(q_scales + head_q) : 1.0f;
  float m_row0 = -INFINITY;
  float m_row1 = -INFINITY;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  mbarrier_wait_parity(&sm.q_bar, 0u);
  const uint64_t desc_p = make_gmma_desc_sw64(sm.P, 512u, 16u);

  uint32_t kv_phase_mask = 0u;

  for (int jt = 0; jt < n_kv_tiles; ++jt) {
    const int st = jt % KV_STAGES;
    const int kv0 = jt * kBc;
    const uint32_t cur_phase = (kv_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.k_bar[st], cur_phase);

    // 1. S[64, 64] = Q_e4m3[64, D_QK] * K_e4m3[64, D_QK]^T via QGMMA.64x64x32.E4M3 (64B swizzle)
    float s_acc[32];
    wgmma_fence();
#pragma unroll
    for (int sl = 0; sl < kQkSlices; ++sl) {
      uint64_t dq = make_gmma_desc_sw64(sm.Q[sl], 512u, 16u);
      uint64_t dk = make_gmma_desc_sw64(sm.K[st][sl], 512u, 16u);
      wgmma_m64n64k32_f32_e4m3_ss_dyn(s_acc, dq, dk, sl != 0 ? 1 : 0);
      dq = gmma_desc_advance_bytes(dq, 32);
      dk = gmma_desc_advance_bytes(dk, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(s_acc, dq, dk);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();

    // Per-head or per-block K/V scales
    const int sc_idx = (scale_block_tokens > 0) ? (kv0 / scale_block_tokens) : 0;
    const float k_sc = k_scales ? __ldg(k_scales + head_kv * kv_scale_stride + sc_idx) : 1.0f;
    const float v_sc = v_scales ? __ldg(v_scales + head_kv * kv_scale_stride + sc_idx) : 1.0f;
    const float qk_scale = softmax_scale * q_sc * k_sc;

    // 2. Online softmax max
    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = kv0 + (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      const bool ok00 = (c0 < seq_kv) && (!causal || c0 <= abs_q0);
      const bool ok01 = (c1 < seq_kv) && (!causal || c1 <= abs_q0);
      const bool ok10 = (c0 < seq_kv) && (!causal || c0 <= abs_q1);
      const bool ok11 = (c1 < seq_kv) && (!causal || c1 <= abs_q1);
      s_acc[4 * i + 0] = ok00 ? (s_acc[4 * i + 0] * qk_scale) : -INFINITY;
      s_acc[4 * i + 1] = ok01 ? (s_acc[4 * i + 1] * qk_scale) : -INFINITY;
      s_acc[4 * i + 2] = ok10 ? (s_acc[4 * i + 2] * qk_scale) : -INFINITY;
      s_acc[4 * i + 3] = ok11 ? (s_acc[4 * i + 3] * qk_scale) : -INFINITY;
      local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
      local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (m_row0 > -1e30f && new_m0 > -1e30f) ? __expf(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (m_row1 > -1e30f && new_m1 > -1e30f) ? __expf(m_row1 - new_m1) : 1.0f;

    // 3. Exponentiate and quantize P -> 64B-swizzled SMEM `sm.P` (scaled by 256.0 for full E4M3 range).
    constexpr float kPScale = 256.0f;
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p00 = (s_acc[4 * i + 0] > -1e30f) ? __expf(s_acc[4 * i + 0] - new_m0) : 0.0f;
      const float p01 = (s_acc[4 * i + 1] > -1e30f) ? __expf(s_acc[4 * i + 1] - new_m0) : 0.0f;
      const float p10 = (s_acc[4 * i + 2] > -1e30f) ? __expf(s_acc[4 * i + 2] - new_m1) : 0.0f;
      const float p11 = (s_acc[4 * i + 3] > -1e30f) ? __expf(s_acc[4 * i + 3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01);
      local_sum1 += (p10 + p11);
      const int c_loc = (i << 3) + (t4 << 1);
      const uint16_t e0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(p00 * kPScale, p01 * kPScale);
      const uint16_t e1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(p10 * kPScale, p11 * kPScale);
      *reinterpret_cast<uint16_t*>(
          sm.P + gmma_swizzle_offset(static_cast<uint32_t>((r0 << 6) | c_loc), GmmaSwizzleMode::Swizzle64B)) = e0;
      *reinterpret_cast<uint16_t*>(
          sm.P + gmma_swizzle_offset(static_cast<uint32_t>((r1 << 6) | c_loc), GmmaSwizzleMode::Swizzle64B)) = e1;
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // Make WG0's `sm.P` stores visible to the async WGMMA proxy using named barrier 1 (128 threads only!).
    fence_proxy_async_shared_cta();
    asm volatile("bar.sync 1, 128;\n" ::: "memory");

    // 4. Wait for V_t[st], then compute O += (P_e4m3 * V_t_e4m3) * (v_sc / 256.0f) via QGMMA.64x64x32.E4M3!
    mbarrier_wait_parity(&sm.v_bar[st], cur_phase);
    kv_phase_mask ^= (1u << st);
    const float pv_scale = v_sc * (1.0f / kPScale);

#pragma unroll
    for (int vsl = 0; vsl < kVSlices; ++vsl) {
      wgmma_fence();
      uint64_t dp = desc_p;
      uint64_t dv = make_gmma_desc_sw64(sm.V_t[st][vsl], 512u, 16u);
      wgmma_m64n64k32_f32_e4m3_ss<0>(s_acc, dp, dv);
      dp = gmma_desc_advance_bytes(dp, 32);
      dv = gmma_desc_advance_bytes(dv, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(s_acc, dp, dv);
      wgmma_commit_group();
      wgmma_wait_group<0>();

      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        sm.O[r0][d0 + 0] = fmaf(sm.O[r0][d0 + 0], alpha0, s_acc[4 * i + 0] * pv_scale);
        sm.O[r0][d0 + 1] = fmaf(sm.O[r0][d0 + 1], alpha0, s_acc[4 * i + 1] * pv_scale);
        sm.O[r1][d0 + 0] = fmaf(sm.O[r1][d0 + 0], alpha1, s_acc[4 * i + 2] * pv_scale);
        sm.O[r1][d0 + 1] = fmaf(sm.O[r1][d0 + 1], alpha1, s_acc[4 * i + 3] * pv_scale);
      }
    }

    // Prevent WAR on `sm.P` across WG0 warps before next iteration overwrites `sm.P`.
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    mbarrier_arrive(&sm.kv_empty_bar[st]);
  }

  pdl_launch_dependents();

  const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int gq0 = q0 + r0;
  const int gq1 = q0 + r1;
  for (int vsl = 0; vsl < kVSlices; ++vsl) {
    const int d_base = vsl << 6;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d0 = d_base + (i << 3) + (t4 << 1);
      if (gq0 < seq_q) {
        const int64_t off0 = static_cast<int64_t>(head_q * seq_q + gq0) * D_V + d0;
        o_out[off0 + 0] = sm.O[r0][d0 + 0] * inv_l0;
        o_out[off0 + 1] = sm.O[r0][d0 + 1] * inv_l0;
      }
      if (gq1 < seq_q) {
        const int64_t off1 = static_cast<int64_t>(head_q * seq_q + gq1) * D_V + d0;
        o_out[off1 + 0] = sm.O[r1][d0 + 0] * inv_l1;
        o_out[off1 + 1] = sm.O[r1][d0 + 1] * inv_l1;
      }
    }
  }
#else
  (void)tmap_q; (void)tmap_k; (void)tmap_v; (void)page_table; (void)page_size;
  (void)q_scales; (void)k_scales; (void)v_scales; (void)kv_scale_stride; (void)scale_block_tokens;
  (void)o_out; (void)seq_q; (void)seq_kv; (void)n_heads_q; (void)n_heads_kv;
  (void)q_pos_offset; (void)softmax_scale; (void)causal;
#endif
}

// =================================================================================================
// 4. Hopper sm_90a MoE Grouped FP8 E4M3 WGMMA (+ Fused SwiGLU Option) + TMA Expert Slabs + PDL
//    Covers all 5 MoE model families (Qwen4Exp, Mistral5, Gemma4Moe, DeepSeekV41, HyV4Flash).
//    Stacked expert slab layout [E * N, K] enables a SINGLE 2D TMA map for all experts!
// =================================================================================================
struct HopperMoeGroupTile {
  int32_t expert_id;
  int32_t tok_start;   // Starting row inside sorted activation buffer [total_toks, K]
  int32_t tok_count;   // Number of valid tokens in this tile (1..64)
  int32_t n_tile_off;  // Output column offset (multiple of 64) within [0, N)
};

template <bool FUSE_SWIGLU>
__global__ void __launch_bounds__(256, 2) k_hopper_moe_grouped_fp8_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_x,
    const __grid_constant__ HopperTensorMap tmap_w_gate,
    const __grid_constant__ HopperTensorMap tmap_w_up,
    const HopperMoeGroupTile* CX_PDL_RESTRICT tiles,
    int n_tiles,
    const float* __restrict__ expert_scale_gate,
    const float* __restrict__ expert_scale_up,
    float* CX_PDL_RESTRICT y_out,
    int N,
    int K,
    int ldy) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 3;
  constexpr uint32_t kBytesA = 64u * 128u;
  constexpr uint32_t kBytesB = 64u * 128u;
  constexpr uint32_t kTxStage = FUSE_SWIGLU ? (kBytesA + 2u * kBytesB) : (kBytesA + kBytesB);

  struct alignas(1024) MoeSmem {
    alignas(1024) uint8_t X[kStages][64 * 128];
    alignas(1024) uint8_t Wg[kStages][64 * 128];
    alignas(1024) uint8_t Wu[FUSE_SWIGLU ? kStages : 1][FUSE_SWIGLU ? (64 * 128) : 16];
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  MoeSmem& sm = *reinterpret_cast<MoeSmem*>(raw_smem);

  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= n_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  const HopperMoeGroupTile tg = tiles[tile_idx];
  const int n_kblks = K >> 7;
  if (tg.tok_count <= 0 || n_kblks <= 0) return;
  const int w_row_off = tg.expert_id * N + tg.n_tile_off;

  if (wg == 1) {
    if (warp == 0 && elect_one_sync()) {
      uint32_t empty_phase_mask = 0u;
      for (int blk = 0; blk < n_kblks; ++blk) {
        const int st = blk % kStages;
        if (blk >= kStages) {
          mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
          empty_phase_mask ^= (1u << st);
        }
        mbarrier_arrive_expect_tx(&sm.full_bar[st], kTxStage);
        tma_load_2d(sm.X[st], &tmap_x, blk << 7, tg.tok_start, &sm.full_bar[st]);
        tma_load_2d(sm.Wg[st], &tmap_w_gate, blk << 7, w_row_off, &sm.full_bar[st]);
        if constexpr (FUSE_SWIGLU) {
          tma_load_2d(sm.Wu[st], &tmap_w_up, blk << 7, w_row_off, &sm.full_bar[st]);
        }
      }
    }
    return;
  }

  // Consumer WG0: runs FP8 WGMMA for Gate (and fused Up when FUSE_SWIGLU=true) with K=128 FP32 promotion!
  float acc_tmp[32];
  float acc_g[32];
  float acc_u[FUSE_SWIGLU ? 32 : 1];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc_g[i] = 0.0f;
  if constexpr (FUSE_SWIGLU) {
#pragma unroll
    for (int i = 0; i < 32; ++i) acc_u[i] = 0.0f;
  } else {
    acc_u[0] = 0.0f;
  }

  uint32_t full_phase_mask = 0u;
  constexpr int kParts = FUSE_SWIGLU ? 2 : 1;
  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk % kStages;
    mbarrier_wait_parity(&sm.full_bar[st], (full_phase_mask >> st) & 1u);
    full_phase_mask ^= (1u << st);

    const uint64_t dx0 = make_gmma_desc_sw128(sm.X[st], 1024u, 16u);
    const uint64_t dg0 = make_gmma_desc_sw128(sm.Wg[st], 1024u, 16u);
    uint64_t du0 = 0ull;
    if constexpr (FUSE_SWIGLU) du0 = make_gmma_desc_sw128(sm.Wu[st], 1024u, 16u);

#pragma unroll 1
    for (int part = 0; part < kParts; ++part) {
      wgmma_fence();
      uint64_t dx = dx0;
      uint64_t dw = (part == 0) ? dg0 : du0;
      wgmma_m64n64k32_f32_e4m3_ss<0>(acc_tmp, dx, dw);
#pragma unroll
      for (int ks = 1; ks < 4; ++ks) {
        dx = gmma_desc_advance_bytes(dx, 32);
        dw = gmma_desc_advance_bytes(dw, 32);
        wgmma_m64n64k32_f32_e4m3_ss<1>(acc_tmp, dx, dw);
      }
      wgmma_commit_group();
      wgmma_wait_group<0>();
      if (part == 0) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_g[i] += acc_tmp[i];
      } else if constexpr (FUSE_SWIGLU) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_u[i] += acc_tmp[i];
      }
    }
    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  const float sg = expert_scale_gate ? __ldg(expert_scale_gate + tg.expert_id) : 1.0f;
  const float su = (FUSE_SWIGLU && expert_scale_up) ? __ldg(expert_scale_up + tg.expert_id) : 1.0f;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = tg.n_tile_off + (i << 3) + (t4 << 1);
    const int c1 = c0 + 1;
    if (r0 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r0) * ldy;
      if (c0 < N) {
        const float gv = acc_g[4 * i + 0] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (acc_u[4 * i + 0] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = acc_g[4 * i + 1] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (acc_u[4 * i + 1] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
    if (r1 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r1) * ldy;
      if (c0 < N) {
        const float gv = acc_g[4 * i + 2] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (acc_u[4 * i + 2] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = acc_g[4 * i + 3] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (acc_u[4 * i + 3] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
  }
#else
  (void)tmap_x; (void)tmap_w_gate; (void)tmap_w_up; (void)tiles; (void)n_tiles;
  (void)expert_scale_gate; (void)expert_scale_up; (void)y_out; (void)N; (void)K; (void)ldy;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
