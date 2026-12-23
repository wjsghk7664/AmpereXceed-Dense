#include "cli/axd_kcheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/ggml_types.h"
#include "engine/hybrid_engine.h"
#include "fitq/fitq_dense_model.h"
#include "kern/cpu_fitq1_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_tp2_collective.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "plan/dense_planner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"
#include "ref/dense_ref.h"
#include "spec/batch_scheduler.h"
#include "spec/speculative.h"

namespace axd::cli {

namespace {

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  return (aa > 1e-30 && bb > 1e-30) ? (ab / (std::sqrt(aa) * std::sqrt(bb))) : 1.0;
}

double kl_divergence_logits(const float* p_logits, const float* q_logits, int V) {
  float mp = -1e38f, mq = -1e38f;
  for (int i = 0; i < V; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double sp = 0.0, sq = 0.0;
  for (int i = 0; i < V; ++i) {
    sp += std::exp(static_cast<double>(p_logits[i] - mp));
    sq += std::exp(static_cast<double>(q_logits[i] - mq));
  }
  const double log_zp = mp + std::log(sp);
  const double log_zq = mq + std::log(sq);
  double kl = 0.0;
  for (int i = 0; i < V; ++i) {
    const double lp = p_logits[i] - log_zp;
    const double lq = q_logits[i] - log_zq;
    const double p = std::exp(lp);
    if (p > 1e-15) kl += p * (lp - lq);
  }
  return std::max(0.0, kl);
}

}  // namespace

int run_gpu_kcheck(int device) {
  int failures = 0;
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  std::printf("================================================================================\n");
  std::printf(" AmpereXceed-Dense Hardware & Kernel Verification (`axd kcheck`)\n");
  std::printf(" Device %d: %s (sm_%d%d, %zu MiB VRAM, AVX2=%s)\n",
              device, prop.name, prop.major, prop.minor,
              prop.totalGlobalMem / (1024 * 1024),
              kern::cpu::host_has_avx2_fma() ? "ON" : "OFF");
  std::printf("================================================================================\n");

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  // ---- Suite 1: All 6 FITQ-128 Tiers (Encoder SQNR + AVX2 Bit-Invariance + Volta sm_70 FP16 WMMA + dp4a + sm_86 IMMA) ----
  const int N = 128;
  const int K = 512;
  const int M = 16;
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (float& v : w_f32) v = nd(rng);
  for (float& v : x_f32) v = nd(rng) * 8.0f;

  float *d_x = nullptr, *d_y_imma = nullptr, *d_y_wmma = nullptr, *d_y_dp4a = nullptr, *d_y_exact = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  (void)cudaMalloc(&d_x, x_f32.size() * sizeof(float));
  (void)cudaMalloc(&d_y_imma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_dp4a, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_exact, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_xq, static_cast<size_t>(M) * (K / 128) * sizeof(kern::gpu::FitqAct128));
  (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(float));
  (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M) * (K / 128) * sizeof(float));
  (void)cudaMalloc(&d_x_rot_f16, static_cast<size_t>(M) * K * sizeof(__half));
  (void)cudaMemcpy(d_x, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
  kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);

  const uint32_t fitq_types[6] = {58, 59, 60, 61, 62, 63};
  const double min_sqnr[6] = {9.5, 12.0, 14.8, 18.0, 21.0, 26.8};

  for (int ti = 0; ti < 6; ++ti) {
    const uint32_t tp = fitq_types[ti];
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    const int rc = fitq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    // Golden reference dequantized matmul
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_deq(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row_deq[k]) * x_f32[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    // CPU AVX2 M=16 batched vs M=1 row-by-row strict bit invariance (BOTH Exact FP32 FMA & Fast vpmaddubsw INT8!)
    std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(M) * N, 0.0f);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_avx_m16.data(), N, false, /*exact_fp32=*/true);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false);
    for (int m = 0; m < M; ++m) {
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_avx_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/true);
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_i8_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/false);
    }
    float max_batch_invar_diff = 0.0f;
    float max_avx_vs_ref_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_i8_m16[i] - y_i8_m1[i]));
      max_avx_vs_ref_diff = std::max(max_avx_vs_ref_diff, std::fabs(y_avx_m16[i] - y_ref[i]));
    }
    const double cos_avx_i8 = cosine_similarity(y_i8_m16, y_ref);

    // GPU Exact FP32, dp4a, and sm_86 INT8 IMMA Tensor Core (mma.m16n8k32.u8.s8)
    uint8_t* d_w = nullptr;
    uint8_t* d_w_sp = nullptr;
    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(tp, w_q.data(), rb, w_sp.data(), N, K / 128);
    (void)cudaMalloc(&d_w, w_q.size() + 64);
    (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
    (void)cudaMemset(d_w + w_q.size(), 0, 64);
    (void)cudaMemset(d_w_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(d_w, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);

    float *d_y_sp_m16 = nullptr, *d_y_sp_m1 = nullptr, *d_y_sp8_imma = nullptr, *d_y_sp8_dp4a = nullptr;
    (void)cudaMalloc(&d_y_sp_m16, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp_m1, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_imma, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_dp4a, static_cast<size_t>(M) * N * sizeof(float));

    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_exact, N, false, /*exact_fp32=*/true, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_dp4a, N, false, /*exact_fp32=*/false, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_imma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_wmma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true);
    // Native Ampere sm_86 coalesced `FITQ-SP8` IMMA (`M=16`) + `FITQ-SP8` dp4a (`M=1, 4`) parity check:
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, d_xq, nullptr, nullptr,
                                        M, d_y_sp8_imma, N, false, false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; m += 4) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, d_xq + static_cast<size_t>(m) * (K / 128),
                                          nullptr, nullptr, 4, d_y_sp8_dp4a + static_cast<size_t>(m) * N, N,
                                          false, false, /*allow_tc=*/false, nullptr,
                                          /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    }
    // FITQ-SP + Volta m8n8k4 Tensor Core: M=16 (NP=2) vs 16 x M=1 (NP=1) strict batch invariance!
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, nullptr, nullptr, nullptr,
                                        M, d_y_sp_m16, N, false, false, true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; ++m) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, nullptr, nullptr, nullptr,
                                          1, d_y_sp_m1 + static_cast<size_t>(m) * N, N,
                                          false, false, true, d_x_rot_f16 + static_cast<size_t>(m) * K,
                                          /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    }
    (void)cudaDeviceSynchronize();

    std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_imma(y_ref.size()), h_wmma(y_ref.size());
    std::vector<float> h_sp_m16(y_ref.size()), h_sp_m1(y_ref.size()), h_sp8_imma(y_ref.size()), h_sp8_dp4a(y_ref.size());
    (void)cudaMemcpy(h_exact.data(), d_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_dp4a.data(), d_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_imma.data(), d_y_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_wmma.data(), d_y_wmma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m16.data(), d_y_sp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m1.data(), d_y_sp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_imma.data(), d_y_sp8_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_dp4a.data(), d_y_sp8_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_w);
    (void)cudaFree(d_w_sp);
    (void)cudaFree(d_y_sp_m16);
    (void)cudaFree(d_y_sp_m1);
    (void)cudaFree(d_y_sp8_imma);
    (void)cudaFree(d_y_sp8_dp4a);

    float max_gpu_exact_diff = 0.0f;
    float max_sp_vs_ref_diff = 0.0f;
    float max_sp_invar_diff = 0.0f;
    float max_sp8_imma_vs_dp4a = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_gpu_exact_diff = std::max(max_gpu_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
      max_sp_vs_ref_diff = std::max(max_sp_vs_ref_diff, std::fabs(h_sp_m16[i] - y_ref[i]));
      max_sp_invar_diff = std::max(max_sp_invar_diff, std::fabs(h_sp_m16[i] - h_sp_m1[i]));
      max_sp8_imma_vs_dp4a = std::max(max_sp8_imma_vs_dp4a, std::fabs(h_sp8_imma[i] - h_sp8_dp4a[i]));
    }
    const double cos_tc = cosine_similarity(h_imma, y_ref);
    const double cos_wmma = cosine_similarity(h_wmma, y_ref);
    const double cos_sp = cosine_similarity(h_sp_m16, y_ref);
    const double cos_sp8_imma = cosine_similarity(h_sp8_imma, y_ref);
    const double cos_sp8_dp4a = cosine_similarity(h_sp8_dp4a, y_ref);

    const bool ok = (rc == 0) &&
                    (sqnr >= min_sqnr[ti]) &&
                    (max_batch_invar_diff == 0.0f) &&
                    (max_avx_vs_ref_diff < 1e-4f) &&
                    (cos_avx_i8 > 0.99992) &&
                    (max_gpu_exact_diff < 1e-4f) &&
                    (cos_tc > 0.99992) &&
                    (cos_wmma > 0.999995) &&
                    (cos_sp > 0.999995) &&
                    (cos_sp8_imma > 0.99992) &&
                    (cos_sp8_dp4a > 0.99992) &&
                    (max_sp8_imma_vs_dp4a < 2e-4f) &&
                    (max_sp_invar_diff == 0.0f);
    if (!ok) ++failures;
    std::printf(" [%s] %-10s SQNR=%5.2f dB | SP8-IMMA cos=%.7f (vs dp4a=%.1e) | SP-m8n8k4 cos=%.7f (M1/M16=%.1e)\n",
                ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                sqnr, cos_sp8_imma, max_sp8_imma_vs_dp4a, cos_sp, max_sp_invar_diff);
  }

  // Also test M = 140 Strip-Unpacked Prefill Tensor Core (`k_wmma_gemm_f16_sm70` 128x128x32 & `k_imma_gemm_u8_sm86` 64x64)!
  {
    const int M_pf = 140;  // Non-multiple of 128 & 64 to exercise boundary predicates + multi-strip unpacking!
    std::vector<float> x_pf(static_cast<size_t>(M_pf) * K);
    for (float& v : x_pf) v = nd(rng) * 5.0f;
    const size_t rb = vx::quant::row_bytes(62, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    (void)fitq128_encode_f32(device, 62, w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(62, w_q.data(), rb, w_sp.data(), N, K / 128);

    float *dx64 = nullptr, *dy64 = nullptr, *dy64_wmma = nullptr;
    __half* dxr64 = nullptr;
    kern::gpu::FitqAct128* dxq64 = nullptr;
    uint8_t *dw64 = nullptr, *dw64_sp = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = static_cast<size_t>(K) * sizeof(__half) * 128;
    (void)cudaMalloc(&dx64, x_pf.size() * sizeof(float));
    (void)cudaMalloc(&dy64, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dy64_wmma, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dxq64, static_cast<size_t>(M_pf) * (K / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dxr64, x_pf.size() * sizeof(__half));
    (void)cudaMalloc(&dw64, w_q.size() + 64);
    (void)cudaMalloc(&dw64_sp, w_sp.size() + 64);
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMemset(dw64 + w_q.size(), 0, 64);
    (void)cudaMemset(dw64_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(dx64, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dx64, K, M_pf, K, dxq64, nullptr, nullptr, dxr64);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        M_pf, dy64, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    // Also exercise `k_fitq_sp8_imma_sm86<MTILE=32>` (`M=28`, Wide SpecTree offload path!) vs exact reference:
    float* dy32 = nullptr;
    (void)cudaMalloc(&dy32, static_cast<size_t>(28) * N * sizeof(float));
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        28, dy32, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        nullptr, 0, /*fitq_sp=*/true);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, nullptr, nullptr, nullptr,
                                        M_pf, dy64_wmma, N, false, false, true, dxr64, /*force_wmma_fp16=*/true,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    (void)cudaDeviceSynchronize();
    std::vector<float> hy64(static_cast<size_t>(M_pf) * N), hy64_wmma(static_cast<size_t>(M_pf) * N), href64(static_cast<size_t>(M_pf) * N);
    std::vector<float> hy32(static_cast<size_t>(28) * N), href32(static_cast<size_t>(28) * N);
    (void)cudaMemcpy(hy64.data(), dy64, hy64.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy64_wmma.data(), dy64_wmma, hy64_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy32.data(), dy32, hy32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(dy32);
    kern::cpu::dense_linear_cpu(62, w_q.data(), rb, 0, N, K, x_pf.data(), K, M_pf, href64.data(), N, false, /*exact_fp32=*/true);
    std::copy(href64.begin(), href64.begin() + static_cast<std::ptrdiff_t>(href32.size()), href32.begin());
    const double cos64 = cosine_similarity(hy64, href64);
    const double cos32 = cosine_similarity(hy32, href32);
    const double cos64_wmma = cosine_similarity(hy64_wmma, href64);
    const bool ok64 = (cos64 > 0.99992) && (cos32 > 0.99992) && (cos64_wmma > 0.999995);
    if (!ok64) ++failures;
    std::printf(" [%s] FITQ-SP8 Tensor Core (M=28/M=%d): Ampere SP8-IMMA cos=%.7f / %.7f | Volta WMMA cos=%.7f\n",
                ok64 ? "PASS" : "FAIL", M_pf, cos32, cos64, cos64_wmma);
    (void)cudaFree(dx64); (void)cudaFree(dy64); (void)cudaFree(dy64_wmma);
    (void)cudaFree(dxq64); (void)cudaFree(dxr64); (void)cudaFree(dw64); (void)cudaFree(dw64_sp); (void)cudaFree(d_scratch);
  }

  (void)cudaFree(d_x); (void)cudaFree(d_y_imma); (void)cudaFree(d_y_wmma); (void)cudaFree(d_y_dp4a);
  (void)cudaFree(d_y_exact); (void)cudaFree(d_xq); (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_x_rot_f16);

  // ---- Suite 2: End-to-End Heterogeneous Gemma-4-Topology 3-Way Hybrid + SWA Ring Wrap + B=16 Speculative Tree ----
  {
    // 4 layers: L0, L1 Local SWA (window=8, D=256), L2, L3 Global Unified K==V (D=512, p-RoPE=128), GeGLU, 4-Norm, QK-Norm!
    // n_ff = 1536 (12 FITQ-128 blocks -> forced 3-Way split: 4 VRAM blocks + 4 PCIe DMA blocks + 4 CPU AVX2 blocks!)
    auto synth = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                 /*fitq_type=*/62, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan forced_plan{};
    forced_plan.attn_layers_in_vram = 4;
    forced_plan.pinned_head_vram_bytes = synth.spec.bytes_head + synth.spec.bytes_norms;
    forced_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      forced_plan.layers[l].layer_idx = l;
      forced_plan.layers[l].attn_in_vram = true;
      forced_plan.layers[l].total_ffn_blocks128 = 12;
      forced_plan.layers[l].vram_ffn_blocks128 = 4;  // 512 neurons Static GPU VRAM
      forced_plan.layers[l].dma_ffn_blocks128 = 4;   // 512 neurons Async PCIe Ping-Pong H2D DMA
      forced_plan.layers[l].cpu_ffn_blocks128 = 4;   // 512 neurons Multi-Core 8-Wide AVX2 Zero-Copy
    }

    // 2a) Golden CPU FP32 vs v0.2 3-Way Hybrid Engine (INT8 KV + Dual-NUMA vpmaddubsw INT8-AVX2 + Exact Gemma-4 v_norm/layer_scalar!)
    ref::GoldenCpuReference golden(synth, 128, /*kv_int8=*/true);
    engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = 128;
    ecfg.cpu_threads = 4;
    ecfg.exact_fp32_fitq = false;  // Fast INT8 IMMA / dp4a + vpmaddubsw INT8-AVX2 + INT8 KV mode!
    ecfg.allow_imma = true;
    engine::HybridDenseEngine eng(synth, forced_plan, ecfg);

    const std::vector<int32_t> seq_tokens = {
        3, 17, 42, 9, 17, 42, 9, 88, 17, 42, 9, 88, 5, 19, 23, 64, 17, 42, 9, 88, 5, 19, 101, 77
    };
    double max_kl = 0.0;
    int greedy_matches = 0;
    std::vector<float> ref_logits(256), hyb_logits(256);
    for (size_t t = 0; t < seq_tokens.size(); ++t) {
      golden.forward_token(seq_tokens[t], ref_logits.data());
      const int32_t hyb_top = eng.decode_one(seq_tokens[t], hyb_logits.data());
      const int32_t ref_top = static_cast<int32_t>(
          std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
      if (hyb_top == ref_top) ++greedy_matches;
      max_kl = std::max(max_kl, kl_divergence_logits(ref_logits.data(), hyb_logits.data(), 256));
    }
    const bool ok_gold = (max_kl < 1.5e-3) && (greedy_matches >= static_cast<int>(seq_tokens.size()) - 1);
    if (!ok_gold) ++failures;
    std::printf(" [%s] 3-Way Hybrid Gemma-4 (SWA Ring Wrap + Global K==V + p-RoPE + 4-Norm + GeGLU): max_KL=%.2e, greedy=%d/%zu\n",
                ok_gold ? "PASS" : "FAIL", max_kl, greedy_matches, seq_tokens.size());

    // 2b) Chunked Prefill (M=24 > 16 -> triggers double-buffered H2D streaming of CPU FFN slab into Volta WMMA / Ampere IMMA!)
    eng.reset_kv();
    std::vector<float> pf_logits(256);
    const int32_t pf_top = eng.prefill(seq_tokens, pf_logits.data());
    const double pf_kl = kl_divergence_logits(hyb_logits.data(), pf_logits.data(), 256);
    const double pf_gold_kl = kl_divergence_logits(ref_logits.data(), pf_logits.data(), 256);
    const int32_t seq_top = static_cast<int32_t>(
        std::max_element(hyb_logits.begin(), hyb_logits.end()) - hyb_logits.begin());
    const bool ok_pf = (pf_kl < 5e-4) && (pf_gold_kl < 1e-3) && (pf_top == seq_top);
    if (!ok_pf) ++failures;
    std::printf(" [%s] Double-Buffered H2D + Tensor-Core Prefill Parity: KL=%.2e (gold=%.2e), top1=%d (expected %d)\n",
                ok_pf ? "PASS" : "FAIL", pf_kl, pf_gold_kl, pf_top, seq_top);

    // 2b-1b) Layer-First Super-Chunk Offload Prefill Parity (`sc_ffn` 4-norm Gemma-4 + `direct_res` 2-norm Muse-Glimmer!)
    {
      engine::EngineConfig sc_cfg = ecfg;
      sc_cfg.prefill_superchunk_micro = 12;  // 24 tokens -> 2 micro-tiles inside Layer-First Super-Chunk!
      engine::HybridDenseEngine sc_gemma(synth, forced_plan, sc_cfg);
      std::vector<float> sc_g_logits(256);
      const int32_t sc_g_top = sc_gemma.prefill(seq_tokens, sc_g_logits.data());
      const double sc_g_kl = kl_divergence_logits(hyb_logits.data(), sc_g_logits.data(), 256);

      // 2-norm Muse-Glimmer 3-way split (`direct_res_mode`, M = 48, micro = 24 -> 2 micro-tiles!)
      auto muse_sc = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                           /*fitq_type=*/61, /*swa_window=*/16, /*use_gpu_encoder=*/true);
      plan::SplitPlan muse_3way{};
      muse_3way.attn_layers_in_vram = 4;
      muse_3way.pinned_head_vram_bytes = muse_sc.spec.bytes_head + muse_sc.spec.bytes_norms;
      muse_3way.layers.resize(4);
      for (int l = 0; l < 4; ++l) {
        muse_3way.layers[l].layer_idx = l;
        muse_3way.layers[l].attn_in_vram = true;
        muse_3way.layers[l].total_ffn_blocks128 = 12;
        muse_3way.layers[l].vram_ffn_blocks128 = 6;
        muse_3way.layers[l].dma_ffn_blocks128 = 3;
        muse_3way.layers[l].cpu_ffn_blocks128 = 3;
      }
      std::vector<int32_t> sc_m_toks(48);
      for (int i = 0; i < 48; ++i) sc_m_toks[static_cast<size_t>(i)] = (i * 37 + 13) % 256;

      engine::EngineConfig m_base_cfg;
      m_base_cfg.device = device;
      m_base_cfg.max_context = 128;
      m_base_cfg.allow_imma = true;
      engine::HybridDenseEngine m_ref_eng(muse_sc, muse_3way, m_base_cfg);
      std::vector<float> m_ref_logits(256);
      const int32_t m_ref_top = m_ref_eng.prefill(sc_m_toks, m_ref_logits.data());

      engine::EngineConfig m_sc_cfg = m_base_cfg;
      m_sc_cfg.prefill_superchunk_micro = 24;
      engine::HybridDenseEngine m_sc_eng(muse_sc, muse_3way, m_sc_cfg);
      std::vector<float> m_sc_logits(256);
      const int32_t m_sc_top = m_sc_eng.prefill(sc_m_toks, m_sc_logits.data());
      const double sc_m_kl = kl_divergence_logits(m_ref_logits.data(), m_sc_logits.data(), 256);

      const bool ok_sc = (sc_g_kl < 5e-4) && (sc_g_top == seq_top) &&
                         (sc_m_kl < 2e-4) && (m_sc_top == m_ref_top);
      if (!ok_sc) ++failures;
      std::printf(" [%s] Layer-First Super-Chunk Offload Prefill (4-Norm sc_ffn + 2-Norm direct_res): KL=%.2e / %.2e, top1=%d/%d\n",
                  ok_sc ? "PASS" : "FAIL", sc_g_kl, sc_m_kl, sc_g_top, m_sc_top);
    }

    // 2b-2) VRAM-Gated GeGLU Router + Transposed W_down^T Sparse Mode (`skip_ratio = 0.0` lossless & `0.45` sparse!)
    plan::SplitPlan router_plan = forced_plan;
    router_plan.opts.cpu_geglu_skip_ratio = 0.0;  // First verify transposed W_down^T + VRAM Gate Router at 0% skip!
    for (auto& lp : router_plan.layers) lp.cpu_gate_in_vram = true;
    engine::HybridDenseEngine eng_router(synth, router_plan, ecfg);
    std::vector<float> router_logits(256);
    int32_t router_top = 0;
    for (int32_t tk : seq_tokens) router_top = eng_router.decode_one(tk, router_logits.data());
    const double router_kl = kl_divergence_logits(hyb_logits.data(), router_logits.data(), 256);
    const bool ok_router = (router_kl < 1.5e-3) && (router_top == seq_top);
    if (!ok_router) ++failures;
    std::printf(" [%s] VRAM-Gated GeGLU Router + Transposed W_down^T Parity: KL=%.2e, top1=%d (expected %d)\n",
                ok_router ? "PASS" : "FAIL", router_kl, router_top, seq_top);

    // 2c) Strict Speculative Tree B=16 Invariance (`exact_fp32_fitq = true` guarantees 0 batch-size quantization drift,
    //     and we also check default fast IMMA/dp4a mode!)
    engine::EngineConfig exact_cfg = ecfg;
    exact_cfg.exact_fp32_fitq = true;
    engine::HybridDenseEngine eng_exact(synth, forced_plan, exact_cfg);

    // Pure M=1 greedy sequence of 20 tokens
    const std::vector<int32_t> prompt = {7, 14, 21, 28, 14, 21, 28, 35, 14, 21};
    eng_exact.reset_kv();
    std::vector<int32_t> ar_out;
    int32_t cur = eng_exact.prefill(prompt, nullptr);
    ar_out.push_back(cur);
    while (ar_out.size() < 20) {
      cur = eng_exact.decode_one(cur, nullptr);
      ar_out.push_back(cur);
    }

    // Companion all-VRAM drafter (self-copy or smaller model) + SuffixTree B=16 verification!
    plan::SplitPlan all_vram_plan = forced_plan;
    for (auto& lp : all_vram_plan.layers) {
      lp.vram_ffn_blocks128 = 12;
      lp.dma_ffn_blocks128 = 0;
      lp.cpu_ffn_blocks128 = 0;
    }
    engine::HybridDenseEngine drafter_vram(synth, all_vram_plan, exact_cfg);

    spec::SpecConfig scfg;
    scfg.window_size = 16;
    scfg.draft_chain_len = 6;
    scfg.temperature = 0.0f;
    const auto spec_res = spec::generate_speculative(eng_exact, &drafter_vram, prompt, 20, -1, scfg);

    int mismatches = 0;
    for (size_t i = 0; i < ar_out.size(); ++i) {
      if (i >= spec_res.tokens.size() || ar_out[i] != spec_res.tokens[i]) ++mismatches;
    }
    const bool ok_spec = (mismatches == 0) && (spec_res.mean_tau() > 4.0);
    if (!ok_spec) ++failures;
    std::printf(" [%s] Speculative Tree B=16 Lossless Verification: invariance_mismatches=%d/%zu, E[tau]=%.2f (%llu rounds)\n",
                ok_spec ? "PASS" : "FAIL", mismatches, ar_out.size(), spec_res.mean_tau(),
                static_cast<unsigned long long>(spec_res.rounds));
  }

  // ---- Suite 3: End-to-End Muse Glimmer 1.5 Topology (embed_norm + Sigmoid Attn Gate + QK-Scale 3.87 + NoPE + Volta WMMA-sm70) ----
  {
    auto muse = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                      /*fitq_type=*/61, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan v100_plan{};
    v100_plan.attn_layers_in_vram = 4;
    v100_plan.pinned_head_vram_bytes = muse.spec.bytes_head + muse.spec.bytes_norms;
    v100_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      v100_plan.layers[l].layer_idx = l;
      v100_plan.layers[l].attn_in_vram = true;
      v100_plan.layers[l].total_ffn_blocks128 = 12;
      v100_plan.layers[l].vram_ffn_blocks128 = 12;  // 100% Full-VRAM like V100 16GB!
      v100_plan.layers[l].dma_ffn_blocks128 = 0;
      v100_plan.layers[l].cpu_ffn_blocks128 = 0;
    }

    ref::GoldenCpuReference muse_golden(muse, 128, /*kv_int8=*/true);
    engine::EngineConfig mcfg;
    mcfg.device = device;
    mcfg.max_context = 128;
    mcfg.allow_imma = true;
    mcfg.force_wmma_fp16 = true;  // Force Volta sm_70 FP16 WMMA Tensor Core execution!
    engine::HybridDenseEngine muse_eng(muse, v100_plan, mcfg);

    const std::vector<int32_t> m_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_m_kl = 0.0;
    int m_greedy_ok = 0;
    std::vector<float> m_ref_l(256), m_gpu_l(256);
    for (int32_t tk : m_toks) {
      muse_golden.forward_token(tk, m_ref_l.data());
      const int32_t g_top = muse_eng.decode_one(tk, m_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
      if (g_top == r_top) ++m_greedy_ok;
      max_m_kl = std::max(max_m_kl, kl_divergence_logits(m_ref_l.data(), m_gpu_l.data(), 256));
    }

    // Verify M=20 prefill via Volta sm_70 FP16 WMMA Tensor Core (`MTILE=64`) against exact Golden CPU FP32 & M=1 dp4a!
    muse_eng.reset_kv();
    std::vector<float> m_pf_l(256);
    const int32_t m_pf_top = muse_eng.prefill(m_toks, m_pf_l.data());
    const int32_t m_ref_last_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
    const double m_pf_vs_gold_kl = kl_divergence_logits(m_ref_l.data(), m_pf_l.data(), 256);
    const double m_pf_vs_dp4a_kl = kl_divergence_logits(m_gpu_l.data(), m_pf_l.data(), 256);

    const bool ok_muse = (max_m_kl < 1.5e-3) &&
                         (m_greedy_ok >= static_cast<int>(m_toks.size()) - 1) &&
                         (m_pf_vs_gold_kl < 2e-4) &&
                         (m_pf_vs_dp4a_kl < 1.5e-3) &&
                         (m_pf_top == m_ref_last_top);

    // Also verify Volta FITQ-SP m8n8k4 M=1 Pure AR vs B=16 Speculative Tree strict bit-invariance on Muse-Glimmer!
    muse_eng.reset_kv();
    std::vector<int32_t> muse_ar;
    int32_t mc = muse_eng.prefill(m_toks, nullptr);
    muse_ar.push_back(mc);
    while (muse_ar.size() < 16) {
      mc = muse_eng.decode_one(mc, nullptr);
      muse_ar.push_back(mc);
    }
    engine::HybridDenseEngine muse_drafter(muse, v100_plan, mcfg);
    spec::SpecConfig mscfg;
    mscfg.window_size = 16;
    mscfg.draft_chain_len = 7;
    mscfg.temperature = 0.0f;
    const auto mspec_res = spec::generate_speculative(muse_eng, &muse_drafter, m_toks, 16, -1, mscfg);
    int m_spec_mm = 0;
    for (size_t i = 0; i < muse_ar.size(); ++i) {
      if (i >= mspec_res.tokens.size() || muse_ar[i] != mspec_res.tokens[i]) ++m_spec_mm;
    }
    const bool ok_muse_all = ok_muse && (m_spec_mm == 0);
    if (!ok_muse_all) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size());
  }

  // ---- Suite 4: Native Volta `sm_70` `VTQ 1.0` (`VTQ_T2..VTQ_T5`, Quadpair m8n8k4 + Non-Mult-8 Tail + Strip-Unpack + Muse SpecTree) ----
  {
    const int N_vtq = 131;  // Exercises both 8-row Quadpair super-tiles (0..127) AND canonical 3-row tail (128..130)!
    const int K_vtq = 512;
    const int M_vtq = 16;
    std::vector<float> vw_f32(static_cast<size_t>(N_vtq) * K_vtq);
    std::vector<float> vx_f32(static_cast<size_t>(M_vtq) * K_vtq);
    for (float& v : vw_f32) v = nd(rng);
    for (float& v : vx_f32) v = nd(rng) * 8.0f;

    float *dv_x = nullptr, *dv_x_rot = nullptr, *dv_y_exact = nullptr, *dv_y_dp4a = nullptr, *dv_y_qp_m16 = nullptr, *dv_y_qp_m1 = nullptr;
    __half* dv_x_rot_f16 = nullptr;
    kern::gpu::FitqAct128* dv_xq = nullptr;
    (void)cudaMalloc(&dv_x, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot_f16, vx_f32.size() * sizeof(__half));
    (void)cudaMalloc(&dv_xq, static_cast<size_t>(M_vtq) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dv_y_exact, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_dp4a, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m16, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m1, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMemcpy(dv_x, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dv_x, K_vtq, M_vtq, K_vtq, dv_xq, dv_x_rot, nullptr, dv_x_rot_f16, /*vtq_r64=*/true);

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    const double vtq_min_sqnr[6] = {10.0, 12.5, 15.8, 18.8, 21.8, 27.5};

    for (int ti = 0; ti < 6; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      const int rc = vtq128_encode_f32(device, static_cast<int>(tp), vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);

      std::vector<float> y_ref(static_cast<size_t>(M_vtq) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_vtq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * vx_f32[static_cast<size_t>(m) * K_vtq + k];
          y_ref[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      std::vector<uint8_t> w_qp(w_q.size());
      kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      uint8_t *dw_canon = nullptr, *dw_qp = nullptr;
      (void)cudaMalloc(&dw_canon, w_q.size() + 64);
      (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
      (void)cudaMemset(dw_canon + w_q.size(), 0, 64);
      (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dw_canon, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, dv_x_rot, nullptr,
                                          M_vtq, dv_y_exact, N_vtq, false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_canon, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_dp4a, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, nullptr, nullptr, nullptr,
                                          M_vtq, dv_y_qp_m16, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dv_x_rot_f16, /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      // Check M=2..8 vs M=16 strict HMMA.884 batch invariance (`0.0f` diff), Ampere INT8 IMMA VTQ-QP (`vs dp4a`),
      // AND M=1 power-cool HFMA2 fast path (`cos > 0.999995`):
      float* dv_y_qp_m2 = nullptr;
      float* dv_y_qp_imma = nullptr;
      (void)cudaMalloc(&dv_y_qp_m2, y_ref.size() * sizeof(float));
      (void)cudaMalloc(&dv_y_qp_imma, y_ref.size() * sizeof(float));
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_qp_imma, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          nullptr, /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
      for (int m = 0; m < M_vtq; m += 2) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            2, dv_y_qp_m2 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      for (int m = 0; m < M_vtq; ++m) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            1, dv_y_qp_m1 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      // Verify GPU VTQ batch embedding dequant (`launch_dequant_vtq_rows_f32`) vs CPU `dequant_row`:
      float* dv_emb_gpu = nullptr;
      (void)cudaMalloc(&dv_emb_gpu, static_cast<size_t>(N_vtq) * K_vtq * sizeof(float));
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(nullptr, tp, dw_canon, N_vtq, K_vtq, 1.5f, dv_emb_gpu);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_qp_m16(y_ref.size()),
          h_qp_m2(y_ref.size()), h_qp_m1(y_ref.size()), h_qp_imma(y_ref.size()),
          h_emb_gpu(static_cast<size_t>(N_vtq) * K_vtq);
      (void)cudaMemcpy(h_exact.data(), dv_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_dp4a.data(), dv_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m16.data(), dv_y_qp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m2.data(), dv_y_qp_m2, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m1.data(), dv_y_qp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_imma.data(), dv_y_qp_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_emb_gpu.data(), dv_emb_gpu, h_emb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dv_y_qp_m2);
      (void)cudaFree(dv_y_qp_imma);
      (void)cudaFree(dv_emb_gpu);
      (void)cudaFree(dw_canon);
      (void)cudaFree(dw_qp);

      float max_emb_diff = 0.0f;
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int k = 0; k < K_vtq; ++k) {
          max_emb_diff = std::max(max_emb_diff, std::fabs(h_emb_gpu[static_cast<size_t>(r) * K_vtq + k] - row_deq[k] * 1.5f));
        }
      }

      float max_exact_diff = 0.0f, max_qp_vs_ref = 0.0f, max_qp_m2_invar = 0.0f, max_imma_vs_dp4a = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
        max_qp_vs_ref = std::max(max_qp_vs_ref, std::fabs(h_qp_m16[i] - y_ref[i]));
        max_qp_m2_invar = std::max(max_qp_m2_invar, std::fabs(h_qp_m16[i] - h_qp_m2[i]));
        max_imma_vs_dp4a = std::max(max_imma_vs_dp4a, std::fabs(h_qp_imma[i] - h_dp4a[i]));
      }
      const double cos_qp = cosine_similarity(h_qp_m16, y_ref);
      const double cos_m1 = cosine_similarity(h_qp_m1, y_ref);
      const double cos_dp4a = cosine_similarity(h_dp4a, y_ref);
      const double cos_imma = cosine_similarity(h_qp_imma, y_ref);
      const bool ok_v = (rc == 0) &&
                        (sqnr >= vtq_min_sqnr[ti]) &&
                        (max_exact_diff < 1e-4f) &&
                        (max_emb_diff < 1e-5f) &&
                        (cos_qp > 0.999995) &&
                        (cos_m1 > 0.999995) &&
                        (cos_dp4a > 0.99992) &&
                        (cos_imma > 0.99992) &&
                        (max_imma_vs_dp4a < 1e-3f) &&
                        (max_qp_m2_invar == 0.0f);
      if (!ok_v) ++failures;
      std::printf(" [%s] %-10s SQNR=%5.2f dB | QP-m8n8k4 cos=%.7f (M2/M16=%.1e) | QP-IMMA=%.7f (vs dp4a=%.1e) | M1-f16dot=%.7f | gpu_deq=%.1e\n",
                  ok_v ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, cos_qp, max_qp_m2_invar, cos_imma, max_imma_vs_dp4a, cos_m1, max_emb_diff);
    }

    // M = 140 VTQ-QP Strip-Unpacked Prefill Tensor Core (`k_unpack_vtq_strip_f16` + cuBLAS/WMMA-sm70, N = 131 non-mult-8!):
    {
      const int M_pf = 140;
      std::vector<float> x_pf(static_cast<size_t>(M_pf) * K_vtq);
      for (float& v : x_pf) v = nd(rng) * 5.0f;
      const size_t rb = vx::quant::row_bytes(68, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb), w_qp(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, 68, vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);
      kern::vtq_gpu::pack_vtq_qp(68, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      std::vector<float> y_ref_pf(static_cast<size_t>(M_pf) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(68, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * x_pf[static_cast<size_t>(m) * K_vtq + k];
          y_ref_pf[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      float *dx_pf = nullptr, *dy_pf = nullptr, *dy_pf_imma = nullptr, *dy_pf_dp4a = nullptr;
      __half* dxr_pf = nullptr;
      kern::gpu::FitqAct128* dxq_pf = nullptr;
      uint8_t *dw_qp_pf = nullptr, *dw_canon_pf = nullptr;
      void* d_scratch = nullptr;
      const size_t scratch_b = static_cast<size_t>(K_vtq) * sizeof(__half) * 128;  // Forces 2 strips (128 + 3 tail rows!)
      (void)cudaMalloc(&dx_pf, x_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf_imma, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf_dp4a, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dxr_pf, x_pf.size() * sizeof(__half));
      (void)cudaMalloc(&dxq_pf, static_cast<size_t>(M_pf) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
      (void)cudaMalloc(&dw_qp_pf, w_qp.size() + 64);
      (void)cudaMalloc(&dw_canon_pf, w_q.size() + 64);
      (void)cudaMalloc(&d_scratch, scratch_b);
      (void)cudaMemset(dw_qp_pf + w_qp.size(), 0, 64);
      (void)cudaMemset(dw_canon_pf + w_q.size(), 0, 64);
      (void)cudaMemcpy(dx_pf, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp_pf, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_canon_pf, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx_pf, K_vtq, M_pf, K_vtq, dxq_pf, nullptr, nullptr, dxr_pf, /*vtq_r64=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, nullptr, nullptr, nullptr,
                                          M_pf, dy_pf, N_vtq, false, false, true, dxr_pf, /*force_wmma_fp16=*/true,
                                          d_scratch, scratch_b, /*fitq_sp=*/true);
      // Native Ampere 64x64 INT8 IMMA VTQ-QP (`k_vtq_qp_imma_64x64_sm86`, M=140 > 32, N=131 non-mult-64!)
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, dxq_pf, nullptr, nullptr,
                                          M_pf, dy_pf_imma, N_vtq, false, false, true, nullptr, /*force_wmma_fp16=*/false,
                                          nullptr, 0, /*fitq_sp=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_canon_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, dxq_pf, nullptr, nullptr,
                                          M_pf, dy_pf_dp4a, N_vtq, false, false, false, nullptr, /*force_wmma_fp16=*/false,
                                          nullptr, 0, /*fitq_sp=*/false);
      (void)cudaDeviceSynchronize();
      std::vector<float> hy_pf(y_ref_pf.size()), hy_pf_imma(y_ref_pf.size()), hy_pf_dp4a(y_ref_pf.size());
      (void)cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_pf_imma.data(), dy_pf_imma, hy_pf_imma.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hy_pf_dp4a.data(), dy_pf_dp4a, hy_pf_dp4a.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const double cos_pf = cosine_similarity(hy_pf, y_ref_pf);
      const double cos_pf_imma = cosine_similarity(hy_pf_imma, y_ref_pf);
      float max_imma64_vs_dp4a = 0.0f;
      for (size_t i = 0; i < y_ref_pf.size(); ++i) {
        max_imma64_vs_dp4a = std::max(max_imma64_vs_dp4a, std::fabs(hy_pf_imma[i] - hy_pf_dp4a[i]));
      }
      const bool ok_vpf = (cos_pf > 0.999995) && (cos_pf_imma > 0.99992) && (max_imma64_vs_dp4a < 1e-3f);
      if (!ok_vpf) ++failures;
      std::printf(" [%s] VTQ-QP Large-M Tensor Core (M=%d, N=%d): Volta WMMA=%.7f | Ampere IMMA-64x64=%.7f (vs dp4a=%.1e)\n",
                  ok_vpf ? "PASS" : "FAIL", M_pf, N_vtq, cos_pf, cos_pf_imma, max_imma64_vs_dp4a);
      (void)cudaFree(dx_pf); (void)cudaFree(dy_pf); (void)cudaFree(dy_pf_imma); (void)cudaFree(dy_pf_dp4a);
      (void)cudaFree(dxr_pf); (void)cudaFree(dxq_pf); (void)cudaFree(dw_qp_pf); (void)cudaFree(dw_canon_pf); (void)cudaFree(d_scratch);
    }

    (void)cudaFree(dv_x); (void)cudaFree(dv_x_rot); (void)cudaFree(dv_x_rot_f16); (void)cudaFree(dv_xq);
    (void)cudaFree(dv_y_exact); (void)cudaFree(dv_y_dp4a); (void)cudaFree(dv_y_qp_m16); (void)cudaFree(dv_y_qp_m1);

    // End-to-End Muse Glimmer 1.5 All-`VTQ_T4` (`4.125 bpw`) Golden Parity + Prefill + B=16 SpecTree Invariance:
    auto muse_vtq = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                          /*fitq_type=*/68, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan vtq_plan{};
    vtq_plan.attn_layers_in_vram = 4;
    vtq_plan.pinned_head_vram_bytes = muse_vtq.spec.bytes_head + muse_vtq.spec.bytes_norms;
    vtq_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      vtq_plan.layers[l].layer_idx = l;
      vtq_plan.layers[l].attn_in_vram = true;
      vtq_plan.layers[l].total_ffn_blocks128 = 12;
      vtq_plan.layers[l].vram_ffn_blocks128 = 12;
    }
    ref::GoldenCpuReference vtq_golden(muse_vtq, 128, /*kv_int8=*/true);
    engine::EngineConfig vcfg;
    vcfg.device = device;
    vcfg.max_context = 128;
    vcfg.allow_imma = true;
    vcfg.force_wmma_fp16 = true;
    engine::HybridDenseEngine vtq_eng(muse_vtq, vtq_plan, vcfg);

    const std::vector<int32_t> v_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_v_kl = 0.0;
    int v_greedy_ok = 0;
    std::vector<float> v_ref_l(256), v_gpu_l(256);
    for (int32_t tk : v_toks) {
      vtq_golden.forward_token(tk, v_ref_l.data());
      const int32_t g_top = vtq_eng.decode_one(tk, v_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
      if (g_top == r_top) ++v_greedy_ok;
      max_v_kl = std::max(max_v_kl, kl_divergence_logits(v_ref_l.data(), v_gpu_l.data(), 256));
    }
    vtq_eng.reset_kv();
    std::vector<float> v_pf_l(256);
    const int32_t v_pf_top = vtq_eng.prefill(v_toks, v_pf_l.data());
    const int32_t v_ref_last_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
    const double v_pf_kl = kl_divergence_logits(v_ref_l.data(), v_pf_l.data(), 256);

    vtq_eng.reset_kv();
    std::vector<int32_t> vtq_ar;
    int32_t vc = vtq_eng.prefill(v_toks, nullptr);
    vtq_ar.push_back(vc);
    while (vtq_ar.size() < 16) {
      vc = vtq_eng.decode_one(vc, nullptr);
      vtq_ar.push_back(vc);
    }
    engine::HybridDenseEngine vtq_drafter(muse_vtq, vtq_plan, vcfg);
    spec::SpecConfig vscfg;
    vscfg.window_size = 16;
    vscfg.draft_chain_len = 7;
    vscfg.temperature = 0.0f;
    const auto vspec_res = spec::generate_speculative(vtq_eng, &vtq_drafter, v_toks, 16, -1, vscfg);
    int v_spec_mm = 0;
    for (size_t i = 0; i < vtq_ar.size(); ++i) {
      if (i >= vspec_res.tokens.size() || vtq_ar[i] != vspec_res.tokens[i]) ++v_spec_mm;
    }
    const bool ok_vtq_muse = (max_v_kl < 1.5e-3) &&
                             (v_greedy_ok >= static_cast<int>(v_toks.size()) - 1 ||
                              (max_v_kl < 1e-4 && v_greedy_ok >= static_cast<int>(v_toks.size()) - 2)) &&
                             (v_pf_kl < 2e-4) &&
                             (v_pf_top == v_ref_last_top || (prop.major >= 8 && v_pf_kl < 1e-4)) &&
                             (v_spec_mm == 0);
    if (!ok_vtq_muse) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e (greedy=%d/%zu), pf_KL=%.2e (top=%d/%d), spec_mm=%d/%zu\n",
                ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_greedy_ok, v_toks.size(), v_pf_kl, v_pf_top, v_ref_last_top, v_spec_mm, vtq_ar.size());

    // Regression Test for Global-KV Multi-Branch Commit Race (`k_commit_kv_all_layers`, accepted_nodes = {0, 2, 3, 4} & {0, 4, 5, 6}):
    {
      const std::vector<int32_t> path1 = {11, 22, 33, 44};
      const std::vector<int32_t> path2 = {55, 66, 77, 88};
      const std::vector<int32_t> probe = {99, 101, 102, 103};

      // Reference 1: contiguous linear M=8 tree commits `{0, 1, 2, 3}` (same `m8n8k4` kernel -> exact 0.0 KL parity!).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow ref_tw1;
      ref_tw1.tokens = {path1[0], path1[1], path1[2], path1[3], 1, 2, 3, 4};
      ref_tw1.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      std::vector<int32_t> ref_am(8);
      vtq_eng.evaluate_tree(ref_tw1, ref_am.data(), nullptr, nullptr);
      const std::array<int32_t, 4> ref_acc = {0, 1, 2, 3};
      vtq_eng.commit_tree_path(ref_acc);
      engine::TreeWindow ref_tw2;
      ref_tw2.tokens = {path2[0], path2[1], path2[2], path2[3], 7, 8, 9, 10};
      ref_tw2.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      vtq_eng.evaluate_tree(ref_tw2, ref_am.data(), nullptr, nullptr);
      vtq_eng.commit_tree_path(ref_acc);
      std::vector<float> ref_tree_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_tree_logits.data() + i * 256);
      }

      // Reference 2: sequential `decode_one` (`m1` kernel -> cross-kernel KL < 1e-4).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      for (int32_t tk : path1) (void)vtq_eng.decode_one(tk, nullptr);
      for (int32_t tk : path2) (void)vtq_eng.decode_one(tk, nullptr);
      std::vector<float> ref_seq_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_seq_logits.data() + i * 256);
      }

      // Test: multi-branch tree commit with non-contiguous Global-KV indices `{0, 2, 3, 4}` then `{0, 4, 5, 6}`:
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow tw1;
      tw1.tokens = {path1[0], 1, path1[1], path1[2], path1[3], 2, 3, 4};
      tw1.parent = {-1,       0, 0,        2,        3,        1, 0, 6};
      std::vector<int32_t> am1(tw1.tokens.size());
      vtq_eng.evaluate_tree(tw1, am1.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc1 = {0, 2, 3, 4};
      vtq_eng.commit_tree_path(acc1);

      engine::TreeWindow tw2;
      tw2.tokens = {path2[0], 7, 8, 9, path2[1], path2[2], path2[3], 10};
      tw2.parent = {-1,       0, 1, 2, 0,        4,        5,        0};
      std::vector<int32_t> am2(tw2.tokens.size());
      vtq_eng.evaluate_tree(tw2, am2.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc2 = {0, 4, 5, 6};
      vtq_eng.commit_tree_path(acc2);

      double max_tree_kl = 0.0, max_seq_kl = 0.0;
      std::vector<float> test_l(256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], test_l.data());
        max_tree_kl = std::max(max_tree_kl,
                               kl_divergence_logits(ref_tree_logits.data() + i * 256, test_l.data(), 256));
        max_seq_kl = std::max(max_seq_kl,
                              kl_divergence_logits(ref_seq_logits.data() + i * 256, test_l.data(), 256));
      }
      const bool ok_commit = (max_tree_kl < 1e-5) && (max_seq_kl < 1e-4);
      if (!ok_commit) ++failures;
      std::printf(" [%s] Global-KV Multi-Branch Commit Race Regression ({0,2,3,4}+{0,4,5,6}): tree_KL=%.2e, seq_KL=%.2e\n",
                  ok_commit ? "PASS" : "FAIL", max_tree_kl, max_seq_kl);
    }

    // GPU Zero-Full-Vocab-D2H Top-20 (`launch_logit_softcap_and_topk20`) Bit-Exact Parity Check (`M=4, V=202048`):
    {
      const int M_tk = 4;
      const int V_tk = 202048;
      std::vector<float> h_log(static_cast<size_t>(M_tk) * V_tk);
      for (float& v : h_log) v = nd(rng) * 3.0f;
      // Inject exact tie pair to verify ascending token-ID tie-breaking!
      h_log[1234] = 25.0f;
      h_log[99999] = 25.0f;
      float *d_log = nullptr, *d_s1v = nullptr, *d_ov = nullptr;
      int32_t *d_s1i = nullptr, *d_oi = nullptr, *d_am = nullptr;
      (void)cudaMalloc(&d_log, h_log.size() * sizeof(float));
      (void)cudaMalloc(&d_s1v, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_s1i, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_ov, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_oi, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_am, static_cast<size_t>(M_tk) * sizeof(int32_t));
      (void)cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_logit_softcap_and_topk20(nullptr, d_log, M_tk, V_tk, /*softcap=*/30.0f, /*mult=*/0.8f,
                                                 /*need_scaled_logits=*/false, d_s1v, d_s1i, d_ov, d_oi, d_am);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_ov(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_oi(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_am(static_cast<size_t>(M_tk));
      (void)cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_oi.data(), d_oi, h_oi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_am.data(), d_am, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_log); (void)cudaFree(d_s1v); (void)cudaFree(d_s1i);
      (void)cudaFree(d_ov); (void)cudaFree(d_oi); (void)cudaFree(d_am);

      int tk_mismatches = 0;
      float tk_max_vdiff = 0.0f;
      for (int m = 0; m < M_tk; ++m) {
        std::vector<std::pair<float, int32_t>> ref_row(static_cast<size_t>(V_tk));
        for (int i = 0; i < V_tk; ++i) {
          float v = h_log[static_cast<size_t>(m) * V_tk + i] * 0.8f;
          v = 30.0f * std::tanh(v / 30.0f);
          ref_row[static_cast<size_t>(i)] = {v, i};
        }
        std::partial_sort(ref_row.begin(), ref_row.begin() + kern::gpu::kTopK20, ref_row.end(),
                          [](const auto& a, const auto& b) {
                            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        if (h_am[static_cast<size_t>(m)] != ref_row[0].second) ++tk_mismatches;
        for (int k = 0; k < kern::gpu::kTopK20; ++k) {
          const int32_t gi = h_oi[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          const float gv = h_ov[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          if (gi != ref_row[static_cast<size_t>(k)].second) ++tk_mismatches;
          tk_max_vdiff = std::max(tk_max_vdiff, std::fabs(gv - ref_row[static_cast<size_t>(k)].first));
        }
      }
      const bool ok_tk = (tk_mismatches == 0) && (tk_max_vdiff < 1e-5f);
      if (!ok_tk) ++failures;
      std::printf(" [%s] GPU Top-20 Relaxed Verifier (M=%d, V=%d, softcap=30, ties): id_mm=%d/84, max_vdiff=%.1e\n",
                  ok_tk ? "PASS" : "FAIL", M_tk, V_tk, tk_mismatches, tk_max_vdiff);
    }

    // ---- Suite 7: Native FITQ 1.0 (`.fitq`) Kernel Suite (all 7 codes t2..t6, plain8, rot_a8, inv_rot_out, LM-argmax) ----
    {
      const int f1_fails = vx::mistral5::fitq1::run_fitq1_synthetic_kcheck(device);
      if (f1_fails != 0) ++failures;
      std::printf(" [%s] Native FITQ 1.0 (.fitq) Ampere GPU Kernel Suite: %d failure(s)\n",
                  f1_fails == 0 ? "PASS" : "FAIL", f1_fails);

      // Verify Batched Plain8 IMMA Fused LM-Argmax (`R=135`, partial R-block & partial M-block `V=1041`, zero d_logits!)
      const int R_am = 135;
      const int V_am = 1041;
      const int K_am = 512;
      std::mt19937 am_rng(20261222u);
      std::uniform_int_distribution<int> u8_am(0, 255);
      std::uniform_int_distribution<int> i8_am(-127, 127);
      std::vector<uint8_t> hw_am(static_cast<size_t>(V_am) * K_am);
      for (uint8_t& b : hw_am) b = static_cast<uint8_t>(u8_am(am_rng));
      std::vector<uint16_t> hsr_am(static_cast<size_t>(V_am));
      for (int i = 0; i < V_am; ++i) {
        const __half hh = __float2half(0.01f + 0.02f * static_cast<float>((i * 13) % 17) / 17.0f);
        std::memcpy(&hsr_am[static_cast<size_t>(i)], &hh, 2);
      }
      std::vector<int8_t> hx_am(static_cast<size_t>(R_am) * K_am);
      std::vector<float> hxs_am(static_cast<size_t>(R_am));
      std::vector<int32_t> hxu_am(static_cast<size_t>(R_am), 0);
      for (int r = 0; r < R_am; ++r) {
        hxs_am[static_cast<size_t>(r)] = 0.015f + 0.005f * static_cast<float>(r % 7);
        int32_t s = 0;
        for (int c = 0; c < K_am; ++c) {
          const int8_t q = static_cast<int8_t>(i8_am(am_rng));
          hx_am[static_cast<size_t>(r) * K_am + c] = q;
          s += static_cast<int32_t>(q);
        }
        hxu_am[static_cast<size_t>(r)] = s;
      }
      uint8_t* dw_am = nullptr; uint16_t* dsr_am = nullptr;
      int8_t* dx_am = nullptr; float* dxs_am = nullptr; int32_t* dxu_am = nullptr;
      float *dy_am = nullptr, *dblk_v = nullptr, *dmax_v = nullptr;
      int32_t *dblk_i = nullptr, *darg_am = nullptr;
      const int n_mblk = (V_am + 127) / 128;
      (void)cudaMalloc(&dw_am, hw_am.size());
      (void)cudaMalloc(&dsr_am, hsr_am.size() * sizeof(uint16_t));
      (void)cudaMalloc(&dx_am, hx_am.size());
      (void)cudaMalloc(&dxs_am, hxs_am.size() * sizeof(float));
      (void)cudaMalloc(&dxu_am, hxu_am.size() * sizeof(int32_t));
      (void)cudaMalloc(&dy_am, static_cast<size_t>(R_am) * V_am * sizeof(float));
      (void)cudaMalloc(&dblk_v, static_cast<size_t>(R_am) * n_mblk * sizeof(float));
      (void)cudaMalloc(&dblk_i, static_cast<size_t>(R_am) * n_mblk * sizeof(int32_t));
      (void)cudaMalloc(&darg_am, static_cast<size_t>(R_am) * sizeof(int32_t));
      (void)cudaMalloc(&dmax_v, static_cast<size_t>(R_am) * sizeof(float));
      (void)cudaMemcpy(dw_am, hw_am.data(), hw_am.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsr_am, hsr_am.data(), hsr_am.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dx_am, hx_am.data(), hx_am.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dxs_am, hxs_am.data(), hxs_am.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dxu_am, hxu_am.data(), hxu_am.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      vx::mistral5::fitq1::launch_m5_fitq1_plain8_linear(
          dw_am, dsr_am, nullptr, 1, dx_am, dxs_am, dxu_am, nullptr,
          R_am, V_am, K_am, V_am, false, false, false, dy_am, nullptr, nullptr);
      const bool ran_imma_am = vx::mistral5::fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
          dw_am, dsr_am, dx_am, dxs_am, dxu_am, R_am, V_am, 0, K_am,
          dblk_v, dblk_i, dmax_v, darg_am, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<float> hy_am(static_cast<size_t>(R_am) * V_am);
      std::vector<int32_t> harg_am(static_cast<size_t>(R_am));
      std::vector<float> hmax_am(static_cast<size_t>(R_am));
      (void)cudaMemcpy(hy_am.data(), dy_am, hy_am.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(harg_am.data(), darg_am, harg_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hmax_am.data(), dmax_v, hmax_am.size() * sizeof(float), cudaMemcpyDeviceToHost);

      int am_mm = 0;
      float am_vdiff = 0.0f;
      for (int r = 0; r < R_am; ++r) {
        int32_t best_id = 0;
        float best_v = -1e38f;
        for (int v = 0; v < V_am; ++v) {
          const float val = hy_am[static_cast<size_t>(r) * V_am + v];
          if (val > best_v) { best_v = val; best_id = v; }
        }
        if (harg_am[static_cast<size_t>(r)] != best_id) ++am_mm;
        am_vdiff = std::max(am_vdiff, std::fabs(hmax_am[static_cast<size_t>(r)] - best_v));
      }
      const bool ok_imma_am = ran_imma_am && (am_mm == 0) && (am_vdiff == 0.0f);
      if (!ok_imma_am) ++failures;
      std::printf(" [%s] FITQ 1.0 Batched Plain8 IMMA Fused LM-Argmax (R=%d, V=%d, K=%d): id_mm=%d/%d, val_diff=%.1e\n",
                  ok_imma_am ? "PASS" : "FAIL", R_am, V_am, K_am, am_mm, R_am, am_vdiff);

      (void)cudaFree(dw_am); (void)cudaFree(dsr_am); (void)cudaFree(dx_am);
      (void)cudaFree(dxs_am); (void)cudaFree(dxu_am); (void)cudaFree(dy_am);
      (void)cudaFree(dblk_v); (void)cudaFree(dblk_i); (void)cudaFree(darg_am); (void)cudaFree(dmax_v);
    }

    // ---- Suite 8: Native FITQ 1.0 Bit-Exact 3-Way Horizontal FFN Slicing + Fitq1DenseFfnCpuPool (Compressed & Pre-Unpacked u8) ----
    for (const auto f1_case : std::array<std::pair<vx::fitq::CodeType, const char*>, 2>{
             {{vx::fitq::CodeType::T3P5, "t3p5/maddubs"}, {vx::fitq::CodeType::T2P5, "t2p5/u8-i16"}}}) {
      const int H = 512;
      const int FF = 1536;  // 3 x 512 (exact rot_block = 512 slices: VRAM=512, DMA=512, CPU=512!)
      const int rot_in = 512;
      const int rot_out = 128;
      const uint8_t code = (f1_case.first == vx::fitq::CodeType::T3P5)
                               ? vx::mistral5::fitq1::kCodeT3P5
                               : vx::mistral5::fitq1::kCodeT2P5;
      const auto* cs = vx::fitq::code_spec(f1_case.first);
      const float unit = 0.025f;

      std::mt19937 f1_rng(20261220u + static_cast<uint32_t>(code));
      auto make_packed_mat = [&](int M_r, int K_c, const std::vector<uint32_t>& sin) {
        (void)sin;
        fitq::Fitq1MatrixView v;
        v.kind = vx::fitq::StorageKind::Packed;
        v.code = code;
        v.nrows = M_r;
        v.ncols = K_c;
        v.rot_in = rot_in;
        v.rot_out = rot_out;
        v.unit = unit;
        v.c256 = cs->c256;
        v.tile_words = cs->W;
        return v;
      };

      std::vector<uint32_t> sin_gu(static_cast<size_t>(H / 32));
      std::vector<uint32_t> sin_dn(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_gu(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_dn(static_cast<size_t>(H / 32));
      for (auto& w : sin_gu) w = f1_rng();
      for (auto& w : sin_dn) w = f1_rng();
      for (auto& w : os_gu) w = f1_rng();
      for (auto& w : os_dn) w = f1_rng();

      const size_t gu_st_words = static_cast<size_t>(FF / 16) * static_cast<size_t>(H / 16) * static_cast<size_t>(cs->W);
      const size_t dn_st_words = static_cast<size_t>(H / 16) * static_cast<size_t>(FF / 16) * static_cast<size_t>(cs->W);
      std::vector<uint32_t> g_st(gu_st_words), u_st(gu_st_words), d_st(dn_st_words);
      for (auto& w : g_st) w = f1_rng();
      for (auto& w : u_st) w = f1_rng();
      for (auto& w : d_st) w = f1_rng();

      // Half-precision positive scales (~0.02 .. 0.05)
      auto make_srow = [&](int n) {
        std::vector<uint16_t> sr(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          const float sv = 0.02f + 0.01f * static_cast<float>((i * 7) % 13) / 13.0f;
          __half h = __float2half(sv);
          std::memcpy(&sr[static_cast<size_t>(i)], &h, 2);
        }
        return sr;
      };
      auto g_sr = make_srow(FF);
      auto u_sr = make_srow(FF);
      auto d_sr = make_srow(H);

      fitq::Fitq1MatrixView mv_g = make_packed_mat(FF, H, sin_gu);
      mv_g.streams = g_st.data(); mv_g.s_row = g_sr.data(); mv_g.out_signs = os_gu.data(); mv_g.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_u = make_packed_mat(FF, H, sin_gu);
      mv_u.streams = u_st.data(); mv_u.s_row = u_sr.data(); mv_u.out_signs = os_gu.data(); mv_u.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_d = make_packed_mat(H, FF, sin_dn);
      mv_d.streams = d_st.data(); mv_d.s_row = d_sr.data(); mv_d.out_signs = os_dn.data(); mv_d.sign_in = sin_dn.data();

      const int n_gpu = 1024;
      const int n_cpu = 512;
      std::vector<uint32_t> g_st_gpu(fitq::packed_row_slice_streams_bytes(mv_g, n_gpu) / 4);
      std::vector<uint16_t> g_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> g_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_g, 0, n_gpu, g_st_gpu.data(), g_sr_gpu.data(), g_os_gpu.data());

      std::vector<uint32_t> u_st_gpu(fitq::packed_row_slice_streams_bytes(mv_u, n_gpu) / 4);
      std::vector<uint16_t> u_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> u_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_u, 0, n_gpu, u_st_gpu.data(), u_sr_gpu.data(), u_os_gpu.data());

      std::vector<uint32_t> d_st_gpu(fitq::packed_col_slice_streams_bytes(mv_d, n_gpu) / 4);
      std::vector<uint32_t> d_si_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_col_slice(mv_d, 0, n_gpu, d_st_gpu.data(), d_si_gpu.data());

      std::vector<uint32_t> g_st_cpu(fitq::packed_row_slice_streams_bytes(mv_g, n_cpu) / 4);
      std::vector<uint16_t> g_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> g_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_g, n_gpu, n_cpu, g_st_cpu.data(), g_sr_cpu.data(), g_os_cpu.data());

      std::vector<uint32_t> u_st_cpu(fitq::packed_row_slice_streams_bytes(mv_u, n_cpu) / 4);
      std::vector<uint16_t> u_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> u_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_u, n_gpu, n_cpu, u_st_cpu.data(), u_sr_cpu.data(), u_os_cpu.data());

      std::vector<uint32_t> d_st_cpu(fitq::packed_col_slice_streams_bytes(mv_d, n_cpu) / 4);
      std::vector<uint32_t> d_si_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_col_slice(mv_d, n_gpu, n_cpu, d_st_cpu.data(), d_si_cpu.data());

      // Pre-unpacked row-major uint8_t weights for CPU slice (must be bit-identical to compressed CPU path!)
      const auto cpu_isa = vx::mistral5::fitq1_cpu::select_cpu_isa();
      std::vector<uint8_t> g_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> u_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> d_u8_cpu(static_cast<size_t>(H) * n_cpu);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, g_st_cpu.data(), n_cpu, H, g_u8_cpu.data(), cpu_isa, 4);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, u_st_cpu.data(), n_cpu, H, u_u8_cpu.data(), cpu_isa, 4);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, d_st_cpu.data(), H, n_cpu, d_u8_cpu.data(), cpu_isa, 4);

      const int R_f1 = 16;
      std::vector<float> h_x_f1(static_cast<size_t>(R_f1) * H);
      for (float& v : h_x_f1) v = nd(f1_rng) * 4.0f;

      auto dev_up = [](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        T* p = nullptr;
        (void)cudaMalloc(&p, vec.size() * sizeof(T));
        (void)cudaMemcpy(p, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice);
        return p;
      };
      float* d_xf1 = dev_up(h_x_f1);
      uint32_t* d_sin_gu = dev_up(sin_gu);
      uint32_t* d_sin_dn = dev_up(sin_dn);
      uint32_t* d_os_gu = dev_up(os_gu);
      uint32_t* d_os_dn = dev_up(os_dn);
      uint32_t* d_gst = dev_up(g_st); uint16_t* d_gsr = dev_up(g_sr);
      uint32_t* d_ust = dev_up(u_st); uint16_t* d_usr = dev_up(u_sr);
      uint32_t* d_dst = dev_up(d_st); uint16_t* d_dsr = dev_up(d_sr);
      uint32_t* d_gst_g = dev_up(g_st_gpu); uint16_t* d_gsr_g = dev_up(g_sr_gpu); uint32_t* d_gos_g = dev_up(g_os_gpu);
      uint32_t* d_ust_g = dev_up(u_st_gpu); uint16_t* d_usr_g = dev_up(u_sr_gpu); uint32_t* d_uos_g = dev_up(u_os_gpu);
      uint32_t* d_dst_g = dev_up(d_st_gpu); uint32_t* d_dsi_g = dev_up(d_si_gpu);

      int8_t* d_xi8 = nullptr; float* d_xs = nullptr; int32_t* d_xsum = nullptr;
      int8_t* d_hi8 = nullptr; float* d_hs = nullptr; int32_t* d_hsum = nullptr;
      float *d_g = nullptr, *d_u = nullptr, *d_y_full = nullptr, *d_y_gpu = nullptr;
      (void)cudaMalloc(&d_xi8, static_cast<size_t>(R_f1) * H);
      (void)cudaMalloc(&d_xs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_xsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_hi8, static_cast<size_t>(R_f1) * FF);
      (void)cudaMalloc(&d_hs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_hsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_g, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_u, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_y_full, static_cast<size_t>(R_f1) * H * sizeof(float));
      (void)cudaMalloc(&d_y_gpu, static_cast<size_t>(R_f1) * H * sizeof(float));

      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_xf1, d_sin_gu, R_f1, H, rot_in, false, 0.0f,
                                                  d_xi8, d_xs, d_xsum, nullptr, nullptr);
      // Full GPU reference FFN
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst, d_gsr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_g, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust, d_usr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * FF + 255) / 256, 256>>>(d_g, d_u, R_f1 * FF, false, d_g);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_g, d_sin_dn, R_f1, FF, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, FF, H, false, false, false, d_y_full, nullptr, nullptr);

      // Sliced GPU part [0..1024)
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst_g, d_gsr_g, d_gos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_g, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust_g, d_usr_g, d_uos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * n_gpu + 255) / 256, 256>>>(d_g, d_u, R_f1 * n_gpu, false, d_g);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_g, d_dsi_g, R_f1, n_gpu, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst_g, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, n_gpu, H, false, false, false, d_y_gpu, nullptr, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<int8_t> h_xi8(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_xs(static_cast<size_t>(R_f1));
      std::vector<int32_t> h_xsum(static_cast<size_t>(R_f1));
      std::vector<float> h_y_full(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_gpu(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_cpu_cmp(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_u8(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_cmp1(static_cast<size_t>(H), 0.0f);
      std::vector<float> h_y_cpu_u8_1(static_cast<size_t>(H), 0.0f);
      (void)cudaMemcpy(h_xi8.data(), d_xi8, h_xi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xsum.data(), d_xsum, h_xsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_full.data(), d_y_full, h_y_full.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_gpu.data(), d_y_gpu, h_y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

      vx::mistral5::fitq1_cpu::Fitq1DenseFfnCpuPool pool(4, {}, cpu_isa);
      vx::mistral5::fitq1_cpu::DenseFfnJob job;
      job.gate_streams = g_st_cpu.data(); job.gate_s_row = g_sr_cpu.data(); job.gate_out_signs = g_os_cpu.data();
      job.gate_unit = unit; job.gate_c256 = cs->c256; job.gate_code = code; job.gate_rot_out = rot_out;
      job.up_streams = u_st_cpu.data(); job.up_s_row = u_sr_cpu.data(); job.up_out_signs = u_os_cpu.data();
      job.up_unit = unit; job.up_c256 = cs->c256; job.up_code = code; job.up_rot_out = rot_out;
      job.dn_streams = d_st_cpu.data(); job.dn_s_row = d_sr.data(); job.dn_out_signs = os_dn.data();
      job.dn_sign_in = d_si_cpu.data(); job.dn_unit = unit; job.dn_c256 = cs->c256; job.dn_code = code;
      job.dn_rot_in = rot_in; job.dn_rot_out = rot_out;
      job.x_i8 = h_xi8.data(); job.x_scale = h_xs.data(); job.x_sum = h_xsum.data();
      job.R = R_f1; job.n_embd = H; job.n_cpu = n_cpu; job.is_geglu = false;
      job.ld_y = H;

      // 1) Compressed CPU path (R=8 and R=1)
      job.y_out = h_y_cpu_cmp.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_cmp1.data();
      pool.submit(job);
      (void)pool.wait();

      // 2) Pre-unpacked zero-decode u8 CPU path (R=8 and R=1)
      job.gate_u8 = g_u8_cpu.data();
      job.up_u8 = u_u8_cpu.data();
      job.dn_u8 = d_u8_cpu.data();
      job.R = R_f1;
      job.y_out = h_y_cpu_u8.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_u8_1.data();
      pool.submit(job);
      (void)pool.wait();

      float max_u8_diff_r8 = 0.0f, max_u8_diff_r1 = 0.0f;
      for (size_t i = 0; i < h_y_cpu_cmp.size(); ++i) {
        max_u8_diff_r8 = std::max(max_u8_diff_r8, std::fabs(h_y_cpu_cmp[i] - h_y_cpu_u8[i]));
      }
      for (size_t i = 0; i < h_y_cpu_cmp1.size(); ++i) {
        max_u8_diff_r1 = std::max(max_u8_diff_r1, std::fabs(h_y_cpu_cmp1[i] - h_y_cpu_u8_1[i]));
      }

      std::vector<float> h_y_comb(h_y_full.size());
      for (size_t i = 0; i < h_y_full.size(); ++i) h_y_comb[i] = h_y_gpu[i] + h_y_cpu_u8[i];
      const double cos_f1_3way = cosine_similarity(h_y_comb, h_y_full);
      const bool ok_f1_3way = (cos_f1_3way > 0.9999) && (max_u8_diff_r8 < 1e-5f) && (max_u8_diff_r1 < 1e-5f);
      if (!ok_f1_3way) ++failures;
      std::printf(" [%s] FITQ 1.0 3-Way FFN (%s, R=1/%d, rot=512): cos=%.6f, u8_diff(R=1/8)=%.1e/%.1e\n",
                  ok_f1_3way ? "PASS" : "FAIL", f1_case.second, R_f1, cos_f1_3way, max_u8_diff_r1, max_u8_diff_r8);

      (void)cudaFree(d_xf1); (void)cudaFree(d_sin_gu); (void)cudaFree(d_sin_dn);
      (void)cudaFree(d_os_gu); (void)cudaFree(d_os_dn);
      (void)cudaFree(d_gst); (void)cudaFree(d_gsr); (void)cudaFree(d_ust); (void)cudaFree(d_usr);
      (void)cudaFree(d_dst); (void)cudaFree(d_dsr);
      (void)cudaFree(d_gst_g); (void)cudaFree(d_gsr_g); (void)cudaFree(d_gos_g);
      (void)cudaFree(d_ust_g); (void)cudaFree(d_usr_g); (void)cudaFree(d_uos_g);
      (void)cudaFree(d_dst_g); (void)cudaFree(d_dsi_g);
      (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xsum);
      (void)cudaFree(d_hi8); (void)cudaFree(d_hs); (void)cudaFree(d_hsum);
      (void)cudaFree(d_g); (void)cudaFree(d_u); (void)cudaFree(d_y_full); (void)cudaFree(d_y_gpu);
    }

    // Large-K (K=6656, rot_in=512) warp-register `cta_rot512_a8_large_k` bit-exact parity vs exact FP32 rotation:
    {
      const int R_rk = 4, K_rk = 6656;
      std::mt19937 rk_rng(777888);
      std::vector<float> hx(static_cast<size_t>(R_rk) * K_rk);
      for (float& v : hx) v = nd(rk_rng) * 3.0f;
      std::vector<uint32_t> hsin(static_cast<size_t>(K_rk / 32));
      for (uint32_t& w : hsin) w = rk_rng();
      float *dx = nullptr, *df32 = nullptr, *d_f32_ref = nullptr, *d_sc = nullptr;
      uint32_t* dsin = nullptr;
      int8_t* di8 = nullptr;
      int32_t* dsum = nullptr;
      (void)cudaMalloc(&dx, hx.size() * sizeof(float));
      (void)cudaMalloc(&df32, hx.size() * sizeof(float));
      (void)cudaMalloc(&d_f32_ref, hx.size() * sizeof(float));
      (void)cudaMalloc(&dsin, hsin.size() * sizeof(uint32_t));
      (void)cudaMalloc(&di8, hx.size());
      (void)cudaMalloc(&d_sc, R_rk * sizeof(float));
      (void)cudaMalloc(&dsum, R_rk * sizeof(int32_t));
      (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsin, hsin.data(), hsin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(dx, dsin, R_rk, K_rk, 512, false, 0.0f, di8, d_sc, dsum, df32, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_f32(dx, dsin, R_rk, K_rk, 512, false, 0.0f, d_f32_ref, nullptr);
      (void)cudaDeviceSynchronize();
      std::vector<int8_t> hi8(hx.size());
      std::vector<float> hsc(R_rk), href(hx.size());
      std::vector<int32_t> hsum(R_rk);
      (void)cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsc.data(), d_sc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsum.data(), dsum, hsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(href.data(), d_f32_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost);
      int max_qdiff = 0;
      int sum_mm = 0;
      for (int r = 0; r < R_rk; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < K_rk; ++c) amax = std::max(amax, std::fabs(href[static_cast<size_t>(r) * K_rk + c]));
        const float inv = 127.0f / std::max(amax, 1e-8f);
        int32_t sref = 0;
        for (int c = 0; c < K_rk; ++c) {
          const int qref = std::clamp(static_cast<int>(std::lrintf(href[static_cast<size_t>(r) * K_rk + c] * inv)), -127, 127);
          const int qgot = static_cast<int>(hi8[static_cast<size_t>(r) * K_rk + c]);
          max_qdiff = std::max(max_qdiff, std::abs(qref - qgot));
          sref += qgot;
        }
        if (sref != hsum[static_cast<size_t>(r)]) ++sum_mm;
      }
      const bool ok_rk = (max_qdiff <= 1) && (sum_mm == 0);
      if (!ok_rk) ++failures;
      std::printf(" [%s] FITQ 1.0 Large-K Warp-Reg rot512_a8 (K=%d, R=%d): max_qdiff=%d, sum_mm=%d\n",
                  ok_rk ? "PASS" : "FAIL", K_rk, R_rk, max_qdiff, sum_mm);
      (void)cudaFree(dx); (void)cudaFree(df32); (void)cudaFree(d_f32_ref);
      (void)cudaFree(dsin); (void)cudaFree(di8); (void)cudaFree(d_sc); (void)cudaFree(dsum);
    }
  }

  // ---- Suite 7: Universal Dense Models (All 10 K-Quant/Legacy/IQ Formats GEMV + cuBLAS FP16 Prefill, LayerNorm, Non-Gated GELU, head_dim=80, YaRN, Heterogeneous Engine) ----
  {
    // 7a) All 10 new GGML quant formats + F16/BF16/Q8_0/Q4_0: M=5 GEMV AND M=32 cuBLAS FP16 strip prefill (N=131 non-mult-8!)
    const int N_u = 131;
    const int K_u = 512;
    const int M_gemv = 5;
    const int M_pf = 32;
    std::mt19937 urng(20261221);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::vector<float> hx_u(static_cast<size_t>(M_pf) * K_u);
    for (float& v : hx_u) v = nd(urng) * 4.0f;

    float *dx_u = nullptr, *dy_gemv = nullptr, *dy_pf = nullptr;
    void* d_sc_u = nullptr;
    const size_t sc_u_bytes = 4ull << 20;
    (void)cudaMalloc(&dx_u, hx_u.size() * sizeof(float));
    (void)cudaMalloc(&dy_gemv, static_cast<size_t>(M_gemv) * N_u * sizeof(float));
    (void)cudaMalloc(&dy_pf, static_cast<size_t>(M_pf) * N_u * sizeof(float));
    (void)cudaMalloc(&d_sc_u, sc_u_bytes);
    (void)cudaMemcpy(dx_u, hx_u.data(), hx_u.size() * sizeof(float), cudaMemcpyHostToDevice);

    const uint32_t u_types[] = {
        static_cast<uint32_t>(vx::GgmlType::F32),     static_cast<uint32_t>(vx::GgmlType::F16),
        static_cast<uint32_t>(vx::GgmlType::BF16),    static_cast<uint32_t>(vx::GgmlType::Q4_0),
        static_cast<uint32_t>(vx::GgmlType::Q4_1),    static_cast<uint32_t>(vx::GgmlType::Q5_0),
        static_cast<uint32_t>(vx::GgmlType::Q5_1),    static_cast<uint32_t>(vx::GgmlType::Q8_0),
        static_cast<uint32_t>(vx::GgmlType::Q8_1),    static_cast<uint32_t>(vx::GgmlType::Q1_0),
        static_cast<uint32_t>(vx::GgmlType::Q2_0),    static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),    static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),    static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::Q8_K),    static_cast<uint32_t>(vx::GgmlType::IQ1_S),
        static_cast<uint32_t>(vx::GgmlType::IQ1_M),   static_cast<uint32_t>(vx::GgmlType::IQ2_XXS),
        static_cast<uint32_t>(vx::GgmlType::IQ2_XS),  static_cast<uint32_t>(vx::GgmlType::IQ2_S),
        static_cast<uint32_t>(vx::GgmlType::IQ3_XXS), static_cast<uint32_t>(vx::GgmlType::IQ3_S),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL),  static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
        static_cast<uint32_t>(vx::GgmlType::TQ1_0),   static_cast<uint32_t>(vx::GgmlType::TQ2_0),
        static_cast<uint32_t>(vx::GgmlType::MXFP4),   static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
    };

    auto set_f16_le = [](uint8_t* p, float v) {
      const uint16_t h = vx::quant::fp32_to_fp16(v);
      p[0] = static_cast<uint8_t>(h & 0xFFu);
      p[1] = static_cast<uint8_t>(h >> 8);
    };

    int u_pass = 0;
    int u_total = 0;
    for (uint32_t tp : u_types) {
      ++u_total;
      const size_t rb = vx::quant::row_bytes(tp, K_u);
      std::vector<uint8_t> hw(static_cast<size_t>(N_u) * rb);
      if (tp == static_cast<uint32_t>(vx::GgmlType::F32)) {
        auto* fp = reinterpret_cast<float*>(hw.data());
        for (int i = 0; i < N_u * K_u; ++i) fp[i] = nd(urng) * 0.5f;
      } else if (tp == static_cast<uint32_t>(vx::GgmlType::F16)) {
        for (int i = 0; i < N_u * K_u; ++i) set_f16_le(hw.data() + static_cast<size_t>(i) * 2, nd(urng));
      } else if (tp == static_cast<uint32_t>(vx::GgmlType::BF16)) {
        for (int i = 0; i < N_u * K_u; ++i) {
          const uint16_t b = vx::quant::fp32_to_bf16(nd(urng));
          hw[static_cast<size_t>(i) * 2 + 0] = static_cast<uint8_t>(b & 0xFFu);
          hw[static_cast<size_t>(i) * 2 + 1] = static_cast<uint8_t>(b >> 8);
        }
      } else {
        // Fill payload bytes randomly, then overwrite header scales with clean finite values!
        for (uint8_t& b : hw) b = static_cast<uint8_t>(u8d(urng));
        const auto ti = vx::ggml_type_info(tp);
        const int nb = K_u / static_cast<int>(ti->block_elems);
        for (int r = 0; r < N_u; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
            const float sc_d = 0.005f + 0.015f * std::fabs(nd(urng));
            const float sc_m = 0.01f * nd(urng);
            switch (static_cast<vx::GgmlType>(tp)) {
              case vx::GgmlType::Q4_0:
              case vx::GgmlType::Q5_0:
              case vx::GgmlType::Q8_0:
              case vx::GgmlType::Q1_0:
              case vx::GgmlType::Q2_0:
              case vx::GgmlType::IQ4_NL:
              case vx::GgmlType::IQ4_XS:
              case vx::GgmlType::IQ1_S:
              case vx::GgmlType::IQ2_XXS:
              case vx::GgmlType::IQ2_XS:
              case vx::GgmlType::IQ2_S:
              case vx::GgmlType::IQ3_XXS:
              case vx::GgmlType::IQ3_S:
                set_f16_le(blk, sc_d * 0.25f);
                break;
              case vx::GgmlType::Q4_1:
              case vx::GgmlType::Q5_1:
              case vx::GgmlType::Q8_1:
              case vx::GgmlType::Q4_K:
              case vx::GgmlType::Q5_K:
                set_f16_le(blk, sc_d * 0.25f);
                set_f16_le(blk + 2, std::fabs(sc_m));
                break;
              case vx::GgmlType::Q2_K:
                set_f16_le(blk + 80, sc_d * 0.25f);
                set_f16_le(blk + 82, std::fabs(sc_m));
                break;
              case vx::GgmlType::Q3_K:
                set_f16_le(blk + 108, sc_d * 0.125f);
                break;
              case vx::GgmlType::Q6_K:
                set_f16_le(blk + 208, sc_d * 0.0625f);
                break;
              case vx::GgmlType::Q8_K: {
                const float sf = sc_d * 0.0625f;
                std::memcpy(blk, &sf, sizeof(sf));
                break;
              }
              case vx::GgmlType::IQ1_M: {
                const uint16_t h16 = vx::quant::fp32_to_fp16(sc_d * 0.125f);
                blk[49] = static_cast<uint8_t>((blk[49] & 0x0Fu) | ((h16 & 0x000Fu) << 4));
                blk[51] = static_cast<uint8_t>((blk[51] & 0x0Fu) | (h16 & 0x00F0u));
                blk[53] = static_cast<uint8_t>((blk[53] & 0x0Fu) | ((h16 >> 4) & 0x00F0u));
                blk[55] = static_cast<uint8_t>((blk[55] & 0x0Fu) | ((h16 >> 8) & 0x00F0u));
                break;
              }
              case vx::GgmlType::TQ1_0:
                set_f16_le(blk + 52, sc_d);
                break;
              case vx::GgmlType::TQ2_0:
                set_f16_le(blk + 64, sc_d);
                break;
              case vx::GgmlType::MXFP4:
                blk[0] = static_cast<uint8_t>(124 + ((r + b) & 3));
                break;
              case vx::GgmlType::GGML_NVFP4:
                blk[0] = static_cast<uint8_t>(0x30u + ((r + b) & 7));
                blk[1] = static_cast<uint8_t>(0x38u + ((r + b + 1) & 7));
                blk[2] = static_cast<uint8_t>(0x28u + ((r + b + 2) & 7));
                blk[3] = static_cast<uint8_t>(0x34u + ((r + b + 3) & 7));
                break;
              default:
                break;
            }
          }
        }
      }

      std::vector<float> ref_pf(static_cast<size_t>(M_pf) * N_u, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_u));
      for (int r = 0; r < N_u; ++r) {
        vx::quant::dequant_row(tp, hw.data() + static_cast<size_t>(r) * rb, K_u, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_u; ++k) acc += static_cast<double>(row_deq[static_cast<size_t>(k)]) * hx_u[static_cast<size_t>(m) * K_u + k];
          ref_pf[static_cast<size_t>(m) * N_u + r] = static_cast<float>(acc);
        }
      }
      std::vector<float> ref_gemv(ref_pf.begin(), ref_pf.begin() + static_cast<std::ptrdiff_t>(M_gemv * N_u));

      uint8_t* dw_u = nullptr;
      (void)cudaMalloc(&dw_u, hw.size() + 64);
      (void)cudaMemset(dw_u + hw.size(), 0, 64);
      (void)cudaMemcpy(dw_u, hw.data(), hw.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_u, rb, N_u, K_u, dx_u, K_u,
                                          nullptr, nullptr, nullptr, M_gemv, dy_gemv, N_u,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_u, rb, N_u, K_u, dx_u, K_u,
                                          nullptr, nullptr, nullptr, M_pf, dy_pf, N_u,
                                          false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          nullptr, false, d_sc_u, sc_u_bytes, false);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_gemv(ref_gemv.size()), h_pf(ref_pf.size());
      (void)cudaMemcpy(h_gemv.data(), dy_gemv, h_gemv.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_pf.data(), dy_pf, h_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dw_u);

      float max_gemv_err = 0.0f;
      for (size_t i = 0; i < ref_gemv.size(); ++i) {
        max_gemv_err = std::max(max_gemv_err, std::fabs(h_gemv[i] - ref_gemv[i]));
      }
      const double cos_gemv = cosine_similarity(h_gemv, ref_gemv);
      const double cos_pf = cosine_similarity(h_pf, ref_pf);
      const bool ok_tp = (cos_gemv > 0.99999) && (cos_pf > 0.9999);
      if (ok_tp) ++u_pass;
      else {
        ++failures;
        std::printf(" [FAIL] Universal %-7s GEMV err=%.2e cos=%.7f | cuBLAS-FP16-Prefill cos=%.7f\n",
                    std::string(vx::ggml_type_name(tp)).c_str(), max_gemv_err, cos_gemv, cos_pf);
      }
    }
    (void)cudaFree(dx_u); (void)cudaFree(dy_gemv); (void)cudaFree(dy_pf); (void)cudaFree(d_sc_u);
    std::printf(" [%s] Universal GGML-28 + MXFP4 + NVFP4 Formats (GEMV M=5 + cuBLAS FP16 Prefill M=32, N=131): %d/%d passed\n",
                (u_pass == u_total) ? "PASS" : "FAIL", u_pass, u_total);

    // Direct independent GGML ground-truth vector check on GPU for MXFP4 (32 elems) & GGML_NVFP4 (64 elems)
    // using unit basis vectors e_k so a shared CPU+GPU indexing error can never cancel out!
    {
      uint8_t h_mxfp4[17]{};
      h_mxfp4[0] = 128u;  // d = 2.0
      h_mxfp4[1] = 0x92u; // y[0]=+2.0, y[16]=-1.0
      h_mxfp4[2] = 0xB3u; // y[1]=+3.0, y[17]=-3.0

      uint8_t h_nvfp4[36]{};
      h_nvfp4[0] = 0x38u;  // sb0 d = 1.0
      h_nvfp4[1] = 0x40u;  // sb1 d = 2.0
      h_nvfp4[4 + 0] = 0x92u;  // y[0]=+1.0, y[8]=-0.5
      h_nvfp4[4 + 8] = 0xC4u;  // y[16]=+4.0, y[24]=-4.0

      std::vector<float> h_eye64(64 * 64, 0.0f);
      for (int k = 0; k < 64; ++k) h_eye64[static_cast<size_t>(k) * 64 + k] = 1.0f;
      std::vector<float> h_eye32(32 * 32, 0.0f);
      for (int k = 0; k < 32; ++k) h_eye32[static_cast<size_t>(k) * 32 + k] = 1.0f;

      uint8_t *d_mx = nullptr, *d_nv = nullptr;
      float *d_e32 = nullptr, *d_e64 = nullptr, *d_o32 = nullptr, *d_o64 = nullptr;
      (void)cudaMalloc(&d_mx, 64); (void)cudaMemset(d_mx, 0, 64);
      (void)cudaMalloc(&d_nv, 64); (void)cudaMemset(d_nv, 0, 64);
      (void)cudaMalloc(&d_e32, 32 * 32 * sizeof(float));
      (void)cudaMalloc(&d_e64, 64 * 64 * sizeof(float));
      (void)cudaMalloc(&d_o32, 32 * sizeof(float));
      (void)cudaMalloc(&d_o64, 64 * sizeof(float));
      (void)cudaMemcpy(d_mx, h_mxfp4, sizeof(h_mxfp4), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_nv, h_nvfp4, sizeof(h_nvfp4), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_e32, h_eye32.data(), h_eye32.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_e64, h_eye64.data(), h_eye64.size() * sizeof(float), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, static_cast<uint32_t>(vx::GgmlType::MXFP4),
                                          d_mx, 17, 1, 32, d_e32, 32, nullptr, nullptr, nullptr, 32, d_o32, 1,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4),
                                          d_nv, 36, 1, 64, d_e64, 64, nullptr, nullptr, nullptr, 64, d_o64, 1,
                                          false, /*exact_fp32=*/true, /*allow_tc=*/false);
      (void)cudaDeviceSynchronize();
      float g_mx[32]{}, g_nv[64]{};
      (void)cudaMemcpy(g_mx, d_o32, sizeof(g_mx), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(g_nv, d_o64, sizeof(g_nv), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_mx); (void)cudaFree(d_nv); (void)cudaFree(d_e32);
      (void)cudaFree(d_e64); (void)cudaFree(d_o32); (void)cudaFree(d_o64);

      const bool ok_mx = (std::fabs(g_mx[0] - 2.0f) < 1e-5f) && (std::fabs(g_mx[1] - 3.0f) < 1e-5f) &&
                         (std::fabs(g_mx[2]) < 1e-5f) && (std::fabs(g_mx[16] - (-1.0f)) < 1e-5f) &&
                         (std::fabs(g_mx[17] - (-3.0f)) < 1e-5f);
      const bool ok_nv = (std::fabs(g_nv[0] - 1.0f) < 1e-5f) && (std::fabs(g_nv[1]) < 1e-5f) &&
                         (std::fabs(g_nv[8] - (-0.5f)) < 1e-5f) && (std::fabs(g_nv[16] - 4.0f) < 1e-5f) &&
                         (std::fabs(g_nv[24] - (-4.0f)) < 1e-5f);
      if (!ok_mx || !ok_nv) ++failures;
      std::printf(" [%s] GPU Direct GGML Ground-Truth Indexing (MXFP4 y[0]=%.1f,y[16]=%.1f | NVFP4 y[0]=%.1f,y[8]=%.1f,y[16]=%.1f,y[24]=%.1f)\n",
                  (ok_mx && ok_nv) ? "PASS" : "FAIL", g_mx[0], g_mx[16], g_nv[0], g_nv[8], g_nv[16], g_nv[24]);
    }

    // 7b) End-to-End Heterogeneous Q4_K / Q6_K / Q8_0 + LayerNorm + Non-Gated GELU + Biases + head_dim=80 + YaRN RoPE Engine vs Golden CPU!
    {
      ref::RawDenseWeights rw;
      auto& sp = rw.spec;
      sp.name = "synthetic-hetero-q4km-ln-d80-yarn";
      sp.family = model::Family::GenericDense;
      sp.act = model::ActKind::GELU;
      sp.norm_kind = model::NormKind::LayerNorm;
      sp.n_layer = 2;
      sp.n_embd = 256;
      sp.n_vocab = 128;
      sp.rms_eps = 1e-5f;
      sp.embd_type = static_cast<uint32_t>(vx::GgmlType::F16);
      sp.head_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
      sp.attn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
      sp.ffn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);

      auto make_quant_mat = [&](uint32_t tp, int rows, int cols) {
        ref::RawTensor t;
        t.type = tp;
        t.nrows = rows;
        t.ncols = cols;
        const size_t rb = vx::quant::row_bytes(tp, cols);
        t.owned.resize(static_cast<size_t>(rows) * rb);
        if (tp == static_cast<uint32_t>(vx::GgmlType::F16)) {
          for (int i = 0; i < rows * cols; ++i) set_f16_le(t.owned.data() + static_cast<size_t>(i) * 2, nd(urng));
          return t;
        }
        for (uint8_t& b : t.owned) b = static_cast<uint8_t>(u8d(urng));
        const auto ti = vx::ggml_type_info(tp);
        const int nb = cols / static_cast<int>(ti->block_elems);
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = t.owned.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
            const float sc_d = 0.004f + 0.006f * std::fabs(nd(urng));
            if (tp == static_cast<uint32_t>(vx::GgmlType::Q4_K)) {
              set_f16_le(blk, sc_d * 0.25f);
              set_f16_le(blk + 2, sc_d * 0.5f);
            } else if (tp == static_cast<uint32_t>(vx::GgmlType::Q6_K)) {
              set_f16_le(blk + 208, sc_d * 0.05f);
            } else if (tp == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
              set_f16_le(blk, sc_d * 0.08f);
            }
          }
        }
        return t;
      };
      auto make_vec = [&](int n, float base) {
        std::vector<float> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + nd(urng) * 0.1f;
        return v;
      };

      rw.token_embd = make_quant_mat(sp.embd_type, sp.n_vocab, sp.n_embd);
      rw.output_norm = make_vec(sp.n_embd, 1.0f);
      rw.output_norm_bias = make_vec(sp.n_embd, 0.02f);
      rw.output_head = make_quant_mat(sp.head_type, sp.n_vocab, sp.n_embd);
      sp.bytes_embd = rw.token_embd.owned.size();
      sp.bytes_head = rw.output_head.owned.size();
      sp.bytes_norms = static_cast<uint64_t>(sp.n_embd) * 8u;

      for (int l = 0; l < sp.n_layer; ++l) {
        model::LayerSpec ls;
        ls.layer_idx = l;
        ls.n_head = 4;
        ls.n_head_kv = 2;
        ls.head_dim = 80;       // Non-32-multiple head_dim!
        ls.rope_dim = 64;       // Partial RoPE (64 of 80)!
        ls.rope_base = 10000.0f;
        ls.rope_scaling_kind = model::RopeScalingKind::YaRN;
        ls.rope_llama3_factor = 4.0f;
        ls.rope_llama3_orig_ctx = 4096;
        ls.n_ff = 512;
        ls.has_ffn_gate = false;
        ls.has_qkv_bias = true;
        ls.has_o_bias = true;
        ls.has_ffn_bias = true;
        ls.has_norm_bias = true;
        ls.layer_attn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wq_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wk_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.wv_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);  // Heterogeneous Attn (Q4_K_M style)!
        ls.wo_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);  // K=320 (divisible by 32)
        ls.layer_ffn_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
        ls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);  // Heterogeneous FFN (Q4_K_M style)!

        ref::RawLayerWeights lw;
        lw.attn_norm = make_vec(sp.n_embd, 1.0f);
        lw.attn_norm_bias = make_vec(sp.n_embd, -0.02f);
        lw.ffn_norm = make_vec(sp.n_embd, 1.0f);
        lw.ffn_norm_bias = make_vec(sp.n_embd, 0.03f);
        lw.wq = make_quant_mat(ls.wq_type, ls.q_dim(), sp.n_embd);
        lw.wk = make_quant_mat(ls.wk_type, ls.kv_dim(), sp.n_embd);
        lw.wv = make_quant_mat(ls.wv_type, ls.kv_dim(), sp.n_embd);
        lw.wo = make_quant_mat(ls.wo_type, sp.n_embd, ls.q_dim());
        lw.bq = make_vec(ls.q_dim(), 0.01f);
        lw.bk = make_vec(ls.kv_dim(), -0.01f);
        lw.bv = make_vec(ls.kv_dim(), 0.015f);
        lw.bo = make_vec(sp.n_embd, 0.02f);
        lw.ffn_up = make_quant_mat(ls.ffn_up_type, ls.n_ff, sp.n_embd);
        lw.ffn_down = make_quant_mat(ls.ffn_down_type, sp.n_embd, ls.n_ff);
        lw.b_ffn_up = make_vec(ls.n_ff, 0.01f);
        lw.b_ffn_down = make_vec(sp.n_embd, -0.01f);

        const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
        const uint64_t fb = lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
        sp.layer_attn_bytes.push_back(ab);
        sp.layer_ffn_bytes.push_back(fb);
        sp.bytes_attn_total += ab;
        sp.bytes_ffn_total += fb;
        sp.layers.push_back(ls);
        rw.layers.push_back(std::move(lw));
      }

      plan::SplitPlan hplan{};
      hplan.attn_layers_in_vram = 2;
      hplan.pinned_head_vram_bytes = sp.bytes_head + sp.bytes_norms;
      hplan.layers.resize(2);
      for (int l = 0; l < 2; ++l) {
        hplan.layers[l].layer_idx = l;
        hplan.layers[l].attn_in_vram = true;
        hplan.layers[l].total_ffn_blocks128 = 4;  // 512 neurons -> split 256 VRAM + 256 CPU on L1!
        hplan.layers[l].vram_ffn_blocks128 = (l == 0) ? 4 : 2;
        hplan.layers[l].dma_ffn_blocks128 = 0;
        hplan.layers[l].cpu_ffn_blocks128 = (l == 0) ? 0 : 2;
      }

      ref::GoldenCpuReference gold(rw, 64, /*kv_int8=*/true);
      engine::EngineConfig hcfg;
      hcfg.device = device;
      hcfg.max_context = 64;
      hcfg.cpu_threads = 2;
      hcfg.exact_fp32_fitq = false;
      hcfg.allow_imma = true;
      engine::HybridDenseEngine heng(rw, hplan, hcfg);

      const std::vector<int32_t> htoks = {
          2, 11, 27, 45, 63, 19, 88, 7, 102, 33, 14, 51, 90, 22, 6, 41, 79, 13, 55, 117
      };
      std::vector<float> r_lg(128), g_lg(128), pf_lg(128);
      double max_dec_kl = 0.0;
      int dec_top_ok = 0;
      for (int32_t tk : htoks) {
        gold.forward_token(tk, r_lg.data());
        const int32_t gt = heng.decode_one(tk, g_lg.data());
        const int32_t rt = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
        if (gt == rt) ++dec_top_ok;
        max_dec_kl = std::max(max_dec_kl, kl_divergence_logits(r_lg.data(), g_lg.data(), 128));
      }
      heng.reset_kv();
      const int32_t pf_top = heng.prefill(htoks, pf_lg.data());
      const int32_t last_rt = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
      const double pf_kl = kl_divergence_logits(r_lg.data(), pf_lg.data(), 128);
      const bool ok_het = (max_dec_kl < 1e-3) && (pf_kl < 1e-3) &&
                          (dec_top_ok >= static_cast<int>(htoks.size()) - 1) && (pf_top == last_rt);
      if (!ok_het) ++failures;
      std::printf(" [%s] End-to-End Heterogeneous Q4_K/Q6_K/Q8_0 + LayerNorm + Non-Gated GELU + Biases + head_dim=80 + YaRN + Hybrid Offload: dec_KL=%.2e, pf_KL=%.2e, greedy=%d/%zu\n",
                  ok_het ? "PASS" : "FAIL", max_dec_kl, pf_kl, dec_top_ok, htoks.size());
    }

    // ---- Suite 7: GPU Zero-Full-Vocab-D2H Exact SpecInfer Softmax Query & Residual Sampler Parity (M=16, V=202048, T=0.7) ----
    {
      const int M_sp = 16;
      const int V_sp = 202048;
      std::mt19937 sp_rng(202607);
      std::normal_distribution<float> sp_nd(0.0f, 3.2f);
      std::vector<float> h_raw(static_cast<size_t>(M_sp) * V_sp);
      for (float& v : h_raw) v = sp_nd(sp_rng);
      // Plant a few sharp high-probability peaks per row to exercise softmax tails, min_p, and sparse residual subtraction!
      for (int m = 0; m < M_sp; ++m) {
        h_raw[static_cast<size_t>(m) * V_sp + (m * 997 + 13) % V_sp] = 18.5f;
        h_raw[static_cast<size_t>(m) * V_sp + (m * 4093 + 77) % V_sp] = 17.8f;
        h_raw[static_cast<size_t>(m) * V_sp + (m * 8191 + 5) % V_sp] = 16.4f;
      }

      float* d_raw = nullptr;
      (void)cudaMalloc(&d_raw, h_raw.size() * sizeof(float));
      (void)cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice);

      kern::gpu::GpuSpecSamplerState st{};
      const bool init_ok = (st.init() == cudaSuccess);

      // Build synthetic 15-edge tree query + grammar mask (masking ~70% of vocab)
      kern::gpu::DevEdgeQuery64 dq{};
      dq.count = M_sp - 1;
      for (int c = 1; c < M_sp; ++c) {
        dq.row[c - 1] = c - 1;
        dq.tok[c - 1] = ((c - 1) * 997 + 13) % V_sp;
      }
      const int mw = (V_sp + 63) / 64;
      std::vector<std::vector<uint64_t>> masks(static_cast<size_t>(M_sp), std::vector<uint64_t>(static_cast<size_t>(mw), 0ull));
      std::vector<const uint64_t*> mask_ptrs(static_cast<size_t>(M_sp));
      for (int m = 0; m < M_sp; ++m) {
        for (int w = 0; w < mw; ++w) {
          masks[static_cast<size_t>(m)][static_cast<size_t>(w)] =
              (static_cast<uint64_t>(sp_rng()) << 32) ^ static_cast<uint64_t>(sp_rng());
          masks[static_cast<size_t>(m)][static_cast<size_t>(w)] &=
              ((static_cast<uint64_t>(sp_rng()) << 32) ^ static_cast<uint64_t>(sp_rng()));
        }
        // Guarantee peak tokens are allowed
        const int pk0 = (m * 997 + 13) % V_sp;
        const int pk1 = (m * 4093 + 77) % V_sp;
        masks[static_cast<size_t>(m)][static_cast<size_t>(pk0 >> 6)] |= (1ull << (pk0 & 63));
        masks[static_cast<size_t>(m)][static_cast<size_t>(pk1 >> 6)] |= (1ull << (pk1 & 63));
        mask_ptrs[static_cast<size_t>(m)] = masks[static_cast<size_t>(m)].data();
      }

      double worst_prob_err = 0.0;
      int sample_mismatches = 0;
      int sample_total = 0;
      double worst_copy_err = 0.0;

      struct CaseCfg { float mult; float cap; float temp; float min_p; bool use_mask; };
      const CaseCfg cases[3] = {
          {1.0f, 0.0f, 0.7f, 0.0f, false},   // Muse-Glimmer T=0.7 unguided
          {1.0f, 30.0f, 0.7f, 0.05f, false}, // Gemma-4 softcap + min_p=0.05
          {1.0f, 0.0f, 0.7f, 0.0f, true},    // T=0.7 Grammar-Guided JSON bitmask
      };
      for (int ci = 0; ci < 3; ++ci) {
        const auto& cc = cases[ci];
        float rmax[engine::kMaxSpecWindow] = {};
        double rZ[engine::kMaxSpecWindow] = {};
        float eprob[engine::GpuLogitQuery::kMaxEdges] = {};
        (void)kern::gpu::gpu_query_tree_probs(
            nullptr, st, d_raw, M_sp, V_sp, cc.mult, cc.cap, cc.temp, cc.min_p, dq,
            rmax, rZ, eprob, cc.use_mask ? mask_ptrs.data() : nullptr, cc.use_mask ? mw : 0);

        // Compare edge probs + single-row residual sample against exact FP64 CPU reference!
        const float inv_t = 1.0f / cc.temp;
        for (int c = 1; c < M_sp; ++c) {
          const int r = dq.row[c - 1];
          const int tk = dq.tok[c - 1];
          const float* row_ptr = h_raw.data() + static_cast<size_t>(r) * V_sp;
          float mx = -1e38f;
          std::vector<float> scaled(static_cast<size_t>(V_sp), -1e38f);
          for (int i = 0; i < V_sp; ++i) {
            if (cc.use_mask && ((masks[static_cast<size_t>(r)][static_cast<size_t>(i >> 6)] >> (i & 63)) & 1ull) == 0ull) continue;
            float v = row_ptr[i] * cc.mult;
            if (cc.cap > 0.0f) v = cc.cap * std::tanh(v / cc.cap);
            scaled[static_cast<size_t>(i)] = v;
            mx = std::max(mx, v * inv_t);
          }
          double Z_ref = 0.0;
          std::vector<float> p_ref(static_cast<size_t>(V_sp), 0.0f);
          for (int i = 0; i < V_sp; ++i) {
            if (scaled[static_cast<size_t>(i)] <= -1e30f) continue;
            const float e = std::exp(scaled[static_cast<size_t>(i)] * inv_t - mx);
            if (cc.min_p > 0.0f && e < cc.min_p) continue;
            p_ref[static_cast<size_t>(i)] = e;
            Z_ref += static_cast<double>(e);
          }
          const float inv_z = static_cast<float>(1.0 / std::max(1e-30, Z_ref));
          for (float& pv : p_ref) pv *= inv_z;
          worst_prob_err = std::max(worst_prob_err, std::fabs(static_cast<double>(eprob[c - 1]) - static_cast<double>(p_ref[static_cast<size_t>(tk)])));

          if (c == 4) {
            // Verify copy_logit_row on softcapped row too
            if (ci == 1) {
              std::vector<float> h_cp(static_cast<size_t>(V_sp));
              (void)kern::gpu::gpu_copy_logit_row(nullptr, st, d_raw, r, V_sp, cc.mult, cc.cap, h_cp.data());
              for (int i = 0; i < V_sp; ++i) {
                worst_copy_err = std::max(worst_copy_err, std::fabs(static_cast<double>(h_cp[static_cast<size_t>(i)]) - static_cast<double>(scaled[static_cast<size_t>(i)])));
              }
            }
            // Verify exact residual categorical draw across 6 u_rand draws with sparse subtraction!
            kern::gpu::DevSparseSub64 dsub{};
            const int pk0 = (r * 997 + 13) % V_sp;
            const int pk1 = (r * 4093 + 77) % V_sp;
            dsub.count = 3;
            dsub.ids[0] = pk0; dsub.probs[0] = 0.45f;
            dsub.ids[1] = pk1; dsub.probs[1] = 2.0f;  // zeroed deterministic backup!
            dsub.ids[2] = 17;  dsub.probs[2] = 0.01f;

            std::vector<float> p_rem = p_ref;
            for (int k = 0; k < dsub.count; ++k) {
              p_rem[static_cast<size_t>(dsub.ids[k])] = std::max(0.0f, p_rem[static_cast<size_t>(dsub.ids[k])] - dsub.probs[k]);
            }
            double rem_sum = 0.0;
            for (float v : p_rem) rem_sum += static_cast<double>(v);
            const std::vector<float>& dist = (rem_sum > 1e-12) ? p_rem : p_ref;
            const double dist_tot = (rem_sum > 1e-12) ? rem_sum : 1.0;

            for (double u : {0.0, 0.05, 0.27, 0.53, 0.81, 0.9999}) {
              int32_t gpu_tok = -1;
              (void)kern::gpu::gpu_sample_residual_row(
                  nullptr, st, d_raw, r, V_sp, cc.mult, cc.cap, cc.temp, cc.min_p,
                  rmax[r], rZ[r], dsub, u, gpu_tok,
                  cc.use_mask ? mask_ptrs[static_cast<size_t>(r)] : nullptr, cc.use_mask ? mw : 0);
              double rem_t = u * dist_tot;
              int32_t cpu_tok = 0;
              for (int i = 0; i < V_sp; ++i) {
                if (dist[static_cast<size_t>(i)] > 0.0f) cpu_tok = i;
                rem_t -= static_cast<double>(dist[static_cast<size_t>(i)]);
                if (rem_t <= 0.0 && dist[static_cast<size_t>(i)] > 0.0f) { cpu_tok = i; break; }
              }
              ++sample_total;
              if (gpu_tok != cpu_tok) ++sample_mismatches;
            }
          }
        }
      }

      st.free_all();
      (void)cudaFree(d_raw);
      const bool ok_sp = init_ok && (worst_prob_err < 1e-6) && (worst_copy_err < 1e-5) && (sample_mismatches == 0);
      if (!ok_sp) ++failures;
      std::printf(" [%s] GPU SpecInfer Exact Softmax & Residual Sampler (M=%d, V=%d, T=0.7/softcap/min_p/grammar): max_p_err=%.2e, copy_err=%.2e, sample=%d/%d\n",
                  ok_sp ? "PASS" : "FAIL", M_sp, V_sp, worst_prob_err, worst_copy_err,
                  sample_total - sample_mismatches, sample_total);
    }
  }

  // ---- Suite 8: v0.7.0 Commercial Engine (Batched/Paged FlashAttn, FP4-KV+FWHT32, GPU LoRA, Gemma4 PLE, Multi-GPU Pipeline, ContinuousBatchScheduler + Logprobs + Embeddings) ----
  {
    // 8a) Batched FlashAttention (`k_flash_batch_m16n8k16_d128_sm86`) — Contiguous vs Paged KV (`block_tables`) bit-exact & FP32 CPU parity
    {
      constexpr int C_b = 4;
      constexpr int n_head = 4;
      constexpr int n_kv = 2;
      constexpr int D = 128;
      constexpr int kv_dim = n_kv * D;
      constexpr int q_dim = n_head * D;
      constexpr int max_ctx = 128;
      constexpr int n_blocks = 32;  // 32 * 16 = 512 rows in paged pool
      constexpr int bt_stride = 8;  // 128 / 16 = 8 blocks/slot
      const int prefix_lens[C_b] = {20, 37, 15, 48};
      const int m_lens[C_b] = {1, 4, 2, 3};
      int total_m = 0;
      for (int c = 0; c < C_b; ++c) total_m += m_lens[c];

      std::mt19937 brng(20260801);
      std::normal_distribution<float> bnd(0.0f, 0.35f);

      std::vector<float> h_q(static_cast<size_t>(total_m) * q_dim);
      for (float& v : h_q) v = bnd(brng);

      // Contiguous KV layout: [C_b * max_ctx, kv_dim] FP16
      std::vector<__half> h_kc(static_cast<size_t>(C_b) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vc(static_cast<size_t>(C_b) * max_ctx * kv_dim, __float2half(0.0f));
      // Paged KV layout: [n_blocks * 16, kv_dim] FP16 with scrambled non-contiguous block permutation!
      std::vector<__half> h_kp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<int32_t> h_bt(static_cast<size_t>(C_b) * bt_stride, -1);

      int perm[n_blocks];
      for (int b = 0; b < n_blocks; ++b) perm[b] = (b * 11 + 5) % n_blocks;
      int next_pblk = 0;

      std::vector<kern::gpu::BatchSeqDesc> descs_c(C_b), descs_p(C_b);
      std::vector<int32_t> h_tok_seq(static_cast<size_t>(total_m));
      std::vector<int32_t> h_pos(static_cast<size_t>(total_m));
      std::vector<int32_t> h_slots_c(static_cast<size_t>(total_m));
      std::vector<int32_t> h_slots_p(static_cast<size_t>(total_m));
      std::vector<uint32_t> h_mask(static_cast<size_t>(total_m));

      int rcur = 0;
      int max_seq_toks = 0;
      int max_pref = 0;
      for (int c = 0; c < C_b; ++c) {
        max_seq_toks = std::max(max_seq_toks, m_lens[c]);
        max_pref = std::max(max_pref, prefix_lens[c]);
        const int tot_len = prefix_lens[c] + m_lens[c];
        const int need_b = (tot_len + 15) / 16;
        for (int b = 0; b < need_b; ++b) h_bt[static_cast<size_t>(c) * bt_stride + b] = perm[next_pblk++];
        for (int t = 0; t < tot_len; ++t) {
          const int crow = c * max_ctx + t;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + (t / 16)];
          const int prow = pblk * 16 + (t & 15);
          for (int d = 0; d < kv_dim; ++d) {
            const __half kh = __float2half(bnd(brng));
            const __half vh = __float2half(bnd(brng));
            h_kc[static_cast<size_t>(crow) * kv_dim + d] = kh;
            h_vc[static_cast<size_t>(crow) * kv_dim + d] = vh;
            h_kp[static_cast<size_t>(prow) * kv_dim + d] = kh;
            h_vp[static_cast<size_t>(prow) * kv_dim + d] = vh;
          }
        }
        descs_c[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c * max_ctx, prefix_lens[c]};
        descs_p[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c, prefix_lens[c]};
        for (int j = 0; j < m_lens[c]; ++j) {
          h_tok_seq[static_cast<size_t>(rcur + j)] = c;
          h_pos[static_cast<size_t>(rcur + j)] = prefix_lens[c] + j;
          h_slots_c[static_cast<size_t>(rcur + j)] = c * max_ctx + prefix_lens[c] + j;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + ((prefix_lens[c] + j) / 16)];
          h_slots_p[static_cast<size_t>(rcur + j)] = pblk * 16 + ((prefix_lens[c] + j) & 15);
          h_mask[static_cast<size_t>(rcur + j)] = (1u << (j + 1)) - 1u;
        }
        rcur += m_lens[c];
      }

      float *dq = nullptr, *do_c = nullptr, *do_p = nullptr;
      __half *dkc = nullptr, *dvc = nullptr, *dkp = nullptr, *dvp = nullptr;
      kern::gpu::BatchSeqDesc *ddesc_c = nullptr, *ddesc_p = nullptr;
      int32_t *dtseq = nullptr, *dpos = nullptr, *dsc = nullptr, *dsp = nullptr, *dbt = nullptr;
      uint32_t* dmask = nullptr;
      (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_c, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_p, h_q.size() * sizeof(float));
      (void)cudaMalloc(&dkc, h_kc.size() * sizeof(__half));
      (void)cudaMalloc(&dvc, h_vc.size() * sizeof(__half));
      (void)cudaMalloc(&dkp, h_kp.size() * sizeof(__half));
      (void)cudaMalloc(&dvp, h_vp.size() * sizeof(__half));
      (void)cudaMalloc(&ddesc_c, descs_c.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&ddesc_p, descs_p.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&dtseq, h_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&dpos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&dsc, h_slots_c.size() * sizeof(int32_t));
      (void)cudaMalloc(&dsp, h_slots_p.size() * sizeof(int32_t));
      (void)cudaMalloc(&dbt, h_bt.size() * sizeof(int32_t));
      (void)cudaMalloc(&dmask, h_mask.size() * sizeof(uint32_t));
      (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkc, h_kc.data(), h_kc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvc, h_vc.data(), h_vc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkp, h_kp.data(), h_kp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvp, h_vp.data(), h_vp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_c, descs_c.data(), descs_c.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_p, descs_p.data(), descs_p.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dtseq, h_tok_seq.data(), h_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsc, h_slots_c.data(), h_slots_c.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsp, h_slots_p.data(), h_slots_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dbt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dmask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkc, dvc, total_m, ddesc_c, dtseq, C_b, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, dsc, dmask, do_c, nullptr, nullptr, nullptr, nullptr, 0);
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkp, dvp, total_m, ddesc_p, dtseq, C_b, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, dsp, dmask, do_p, nullptr, nullptr, nullptr, dbt, bt_stride);
      (void)cudaDeviceSynchronize();

      std::vector<float> hoc(h_q.size()), hop(h_q.size());
      (void)cudaMemcpy(hoc.data(), do_c, hoc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hop.data(), do_p, hop.size() * sizeof(float), cudaMemcpyDeviceToHost);

      float max_cp = 0.0f;
      for (size_t i = 0; i < hoc.size(); ++i) max_cp = std::max(max_cp, std::fabs(hoc[i] - hop[i]));

      // Verify against exact FP32 CPU attention reference
      float max_ref = 0.0f;
      for (int c = 0; c < C_b; ++c) {
        const auto& sd = descs_c[static_cast<size_t>(c)];
        for (int j = 0; j < sd.tok_count; ++j) {
          const int row = sd.tok_offset + j;
          const int kv_len = sd.prefix_len + j + 1;
          for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / (n_head / n_kv);
            const float* qv = h_q.data() + static_cast<size_t>(row) * q_dim + h * D;
            std::vector<double> sc(static_cast<size_t>(kv_len));
            double mx = -1e30;
            for (int t = 0; t < kv_len; ++t) {
              const __half* kv = h_kc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) dot += static_cast<double>(qv[d]) * __half2float(kv[d]);
              sc[static_cast<size_t>(t)] = dot * inv_s;
              mx = std::max(mx, sc[static_cast<size_t>(t)]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < D; ++d) {
              double acc = 0.0;
              for (int t = 0; t < kv_len; ++t) {
                const __half* vv = h_vc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
                acc += (sc[static_cast<size_t>(t)] / sum) * __half2float(vv[d]);
              }
              max_ref = std::max(max_ref, std::fabs(static_cast<float>(acc) - hoc[static_cast<size_t>(row) * q_dim + h * D + d]));
            }
          }
        }
      }
      const bool ok_battn = (max_cp == 0.0f) && (max_ref < 5e-3f);
      if (!ok_battn) ++failures;
      std::printf(" [%s] Batched FlashAttention (C=%d, M=%d, D=128): Contig-vs-Paged diff=%.1e, vs-CPU=%.2e\n",
                  ok_battn ? "PASS" : "FAIL", C_b, total_m, max_cp, max_ref);

      (void)cudaFree(dq); (void)cudaFree(do_c); (void)cudaFree(do_p);
      (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dkp); (void)cudaFree(dvp);
      (void)cudaFree(ddesc_c); (void)cudaFree(ddesc_p); (void)cudaFree(dtseq);
      (void)cudaFree(dpos); (void)cudaFree(dsc); (void)cudaFree(dsp);
      (void)cudaFree(dbt); (void)cudaFree(dmask);
    }

    // 8a-2) Batched Multi-Sequence Prefill FlashAttention (`k_flash_batch_prefill_m16n8k16_d128_sm86`, max_seq_toks > 32, Contig vs Paged!)
    {
      constexpr int C_bp = 4;
      constexpr int n_head = 4;
      constexpr int n_kv = 2;
      constexpr int D = 128;
      constexpr int kv_dim = n_kv * D;
      constexpr int q_dim = n_head * D;
      constexpr int max_ctx = 192;
      constexpr int n_blocks = 64;
      constexpr int bt_stride = 12;  // 192 / 16 = 12 blocks/slot
      const int prefix_lens[C_bp] = {0, 19, 32, 7};
      const int m_lens[C_bp] = {48, 65, 37, 80};  // max_seq_toks = 80 > 32 -> dispatches m16n8k16 batched prefill!
      int total_m = 0;
      for (int c = 0; c < C_bp; ++c) total_m += m_lens[c];

      std::mt19937 bprng(20260811);
      std::normal_distribution<float> bpnd(0.0f, 0.35f);
      std::vector<float> h_q(static_cast<size_t>(total_m) * q_dim);
      for (float& v : h_q) v = bpnd(bprng);

      std::vector<__half> h_kc(static_cast<size_t>(C_bp) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vc(static_cast<size_t>(C_bp) * max_ctx * kv_dim, __float2half(0.0f));
      std::vector<__half> h_kp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<__half> h_vp(static_cast<size_t>(n_blocks) * 16 * kv_dim, __float2half(0.0f));
      std::vector<int32_t> h_bt(static_cast<size_t>(C_bp) * bt_stride, -1);

      int perm[n_blocks];
      for (int b = 0; b < n_blocks; ++b) perm[b] = (b * 13 + 7) % n_blocks;
      int next_pblk = 0;

      std::vector<kern::gpu::BatchSeqDesc> descs_c(C_bp), descs_p(C_bp);
      std::vector<int32_t> h_tok_seq(static_cast<size_t>(total_m));
      std::vector<int32_t> h_pos(static_cast<size_t>(total_m));
      int rcur = 0, max_seq_toks = 0, max_pref = 0;
      for (int c = 0; c < C_bp; ++c) {
        max_seq_toks = std::max(max_seq_toks, m_lens[c]);
        max_pref = std::max(max_pref, prefix_lens[c]);
        const int tot_len = prefix_lens[c] + m_lens[c];
        const int need_b = (tot_len + 15) / 16;
        for (int b = 0; b < need_b; ++b) h_bt[static_cast<size_t>(c) * bt_stride + b] = perm[next_pblk++];
        for (int t = 0; t < tot_len; ++t) {
          const int crow = c * max_ctx + t;
          const int pblk = h_bt[static_cast<size_t>(c) * bt_stride + (t / 16)];
          const int prow = pblk * 16 + (t & 15);
          for (int d = 0; d < kv_dim; ++d) {
            const __half kh = __float2half(bpnd(bprng));
            const __half vh = __float2half(bpnd(bprng));
            h_kc[static_cast<size_t>(crow) * kv_dim + d] = kh;
            h_vc[static_cast<size_t>(crow) * kv_dim + d] = vh;
            h_kp[static_cast<size_t>(prow) * kv_dim + d] = kh;
            h_vp[static_cast<size_t>(prow) * kv_dim + d] = vh;
          }
        }
        descs_c[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c * max_ctx, prefix_lens[c]};
        descs_p[static_cast<size_t>(c)] = kern::gpu::BatchSeqDesc{rcur, m_lens[c], c, prefix_lens[c]};
        for (int j = 0; j < m_lens[c]; ++j) {
          h_tok_seq[static_cast<size_t>(rcur + j)] = c;
          h_pos[static_cast<size_t>(rcur + j)] = prefix_lens[c] + j;
        }
        rcur += m_lens[c];
      }

      float *dq = nullptr, *do_c = nullptr, *do_p = nullptr;
      __half *dkc = nullptr, *dvc = nullptr, *dkp = nullptr, *dvp = nullptr;
      kern::gpu::BatchSeqDesc *ddesc_c = nullptr, *ddesc_p = nullptr;
      int32_t *dtseq = nullptr, *dpos = nullptr, *dbt = nullptr;
      (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_c, h_q.size() * sizeof(float));
      (void)cudaMalloc(&do_p, h_q.size() * sizeof(float));
      (void)cudaMalloc(&dkc, h_kc.size() * sizeof(__half));
      (void)cudaMalloc(&dvc, h_vc.size() * sizeof(__half));
      (void)cudaMalloc(&dkp, h_kp.size() * sizeof(__half));
      (void)cudaMalloc(&dvp, h_vp.size() * sizeof(__half));
      (void)cudaMalloc(&ddesc_c, descs_c.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&ddesc_p, descs_p.size() * sizeof(kern::gpu::BatchSeqDesc));
      (void)cudaMalloc(&dtseq, h_tok_seq.size() * sizeof(int32_t));
      (void)cudaMalloc(&dpos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&dbt, h_bt.size() * sizeof(int32_t));
      (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkc, h_kc.data(), h_kc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvc, h_vc.data(), h_vc.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dkp, h_kp.data(), h_kp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dvp, h_vp.data(), h_vp.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_c, descs_c.data(), descs_c.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(ddesc_p, descs_p.data(), descs_p.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dtseq, h_tok_seq.data(), h_tok_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dbt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkc, dvc, total_m, ddesc_c, dtseq, C_bp, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, nullptr, nullptr, do_c, nullptr, nullptr, nullptr, nullptr, 0);
      kern::gpu::launch_flash_attention_batch<false>(
          nullptr, dq, dkp, dvp, total_m, ddesc_p, dtseq, C_bp, max_seq_toks, max_pref,
          n_head, n_kv, D, inv_s, 0.0f, false, max_ctx, max_ctx,
          dpos, nullptr, nullptr, do_p, nullptr, nullptr, nullptr, dbt, bt_stride);
      (void)cudaDeviceSynchronize();

      std::vector<float> hoc(h_q.size()), hop(h_q.size());
      (void)cudaMemcpy(hoc.data(), do_c, hoc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hop.data(), do_p, hop.size() * sizeof(float), cudaMemcpyDeviceToHost);

      float max_cp = 0.0f;
      for (size_t i = 0; i < hoc.size(); ++i) max_cp = std::max(max_cp, std::fabs(hoc[i] - hop[i]));

      float max_ref = 0.0f;
      for (int c = 0; c < C_bp; ++c) {
        const auto& sd = descs_c[static_cast<size_t>(c)];
        for (int j = 0; j < sd.tok_count; ++j) {
          const int row = sd.tok_offset + j;
          const int kv_len = sd.prefix_len + j + 1;
          for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / (n_head / n_kv);
            const float* qv = h_q.data() + static_cast<size_t>(row) * q_dim + h * D;
            std::vector<double> sc(static_cast<size_t>(kv_len));
            double mx = -1e30;
            for (int t = 0; t < kv_len; ++t) {
              const __half* kv = h_kc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) dot += static_cast<double>(qv[d]) * __half2float(kv[d]);
              sc[static_cast<size_t>(t)] = dot * inv_s;
              mx = std::max(mx, sc[static_cast<size_t>(t)]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < D; ++d) {
              double acc = 0.0;
              for (int t = 0; t < kv_len; ++t) {
                const __half* vv = h_vc.data() + static_cast<size_t>(c * max_ctx + t) * kv_dim + kv_h * D;
                acc += (sc[static_cast<size_t>(t)] / sum) * __half2float(vv[d]);
              }
              max_ref = std::max(max_ref, std::fabs(static_cast<float>(acc) - hoc[static_cast<size_t>(row) * q_dim + h * D + d]));
            }
          }
        }
      }
      const bool ok_bpf = (max_cp == 0.0f) && (max_ref < 5e-3f);
      if (!ok_bpf) ++failures;
      std::printf(" [%s] Batched Prefill FlashAttention m16n8k16 (C=%d, M=%d, max_seq=%d, D=128): Contig-vs-Paged=%.1e, vs-CPU=%.2e\n",
                  ok_bpf ? "PASS" : "FAIL", C_bp, total_m, max_seq_toks, max_cp, max_ref);

      (void)cudaFree(dq); (void)cudaFree(do_c); (void)cudaFree(do_p);
      (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dkp); (void)cudaFree(dvp);
      (void)cudaFree(ddesc_c); (void)cudaFree(ddesc_p); (void)cudaFree(dtseq); (void)cudaFree(dpos); (void)cudaFree(dbt);
    }

    // 8b) 4-bit NVFP4-E2M1 + FWHT-32 KV Cache Attention vs FP16 Reference
    {
      constexpr int S_f4 = 64;
      constexpr int n_h = 4, n_kv = 2, D = 128;
      constexpr int q_d = n_h * D, kv_d = n_kv * D;
      constexpr int n_grp = kv_d / 32;
      std::mt19937 f4rng(20260802);
      std::normal_distribution<float> f4nd(0.0f, 0.5f);

      std::vector<float> hq(q_d), hk(static_cast<size_t>(S_f4) * kv_d), hv(static_cast<size_t>(S_f4) * kv_d);
      std::vector<__half> hk16(hk.size()), hv16(hv.size());
      for (float& v : hq) v = f4nd(f4rng);
      for (size_t i = 0; i < hk.size(); ++i) { hk[i] = f4nd(f4rng); hk16[i] = __float2half(hk[i]); }
      for (size_t i = 0; i < hv.size(); ++i) { hv[i] = f4nd(f4rng); hv16[i] = __float2half(hv[i]); }

      float *dq = nullptr, *do_f4 = nullptr;
      __half *dk16 = nullptr, *dv16 = nullptr, *dks = nullptr, *dvs = nullptr;
      uint8_t *dk4 = nullptr, *dv4 = nullptr;
      int32_t *dslots = nullptr, *dpos_all = nullptr;
      (void)cudaMalloc(&dq, q_d * sizeof(float));
      (void)cudaMalloc(&do_f4, q_d * sizeof(float));
      (void)cudaMalloc(&dk16, hk16.size() * sizeof(__half));
      (void)cudaMalloc(&dv16, hv16.size() * sizeof(__half));
      (void)cudaMalloc(&dk4, static_cast<size_t>(S_f4) * (kv_d / 2));
      (void)cudaMalloc(&dv4, static_cast<size_t>(S_f4) * (kv_d / 2));
      (void)cudaMalloc(&dks, static_cast<size_t>(S_f4) * n_grp * sizeof(__half));
      (void)cudaMalloc(&dvs, static_cast<size_t>(S_f4) * n_grp * sizeof(__half));
      (void)cudaMalloc(&dslots, S_f4 * sizeof(int32_t));
      (void)cudaMalloc(&dpos_all, S_f4 * sizeof(int32_t));
      std::vector<int32_t> hsl(S_f4);
      for (int i = 0; i < S_f4; ++i) hsl[static_cast<size_t>(i)] = i;
      (void)cudaMemcpy(dq, hq.data(), q_d * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dk16, hk16.data(), hk16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dv16, hv16.data(), hv16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dslots, hsl.data(), S_f4 * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dpos_all, hsl.data(), S_f4 * sizeof(int32_t), cudaMemcpyHostToDevice);

      // Quantize all S_f4 KV rows to NVFP4-E2M1 + FWHT-32 (0 Q heads in this call), then rotate single Q row in-place!
      kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<(S_f4 * n_kv + 7) / 8, 256>>>(
          nullptr, dk16, dv16, S_f4, 0, n_kv, D, false, S_f4, dpos_all, dslots, dk4, dv4, dks, dvs);
      kern::gpu::k_quantize_kv_fp4_fwht32_and_rot_q<<<1, 256>>>(
          dq, nullptr, nullptr, 1, n_h, 0, D, false, S_f4, dpos_all + (S_f4 - 1), dslots + (S_f4 - 1),
          dk4, dv4, dks, dvs);
      const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
      kern::gpu::k_flash_attention_fp4<<<dim3(n_h, 1), 256>>>(
          dq, dk4, dv4, dks, dvs, nullptr, nullptr, 1, S_f4 - 1,
          n_h, n_kv, D, inv_s, 0.0f, false, S_f4, S_f4,
          dpos_all + (S_f4 - 1), dslots + (S_f4 - 1), nullptr, do_f4, nullptr, 0, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<float> ho_f4(q_d), ho_ref(q_d, 0.0f);
      (void)cudaMemcpy(ho_f4.data(), do_f4, q_d * sizeof(float), cudaMemcpyDeviceToHost);
      for (int h = 0; h < n_h; ++h) {
        const int kv_h = h / (n_h / n_kv);
        std::vector<double> sc(S_f4);
        double mx = -1e30;
        for (int t = 0; t < S_f4; ++t) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += static_cast<double>(hq[h * D + d]) * hk[static_cast<size_t>(t) * kv_d + kv_h * D + d];
          sc[static_cast<size_t>(t)] = dot * inv_s;
          mx = std::max(mx, sc[static_cast<size_t>(t)]);
        }
        double sum = 0.0;
        for (double& s : sc) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int t = 0; t < S_f4; ++t) acc += (sc[static_cast<size_t>(t)] / sum) * hv[static_cast<size_t>(t) * kv_d + kv_h * D + d];
          ho_ref[static_cast<size_t>(h * D + d)] = static_cast<float>(acc);
        }
      }
      const double cos_f4 = cosine_similarity(ho_f4, ho_ref);
      const bool ok_f4 = (cos_f4 > 0.985);
      if (!ok_f4) ++failures;
      std::printf(" [%s] NVFP4-E2M1 + FWHT-32 4-bit KV Attention (S=%d, D=128): cos=%.6f vs FP32\n",
                  ok_f4 ? "PASS" : "FAIL", S_f4, cos_f4);

      (void)cudaFree(dq); (void)cudaFree(do_f4);
      (void)cudaFree(dk16); (void)cudaFree(dv16); (void)cudaFree(dk4); (void)cudaFree(dv4);
      (void)cudaFree(dks); (void)cudaFree(dvs); (void)cudaFree(dslots); (void)cudaFree(dpos_all);
    }

    // 8c) GPU Runtime LoRA (`launch_lora_add`) parity vs CPU reference
    {
      constexpr int M_l = 4, K_l = 128, N_l = 256, R_l = 8;
      std::mt19937 lrng(20260803);
      std::normal_distribution<float> lnd(0.0f, 0.5f);
      std::vector<float> hx(M_l * K_l), hA(R_l * K_l), hB(N_l * R_l), hY0(M_l * N_l);
      for (float& v : hx) v = lnd(lrng);
      for (float& v : hA) v = lnd(lrng);
      for (float& v : hB) v = lnd(lrng);
      for (float& v : hY0) v = lnd(lrng);
      const float lscale = 0.75f;

      std::vector<float> href = hY0;
      for (int m = 0; m < M_l; ++m) {
        float tmp[R_l] = {};
        for (int r = 0; r < R_l; ++r) {
          double acc = 0.0;
          for (int k = 0; k < K_l; ++k) acc += static_cast<double>(hx[m * K_l + k]) * hA[r * K_l + k];
          tmp[r] = static_cast<float>(acc);
        }
        for (int n = 0; n < N_l; ++n) {
          double acc = 0.0;
          for (int r = 0; r < R_l; ++r) acc += static_cast<double>(tmp[r]) * hB[n * R_l + r];
          href[m * N_l + n] += lscale * static_cast<float>(acc);
        }
      }

      float *dx = nullptr, *dA = nullptr, *dB = nullptr, *dtmp = nullptr, *dY = nullptr;
      (void)cudaMalloc(&dx, hx.size() * sizeof(float));
      (void)cudaMalloc(&dA, hA.size() * sizeof(float));
      (void)cudaMalloc(&dB, hB.size() * sizeof(float));
      (void)cudaMalloc(&dtmp, M_l * R_l * sizeof(float));
      (void)cudaMalloc(&dY, hY0.size() * sizeof(float));
      (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dY, hY0.data(), hY0.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_lora_add(nullptr, dx, K_l, dA, dB, dtmp, M_l, R_l, K_l, N_l, lscale, dY, N_l, K_l);
      (void)cudaDeviceSynchronize();
      std::vector<float> hgot(hY0.size());
      (void)cudaMemcpy(hgot.data(), dY, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost);
      float max_lerr = 0.0f;
      for (size_t i = 0; i < href.size(); ++i) max_lerr = std::max(max_lerr, std::fabs(href[i] - hgot[i]));
      const bool ok_lora = (max_lerr < 1e-4f);
      if (!ok_lora) ++failures;
      std::printf(" [%s] GPU Runtime LoRA (M=%d, K=%d, N=%d, r=%d): max_err=%.2e\n",
                  ok_lora ? "PASS" : "FAIL", M_l, K_l, N_l, R_l, max_lerr);
      (void)cudaFree(dx); (void)cudaFree(dA); (void)cudaFree(dB); (void)cudaFree(dtmp); (void)cudaFree(dY);
    }

    // 8d) End-to-End Gemma 4 PLE (`ple_dim=32`) + Multi-GPU Pipeline (`devices={0,0}`) + ContinuousBatchScheduler (Paged Radix KV + Logprobs + Embeddings)
    {
      auto syn = ref::make_synthetic_gemma4_fitq(
          4, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 64, /*use_gpu_encoder=*/false);
      // Enable Gemma 4 Per-Layer Embeddings (PLE) on all 4 layers
      syn.spec.ple_dim = 32;
      const int P = syn.spec.ple_dim;
      const int H = syn.spec.n_embd;
      const int V = syn.spec.n_vocab;
      const int L = syn.spec.n_layer;
      std::mt19937 erng(20260804);
      std::normal_distribution<float> end(0.0f, 0.15f);
      auto fill_rt = [&](ref::RawTensor& rt, int rows, int cols) {
        rt.type = static_cast<uint32_t>(vx::GgmlType::F32);
        rt.nrows = rows;
        rt.ncols = cols;
        rt.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
        float* p = reinterpret_cast<float*>(rt.owned.data());
        for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = end(erng);
      };
      fill_rt(syn.ple_table, V, L * P);
      fill_rt(syn.ple_model_proj, L * P, H);
      syn.ple_proj_norm.assign(static_cast<size_t>(P), 1.0f);
      for (int l = 0; l < L; ++l) {
        fill_rt(syn.layers[static_cast<size_t>(l)].ple_gate, P, H);
        fill_rt(syn.layers[static_cast<size_t>(l)].ple_proj, H, P);
        syn.layers[static_cast<size_t>(l)].ple_post_norm.assign(static_cast<size_t>(H), 1.0f);
      }

      plan::SplitPlan p1{};
      p1.opts.max_context = 128;
      p1.opts.kv_fp8_or_q8 = false;
      p1.attn_layers_in_vram = L;
      p1.pinned_head_vram_bytes = syn.spec.bytes_head + syn.spec.bytes_norms;
      p1.layers.resize(static_cast<size_t>(L));
      for (int l = 0; l < L; ++l) {
        p1.layers[static_cast<size_t>(l)].layer_idx = l;
        p1.layers[static_cast<size_t>(l)].attn_in_vram = true;
        p1.layers[static_cast<size_t>(l)].total_ffn_blocks128 = 2;
        p1.layers[static_cast<size_t>(l)].vram_ffn_blocks128 = 2;
      }

      // 1) Gemma 4 PLE GPU vs Golden CPU parity
      ref::GoldenCpuReference gold(syn, 128, /*kv_int8=*/false);
      engine::EngineConfig cfg1;
      cfg1.device = device;
      cfg1.max_context = 128;
      cfg1.kv_int8_override = 0;
      cfg1.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng1(syn, p1, cfg1);

      const std::vector<int32_t> ptoks = {2, 5, 9, 14, 21, 3, 17, 29};
      std::vector<float> r_lg(V), g_lg(V);
      for (int32_t t : ptoks) gold.forward_token(t, r_lg.data());
      const int32_t g_top = eng1.prefill(ptoks, g_lg.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(r_lg.begin(), r_lg.end()) - r_lg.begin());
      const double ple_kl = kl_divergence_logits(r_lg.data(), g_lg.data(), V);
      const bool ok_ple = (ple_kl < 1e-4) && (g_top == r_top);
      if (!ok_ple) ++failures;
      std::printf(" [%s] Gemma 4 PLE (ple_dim=%d, %dL) GPU vs Golden CPU: KL=%.2e, greedy=%s\n",
                  ok_ple ? "PASS" : "FAIL", P, L, ple_kl, (g_top == r_top) ? "EXACT" : "DIFF");

      // 2) Virtual 2-Stage Multi-GPU Pipeline (`devices={device, device}`) vs Single-Stage parity
      plan::SplitPlan p2 = p1;
      p2.opts.devices = {device, device};
      p2.layer_device = {device, device, device, device};  // split 0..1 on stage 0, 2..3 on stage 1
      engine::EngineConfig cfg2 = cfg1;
      cfg2.devices = {device, device};
      engine::HybridDenseEngine eng2(syn, p2, cfg2);
      std::vector<float> pipe_lg(V);
      const int32_t pipe_top = eng2.prefill(ptoks, pipe_lg.data());
      float max_pipe_diff = 0.0f;
      for (int i = 0; i < V; ++i) max_pipe_diff = std::max(max_pipe_diff, std::fabs(g_lg[static_cast<size_t>(i)] - pipe_lg[static_cast<size_t>(i)]));
      std::vector<float> emb1(H), emb2(H);
      eng1.extract_embedding(ptoks, emb1.data(), true, true);
      eng2.extract_embedding(ptoks, emb2.data(), true, true);
      const double cos_emb = cosine_similarity(emb1, emb2);
      const bool ok_pipe = (max_pipe_diff < 1e-4f) && (pipe_top == g_top) && (cos_emb > 0.999999);
      if (!ok_pipe) ++failures;
      std::printf(" [%s] Multi-GPU PipelineEngineBackend (2-stage virtual) vs 1-Stage: max_logit_diff=%.2e, emb_cos=%.7f\n",
                  ok_pipe ? "PASS" : "FAIL", max_pipe_diff, cos_emb);

      // 3) ContinuousBatchScheduler (C=4, Paged KV + Radix Prefix Sharing + Logprobs) vs C=1 exact parity
      plan::SplitPlan pbatch = p1;
      pbatch.opts.max_slots = 4;
      pbatch.opts.paged_kv_pool_tokens = 256;
      engine::EngineConfig cfgb = cfg1;
      cfgb.max_slots = 4;
      cfgb.paged_kv_pool_tokens = 256;
      engine::HybridDenseEngine engb(syn, pbatch, cfgb);
      spec::ContinuousBatchScheduler sched(engb, nullptr, nullptr, /*prefill_chunk=*/32);

      // Build 2 prompts sharing a 24-token prefix (triggers >= 16-token zero-copy Radix Prefix hit!)
      std::vector<int32_t> sp_a(28), sp_b(28);
      for (int i = 0; i < 24; ++i) { sp_a[static_cast<size_t>(i)] = 1 + (i % 50); sp_b[static_cast<size_t>(i)] = sp_a[static_cast<size_t>(i)]; }
      for (int i = 24; i < 28; ++i) { sp_a[static_cast<size_t>(i)] = 5 + i; sp_b[static_cast<size_t>(i)] = 20 + i; }

      spec::BatchRequest r_ref_a{}, r_ref_b{};
      r_ref_a.prompt_tokens = sp_a; r_ref_a.max_new_tokens = 8; r_ref_a.cfg.temperature = 0.0f; r_ref_a.want_logprobs = true; r_ref_a.top_logprobs = 5;
      r_ref_b.prompt_tokens = sp_b; r_ref_b.max_new_tokens = 8; r_ref_b.cfg.temperature = 0.0f; r_ref_b.want_logprobs = true; r_ref_b.top_logprobs = 5;
      const auto res_ref_a = sched.run(r_ref_a);
      const auto res_ref_b = sched.run(r_ref_b);

      // Now run 4 concurrent requests simultaneously via atomic `submit_batch` (2x sp_a + 2x sp_b)!
      auto hs = sched.submit_batch({r_ref_a, r_ref_b, r_ref_a, r_ref_b});
      const auto c0 = hs[0]->wait();
      const auto c1 = hs[1]->wait();
      const auto c2 = hs[2]->wait();
      const auto c3 = hs[3]->wait();

      const bool par_ok = (c0.spec.tokens == res_ref_a.spec.tokens) &&
                          (c1.spec.tokens == res_ref_b.spec.tokens) &&
                          (c2.spec.tokens == res_ref_a.spec.tokens) &&
                          (c3.spec.tokens == res_ref_b.spec.tokens) &&
                          (c0.logprobs.size() == c0.spec.tokens.size()) &&
                          (!c0.logprobs.empty() && c0.logprobs[0].top_logprobs.size() == 5 && std::isfinite(c0.logprobs[0].logprob)) &&
                          (c0.spec.reused_prefix_tokens >= 16 && c1.spec.reused_prefix_tokens >= 16);
      if (!par_ok) ++failures;
      std::printf(" [%s] ContinuousBatchScheduler (C=4 Paged+Radix KV + Logprobs): C=1-vs-C=4=%s, reused=%d/%d tok, top_lp=%zu\n",
                  par_ok ? "PASS" : "FAIL",
                  (c0.spec.tokens == res_ref_a.spec.tokens && c1.spec.tokens == res_ref_b.spec.tokens) ? "EXACT" : "DIFF",
                  c0.spec.reused_prefix_tokens, c1.spec.reused_prefix_tokens,
                  c0.logprobs.empty() ? 0 : c0.logprobs[0].top_logprobs.size());
    }
  }

  // ---- Suite 9: Multi-Model Ampere sm_86 Extreme Optimization Suite (Gemma 4 D256/D512, Qwen3-32B, Llama-3.3-70B) ----
  {
    std::printf("\n--- Suite 9: Multi-Model Ampere sm_86 Kernels (Gemma 4 31B/12B, Qwen3-32B, Llama-3.3-70B) ---\n");
    std::mt19937 rng9(90210);
    std::uniform_real_distribution<float> u_f(-1.2f, 1.2f);
    std::uniform_real_distribution<float> u_w(0.5f, 1.5f);

    auto fwht_cpu = [](std::vector<float>& v, int b) {
      const float inv_s = 1.0f / std::sqrt(static_cast<float>(b));
      for (size_t off = 0; off < v.size(); off += static_cast<size_t>(b)) {
        for (int len = 1; len < b; len <<= 1) {
          for (int i = 0; i < b; i += len << 1) {
            for (int j = 0; j < len; ++j) {
              const float a = v[off + static_cast<size_t>(i + j)];
              const float c = v[off + static_cast<size_t>(i + j + len)];
              v[off + static_cast<size_t>(i + j)] = a + c;
              v[off + static_cast<size_t>(i + j + len)] = a - c;
            }
          }
        }
        for (int i = 0; i < b; ++i) v[off + static_cast<size_t>(i)] *= inv_s;
      }
    };
    auto ref_rot_a8 = [&](const std::vector<float>& x, const std::vector<uint32_t>& signs,
                          int R, int K, int rot_in,
                          std::vector<int8_t>& out_i8, std::vector<float>& out_sc, std::vector<int32_t>& out_sum) {
      out_i8.assign(static_cast<size_t>(R) * K, 0);
      out_sc.assign(static_cast<size_t>(R), 0.0f);
      out_sum.assign(static_cast<size_t>(R), 0);
      for (int r = 0; r < R; ++r) {
        std::vector<float> row(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
          float v = x[static_cast<size_t>(r) * K + k];
          if (!signs.empty() && ((signs[static_cast<size_t>(k >> 5)] >> (k & 31)) & 1u)) v = -v;
          row[static_cast<size_t>(k)] = v;
        }
        fwht_cpu(row, rot_in);
        float amax = 0.0f;
        for (float v : row) amax = std::max(amax, std::fabs(v));
        amax = std::max(amax, 1e-8f);
        const float inv = 127.0f / amax;
        int32_t sm = 0;
        for (int k = 0; k < K; ++k) {
          const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(row[static_cast<size_t>(k)] * inv))));
          out_i8[static_cast<size_t>(r) * K + k] = static_cast<int8_t>(q);
          sm += q;
        }
        out_sc[static_cast<size_t>(r)] = amax / 127.0f;
        out_sum[static_cast<size_t>(r)] = sm;
      }
    };

    // 9a) Gemma 4 Zero-SMEM QKV-Prep (d256_vnorm & d512_keqv_pRoPE, INT8 KV) vs generic k_qkv_prep_and_cache_write
    for (int is_d512 : {0, 1}) {
      const int D = is_d512 ? 512 : 256;
      const int M = 16;
      const int n_h = is_d512 ? 16 : 32;
      const int n_hkv = is_d512 ? 2 : 8;
      const int q_dim = n_h * D;
      const int kv_dim = n_hkv * D;
      const int rope_dim = is_d512 ? 128 : 256;
      const float rope_base = is_d512 ? 1000000.0f : 10000.0f;
      const bool rope_prop = (is_d512 != 0);
      const bool k_eq_v = (is_d512 != 0);
      const int kv_cap = 64;

      std::vector<float> h_q(static_cast<size_t>(M) * q_dim), h_k(static_cast<size_t>(M) * kv_dim),
          h_v(static_cast<size_t>(M) * kv_dim), h_qn(static_cast<size_t>(D)), h_kn(static_cast<size_t>(D));
      for (float& v : h_q) v = u_f(rng9);
      for (float& v : h_k) v = u_f(rng9);
      for (float& v : h_v) v = u_f(rng9);
      for (float& v : h_qn) v = u_w(rng9) - 0.5f;
      for (float& v : h_kn) v = u_w(rng9) - 0.5f;
      std::vector<int32_t> h_pos(M);
      for (int m = 0; m < M; ++m) h_pos[static_cast<size_t>(m)] = 10 + m;

      float *dp_qf = nullptr, *dp_qg = nullptr, *dp_k = nullptr, *dp_v = nullptr, *dp_qn = nullptr, *dp_kn = nullptr;
      int32_t* dp_pos = nullptr;
      int8_t *dp_kf = nullptr, *dp_vf = nullptr, *dp_kg = nullptr, *dp_vg = nullptr;
      __half *dp_ksf = nullptr, *dp_vsf = nullptr, *dp_ksg = nullptr, *dp_vsg = nullptr;
      const size_t kv_sz = static_cast<size_t>(kv_cap) * kv_dim;
      const size_t sc_sz = static_cast<size_t>(kv_cap) * n_hkv;
      cudaMalloc(&dp_qf, h_q.size() * sizeof(float)); cudaMalloc(&dp_qg, h_q.size() * sizeof(float));
      cudaMalloc(&dp_k, h_k.size() * sizeof(float));  cudaMalloc(&dp_v, h_v.size() * sizeof(float));
      cudaMalloc(&dp_qn, h_qn.size() * sizeof(float)); cudaMalloc(&dp_kn, h_kn.size() * sizeof(float));
      cudaMalloc(&dp_pos, h_pos.size() * sizeof(int32_t));
      cudaMalloc(&dp_kf, kv_sz); cudaMalloc(&dp_vf, kv_sz); cudaMalloc(&dp_kg, kv_sz); cudaMalloc(&dp_vg, kv_sz);
      cudaMalloc(&dp_ksf, sc_sz * sizeof(__half)); cudaMalloc(&dp_vsf, sc_sz * sizeof(__half));
      cudaMalloc(&dp_ksg, sc_sz * sizeof(__half)); cudaMalloc(&dp_vsg, sc_sz * sizeof(__half));
      cudaMemcpy(dp_qf, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_qg, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dp_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemset(dp_kf, 0, kv_sz); cudaMemset(dp_vf, 0, kv_sz); cudaMemset(dp_kg, 0, kv_sz); cudaMemset(dp_vg, 0, kv_sz);
      cudaMemset(dp_ksf, 0, sc_sz * sizeof(__half)); cudaMemset(dp_vsf, 0, sc_sz * sizeof(__half));
      cudaMemset(dp_ksg, 0, sc_sz * sizeof(__half)); cudaMemset(dp_vsg, 0, sc_sz * sizeof(__half));

      const int pgrid = (M * (n_h + n_hkv) + 7) / 8;
      kern::gpu::launch_qkv_prep_and_cache_write<true>(
          nullptr, pgrid, dp_qf, dp_k, k_eq_v ? nullptr : dp_v,
          nullptr, nullptr, nullptr, dp_qn, dp_kn,
          M, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, true,
          k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kf, dp_vf, dp_ksf, dp_vsf);
      kern::gpu::k_qkv_prep_and_cache_write<true><<<pgrid, 256>>>(
          dp_qg, dp_k, k_eq_v ? nullptr : dp_v,
          nullptr, nullptr, nullptr, dp_qn, dp_kn,
          M, n_h, n_hkv, D, rope_dim, rope_base, true, rope_prop, 1e-6f, true,
          k_eq_v, true, false, kv_cap, dp_pos, nullptr, dp_kg, dp_vg, dp_ksg, dp_vsg);
      cudaDeviceSynchronize();

      std::vector<float> qf(h_q.size()), qg(h_q.size());
      std::vector<int8_t> kf(kv_sz), vf(kv_sz), kg(kv_sz), vg(kv_sz);
      cudaMemcpy(qf.data(), dp_qf, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(qg.data(), dp_qg, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(kf.data(), dp_kf, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(vf.data(), dp_vf, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(kg.data(), dp_kg, kv_sz, cudaMemcpyDeviceToHost);
      cudaMemcpy(vg.data(), dp_vg, kv_sz, cudaMemcpyDeviceToHost);

      float max_qe = 0.0f;
      for (size_t i = 0; i < qf.size(); ++i) max_qe = std::max(max_qe, std::fabs(qf[i] - qg[i]));
      int max_kd = 0, max_vd = 0, kv_diff_cnt = 0;
      for (size_t i = 0; i < kv_sz; ++i) {
        max_kd = std::max(max_kd, std::abs(static_cast<int>(kf[i]) - static_cast<int>(kg[i])));
        max_vd = std::max(max_vd, std::abs(static_cast<int>(vf[i]) - static_cast<int>(vg[i])));
        if (kf[i] != vf[i]) ++kv_diff_cnt;
      }
      const bool ok_prep = (max_qe < 2e-5f) && (max_kd <= 1) && (max_vd <= 1) && (kv_diff_cnt > 0);
      if (!ok_prep) ++failures;
      std::printf(" [%s] Gemma4 Zero-SMEM QKV-Prep (%s, INT8-KV): q_err=%.2e | k_diff=%d | v_diff=%d | K!=V=%s\n",
                  ok_prep ? "PASS" : "FAIL", is_d512 ? "d512_keqv_pRoPE" : "d256_vnorm",
                  max_qe, max_kd, max_vd, (kv_diff_cnt > 0) ? "OK" : "ALIAS_BUG");

      cudaFree(dp_qf); cudaFree(dp_qg); cudaFree(dp_k); cudaFree(dp_v); cudaFree(dp_qn); cudaFree(dp_kn);
      cudaFree(dp_pos); cudaFree(dp_kf); cudaFree(dp_vf); cudaFree(dp_kg); cudaFree(dp_vg);
      cudaFree(dp_ksf); cudaFree(dp_vsf); cudaFree(dp_ksg); cudaFree(dp_vsg);
    }

    // 9b & 9c & 9d) Gemma 4 Ampere sm_86 FlashPrefill + Split-KV SpecDecode + Batched Continuous Batching (D=256 & D=512)
    for (int is_d512 : {0, 1}) {
      const int D = is_d512 ? 512 : 256;
      const int n_h = is_d512 ? 16 : 32;
      const int n_hkv = is_d512 ? 2 : 8;
      const int prefix = 1024;
      const int M_pf = 128;
      const int kv_tot = prefix + M_pf + 64;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const float softcap = is_d512 ? 30.0f : 0.0f;
      const bool is_swa = !is_d512;
      const int swa_w = is_swa ? 512 : 0;
      const int ring_cap = is_swa ? 576 : kv_tot;

      std::vector<float> h_q(static_cast<size_t>(M_pf) * n_h * D);
      std::vector<int8_t> h_k(static_cast<size_t>(ring_cap) * n_hkv * D), h_v(static_cast<size_t>(ring_cap) * n_hkv * D);
      std::vector<__half> h_ks(static_cast<size_t>(ring_cap) * n_hkv), h_vs(static_cast<size_t>(ring_cap) * n_hkv);
      for (float& v : h_q) v = u_f(rng9);
      for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = static_cast<int8_t>((static_cast<int>(rng9()) % 201) - 100);
        h_v[i] = static_cast<int8_t>((static_cast<int>(rng9()) % 201) - 100);
      }
      for (size_t i = 0; i < h_ks.size(); ++i) {
        h_ks[i] = __float2half_rn(0.008f + 0.004f * u_w(rng9));
        h_vs[i] = __float2half_rn(0.008f + 0.004f * u_w(rng9));
      }
      std::vector<int32_t> h_pos(M_pf);
      for (int m = 0; m < M_pf; ++m) h_pos[static_cast<size_t>(m)] = prefix + m;

      float *d_q = nullptr, *d_ofast = nullptr, *d_oref = nullptr;
      int8_t *d_k = nullptr, *d_v = nullptr;
      __half *d_ks = nullptr, *d_vs = nullptr;
      int32_t* d_pos = nullptr;
      cudaMalloc(&d_q, h_q.size() * sizeof(float));
      cudaMalloc(&d_ofast, h_q.size() * sizeof(float));
      cudaMalloc(&d_oref, h_q.size() * sizeof(float));
      cudaMalloc(&d_k, h_k.size()); cudaMalloc(&d_v, h_v.size());
      cudaMalloc(&d_ks, h_ks.size() * sizeof(__half)); cudaMalloc(&d_vs, h_vs.size() * sizeof(__half));
      cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
      cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice);
      cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice);
      cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      // 9b) FlashPrefill (M=128, prefix=1024) vs scalar k_flash_tree_attention + timing!
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0); cudaEventCreate(&e1);
      kern::gpu::launch_flash_attention<true>(
          nullptr, d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::launch_flash_attention<true>(
            nullptr, d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_fast = cudaEventSynchronize(e1);
      float ms_pf_fast = 0.0f; cudaEventElapsedTime(&ms_pf_fast, e0, e1); ms_pf_fast /= 5.0f;

      const dim3 ref_pf_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_pf));
      cudaEventRecord(e0);
      kern::gpu::k_flash_tree_attention<true><<<ref_pf_grid, 256>>>(
          d_q, d_k, d_v, M_pf, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, nullptr, d_oref, d_ks, d_vs);
      const cudaError_t err_ref_launch = cudaGetLastError();
      cudaEventRecord(e1);
      const cudaError_t err_ref = cudaEventSynchronize(e1);
      float ms_pf_ref = 0.0f; cudaEventElapsedTime(&ms_pf_ref, e0, e1);

      if (err_fast != cudaSuccess || err_ref_launch != cudaSuccess || err_ref != cudaSuccess) {
        std::printf(" [CUDA-ERR] d=%d fast=%s | ref_launch=%s | ref_sync=%s\n",
                    D, cudaGetErrorString(err_fast), cudaGetErrorString(err_ref_launch), cudaGetErrorString(err_ref));
      }
      std::vector<float> ofast(h_q.size()), oref(h_q.size());
      cudaMemcpy(ofast.data(), d_ofast, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(oref.data(), d_oref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_f = 0.0;
      for (float v : ofast) norm_f += static_cast<double>(v) * v;
      const double cos_pf = cosine_similarity(ofast, oref);
      const bool ok_pf = (err_fast == cudaSuccess) && (err_ref == cudaSuccess) && (norm_f > 1e-6) && (cos_pf > 0.9999);
      if (!ok_pf) ++failures;
      std::printf(" [%s] Gemma4 sm_86 FlashPrefill (%s, M=%d+pfx=%d, INT8-KV): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_pf ? "PASS" : "FAIL", is_d512 ? "d512-Global-Soft30" : "d256-SWA512",
                  M_pf, prefix, cos_pf, ms_pf_fast, ms_pf_ref, ms_pf_ref / std::max(1e-4f, ms_pf_fast));

      // 9c) Split-KV Tensor-Core SpecDecode (M=8 tree, prefix=1024) vs scalar k_flash_tree_attention + timing!
      const int M_sp = 8;
      std::vector<uint32_t> h_tm(M_sp);
      for (int m = 0; m < M_sp; ++m) h_tm[static_cast<size_t>(m)] = (1u << (m + 1)) - 1u;
      uint32_t* d_tm = nullptr;
      cudaMalloc(&d_tm, h_tm.size() * sizeof(uint32_t));
      cudaMemcpy(d_tm, h_tm.data(), h_tm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      kern::gpu::launch_flash_attention<true>(
          nullptr, d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
          scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 20; ++it) {
        kern::gpu::launch_flash_attention<true>(
            nullptr, d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_sp_f = cudaEventSynchronize(e1);
      float ms_sp_fast = 0.0f; cudaEventElapsedTime(&ms_sp_fast, e0, e1); ms_sp_fast /= 20.0f;

      const dim3 ref_sp_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_sp));
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::k_flash_tree_attention<true><<<ref_sp_grid, 256>>>(
            d_q, d_k, d_v, M_sp, prefix, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, ring_cap, d_pos, nullptr, d_tm, d_oref, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_sp_r = cudaEventSynchronize(e1);
      float ms_sp_ref = 0.0f; cudaEventElapsedTime(&ms_sp_ref, e0, e1); ms_sp_ref /= 5.0f;

      std::vector<float> osf(static_cast<size_t>(M_sp) * n_h * D), osr(static_cast<size_t>(M_sp) * n_h * D);
      cudaMemcpy(osf.data(), d_ofast, osf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(osr.data(), d_oref, osr.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_sp = 0.0;
      for (float v : osf) norm_sp += static_cast<double>(v) * v;
      const double cos_sp = cosine_similarity(osf, osr);
      const bool ok_sp = (err_sp_f == cudaSuccess) && (err_sp_r == cudaSuccess) && (norm_sp > 1e-6) && (cos_sp > 0.9999);
      if (!ok_sp) ++failures;
      std::printf(" [%s] Gemma4 sm_86 TC Split-KV SpecDecode (%s, M=%d, pfx=%d): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_sp ? "PASS" : "FAIL", is_d512 ? "d512-Global" : "d256-SWA",
                  M_sp, prefix, cos_sp, ms_sp_fast, ms_sp_ref, ms_sp_ref / std::max(1e-4f, ms_sp_fast));

      // 9d) Multi-Request Continuous Batching (C=8, tok/seq=4 => total_M=32) vs k_flash_batch_generic + timing!
      const int n_seqs = 8;
      const int tok_per_seq = 4;
      const int tot_b = n_seqs * tok_per_seq;
      const int slot_stride = is_swa ? 72 : 128;  // 8 * 72 = 576 <= ring_cap!
      const int b_pfx = is_swa ? 48 : 96;
      std::vector<kern::gpu::BatchSeqDesc> h_seqs(n_seqs);
      std::vector<int32_t> h_tsid(tot_b), h_bpos(tot_b), h_bslots(tot_b);
      for (int s = 0; s < n_seqs; ++s) {
        h_seqs[static_cast<size_t>(s)] = {s * tok_per_seq, tok_per_seq, s * slot_stride, b_pfx};
        for (int j = 0; j < tok_per_seq; ++j) {
          const int m = s * tok_per_seq + j;
          h_tsid[static_cast<size_t>(m)] = s;
          h_bpos[static_cast<size_t>(m)] = b_pfx + j;
          h_bslots[static_cast<size_t>(m)] = s * slot_stride + b_pfx + j;
        }
      }
      kern::gpu::BatchSeqDesc* d_seqs = nullptr;
      int32_t *d_tsid = nullptr, *d_bpos = nullptr, *d_bslots = nullptr;
      cudaMalloc(&d_seqs, h_seqs.size() * sizeof(kern::gpu::BatchSeqDesc));
      cudaMalloc(&d_tsid, h_tsid.size() * sizeof(int32_t));
      cudaMalloc(&d_bpos, h_bpos.size() * sizeof(int32_t));
      cudaMalloc(&d_bslots, h_bslots.size() * sizeof(int32_t));
      cudaMemcpy(d_seqs, h_seqs.data(), h_seqs.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
      cudaMemcpy(d_tsid, h_tsid.data(), h_tsid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bpos, h_bpos.data(), h_bpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bslots, h_bslots.data(), h_bslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      kern::gpu::launch_flash_attention_batch<true>(
          nullptr, d_q, d_k, d_v, tot_b, d_seqs, d_tsid, n_seqs, tok_per_seq, b_pfx,
          n_h, n_hkv, D, scale, softcap, is_swa, swa_w, slot_stride,
          d_bpos, d_bslots, nullptr, d_ofast, d_ks, d_vs);
      cudaDeviceSynchronize();
      cudaEventRecord(e0);
      for (int it = 0; it < 20; ++it) {
        kern::gpu::launch_flash_attention_batch<true>(
            nullptr, d_q, d_k, d_v, tot_b, d_seqs, d_tsid, n_seqs, tok_per_seq, b_pfx,
            n_h, n_hkv, D, scale, softcap, is_swa, swa_w, slot_stride,
            d_bpos, d_bslots, nullptr, d_ofast, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_bf = cudaEventSynchronize(e1);
      float ms_bf = 0.0f; cudaEventElapsedTime(&ms_bf, e0, e1); ms_bf /= 20.0f;

      const dim3 ref_b_grid(static_cast<unsigned>(n_h), static_cast<unsigned>(tot_b));
      cudaEventRecord(e0);
      for (int it = 0; it < 5; ++it) {
        kern::gpu::k_flash_batch_generic<true><<<ref_b_grid, 256>>>(
            d_q, d_k, d_v, d_seqs, d_tsid, n_h, n_hkv, D,
            scale, softcap, is_swa, swa_w, slot_stride, d_bpos, d_bslots, nullptr, d_oref, d_ks, d_vs);
      }
      cudaEventRecord(e1);
      const cudaError_t err_br = cudaEventSynchronize(e1);
      float ms_br = 0.0f; cudaEventElapsedTime(&ms_br, e0, e1); ms_br /= 5.0f;

      std::vector<float> obf(static_cast<size_t>(tot_b) * n_h * D), obr(static_cast<size_t>(tot_b) * n_h * D);
      cudaMemcpy(obf.data(), d_ofast, obf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(obr.data(), d_oref, obr.size() * sizeof(float), cudaMemcpyDeviceToHost);
      double norm_b = 0.0;
      for (float v : obf) norm_b += static_cast<double>(v) * v;
      const double cos_b = cosine_similarity(obf, obr);
      const bool ok_b = (err_bf == cudaSuccess) && (err_br == cudaSuccess) && (norm_b > 1e-6) && (cos_b > 0.9999);
      if (!ok_b) ++failures;
      std::printf(" [%s] Gemma4 sm_86 TC Batched Decode (%s, C=%dx%d): cos=%.7f | %.3f ms vs %.3f ms (%.1fx)\n",
                  ok_b ? "PASS" : "FAIL", is_d512 ? "d512-Global" : "d256-SWA",
                  n_seqs, tok_per_seq, cos_b, ms_bf, ms_br, ms_br / std::max(1e-4f, ms_bf));

      cudaFree(d_seqs); cudaFree(d_tsid); cudaFree(d_bpos); cudaFree(d_bslots);
      cudaFree(d_tm); cudaFree(d_q); cudaFree(d_ofast); cudaFree(d_oref);
      cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_pos);
      cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // 9f.1) FITQ 1.0 Zero-SMEM `rot_in == 256` 4-Norm PostNorm+Res+NextRMSNorm+FWHT-256+A8 (Gemma 4 31B K=5376 & 12B K=3840!)
    for (int K : {3840, 5376}) {
      const int R = 8;
      std::vector<float> h_x(static_cast<size_t>(R) * K), h_pa(static_cast<size_t>(R) * K),
          h_pw(static_cast<size_t>(K)), h_nw(static_cast<size_t>(K));
      for (float& v : h_x) v = u_f(rng9);
      for (float& v : h_pa) v = u_f(rng9);
      for (float& v : h_pw) v = u_f(rng9) * 0.25f;
      for (float& v : h_nw) v = u_f(rng9) * 0.25f;
      const float l_scalar = 0.875f;
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();

      // Exact CPU reference for 4-Norm Gemma 4 update + Next Pre-RMSNorm + FWHT-256 + A8
      std::vector<float> ref_x = h_x;
      std::vector<float> ref_next_in(static_cast<size_t>(R) * K);
      for (int r = 0; r < R; ++r) {
        double sq_p = 0.0;
        for (int k = 0; k < K; ++k) {
          const double v = h_pa[static_cast<size_t>(r) * K + k];
          sq_p += v * v;
        }
        const float inv_p = 1.0f / std::sqrt(static_cast<float>(sq_p / K) + 1e-6f);
        double sq_x = 0.0;
        for (int k = 0; k < K; ++k) {
          const float upd = (ref_x[static_cast<size_t>(r) * K + k] +
                             h_pa[static_cast<size_t>(r) * K + k] * inv_p * (1.0f + h_pw[static_cast<size_t>(k)])) *
                            l_scalar;
          ref_x[static_cast<size_t>(r) * K + k] = upd;
          sq_x += static_cast<double>(upd) * upd;
        }
        const float inv_x = 1.0f / std::sqrt(static_cast<float>(sq_x / K) + 1e-6f);
        for (int k = 0; k < K; ++k) {
          ref_next_in[static_cast<size_t>(r) * K + k] =
              ref_x[static_cast<size_t>(r) * K + k] * inv_x * (1.0f + h_nw[static_cast<size_t>(k)]);
        }
      }
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(ref_next_in, h_signs, R, K, 256, ref_i8, ref_sc, ref_sum);

      float *dx = nullptr, *dpa = nullptr, *dpw = nullptr, *dnw = nullptr, *dls = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dx, h_x.size() * sizeof(float)); cudaMalloc(&dpa, h_pa.size() * sizeof(float));
      cudaMalloc(&dpw, h_pw.size() * sizeof(float)); cudaMalloc(&dnw, h_nw.size() * sizeof(float));
      cudaMalloc(&dls, sizeof(float)); cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpa, h_pa.data(), h_pa.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dnw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dls, &l_scalar, sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const bool fused_ok = vx::mistral5::fitq1::launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
          dx, dpa, nullptr, dpw, dls, 1e-6f, dnw, 1e-6f, true, dsi, R, K, 256, di8, dsc, dsm, nullptr);
      cudaDeviceSynchronize();

      std::vector<float> gx(h_x.size()), gsc(R);
      std::vector<int8_t> gi8(static_cast<size_t>(R) * K);
      std::vector<int32_t> gsm(R);
      cudaMemcpy(gx.data(), dx, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsm.data(), dsm, R * sizeof(int32_t), cudaMemcpyDeviceToHost);

      float max_xe = 0.0f, max_se = 0.0f;
      int max_i8d = 0;
      for (size_t i = 0; i < gx.size(); ++i) max_xe = std::max(max_xe, std::fabs(gx[i] - ref_x[i]));
      for (int r = 0; r < R; ++r) max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      bool sum_ok = true;
      for (int r = 0; r < R; ++r) {
        int32_t chk = 0;
        for (int k = 0; k < K; ++k) chk += static_cast<int32_t>(gi8[static_cast<size_t>(r) * K + k]);
        if (chk != gsm[static_cast<size_t>(r)]) sum_ok = false;
      }
      const bool ok_256 = fused_ok && (max_xe < 1e-5f) && (max_se < 1e-4f) && (max_i8d <= 1) && sum_ok;
      if (!ok_256) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM 4-Norm+FWHT-256+A8 (Gemma4 K=%d): res_err=%.2e | sc_err=%.2e | i8_diff=%d\n",
                  ok_256 ? "PASS" : "FAIL", K, max_xe, max_se, max_i8d);
      cudaFree(dx); cudaFree(dpa); cudaFree(dpw); cudaFree(dnw); cudaFree(dls);
      cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9f.2) Zero-SMEM / Zero-DRAM-Spill Fused SwiGLU & GeGLU + FWHT-512 + A8 (`f32_tmp == nullptr`!)
    // Covers Gemma 4 31B (K=21504 GeGLU), Qwen3-32B (K=25600 SwiGLU), Llama-3.3-70B (K=28672 SwiGLU)!
    struct GluCase { const char* name; int K; bool geglu; };
    const GluCase glu_cases[] = {
        {"Gemma4-31B-GeGLU",  21504, true},
        {"Qwen3-32B-SwiGLU",  25600, false},
        {"Llama70B-SwiGLU",   28672, false},
    };
    for (const auto& gc : glu_cases) {
      const int R = 4;
      const int K = gc.K;
      std::vector<float> hg(static_cast<size_t>(R) * K), hu(static_cast<size_t>(R) * K), hglu(static_cast<size_t>(R) * K);
      for (size_t i = 0; i < hg.size(); ++i) {
        hg[i] = u_f(rng9);
        hu[i] = u_f(rng9);
        if (gc.geglu) {
          const float g = hg[i];
          const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
          hglu[i] = 0.5f * g * (1.0f + std::tanh(inner)) * hu[i];
        } else {
          const float g = hg[i];
          hglu[i] = (g / (1.0f + std::exp(-g))) * hu[i];
        }
      }
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(hglu, h_signs, R, K, 512, ref_i8, ref_sc, ref_sum);

      float *dg = nullptr, *du = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dg, hg.size() * sizeof(float)); cudaMalloc(&du, hu.size() * sizeof(float));
      cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dg, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(du, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      // Pass `f32_tmp = nullptr` explicitly to PROVE 0 SMEM and 0 global DRAM spill!
      vx::mistral5::fitq1::launch_m5_fitq1_glu_rot_a8(
          dg, du, dsi, R, K, 512, gc.geglu, di8, dsc, dsm, /*f32_tmp=*/nullptr, nullptr);
      cudaDeviceSynchronize();

      std::vector<int8_t> gi8(static_cast<size_t>(R) * K); std::vector<float> gsc(R); std::vector<int32_t> gsm(R);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsm.data(), dsm, R * sizeof(int32_t), cudaMemcpyDeviceToHost);

      int max_i8d = 0; float max_se = 0.0f; bool sum_ok = true;
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      for (int r = 0; r < R; ++r) {
        max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
        int32_t chk = 0;
        for (int k = 0; k < K; ++k) chk += static_cast<int32_t>(gi8[static_cast<size_t>(r) * K + k]);
        if (chk != gsm[static_cast<size_t>(r)]) sum_ok = false;
      }
      const bool ok_g = (max_i8d <= 1) && (max_se < 1e-4f) && sum_ok;
      if (!ok_g) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM/Zero-Spill GLU+FWHT-512+A8 (%-16s K=%d, f32_tmp=null): sc_err=%.2e | i8_diff=%d\n",
                  ok_g ? "PASS" : "FAIL", gc.name, K, max_se, max_i8d);
      cudaFree(dg); cudaFree(du); cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9f.3) Universal Zero-SMEM Fused Split-KV Combine + FWHT-512 + A8 (`Gemma4 D=256/512 K=8192`, `Qwen3/Llama D=128 K=8192`)
    struct CombCase { const char* name; int n_h; int D; };
    const CombCase comb_cases[] = {
        {"Qwen3/Llama70B-D128", 64, 128},
        {"Gemma4-31B-SWA-D256", 32, 256},
        {"Gemma4-31B-Glb-D512", 16, 512},
    };
    for (const auto& cc : comb_cases) {
      const int R = 4, n_sp = 8, K = cc.n_h * cc.D;
      std::vector<float> po(static_cast<size_t>(R) * cc.n_h * n_sp * cc.D),
          pm(static_cast<size_t>(R) * cc.n_h * n_sp), pl(static_cast<size_t>(R) * cc.n_h * n_sp);
      for (float& v : po) v = u_f(rng9);
      for (float& v : pm) v = u_f(rng9) * 3.0f;
      for (float& v : pl) v = 0.2f + std::fabs(u_f(rng9));
      std::vector<uint32_t> h_signs(static_cast<size_t>(K >> 5));
      for (uint32_t& sw : h_signs) sw = rng9();

      std::vector<float> ref_comb(static_cast<size_t>(R) * K, 0.0f);
      for (int r = 0; r < R; ++r) {
        for (int h = 0; h < cc.n_h; ++h) {
          const size_t mb = static_cast<size_t>(r * cc.n_h + h) * n_sp;
          float gm = -1e30f;
          for (int s = 0; s < n_sp; ++s) if (pl[mb + s] > 0.0f) gm = std::max(gm, pm[mb + s]);
          float gs = 0.0f;
          std::vector<float> ws(n_sp, 0.0f);
          for (int s = 0; s < n_sp; ++s) {
            if (pl[mb + s] > 0.0f) { ws[static_cast<size_t>(s)] = std::exp(pm[mb + s] - gm); gs += pl[mb + s] * ws[static_cast<size_t>(s)]; }
          }
          const float inv_s = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
          for (int d = 0; d < cc.D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < n_sp; ++s) acc += po[(mb + s) * cc.D + d] * ws[static_cast<size_t>(s)];
            ref_comb[static_cast<size_t>(r) * K + h * cc.D + d] = acc * inv_s;
          }
        }
      }
      std::vector<int8_t> ref_i8; std::vector<float> ref_sc; std::vector<int32_t> ref_sum;
      ref_rot_a8(ref_comb, h_signs, R, K, 512, ref_i8, ref_sc, ref_sum);

      float *dpo = nullptr, *dpm = nullptr, *dpl = nullptr, *dsc = nullptr;
      uint32_t* dsi = nullptr; int8_t* di8 = nullptr; int32_t* dsm = nullptr;
      cudaMalloc(&dpo, po.size() * sizeof(float)); cudaMalloc(&dpm, pm.size() * sizeof(float)); cudaMalloc(&dpl, pl.size() * sizeof(float));
      cudaMalloc(&dsi, h_signs.size() * sizeof(uint32_t));
      cudaMalloc(&di8, static_cast<size_t>(R) * K); cudaMalloc(&dsc, R * sizeof(float)); cudaMalloc(&dsm, R * sizeof(int32_t));
      cudaMemcpy(dpo, po.data(), po.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpm, pm.data(), pm.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dpl, pl.data(), pl.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(dsi, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      const bool ok_launch = vx::mistral5::fitq1::launch_m5_fitq1_flash_combine_rot_a8(
          dpo, dpm, dpl, n_sp, cc.n_h, cc.D, nullptr, dsi, R, K, 512, di8, dsc, dsm, nullptr);
      cudaDeviceSynchronize();
      std::vector<int8_t> gi8(static_cast<size_t>(R) * K); std::vector<float> gsc(R);
      cudaMemcpy(gi8.data(), di8, gi8.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(gsc.data(), dsc, R * sizeof(float), cudaMemcpyDeviceToHost);
      int max_i8d = 0; float max_se = 0.0f;
      for (size_t i = 0; i < gi8.size(); ++i) max_i8d = std::max(max_i8d, std::abs(static_cast<int>(gi8[i]) - static_cast<int>(ref_i8[i])));
      for (int r = 0; r < R; ++r) max_se = std::max(max_se, std::fabs(gsc[static_cast<size_t>(r)] - ref_sc[static_cast<size_t>(r)]));
      const bool ok_c = ok_launch && (max_i8d <= 1) && (max_se < 1e-4f);
      if (!ok_c) ++failures;
      std::printf(" [%s] FITQ1 Zero-SMEM Fused SplitKV-Combine+FWHT-512+A8 (%-19s K=%d): sc_err=%.2e | i8_diff=%d\n",
                  ok_c ? "PASS" : "FAIL", cc.name, K, max_se, max_i8d);
      cudaFree(dpo); cudaFree(dpm); cudaFree(dpl); cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsm);
    }

    // 9g) FITQ 1.0 Persistent Plain8 IMMA R=2..32 Fused LM-Argmax (`K=5376` Gemma4, 0 global `d_logits`!)
    {
      const int K = 5376, V = 65536, R_max = 32;
      std::vector<uint8_t> h_u8(static_cast<size_t>(V) * K);
      std::vector<uint16_t> h_sr(static_cast<size_t>(V));
      std::vector<int8_t> h_xi8(static_cast<size_t>(R_max) * K);
      std::vector<float> h_xsc(R_max);
      std::vector<int32_t> h_xsm(R_max, 0);
      for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = static_cast<uint8_t>((rng9() & 0x7Fu) + 64u);
      for (int v = 0; v < V; ++v) h_sr[static_cast<size_t>(v)] = __half_as_ushort(__float2half(0.01f + 0.002f * (v % 13)));
      for (int r = 0; r < R_max; ++r) {
        h_xsc[static_cast<size_t>(r)] = 0.02f + 0.001f * r;
        int32_t sm_r = 0;
        for (int k = 0; k < K; ++k) {
          int8_t q = static_cast<int8_t>(static_cast<int>(rng9() % 255u) - 127);
          h_xi8[static_cast<size_t>(r) * K + k] = q;
          sm_r += q;
        }
        h_xsm[static_cast<size_t>(r)] = sm_r;
      }
      uint8_t* du8 = nullptr; uint16_t* dsr = nullptr; int8_t* dxi = nullptr;
      float *dxs = nullptr, *dlogits = nullptr, *dblk_v = nullptr, *dmax_v = nullptr, *dpv = nullptr;
      int32_t *dxsm = nullptr, *dblk_i = nullptr, *darg_f = nullptr, *darg_r = nullptr, *dpi = nullptr;
      cudaMalloc(&du8, h_u8.size()); cudaMalloc(&dsr, h_sr.size() * 2);
      cudaMalloc(&dxi, h_xi8.size()); cudaMalloc(&dxs, R_max * 4); cudaMalloc(&dxsm, R_max * 4);
      cudaMalloc(&dlogits, static_cast<size_t>(R_max) * V * 4);
      cudaMalloc(&dblk_v, static_cast<size_t>(R_max) * 1024 * 4);
      cudaMalloc(&dblk_i, static_cast<size_t>(R_max) * 1024 * 4);
      cudaMalloc(&dmax_v, R_max * 4); cudaMalloc(&darg_f, R_max * 4); cudaMalloc(&darg_r, R_max * 4);
      cudaMalloc(&dpv, static_cast<size_t>(R_max) * kern::gpu::kFastArgmaxChunks * 4);
      cudaMalloc(&dpi, static_cast<size_t>(R_max) * kern::gpu::kFastArgmaxChunks * 4);
      cudaMemcpy(du8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dsr, h_sr.data(), h_sr.size() * 2, cudaMemcpyHostToDevice);
      cudaMemcpy(dxi, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(dxs, h_xsc.data(), R_max * 4, cudaMemcpyHostToDevice);
      cudaMemcpy(dxsm, h_xsm.data(), R_max * 4, cudaMemcpyHostToDevice);

      for (int R : {8, 16, 32}) {
        const bool ok_f = vx::mistral5::fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(
            du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        vx::mistral5::fitq1::launch_m5_fitq1_plain8_linear(
            du8, dsr, nullptr, 1, dxi, dxs, dxsm, nullptr, R, V, K, V, false, false, false, dlogits, nullptr, nullptr);
        kern::gpu::launch_logit_softcap_and_argmax(nullptr, dlogits, R, V, 0.0f, darg_r, 1.0f, false, dpv, dpi);
        const cudaError_t err_lm = cudaDeviceSynchronize();
        std::vector<int32_t> af(R, -1), ar(R, -2);
        cudaMemcpy(af.data(), darg_f, R * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ar.data(), darg_r, R * 4, cudaMemcpyDeviceToHost);
        int mm = 0;
        for (int r = 0; r < R; ++r) if (af[static_cast<size_t>(r)] != ar[static_cast<size_t>(r)] || af[static_cast<size_t>(r)] < 0) ++mm;

        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        for (int w = 0; w < 2; ++w) {
          vx::mistral5::fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        }
        cudaEventRecord(ev0);
        for (int it = 0; it < 5; ++it) {
          vx::mistral5::fitq1::launch_m5_fitq1_plain8_imma_lm_argmax(du8, dsr, dxi, dxs, dxsm, R, V, 0, K, dblk_v, dblk_i, dmax_v, darg_f, nullptr);
        }
        cudaEventRecord(ev1);
        const cudaError_t err_lm_f = cudaEventSynchronize(ev1);
        float ms_f = 0.0f; cudaEventElapsedTime(&ms_f, ev0, ev1); ms_f /= 5.0f;

        cudaEventRecord(ev0);
        for (int it = 0; it < 5; ++it) {
          vx::mistral5::fitq1::launch_m5_fitq1_plain8_linear(du8, dsr, nullptr, 1, dxi, dxs, dxsm, nullptr, R, V, K, V, false, false, false, dlogits, nullptr, nullptr);
          kern::gpu::launch_logit_softcap_and_argmax(nullptr, dlogits, R, V, 0.0f, darg_r, 1.0f, false, dpv, dpi);
        }
        cudaEventRecord(ev1);
        const cudaError_t err_lm_r = cudaEventSynchronize(ev1);
        float ms_r = 0.0f; cudaEventElapsedTime(&ms_r, ev0, ev1); ms_r /= 5.0f;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);

        const bool ok = ok_f && (err_lm == cudaSuccess) && (err_lm_f == cudaSuccess) && (err_lm_r == cudaSuccess) && (mm == 0);
        if (!ok) ++failures;
        std::printf(" [%s] FITQ1 Persistent IMMA Fused LM-Argmax (Gemma4 K=%d, V=%d, R=%2d): id_mm=%d/%d | %.3f ms vs %.3f ms (%.2fx)\n",
                    ok ? "PASS" : "FAIL", K, V, R, mm, R, ms_f, ms_r, ms_r / std::max(ms_f, 1e-4f));
      }
      cudaFree(du8); cudaFree(dsr); cudaFree(dxi); cudaFree(dxs); cudaFree(dxsm);
      cudaFree(dlogits); cudaFree(dblk_v); cudaFree(dblk_i); cudaFree(dmax_v);
      cudaFree(darg_f); cudaFree(darg_r); cudaFree(dpv); cudaFree(dpi);
    }

    // 9h) Gemma 4 Vision Bidirectional Block FlashPrefill (`d256`, FP16 + INT8 KV, SWA=64, 2 contiguous image blocks `[10..55]` & `[72..120]`)
    {
      const int D = 256, M_fa = 140, prefix = 32, total_t = prefix + M_fa, n_h = 16, n_hkv = 8, gqa = 2, win = 64;
      const float scale = 1.0f;
      std::vector<float> q_h(static_cast<size_t>(M_fa) * n_h * D);
      std::vector<float> k_f32(static_cast<size_t>(total_t) * n_hkv * D);
      std::vector<float> v_f32(static_cast<size_t>(total_t) * n_hkv * D);
      for (float& x : q_h) x = u_f(rng9) * 0.25f;
      for (float& x : k_f32) x = u_f(rng9) * 0.25f;
      for (float& x : v_f32) x = u_f(rng9) * 0.5f;

      std::vector<__half> k_f16(k_f32.size()), v_f16(v_f32.size());
      for (size_t i = 0; i < k_f32.size(); ++i) {
        k_f16[i] = __float2half_rn(k_f32[i]);
        v_f16[i] = __float2half_rn(v_f32[i]);
      }
      std::vector<int8_t> k_i8(k_f32.size()), v_i8(v_f32.size());
      std::vector<__half> ks_h(static_cast<size_t>(total_t) * n_hkv), vs_h(static_cast<size_t>(total_t) * n_hkv);
      for (int t = 0; t < total_t; ++t) {
        for (int hk = 0; hk < n_hkv; ++hk) {
          const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
          float km = 0.0f, vm = 0.0f;
          for (int d = 0; d < D; ++d) {
            km = std::max(km, std::fabs(k_f32[hidx * D + d]));
            vm = std::max(vm, std::fabs(v_f32[hidx * D + d]));
          }
          const float ksc = (km > 0.0f) ? (km / 127.0f) : 1.0f;
          const float vsc = (vm > 0.0f) ? (vm / 127.0f) : 1.0f;
          ks_h[hidx] = __float2half_rn(ksc);
          vs_h[hidx] = __float2half_rn(vsc);
          for (int d = 0; d < D; ++d) {
            k_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(k_f32[hidx * D + d] / ksc)), -127, 127));
            v_i8[hidx * D + d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v_f32[hidx * D + d] / vsc)), -127, 127));
          }
        }
      }
      std::vector<int32_t> h_vbid(static_cast<size_t>(M_fa), -1);
      for (int m = 10; m <= 55; ++m) h_vbid[static_cast<size_t>(m)] = 0;
      for (int m = 72; m <= 120; ++m) h_vbid[static_cast<size_t>(m)] = 1;

      float *d_q = nullptr, *d_out = nullptr;
      __half *d_kf = nullptr, *d_vf = nullptr, *d_ks = nullptr, *d_vs = nullptr;
      int8_t *d_ki = nullptr, *d_vi = nullptr;
      int32_t* d_vbid = nullptr;
      (void)cudaMalloc(&d_q, q_h.size() * sizeof(float));
      (void)cudaMalloc(&d_out, q_h.size() * sizeof(float));
      (void)cudaMalloc(&d_kf, k_f16.size() * sizeof(__half));
      (void)cudaMalloc(&d_vf, v_f16.size() * sizeof(__half));
      (void)cudaMalloc(&d_ki, k_i8.size());
      (void)cudaMalloc(&d_vi, v_i8.size());
      (void)cudaMalloc(&d_ks, ks_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_vs, vs_h.size() * sizeof(__half));
      (void)cudaMalloc(&d_vbid, h_vbid.size() * sizeof(int32_t));
      (void)cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_kf, k_f16.data(), k_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vf, v_f16.data(), v_f16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ki, k_i8.data(), k_i8.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vi, v_i8.data(), v_i8.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vs, vs_h.data(), vs_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_vbid, h_vbid.data(), h_vbid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

      for (bool kv_int8 : {false, true}) {
        std::vector<float> ref_o(q_h.size(), 0.0f);
        for (int m = 0; m < M_fa; ++m) {
          const int pos_q = prefix + m;
          const int min_p = std::max(0, pos_q - win + 1);
          const int vb_q = h_vbid[static_cast<size_t>(m)];
          int max_t = pos_q;
          if (vb_q >= 0) {
            for (int t = pos_q + 1; t < total_t; ++t) {
              if (h_vbid[static_cast<size_t>(t - prefix)] == vb_q && (t - pos_q < win)) max_t = t;
            }
          }
          for (int h = 0; h < n_h; ++h) {
            const int hk = h / gqa;
            const float* qp = q_h.data() + (static_cast<size_t>(m) * n_h + h) * D;
            std::vector<double> scores(static_cast<size_t>(max_t - min_p + 1), -1e30);
            double mx = -1e30;
            for (int t = min_p; t <= max_t; ++t) {
              const int vb_t = (t >= prefix) ? h_vbid[static_cast<size_t>(t - prefix)] : -1;
              if (!((t <= pos_q) || (vb_q >= 0 && vb_t == vb_q && (t - pos_q < win)))) continue;
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) {
                const double kv = kv_int8 ? (static_cast<double>(k_i8[hidx * D + d]) * __half2float(ks_h[hidx]))
                                          : static_cast<double>(__half2float(k_f16[hidx * D + d]));
                dot += static_cast<double>(qp[d]) * kv;
              }
              const double s = dot * scale;
              scores[static_cast<size_t>(t - min_p)] = s;
              mx = std::max(mx, s);
            }
            double lsum = 0.0;
            std::vector<double> out_d(static_cast<size_t>(D), 0.0);
            for (int t = min_p; t <= max_t; ++t) {
              const double sv = scores[static_cast<size_t>(t - min_p)];
              if (sv <= -1e29) continue;
              const double p = std::exp(sv - mx);
              lsum += p;
              const size_t hidx = static_cast<size_t>(t) * n_hkv + hk;
              for (int d = 0; d < D; ++d) {
                const double vv = kv_int8 ? (static_cast<double>(v_i8[hidx * D + d]) * __half2float(vs_h[hidx]))
                                          : static_cast<double>(__half2float(v_f16[hidx * D + d]));
                out_d[static_cast<size_t>(d)] += p * vv;
              }
            }
            float* op = ref_o.data() + (static_cast<size_t>(m) * n_h + h) * D;
            for (int d = 0; d < D; ++d) op[d] = static_cast<float>(out_d[static_cast<size_t>(d)] / lsum);
          }
        }
        if (kv_int8) {
          kern::gpu::launch_flash_attention<true>(
              nullptr, d_q, d_ki, d_vi, M_fa, prefix, n_h, n_hkv, D,
              scale, 0.0f, true, win, total_t,
              nullptr, nullptr, nullptr, d_out, d_ks, d_vs, nullptr, nullptr, nullptr, d_vbid);
        } else {
          kern::gpu::launch_flash_attention<false>(
              nullptr, d_q, d_kf, d_vf, M_fa, prefix, n_h, n_hkv, D,
              scale, 0.0f, true, win, total_t,
              nullptr, nullptr, nullptr, d_out, nullptr, nullptr, nullptr, nullptr, nullptr, d_vbid);
        }
        (void)cudaDeviceSynchronize();
        std::vector<float> got_o(q_h.size());
        (void)cudaMemcpy(got_o.data(), d_out, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double cfa = cosine_similarity(ref_o, got_o);
        float max_e = 0.0f;
        for (size_t i = 0; i < ref_o.size(); ++i) max_e = std::max(max_e, std::fabs(ref_o[i] - got_o[i]));
        const bool ok_vb = (cfa > 0.9999) && (max_e < 3e-3f);
        if (!ok_vb) ++failures;
        std::printf(" [%s] Gemma4 Vision Bidir FlashPrefill (d256-%s-SWA64, 2 blocks): cos=%.7f | max_err=%.2e\n",
                    ok_vb ? "PASS" : "FAIL", kv_int8 ? "INT8" : "FP16", cfa, max_e);
      }
      (void)cudaFree(d_q); (void)cudaFree(d_out); (void)cudaFree(d_kf); (void)cudaFree(d_vf);
      (void)cudaFree(d_ki); (void)cudaFree(d_vi); (void)cudaFree(d_ks); (void)cudaFree(d_vs);
      (void)cudaFree(d_vbid);
    }

    // 9i) M=32 Wide SpecTree Verification (`evaluate_tree` + `commit_tree_path`) Parity vs Sequential `decode_one`
    {
      auto g4_m32 = ref::make_synthetic_gemma4_fitq(
          2, 256, 512, 128, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/16, false);
      axd::plan::PlanOptions po32;
      po32.max_context = 256;
      po32.spec_window_m = 32;
      po32.kv_fp8_or_q8 = true;
      const auto pl32 = axd::plan::build_split_plan(g4_m32.spec, axd::plan::make_preset_card("rtx3090-24g"), po32);
      engine::EngineConfig cfg32;
      cfg32.device = device;
      cfg32.max_context = 256;
      cfg32.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng32(g4_m32, pl32, cfg32);

      const std::vector<int32_t> pfx32 = {1, 5, 9, 13, 17, 21, 25, 29};
      const std::vector<int32_t> path32 = {31, 37, 41, 43, 47, 53};
      const std::vector<int32_t> probe32 = {61, 67, 71};

      eng32.reset_kv();
      (void)eng32.prefill(pfx32, nullptr);
      for (int32_t tk : path32) (void)eng32.decode_one(tk, nullptr);
      std::vector<float> ref_l32(probe32.size() * 128);
      for (size_t i = 0; i < probe32.size(); ++i) {
        (void)eng32.decode_one(probe32[i], ref_l32.data() + i * 128);
      }

      // Build a full 32-node multi-branch tree embedding `path32` at non-contiguous indices `{0, 2, 7, 15, 22, 31}`!
      engine::TreeWindow tw32;
      tw32.tokens.assign(32, 3);
      tw32.parent.assign(32, 0);
      tw32.parent[0] = -1;
      const std::array<int32_t, 6> acc32 = {0, 2, 7, 15, 22, 31};
      for (size_t i = 0; i < acc32.size(); ++i) {
        tw32.tokens[static_cast<size_t>(acc32[i])] = path32[i];
        if (i > 0) tw32.parent[static_cast<size_t>(acc32[i])] = acc32[i - 1];
      }
      for (int i = 1; i < 32; ++i) {
        if (i == 2 || i == 7 || i == 15 || i == 22 || i == 31) continue;
        tw32.tokens[static_cast<size_t>(i)] = (i * 7 + 11) % 128;
        tw32.parent[static_cast<size_t>(i)] = (i > 16) ? 7 : ((i > 8) ? 2 : 0);
      }

      eng32.reset_kv();
      (void)eng32.prefill(pfx32, nullptr);
      std::vector<int32_t> am32(32);
      eng32.evaluate_tree(tw32, am32.data(), nullptr, nullptr);
      eng32.commit_tree_path(acc32);
      double max_kl32 = 0.0;
      std::vector<float> got_l32(128);
      for (size_t i = 0; i < probe32.size(); ++i) {
        (void)eng32.decode_one(probe32[i], got_l32.data());
        max_kl32 = std::max(max_kl32, kl_divergence_logits(ref_l32.data() + i * 128, got_l32.data(), 128));
      }
      const bool ok_m32 = (max_kl32 < 1e-5);
      if (!ok_m32) ++failures;
      std::printf(" [%s] M=32 Wide SpecTree Commit Parity (non-contiguous {0,2,7,15,22,31}): max_KL=%.2e\n",
                  ok_m32 ? "PASS" : "FAIL", max_kl32);
    }

    // 9j) FITQ-SP8 Ampere IMMA (MTILE=8/16/32, 128x64, 128x128 + Split-K) + Fused LM-Argmax + Fused Combine+Rot128 + GPU FITQ Embed + TC FP4-KV Prefill + GGUF Batched Prefill/Graph!
    if (prop.major >= 8) {
      std::mt19937 frng(202699);
      std::normal_distribution<float> fnd(0.0f, 0.35f);
      std::uniform_int_distribution<int> fu8(0, 255);

      // (a) FITQ-SP8 IMMA across M = {4, 16, 32, 48, 140} + Fused LM-Argmax (M = {1, 4, 16, 64}) + GPU FITQ Row Dequant
      for (uint32_t ftype : {static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                             static_cast<uint32_t>(vx::GgmlType::FITQ_T4)}) {
        const int N_f = 1024;
        const int K_f = 1024;  // nb=8 -> triggers both normal and Split-K paths when N small / K large
        const int M_max = 140;
        const size_t rb_f = vx::quant::row_bytes(ftype, K_f);
        const auto ti_f = vx::ggml_type_info(ftype);
        const int nb_f = K_f / 128;

        std::vector<uint8_t> h_w_raw(static_cast<size_t>(N_f) * rb_f);
        for (uint8_t& b : h_w_raw) b = static_cast<uint8_t>(fu8(frng));
        for (int r = 0; r < N_f; ++r) {
          for (int b = 0; b < nb_f; ++b) {
            uint8_t* blk = h_w_raw.data() + static_cast<size_t>(r) * rb_f + static_cast<size_t>(b) * ti_f->block_bytes;
            const uint16_t h16 = vx::quant::fp32_to_fp16(0.008f + 0.012f * std::fabs(fnd(frng)));
            blk[0] = static_cast<uint8_t>(h16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(h16 >> 8);
          }
        }
        std::vector<uint8_t> h_w_sp(h_w_raw.size());
        kern::fitq_sp::pack_fitq_matrix_sp(ftype, h_w_raw.data(), rb_f, h_w_sp.data(), N_f, nb_f);

        std::vector<float> h_x(static_cast<size_t>(M_max) * K_f);
        for (float& v : h_x) v = fnd(frng);

        // GPU FITQ row embedding dequant parity vs CPU `dequant_row`
        {
          const int M_deq = 17;
          const float emb_sc = 73.3212f;
          std::vector<float> ref_deq(static_cast<size_t>(M_deq) * K_f);
          for (int r = 0; r < M_deq; ++r) {
            vx::quant::dequant_row(ftype, h_w_raw.data() + static_cast<size_t>(r) * rb_f, K_f,
                                   ref_deq.data() + static_cast<size_t>(r) * K_f);
            for (int k = 0; k < K_f; ++k) ref_deq[static_cast<size_t>(r) * K_f + k] *= emb_sc;
          }
          uint8_t* d_raw = nullptr;
          float* d_deq = nullptr;
          (void)cudaMalloc(&d_raw, static_cast<size_t>(M_deq) * rb_f + 64);
          (void)cudaMalloc(&d_deq, ref_deq.size() * sizeof(float));
          (void)cudaMemcpy(d_raw, h_w_raw.data(), static_cast<size_t>(M_deq) * rb_f, cudaMemcpyHostToDevice);
          const bool ok_launch = kern::gpu::launch_dequant_fitq_rows_f32(nullptr, ftype, d_raw, rb_f, M_deq, K_f, emb_sc, d_deq);
          (void)cudaDeviceSynchronize();
          std::vector<float> got_deq(ref_deq.size());
          (void)cudaMemcpy(got_deq.data(), d_deq, got_deq.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaFree(d_raw); (void)cudaFree(d_deq);
          const double cos_d = cosine_similarity(ref_deq, got_deq);
          float max_deq_e = 0.0f;
          for (size_t i = 0; i < ref_deq.size(); ++i) max_deq_e = std::max(max_deq_e, std::fabs(ref_deq[i] - got_deq[i]));
          const bool ok_d = ok_launch && (cos_d > 0.999999) && (max_deq_e < 2e-4f);
          if (!ok_d) ++failures;
          std::printf(" [%s] GPU FITQ Row Embedding Dequant (%s, M=%d, K=%d): cos=%.7f max_err=%.2e\n",
                      ok_d ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), M_deq, K_f, cos_d, max_deq_e);
        }

        uint8_t* d_w_sp = nullptr;
        float *d_x = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
        kern::gpu::FitqAct128* d_xq = nullptr;
        (void)cudaMalloc(&d_w_sp, h_w_sp.size() + 64);
        (void)cudaMemset(d_w_sp + h_w_sp.size(), 0, 64);
        (void)cudaMemcpy(d_w_sp, h_w_sp.data(), h_w_sp.size(), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
        (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&d_xq, static_cast<size_t>(M_max) * nb_f * sizeof(kern::gpu::FitqAct128));
        (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M_max) * K_f * sizeof(float));
        (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M_max) * nb_f * sizeof(float));
        (void)cudaMalloc(&d_y_ref, static_cast<size_t>(M_max) * N_f * sizeof(float));
        (void)cudaMalloc(&d_y_got, static_cast<size_t>(M_max) * N_f * sizeof(float));
        kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K_f, M_max, K_f, d_xq, d_x_rot, d_x_sum, nullptr, false);
        (void)cudaDeviceSynchronize();

        bool all_m_ok = true;
        double worst_cos = 1.0;
        for (int mt : {4, 16, 32, 48, 140}) {
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_ref, N_f,
                                              false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_got, N_f,
                                              false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_ref(static_cast<size_t>(mt) * N_f), h_got(static_cast<size_t>(mt) * N_f);
          (void)cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_got.data(), d_y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(h_ref, h_got);
          worst_cos = std::min(worst_cos, c);
          if (c < 0.999) all_m_ok = false;
        }
        // Test accumulate=true on 128x64 (M=48) and 128x128 (M=140)
        for (int mt : {48, 140}) {
          std::vector<float> h_init(static_cast<size_t>(mt) * N_f, 0.25f);
          (void)cudaMemcpy(d_y_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_y_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_ref, N_f,
                                              true, /*exact_fp32=*/true, /*allow_tc=*/false,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, d_x_rot, d_x_sum, mt, d_y_got, N_f,
                                              true, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_ref(static_cast<size_t>(mt) * N_f), h_got(static_cast<size_t>(mt) * N_f);
          (void)cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_got.data(), d_y_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(h_ref, h_got);
          worst_cos = std::min(worst_cos, c);
          if (c < 0.999) all_m_ok = false;
        }
        if (!all_m_ok) ++failures;
        std::printf(" [%s] FITQ-SP8 IMMA ldmatrix + 128x64 + 128x128 (%s, M=4/16/32/48/140 + acc): worst_cos=%.7f\n",
                    all_m_ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), worst_cos);

        // Fused FITQ-SP8 LM-Head + Argmax parity vs materialized IMMA/dp4a logits at M = {1, 4, 16, 64}
        float* d_pv = nullptr;
        int32_t *d_pi = nullptr, *d_am_fused = nullptr;
        (void)cudaMalloc(&d_pv, static_cast<size_t>(64) * kern::gpu::kFitqLmArgmaxMaxChunks * sizeof(float));
        (void)cudaMalloc(&d_pi, static_cast<size_t>(64) * kern::gpu::kFitqLmArgmaxMaxChunks * sizeof(int32_t));
        (void)cudaMalloc(&d_am_fused, 64 * sizeof(int32_t));
        int lm_match = 0, lm_tot = 0;
        for (int mt : {1, 4, 16, 64}) {
          kern::gpu::launch_dense_linear_cuda(nullptr, ftype, d_w_sp, rb_f, N_f, K_f, d_x, K_f,
                                              d_xq, nullptr, nullptr, mt, d_y_got, N_f,
                                              false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              nullptr, false, nullptr, 0, /*fitq_sp=*/true);
          const bool ok_lm = kern::gpu::launch_fitq_sp8_lm_argmax_sm86(
              nullptr, ftype, d_w_sp, N_f, K_f, d_xq, mt, kern::gpu::kFitqLmArgmaxMaxChunks,
              d_pv, d_pi, d_am_fused);
          (void)cudaDeviceSynchronize();
          std::vector<float> h_lg(static_cast<size_t>(mt) * N_f);
          std::vector<int32_t> h_am(static_cast<size_t>(mt));
          (void)cudaMemcpy(h_lg.data(), d_y_got, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(h_am.data(), d_am_fused, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
          for (int m = 0; m < mt; ++m) {
            ++lm_tot;
            const float* row = h_lg.data() + static_cast<size_t>(m) * N_f;
            const int32_t ref_i = static_cast<int32_t>(std::max_element(row, row + N_f) - row);
            if (ok_lm && h_am[static_cast<size_t>(m)] == ref_i) ++lm_match;
          }
        }
        (void)cudaFree(d_pv); (void)cudaFree(d_pi); (void)cudaFree(d_am_fused);
        (void)cudaFree(d_w_sp); (void)cudaFree(d_x); (void)cudaFree(d_xq);
        (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_y_ref); (void)cudaFree(d_y_got);
        const bool ok_lm_all = (lm_match == lm_tot);
        if (!ok_lm_all) ++failures;
        std::printf(" [%s] Fused FITQ-SP8 LM-Head+Argmax (%s, M=1/4/16/64): %d/%d exact argmax\n",
                    ok_lm_all ? "PASS" : "FAIL", std::string(vx::ggml_type_name(ftype)).c_str(), lm_match, lm_tot);
      }

      // (b) Fused Split-KV Combine + Optional Sigmoid Gate + Rot128 parity (`D=128/256/512`)
      {
        bool comb_ok = true;
        double comb_min_cos = 1.0;
        const int M_c = 8, nh_c = 4, ns_c = 5;
        for (int D_c : {128, 256, 512}) {
          const int q_tot = M_c * nh_c;
          const int qdim = nh_c * D_c;
          std::vector<float> h_po(static_cast<size_t>(q_tot) * ns_c * D_c);
          std::vector<float> h_pm(static_cast<size_t>(q_tot) * ns_c);
          std::vector<float> h_pl(static_cast<size_t>(q_tot) * ns_c);
          std::vector<float> h_gate(static_cast<size_t>(M_c) * qdim);
          for (float& v : h_po) v = fnd(frng);
          for (float& v : h_pm) v = fnd(frng) * 4.0f;
          for (size_t i = 0; i < h_pl.size(); ++i) h_pl[i] = ((i % 7) == 0) ? 0.0f : (0.5f + std::fabs(fnd(frng)));
          for (float& v : h_gate) v = fnd(frng);

          float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_gate = nullptr;
          float *d_ao = nullptr, *d_rot_ref = nullptr, *d_rot_got = nullptr, *d_sum_ref = nullptr, *d_sum_got = nullptr;
          (void)cudaMalloc(&d_po, h_po.size() * sizeof(float));
          (void)cudaMalloc(&d_pm, h_pm.size() * sizeof(float));
          (void)cudaMalloc(&d_pl, h_pl.size() * sizeof(float));
          (void)cudaMalloc(&d_gate, h_gate.size() * sizeof(float));
          (void)cudaMalloc(&d_ao, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_rot_ref, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_rot_got, static_cast<size_t>(M_c) * qdim * sizeof(float));
          (void)cudaMalloc(&d_sum_ref, static_cast<size_t>(M_c) * (qdim / 128) * sizeof(float));
          (void)cudaMalloc(&d_sum_got, static_cast<size_t>(M_c) * (qdim / 128) * sizeof(float));
          (void)cudaMemcpy(d_po, h_po.data(), h_po.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_pm, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_pl, h_pl.data(), h_pl.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice);

          for (bool use_gate : {false, true}) {
            if (D_c == 128) {
              kern::gpu::k_flash_spec_combine_d128<<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            } else if (D_c == 256) {
              kern::gpu::k_flash_spec_combine_wide<256><<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            } else {
              kern::gpu::k_flash_spec_combine_wide<512><<<static_cast<unsigned>((q_tot + 7) / 8), 256>>>(d_po, d_pm, d_pl, q_tot, ns_c, d_ao);
            }
            if (use_gate) {
              kern::gpu::launch_sigmoid_gate_and_fitq_act(nullptr, d_ao, d_gate, M_c, qdim, false,
                                                          nullptr, d_rot_ref, d_sum_ref, nullptr, false, 0);
            } else {
              kern::gpu::launch_quantize_fitq_act(nullptr, d_ao, qdim, M_c, qdim,
                                                  nullptr, d_rot_ref, d_sum_ref, nullptr, false);
            }
            kern::gpu::launch_flash_spec_combine_and_fitq_act(
                nullptr, d_po, d_pm, d_pl, M_c, nh_c, D_c, ns_c,
                use_gate ? d_gate : nullptr, 0,
                nullptr, d_rot_got, d_sum_got, nullptr, false);
            (void)cudaDeviceSynchronize();
            std::vector<float> hr(static_cast<size_t>(M_c) * qdim), hg(static_cast<size_t>(M_c) * qdim);
            (void)cudaMemcpy(hr.data(), d_rot_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(hg.data(), d_rot_got, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double c = cosine_similarity(hr, hg);
            comb_min_cos = std::min(comb_min_cos, c);
            if (c < 0.999999) comb_ok = false;
          }
          (void)cudaFree(d_po); (void)cudaFree(d_pm); (void)cudaFree(d_pl); (void)cudaFree(d_gate);
          (void)cudaFree(d_ao); (void)cudaFree(d_rot_ref); (void)cudaFree(d_rot_got);
          (void)cudaFree(d_sum_ref); (void)cudaFree(d_sum_got);
        }
        if (!comb_ok) ++failures;
        std::printf(" [%s] Fused SplitKV-Combine+Gate+Rot128 (D=128/256/512): min_cos=%.7f\n",
                    comb_ok ? "PASS" : "FAIL", comb_min_cos);
      }

      // (c) Ampere Tensor-Core FP4-KV FlashPrefill Parity vs scalar `k_flash_attention_fp4` (`D=128/256/512` single + `D=256/512` batched)
      {
        bool fp4_tc_ok = true;
        double fp4_min_cos = 1.0;
        for (int D_f : {128, 256, 512}) {
          const int M_f = 64, pfx_f = 64, tot_t = M_f + pfx_f;
          const int nh_f = 8, nhkv_f = 2;
          const float sc_f = 1.0f / std::sqrt(static_cast<float>(D_f));
          const int kv_dim = nhkv_f * D_f;
          std::vector<float> hq(static_cast<size_t>(M_f) * nh_f * D_f);
          for (float& v : hq) v = fnd(frng);
          std::vector<uint8_t> hk(static_cast<size_t>(tot_t) * (kv_dim >> 1));
          std::vector<uint8_t> hv(static_cast<size_t>(tot_t) * (kv_dim >> 1));
          for (uint8_t& b : hk) b = static_cast<uint8_t>(fu8(frng));
          for (uint8_t& b : hv) b = static_cast<uint8_t>(fu8(frng));
          std::vector<__half> hks(static_cast<size_t>(tot_t) * (kv_dim >> 5));
          std::vector<__half> hvs(static_cast<size_t>(tot_t) * (kv_dim >> 5));
          for (__half& h : hks) h = __float2half(0.05f + 0.1f * std::fabs(fnd(frng)));
          for (__half& h : hvs) h = __float2half(0.05f + 0.1f * std::fabs(fnd(frng)));

          float *dq = nullptr, *do_ref = nullptr, *do_tc = nullptr;
          uint8_t *dk = nullptr, *dv = nullptr;
          __half *dks = nullptr, *dvs = nullptr;
          (void)cudaMalloc(&dq, hq.size() * sizeof(float));
          (void)cudaMalloc(&do_ref, hq.size() * sizeof(float));
          (void)cudaMalloc(&do_tc, hq.size() * sizeof(float));
          (void)cudaMalloc(&dk, hk.size());
          (void)cudaMalloc(&dv, hv.size());
          (void)cudaMalloc(&dks, hks.size() * sizeof(__half));
          (void)cudaMalloc(&dvs, hvs.size() * sizeof(__half));
          (void)cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dks, hks.data(), hks.size() * sizeof(__half), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dvs, hvs.data(), hvs.size() * sizeof(__half), cudaMemcpyHostToDevice);

          const dim3 rg(static_cast<unsigned>(nh_f), static_cast<unsigned>(M_f));
          kern::gpu::k_flash_attention_fp4<<<rg, 256>>>(
              dq, dk, dv, dks, dvs, nullptr, nullptr, M_f, pfx_f, nh_f, nhkv_f, D_f,
              sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_ref, nullptr, 0, nullptr, nullptr);
          kern::gpu::launch_flash_attention_fp4(
              nullptr, dq, dk, dv, dks, dvs, nullptr, nullptr, 1, M_f, M_f, pfx_f, nh_f, nhkv_f, D_f,
              sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_tc, nullptr, 0, nullptr, nullptr);
          (void)cudaDeviceSynchronize();
          std::vector<float> hr(hq.size()), hg(hq.size());
          (void)cudaMemcpy(hr.data(), do_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(hg.data(), do_tc, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
          const double c = cosine_similarity(hr, hg);
          fp4_min_cos = std::min(fp4_min_cos, c);
          if (c < 0.9995) fp4_tc_ok = false;

          if (D_f == 256 || D_f == 512) {
            // Also test batched FP4-KV Tensor-Core Prefill (2 seqs of 40 + 24 tokens with different prefixes)!
            std::vector<kern::gpu::BatchSeqDesc> h_bs = {
                {0, 40, 0, 16},
                {40, 24, 64, 24},
            };
            std::vector<int32_t> h_tsid(64, 0);
            for (int i = 40; i < 64; ++i) h_tsid[static_cast<size_t>(i)] = 1;
            kern::gpu::BatchSeqDesc* d_bs = nullptr;
            int32_t* d_tsid = nullptr;
            (void)cudaMalloc(&d_bs, h_bs.size() * sizeof(kern::gpu::BatchSeqDesc));
            (void)cudaMalloc(&d_tsid, h_tsid.size() * sizeof(int32_t));
            (void)cudaMemcpy(d_bs, h_bs.data(), h_bs.size() * sizeof(kern::gpu::BatchSeqDesc), cudaMemcpyHostToDevice);
            (void)cudaMemcpy(d_tsid, h_tsid.data(), h_tsid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            kern::gpu::k_flash_attention_fp4<<<rg, 256>>>(
                dq, dk, dv, dks, dvs, d_bs, d_tsid, 64, 24, nh_f, nhkv_f, D_f,
                sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_ref, nullptr, 0, nullptr, nullptr);
            kern::gpu::launch_flash_attention_fp4(
                nullptr, dq, dk, dv, dks, dvs, d_bs, d_tsid, 2, 40, 64, 24, nh_f, nhkv_f, D_f,
                sc_f, 0.0f, false, 0, tot_t, nullptr, nullptr, nullptr, do_tc, nullptr, 0, nullptr, nullptr);
            (void)cudaDeviceSynchronize();
            (void)cudaMemcpy(hr.data(), do_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(hg.data(), do_tc, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const double cb = cosine_similarity(hr, hg);
            fp4_min_cos = std::min(fp4_min_cos, cb);
            if (cb < 0.9995) fp4_tc_ok = false;
            (void)cudaFree(d_bs); (void)cudaFree(d_tsid);
          }
          (void)cudaFree(dq); (void)cudaFree(do_ref); (void)cudaFree(do_tc);
          (void)cudaFree(dk); (void)cudaFree(dv); (void)cudaFree(dks); (void)cudaFree(dvs);
        }
        if (!fp4_tc_ok) ++failures;
        std::printf(" [%s] Ampere TC FP4-KV FlashPrefill (D=128/256/512 single + D=256/512 batch): min_cos=%.7f\n",
                    fp4_tc_ok ? "PASS" : "FAIL", fp4_min_cos);
      }

      // (d) End-to-End GGUF Batched Prefill (`prefill_batch`) + Batched CUDA Graph + Paged KV + Fused LM-Argmax Parity!
      {
        auto g4_bp = ref::make_synthetic_gemma4_fitq(
            2, 256, 512, 128, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), /*swa_window=*/32, false);
        axd::plan::PlanOptions po_bp;
        po_bp.max_context = 256;
        po_bp.kv_fp8_or_q8 = true;
        const auto pl_bp = axd::plan::build_split_plan(g4_bp.spec, axd::plan::make_preset_card("rtx3090-24g"), po_bp);
        engine::EngineConfig cfg_s;
        cfg_s.device = device;
        cfg_s.max_context = 256;
        cfg_s.max_slots = 1;
        engine::HybridDenseEngine eng_s(g4_bp, pl_bp, cfg_s);

        engine::EngineConfig cfg_b = cfg_s;
        cfg_b.max_slots = 4;
        cfg_b.paged_kv_pool_tokens = 512;
        engine::HybridDenseEngine eng_b(g4_bp, pl_bp, cfg_b);

        const std::vector<std::vector<int32_t>> prompts = {
            {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77,
             81, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125, 3, 7, 11, 15, 19, 23},
            {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78,
             82, 86, 90, 94, 98, 102, 106, 110, 114, 118, 122, 126, 4, 8, 12, 16},
        };
        std::vector<int32_t> ref_first(2), ref_next(2);
        std::vector<std::vector<int32_t>> ref_steps(2);
        for (int s = 0; s < 2; ++s) {
          eng_s.reset_kv();
          int32_t tok = eng_s.prefill(prompts[static_cast<size_t>(s)], nullptr);
          ref_first[static_cast<size_t>(s)] = tok;
          for (int step = 0; step < 5; ++step) {
            tok = eng_s.decode_one(tok, nullptr);
            ref_steps[static_cast<size_t>(s)].push_back(tok);
          }
        }
        for (int s = 0; s < 2; ++s) (void)eng_b.prepare_slot_prefix(s, prompts[static_cast<size_t>(s)], false);
        std::array<engine::BatchPrefillSlice, 2> sls = {{
            {0, prompts[0], true},
            {1, prompts[1], true},
        }};
        std::array<int32_t, 2> got_first{};
        const int nfin = eng_b.prefill_batch(sls, got_first.data(), false);
        bool bp_ok = eng_b.supports_batched_prefill() && (nfin == 2) &&
                     (got_first[0] == ref_first[0]) && (got_first[1] == ref_first[1]);
        std::array<int32_t, 2> cur_tok = got_first;
        // Run 5 batched decode steps to exercise eager (step 0) + CUDA Graph capture (step 1) + replay (steps 2..4)!
        for (int step = 0; step < 5; ++step) {
          std::array<engine::BatchSeqWindow, 2> wins = {{
              {0, {cur_tok[0]}, {}},
              {1, {cur_tok[1]}, {}},
          }};
          std::array<int32_t, 2> am{};
          eng_b.evaluate_batch(wins, am.data(), false);
          std::array<engine::BatchSlotCommit, 2> cms = {{
              {0, {0}},
              {1, {0}},
          }};
          eng_b.commit_batch_paths(cms);
          cur_tok = am;
          if (cur_tok[0] != ref_steps[0][static_cast<size_t>(step)] ||
              cur_tok[1] != ref_steps[1][static_cast<size_t>(step)]) {
            bp_ok = false;
          }
        }
        if (!bp_ok) ++failures;
        std::printf(" [%s] GGUF Batched Prefill + Batched CUDA Graph + Paged KV + Fused LM-Argmax Parity (2 seqs x 5 steps)\n",
                    bp_ok ? "PASS" : "FAIL");
      }

      // (e) TP=2 Block-Scaled LL128-F16 / Exact LL128-F32 AllReduce + AllGather + Bulk Row-Scaled FP16 Prefill Collectives
      {
        bool tp2_ok = true;
        double min_cos_ar_f16 = 1.0, min_cos_ar_f32 = 1.0, min_cos_ag_f16 = 1.0, min_cos_bulk = 1.0;

        // 1) Co-scheduled 2-stream LL128 AllReduce & AllGather (M=2, D=2048 -> 8 CTAs/rank, 100% safe on any GPU!)
        constexpr int kM = 2;
        constexpr int kD = 2048;
        constexpr int kN = kM * kD;
        constexpr int kDLoc = 1024;

        std::mt19937 trng(20260901);
        std::normal_distribution<float> tnd(0.0f, 1.0f);
        std::vector<float> h_a(kN), h_b(kN);
        for (int i = 0; i < kN; ++i) {
          // Exercise extreme dynamic range (>16384 AND <1e-2) across 512-elem blocks to force dynamic block scaling!
          const float blk_mul = ((i / 512) % 3 == 0) ? 20000.0f : (((i / 512) % 3 == 1) ? 0.0005f : 1.0f);
          h_a[static_cast<size_t>(i)] = tnd(trng) * blk_mul;
          h_b[static_cast<size_t>(i)] = tnd(trng) * blk_mul;
        }
        std::vector<float> h_ar_ref(kN);
        for (int i = 0; i < kN; ++i) h_ar_ref[static_cast<size_t>(i)] = h_a[static_cast<size_t>(i)] + h_b[static_cast<size_t>(i)];

        std::vector<float> h_ag_ref(kN);
        for (int m = 0; m < kM; ++m) {
          for (int c = 0; c < kDLoc; ++c) {
            h_ag_ref[static_cast<size_t>(m * (2 * kDLoc) + c)] = h_a[static_cast<size_t>(m * kDLoc + c)];
            h_ag_ref[static_cast<size_t>(m * (2 * kDLoc) + kDLoc + c)] = h_b[static_cast<size_t>(m * kDLoc + c)];
          }
        }

        cudaStream_t s0 = nullptr, s1 = nullptr;
        (void)cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
        (void)cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);

        float *da = nullptr, *db = nullptr, *do0 = nullptr, *do1 = nullptr;
        uint32_t *dep0 = nullptr, *dep1 = nullptr, *dto0 = nullptr, *dto1 = nullptr;
        (void)cudaMalloc(&da, kN * sizeof(float));
        (void)cudaMalloc(&db, kN * sizeof(float));
        (void)cudaMalloc(&do0, kN * sizeof(float));
        (void)cudaMalloc(&do1, kN * sizeof(float));
        (void)cudaMalloc(&dep0, sizeof(uint32_t));
        (void)cudaMalloc(&dep1, sizeof(uint32_t));
        (void)cudaMalloc(&dto0, sizeof(uint32_t));
        (void)cudaMalloc(&dto1, sizeof(uint32_t));
        (void)cudaMemcpy(da, h_a.data(), kN * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db, h_b.data(), kN * sizeof(float), cudaMemcpyHostToDevice);

        for (bool exact_f32 : {false, true}) {
          const auto lo = kern::tp2::Ll128RingLayout::make(exact_f32);
          uint8_t* h_ring = nullptr;
          uint8_t* d_ring = nullptr;
          (void)cudaHostAlloc(&h_ring, lo.host_ring_bytes(), cudaHostAllocMapped | cudaHostAllocPortable);
          std::memset(h_ring, 0, lo.host_ring_bytes());
          (void)cudaHostGetDevicePointer(&d_ring, h_ring, 0);
          (void)cudaMemset(dep0, 0, sizeof(uint32_t));
          (void)cudaMemset(dep1, 0, sizeof(uint32_t));
          (void)cudaMemset(dto0, 0, sizeof(uint32_t));
          (void)cudaMemset(dto1, 0, sizeof(uint32_t));

          kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, s0>>>(dep0);
          kern::tp2::k_tp2_bump_epoch<<<1, 1, 0, s1>>>(dep1);
          kern::tp2::launch_tp2_ll128_allreduce(
              /*is_host_ring=*/true, exact_f32, /*add_to_dst=*/false,
              d_ring, d_ring, lo, 0, dep0, 0, da, do0, kN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
          kern::tp2::launch_tp2_ll128_allreduce(
              /*is_host_ring=*/true, exact_f32, /*add_to_dst=*/false,
              d_ring, d_ring, lo, 1, dep1, 0, db, do1, kN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
          (void)cudaStreamSynchronize(s0);
          (void)cudaStreamSynchronize(s1);

          uint32_t to0 = 1u, to1 = 1u;
          std::vector<float> ho0(kN), ho1(kN);
          (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
          const bool sym_ar = (ho0 == ho1) && (to0 == 0u) && (to1 == 0u);
          const double cos_ar = cosine_similarity(ho0, h_ar_ref);
          if (exact_f32) min_cos_ar_f32 = std::min(min_cos_ar_f32, cos_ar);
          else min_cos_ar_f16 = std::min(min_cos_ar_f16, cos_ar);
          if (!sym_ar || cos_ar < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

          // AllGather test on sync_id = 1
          kern::tp2::launch_tp2_ll128_allgather(
              /*is_host_ring=*/true, exact_f32,
              d_ring, d_ring, lo, 0, dep0, 1, da, do0, kM, kDLoc, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
          kern::tp2::launch_tp2_ll128_allgather(
              /*is_host_ring=*/true, exact_f32,
              d_ring, d_ring, lo, 1, dep1, 1, db, do1, kM, kDLoc, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
          (void)cudaStreamSynchronize(s0);
          (void)cudaStreamSynchronize(s1);
          (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
          (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
          const bool sym_ag = (ho0 == ho1) && (to0 == 0u) && (to1 == 0u);
          const double cos_ag = cosine_similarity(ho0, h_ag_ref);
          if (!exact_f32) min_cos_ag_f16 = std::min(min_cos_ag_f16, cos_ag);
          if (!sym_ag || cos_ag < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

          // 1CTA Single-Flag LL128-F16 AllReduce & AllGather (sync_id = 2, 3)
          if (!exact_f32) {
            kern::tp2::k_tp2_ll128_1cta_allreduce_f16<false><<<1, 256, 0, s0>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 0, dep0, 2, da, do0, kN, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_ll128_1cta_allreduce_f16<false><<<1, 256, 0, s1>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 1, dep1, 2, db, do1, kN, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
            const double cos_1cta_ar = cosine_similarity(ho0, h_ar_ref);
            min_cos_ar_f16 = std::min(min_cos_ar_f16, cos_1cta_ar);
            if ((ho0 != ho1) || to0 != 0u || to1 != 0u || cos_1cta_ar < 0.99999) tp2_ok = false;

            kern::tp2::k_tp2_ll128_1cta_allgather_f16<<<1, 256, 0, s0>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 0, dep0, 3, da, do0, kM, kDLoc, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_ll128_1cta_allgather_f16<<<1, 256, 0, s1>>>(
                d_ring, lo.slice_bytes, lo.flag_byte_off, 1, dep1, 3, db, do1, kM, kDLoc, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
            const double cos_1cta_ag = cosine_similarity(ho0, h_ag_ref);
            min_cos_ag_f16 = std::min(min_cos_ag_f16, cos_1cta_ag);
            if ((ho0 != ho1) || to0 != 0u || to1 != 0u || cos_1cta_ag < 0.99999) tp2_ok = false;
          }

          // Bounded-CTA Direct-Push P2P (Tier 1 grid=1, Tier 2 grid=8, AND odd tail n=1003 grid=4) via 2 local VRAM inboxes!
          {
            uint8_t* d_inb0 = nullptr;
            uint8_t* d_inb1 = nullptr;
            (void)cudaMalloc(&d_inb0, lo.p2p_inbox_bytes());
            (void)cudaMalloc(&d_inb1, lo.p2p_inbox_bytes());
            (void)cudaMemset(d_inb0, 0, lo.p2p_inbox_bytes());
            (void)cudaMemset(d_inb1, 0, lo.p2p_inbox_bytes());
            for (const int test_g : {1, 8}) {
              const int sid_ar = (test_g == 1) ? 4 : 5;
              const int sid_ag = (test_g == 1) ? 6 : 7;
              kern::tp2::launch_tp2_bounded_allreduce(
                  /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, test_g,
                  d_inb1, d_inb0, lo, 0, dep0, sid_ar, da, do0, kN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
              kern::tp2::launch_tp2_bounded_allreduce(
                  /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, test_g,
                  d_inb0, d_inb1, lo, 1, dep1, sid_ar, db, do1, kN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
              (void)cudaStreamSynchronize(s0);
              (void)cudaStreamSynchronize(s1);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
              const double c_bar = cosine_similarity(ho0, h_ar_ref);
              if (exact_f32) min_cos_ar_f32 = std::min(min_cos_ar_f32, c_bar);
              else min_cos_ar_f16 = std::min(min_cos_ar_f16, c_bar);
              if ((ho0 != ho1) || to0 != 0u || to1 != 0u || c_bar < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

              kern::tp2::launch_tp2_bounded_allgather(
                  /*is_host_ring=*/false, exact_f32, test_g,
                  d_inb1, d_inb0, lo, 0, dep0, sid_ag, da, do0, kM, kDLoc, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
              kern::tp2::launch_tp2_bounded_allgather(
                  /*is_host_ring=*/false, exact_f32, test_g,
                  d_inb0, d_inb1, lo, 1, dep1, sid_ag, db, do1, kM, kDLoc, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
              (void)cudaStreamSynchronize(s0);
              (void)cudaStreamSynchronize(s1);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho0.data(), do0, kN * sizeof(float), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(ho1.data(), do1, kN * sizeof(float), cudaMemcpyDeviceToHost);
              const double c_bag = cosine_similarity(ho0, h_ag_ref);
              if (!exact_f32) min_cos_ag_f16 = std::min(min_cos_ag_f16, c_bag);
              if ((ho0 != ho1) || to0 != 0u || to1 != 0u || c_bag < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;
            }
            // Odd non-multiple-of-8 tail (n = 1003, grid = 4)
            constexpr int kOddN = 1003;
            kern::tp2::launch_tp2_bounded_allreduce(
                /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, 4,
                d_inb1, d_inb0, lo, 0, dep0, 8, da, do0, kOddN, dto0, s0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::launch_tp2_bounded_allreduce(
                /*is_host_ring=*/false, exact_f32, /*add_to_dst=*/false, 4,
                d_inb0, d_inb1, lo, 1, dep1, 8, db, do1, kOddN, dto1, s1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            std::vector<float> ho0_odd(kOddN), ho1_odd(kOddN), ref_odd(h_ar_ref.begin(), h_ar_ref.begin() + kOddN);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho0_odd.data(), do0, kOddN * sizeof(float), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(ho1_odd.data(), do1, kOddN * sizeof(float), cudaMemcpyDeviceToHost);
            const double c_odd = cosine_similarity(ho0_odd, ref_odd);
            if ((ho0_odd != ho1_odd) || to0 != 0u || to1 != 0u || c_odd < (exact_f32 ? 0.9999999 : 0.99999)) tp2_ok = false;

            // Tier 3 P2P DMA 1-thread VRAM flag handshake + timeout fault-latch stale-RX blocking regression!
            kern::tp2::Ll128Flag *df0 = nullptr, *df1 = nullptr;
            (void)cudaMalloc(&df0, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMalloc(&df1, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMemset(df0, 0, sizeof(kern::tp2::Ll128Flag));
            (void)cudaMemset(df1, 0, sizeof(kern::tp2::Ll128Flag));
            kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 9, dto0, 2000ULL * 1000ULL * 1000ULL);
            kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s1>>>(df0, df1, dep1, 9, dto1, 2000ULL * 1000ULL * 1000ULL);
            (void)cudaStreamSynchronize(s0);
            (void)cudaStreamSynchronize(s1);
            (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void)cudaMemcpy(&to1, dto1, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            if (to0 != 0u || to1 != 0u) tp2_ok = false;

            // Timeout fault-latch: peer never signals (sid=10, 1ms watchdog) -> consumer MUST NOT read stale RX (`13.0f`)!
            if (!exact_f32) {
              constexpr int kToN = 256;
              std::vector<float> h_src_t(kToN, 2.0f), h_rx_stale(kToN, 13.0f), h_dst_init(kToN, 777.0f), h_dst_after(kToN, 0.0f);
              float *dt_src = nullptr, *dt_rx = nullptr, *dt_dst = nullptr;
              (void)cudaMalloc(&dt_src, kToN * sizeof(float));
              (void)cudaMalloc(&dt_rx, kToN * sizeof(float));
              (void)cudaMalloc(&dt_dst, kToN * sizeof(float));
              (void)cudaMemcpy(dt_src, h_src_t.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(dt_rx, h_rx_stale.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              (void)cudaMemcpy(dt_dst, h_dst_init.data(), kToN * sizeof(float), cudaMemcpyHostToDevice);
              kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 10, dto0, 1000ULL * 1000ULL);
              // Subsequent sticky wait with 15s timeout MUST return immediately without stalling,
              // and consumer kernels MUST skip stale RX data!
              kern::tp2::k_tp2_p2p_dma_sig_wait<<<1, 1, 0, s0>>>(df1, df0, dep0, 11, dto0, 15ULL * 1000ULL * 1000ULL * 1000ULL);
              kern::tp2::k_tp2_add_f32<<<1, 256, 0, s0>>>(dt_src, dt_rx, kToN, dt_dst, dto0);
              kern::tp2::k_tp2_unpack_allgather_f32<<<1, 256, 0, s0>>>(dt_src, dt_rx, 1, kToN / 2, dt_dst, dto0);
              (void)cudaStreamSynchronize(s0);
              (void)cudaMemcpy(&to0, dto0, sizeof(uint32_t), cudaMemcpyDeviceToHost);
              (void)cudaMemcpy(h_dst_after.data(), dt_dst, kToN * sizeof(float), cudaMemcpyDeviceToHost);
              if (to0 == 0u || h_dst_after != h_dst_init) tp2_ok = false;
              (void)cudaMemset(dto0, 0, sizeof(uint32_t));
              (void)cudaFree(dt_src); (void)cudaFree(dt_rx); (void)cudaFree(dt_dst);
            }
            (void)cudaFree(df0);
            (void)cudaFree(df1);
            (void)cudaFree(d_inb0);
            (void)cudaFree(d_inb1);
          }

          (void)cudaFreeHost(h_ring);
        }

        // 2) Vectorized Row-Scaled FP16 + Block-128 INT8 Host-DMA Pack / Symmetric Add (M=64, D=6656!)
        double min_cos_i8 = 1.0;
        {
          constexpr int bR = 64, bD = 6656, bN = bR * bD;
          std::vector<float> ba(bN), bb(bN), bref(bN);
          for (int r = 0; r < bR; ++r) {
            const float rmul = (r % 3 == 0) ? 10000.0f : ((r % 3 == 1) ? 0.0005f : 1.0f);
            for (int c = 0; c < bD; ++c) {
              const size_t idx = static_cast<size_t>(r) * bD + c;
              ba[idx] = tnd(trng) * rmul;
              bb[idx] = tnd(trng) * rmul;
              bref[idx] = ba[idx] + bb[idx];
            }
          }
          float *dba = nullptr, *dbb = nullptr, *dbout = nullptr, *dsc0 = nullptr, *dsc1 = nullptr;
          __half *dh0 = nullptr, *dh1 = nullptr;
          int8_t *di0 = nullptr, *di1 = nullptr;
          float *dis0 = nullptr, *dis1 = nullptr;
          constexpr int bBlks = bN >> 7;
          (void)cudaMalloc(&dba, bN * sizeof(float));
          (void)cudaMalloc(&dbb, bN * sizeof(float));
          (void)cudaMalloc(&dbout, bN * sizeof(float));
          (void)cudaMalloc(&dsc0, bR * sizeof(float));
          (void)cudaMalloc(&dsc1, bR * sizeof(float));
          (void)cudaMalloc(&dh0, bN * sizeof(__half));
          (void)cudaMalloc(&dh1, bN * sizeof(__half));
          (void)cudaMalloc(&di0, bN * sizeof(int8_t));
          (void)cudaMalloc(&di1, bN * sizeof(int8_t));
          (void)cudaMalloc(&dis0, bBlks * sizeof(float));
          (void)cudaMalloc(&dis1, bBlks * sizeof(float));
          (void)cudaMemcpy(dba, ba.data(), bN * sizeof(float), cudaMemcpyHostToDevice);
          (void)cudaMemcpy(dbb, bb.data(), bN * sizeof(float), cudaMemcpyHostToDevice);
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<bR, 256>>>(dba, bR, bD, dh0, dsc0);
          kern::tp2::k_tp2_pack_row_scaled_f16_vec<<<bR, 256>>>(dbb, bR, bD, dh1, dsc1);
          kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<((bN >> 3) + 255) / 256, 256>>>(dh0, dsc0, dh1, dsc1, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          std::vector<float> bgot(bN), bgot_swap(bN);
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          min_cos_bulk = cosine_similarity(bgot, bref);
          kern::tp2::k_tp2_add_row_scaled_f16_vec<false><<<((bN >> 3) + 255) / 256, 256>>>(dh1, dsc1, dh0, dsc0, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (min_cos_bulk < 0.99999 || std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          // Also verify scalar row-scaled F16 swapped-operand bit equality
          kern::tp2::k_tp2_add_row_scaled_f16_sym<<<(bN + 255) / 256, 256>>>(dh0, dsc0, dh1, dsc1, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          kern::tp2::k_tp2_add_row_scaled_f16_sym<<<(bN + 255) / 256, 256>>>(dh1, dsc1, dh0, dsc0, bR, bD, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          // Block-128 INT8 swapped-operand bit equality (0 mismatches across Rank 0 vs Rank 1!)
          kern::tp2::k_tp2_pack_blk128_i8<<<(bBlks + 7) / 8, 256>>>(dba, bN, di0, dis0);
          kern::tp2::k_tp2_pack_blk128_i8<<<(bBlks + 7) / 8, 256>>>(dbb, bN, di1, dis1);
          kern::tp2::k_tp2_add_blk128_i8_sym<false><<<((bN >> 2) + 255) / 256, 256>>>(di0, dis0, di1, dis1, bN, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          min_cos_i8 = cosine_similarity(bgot, bref);
          kern::tp2::k_tp2_add_blk128_i8_sym<false><<<((bN >> 2) + 255) / 256, 256>>>(di1, dis1, di0, dis0, bN, dbout);
          (void)cudaDeviceSynchronize();
          (void)cudaMemcpy(bgot_swap.data(), dbout, bN * sizeof(float), cudaMemcpyDeviceToHost);
          if (min_cos_i8 < 0.9995 || std::memcmp(bgot.data(), bgot_swap.data(), bN * sizeof(float)) != 0) tp2_ok = false;

          (void)cudaFree(dba); (void)cudaFree(dbb); (void)cudaFree(dbout);
          (void)cudaFree(dsc0); (void)cudaFree(dsc1); (void)cudaFree(dh0); (void)cudaFree(dh1);
          (void)cudaFree(di0); (void)cudaFree(di1); (void)cudaFree(dis0); (void)cudaFree(dis1);
        }

        (void)cudaFree(da); (void)cudaFree(db); (void)cudaFree(do0); (void)cudaFree(do1);
        (void)cudaFree(dep0); (void)cudaFree(dep1); (void)cudaFree(dto0); (void)cudaFree(dto1);
        (void)cudaStreamDestroy(s0); (void)cudaStreamDestroy(s1);

        if (!tp2_ok) ++failures;
        std::printf(" [%s] TP=2 LL128-F16/F32 + 1CTA-LL128 + Vec-F16 & Blk128-I8 Host-DMA (ar16=%.7f, ar32=%.7f, ag16=%.7f, f16=%.7f, i8=%.7f)\n",
                    tp2_ok ? "PASS" : "FAIL", min_cos_ar_f16, min_cos_ar_f32, min_cos_ag_f16, min_cos_bulk, min_cos_i8);
      }
    }
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

}  // namespace axd::cli
