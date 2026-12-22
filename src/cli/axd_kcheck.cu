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
#include "kern/gpu_tp2_nvlink.cuh"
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
        static_cast<uint32_t>(vx::GgmlType::F16),    static_cast<uint32_t>(vx::GgmlType::BF16),
        static_cast<uint32_t>(vx::GgmlType::Q4_0),   static_cast<uint32_t>(vx::GgmlType::Q4_1),
        static_cast<uint32_t>(vx::GgmlType::Q5_0),   static_cast<uint32_t>(vx::GgmlType::Q5_1),
        static_cast<uint32_t>(vx::GgmlType::Q8_0),   static_cast<uint32_t>(vx::GgmlType::Q2_K),
        static_cast<uint32_t>(vx::GgmlType::Q3_K),   static_cast<uint32_t>(vx::GgmlType::Q4_K),
        static_cast<uint32_t>(vx::GgmlType::Q5_K),   static_cast<uint32_t>(vx::GgmlType::Q6_K),
        static_cast<uint32_t>(vx::GgmlType::IQ4_NL), static_cast<uint32_t>(vx::GgmlType::IQ4_XS),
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
      if (tp == static_cast<uint32_t>(vx::GgmlType::F16)) {
        for (int i = 0; i < N_u * K_u; ++i) set_f16_le(hw.data() + static_cast<size_t>(i) * 2, nd(urng));
      } else if (tp == static_cast<uint32_t>(vx::GgmlType::BF16)) {
        for (int i = 0; i < N_u * K_u; ++i) {
          const uint16_t b = vx::quant::fp32_to_bf16(nd(urng));
          hw[static_cast<size_t>(i) * 2 + 0] = static_cast<uint8_t>(b & 0xFFu);
          hw[static_cast<size_t>(i) * 2 + 1] = static_cast<uint8_t>(b >> 8);
        }
      } else {
        // Fill payload bytes randomly, then overwrite FP16 header scales with clean finite values!
        for (uint8_t& b : hw) b = static_cast<uint8_t>(u8d(urng));
        const auto ti = vx::ggml_type_info(tp);
        const int nb = K_u / static_cast<int>(ti->block_elems);
        for (int r = 0; r < N_u; ++r) {
          for (int b = 0; b < nb; ++b) {
            uint8_t* blk = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * ti->block_bytes;
            const float sc_d = 0.01f + 0.02f * std::fabs(nd(urng));
            const float sc_m = 0.01f * nd(urng);
            switch (static_cast<vx::GgmlType>(tp)) {
              case vx::GgmlType::Q4_0:
              case vx::GgmlType::Q5_0:
              case vx::GgmlType::Q8_0:
              case vx::GgmlType::IQ4_NL:
              case vx::GgmlType::IQ4_XS:
                set_f16_le(blk, sc_d * 0.25f);
                break;
              case vx::GgmlType::Q4_1:
              case vx::GgmlType::Q5_1:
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
      const bool ok_tp = (max_gemv_err < 5e-4f) && (cos_gemv > 0.999999) && (cos_pf > 0.99998);
      if (ok_tp) ++u_pass;
      else {
        ++failures;
        std::printf(" [FAIL] Universal %-7s GEMV err=%.2e cos=%.7f | cuBLAS-FP16-Prefill cos=%.7f\n",
                    std::string(vx::ggml_type_name(tp)).c_str(), max_gemv_err, cos_gemv, cos_pf);
      }
    }
    (void)cudaFree(dx_u); (void)cudaFree(dy_gemv); (void)cudaFree(dy_pf); (void)cudaFree(d_sc_u);
    std::printf(" [%s] Universal GGML Formats (14 types incl. Q2_K..Q6_K, Q4_1..Q5_1, IQ4_NL/XS | GEMV M=5 + cuBLAS FP16 Prefill M=32, N=131): %d/%d passed\n",
                (u_pass == u_total) ? "PASS" : "FAIL", u_pass, u_total);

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

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

// Wave 3B: Force real CUDA 12.9 SASS compilation of all new/modified kernels for ptxas zero-spill auditing.
[[maybe_unused]] void axd_hyper_w3_link_verify_kernels(cudaStream_t stream) {
  if (stream != reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1))) return;
  axd::multi::ExecTopologyDesc topo{};
  topo.world = 4;
  topo.sm_count = 82;
  topo.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
  axd::kern::tp2::TpPeerPtrs4 peers{};
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, false, 3, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_direct_push_ll16_epilogue(stream, true, 4, nullptr, 1, 128, 1, peers, 0, nullptr, 0);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, true, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  // Non-128-aligned NVLink fallback (exercises k_tp_ll16_elem_allreduce for world in {2,3,4})
  for (int w = 2; w <= 4; ++w) {
    topo.world = w;
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, false, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
    axd::kern::tp2::launch_tp_collective_fused(
        stream, topo, true, false, nullptr, nullptr, 1, 192, peers, 0, nullptr, 0,
        nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, false, nullptr, 1e-6f, false,
        nullptr, nullptr, nullptr, nullptr, false);
  }
  topo.world = 4;
  topo.link_kind = axd::multi::CommLinkKind::PcieP2P;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, false, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  topo.link_kind = axd::multi::CommLinkKind::HostMailbox;
  axd::kern::tp2::launch_tp_collective_fused(
      stream, topo, true, false, nullptr, nullptr, 1, 128, peers, 0, nullptr, 0,
      nullptr, nullptr, 0, nullptr, nullptr, 1e-6f, nullptr, true, nullptr, 1e-6f, false,
      nullptr, nullptr, nullptr, nullptr, false);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 2, 0, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 3, 1, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::tp2::launch_tp_push_and_merge_topk64_lse(
      stream, 4, 2, 1, 0, nullptr, nullptr, nullptr, static_cast<const double*>(nullptr), peers, 0, nullptr, 0,
      0.95f, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  axd::kern::gpu::launch_fitq_direct_push_ll16_epilogue(stream, true, 2, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::gpu::launch_fitq_direct_push_ll16_epilogue(stream, false, 4, nullptr, 1, 128, 1, nullptr, nullptr, nullptr, nullptr, 0);
  axd::kern::gpu::launch_logit_softcap_and_topk64_lse(
      stream, nullptr, 1, 1024, 0.0f, 1.0f, false,
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr),
      nullptr, nullptr, nullptr, static_cast<double*>(nullptr), nullptr, nullptr);
  axd::kern::gpu::launch_flash_paged_splitk_d128(
      stream, 82, nullptr, nullptr, nullptr, 4, 1024, 8, 2, 0.088f, 0.0f,
      false, 0, 0, nullptr, nullptr, 16, 0, 2, nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr);
  axd::kern::gpu::launch_dcp_merge_lse_shards(stream, nullptr, nullptr, 3, 1, 8, 128, nullptr);
}

}  // namespace axd::cli
