#pragma once
// SM70 Q4_K MMQ. Decode each weight in registers with the same FP32
// multiply/subtract and FP16 rounding as the strip-unpack cuBLAS path.
// HMMA.884 accumulates FP32 directly across K, without writing weights to HBM.
// Activations use [token/8][k/8][token%8][8] scratch and per-row power-of-two
// scaling to protect extreme input ranges. No allocation during graph capture.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace axd::kern::gpu::ggml_gpu::q4k_mmq {

inline constexpr int kQ4kSuperBlockElems = 256;
inline constexpr int kQ4kSuperBlockBytes = 144;
inline constexpr int kQ4kSubBlockElems = 32;
inline constexpr int kTileToks = 64;
inline constexpr int kPrepThreads = 256;
inline constexpr int kSwizzleGroupM = 4;
inline constexpr float kMinNormalF16 = 6.103515625e-05f;  // 2^-14

__host__ __device__ __forceinline__ constexpr int round_up_8(int n) {
  return (n + 7) & ~7;
}

// B-fragment `uint4` index (`8` `__half` values = `16` bytes) for token `t` (`0..m8-1`) and 8-col chunk `k8` (`0..K/8-1`).
// Consecutive tokens `t = 8*nb + (0..7)` occupy 8 consecutive `uint4`s (one 128B cache line), and consecutive `k8`
// chunks of an 8-token block are contiguous (`[t >> 3][k8][t & 7]`).
__host__ __device__ __forceinline__ size_t xh_u4_offset(int t, int k8, int K) {
  return static_cast<size_t>(t >> 3) * static_cast<size_t>(K) +
         static_cast<size_t>(k8) * 8u +
         static_cast<size_t>(t & 7);
}

// Scratch layout for `m_chunk` tokens (padded to `m8 = round_up_8(m_chunk)`):
//   [0 .. xh_bytes)                 : `__half` B-fragment buffer (`m8 * K * 2` bytes, 256B aligned)
//   [xs_off .. total_bytes)         : `float` per-token inverse scales (`m8 * 4` bytes, 256B aligned)
__host__ __device__ inline size_t scratch_layout(int m_chunk, int K,
                                                 size_t& xs_off_bytes) {
  const size_t m8 = static_cast<size_t>(round_up_8(m_chunk));
  const size_t xh_b = ((m8 * static_cast<size_t>(K) * sizeof(__half)) + 255u) & ~size_t(255u);
  const size_t xs_b = ((m8 * sizeof(float)) + 255u) & ~size_t(255u);
  xs_off_bytes = xh_b;
  return xh_b + xs_b;
}

inline int max_tokens_for_scratch(size_t scratch_bytes, int K) {
  if (K <= 0 || (K & 255) != 0) return 0;
  size_t xs_off = 0;
  const size_t min_64 = scratch_layout(kTileToks, K, xs_off);
  if (scratch_bytes < min_64) return 0;
  // Per-token asymptotic footprint is `K * (2 + 4/32) + 4 = 2.125 * K + 4` bytes; binary-search exact 64-token multiple.
  int lo = 1;
  int hi = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * 2u)) / kTileToks + 2;
  hi = std::min(hi, 1024);  // cap at 65,536 tokens per chunk
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (scratch_layout(mid * kTileToks, K, xs_off) <= scratch_bytes) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo * kTileToks;
}

__device__ __forceinline__ float warp_max_abs_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

// Grid: `m8 = round_up_8(m_chunk)` blocks, `kPrepThreads = 256` threads (`8` warps).
// Rows `t >= m_chunk` zero-fill their slots in the tail 8-token B-fragment block so no uninitialized memory is read.
template <int = 0>
__global__ void __launch_bounds__(kPrepThreads) k_q4k_mmq_prep_x(
    const float* __restrict__ d_x, int ldx, int K, int m_chunk,
    __half* __restrict__ d_xh, float* __restrict__ d_xs) {
  __shared__ float s_wmax[kPrepThreads >> 5];
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kNumWarps = kPrepThreads >> 5;
  const int G = K >> 5;

  if (t >= m_chunk) {
    if (tid == 0) d_xs[t] = 0.0f;

    uint4* xh_u4 = reinterpret_cast<uint4*>(d_xh);
    const int n_k8 = K >> 3;
    for (int k8 = tid; k8 < n_k8; k8 += kPrepThreads) {
      xh_u4[xh_u4_offset(t, k8, K)] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const float* xr = d_x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u);

  float mx = 0.0f;
  if (vec4_ok) {
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    const int k4_n = K >> 2;
    for (int i = tid; i < k4_n; i += kPrepThreads) {
      const float4 v = __ldg(xr4 + i);
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (int i = tid; i < K; i += kPrepThreads) {
      mx = fmaxf(mx, fabsf(__ldg(xr + i)));
    }
  }
  mx = warp_max_abs_f32(mx);
  if (lane == 0) s_wmax[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float bmax = (lane < kNumWarps) ? s_wmax[lane] : 0.0f;
    bmax = warp_max_abs_f32(bmax);
    if (lane == 0) s_wmax[0] = bmax;
  }
  __syncthreads();
  mx = s_wmax[0];

  int e = 0;
  // Match the cuBLAS input cast on ordinary rows, including subnormals.
  // Rescue very small rows and those that would overflow FP16.
  if (mx > 0.0f && isfinite(mx) && (mx < kMinNormalF16 || mx > 65504.0f)) {
    e = min(100, max(-114, 14 - ilogbf(mx)));
  }
  const float sc = ldexpf(1.0f, e);
  if (tid == 0) d_xs[t] = ldexpf(1.0f, -e);

  const size_t base_half = xh_u4_offset(t, 0, K) * 8u + static_cast<size_t>(lane & 7);
  for (int g = warp; g < G; g += kNumWarps) {
    const float v = __fmul_rn(__ldg(xr + (g << 5) + lane), sc);
    const __half h = __float2half_rn(v);
    d_xh[base_half + static_cast<size_t>((g << 2) + (lane >> 3)) * 64u] = h;
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ float q4k_f16_to_f32(uint32_t bits16) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits16)));
}

// Branch-free extraction of 6-bit scale `sc` and 6-bit min `mn` for 32-element sub-block `g` (`0..7`)
// from the 12 packed scale bytes (`w1, w2, w3`). Matches `deq32<T_Q4_K>` bit-for-bit.
__device__ __forceinline__ void q4k_sub_scale_min(int g, uint32_t w1, uint32_t w2, uint32_t w3,
                                                  uint32_t& sc, uint32_t& mn) {
  const uint32_t sel = 0x4440u | static_cast<uint32_t>(g & 3);
  const uint32_t b0 = __byte_perm(w1, 0u, sel);
  const uint32_t b1 = __byte_perm(w2, 0u, sel);
  const uint32_t b2 = __byte_perm(w3, 0u, sel);
  const bool hi = (g >= 4);
  sc = hi ? ((b2 & 0xfu) | ((b0 >> 6) << 4)) : (b0 & 63u);
  mn = hi ? ((b2 >> 4) | ((b1 >> 6) << 4)) : (b1 & 63u);
}

// Pack two dequantized weights from adjacent bytes into an HMMA operand.
__device__ __forceinline__ uint32_t q4k_weight_pair(uint32_t q, float scale, float minimum) {
  const float x = __fsub_rn(__fmul_rn(scale, static_cast<float>(q & 15u)), minimum);
  const float y = __fsub_rn(__fmul_rn(scale, static_cast<float>((q >> 8) & 15u)), minimum);
  const __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void volta_mma_m8n8k4(float (&d)[8],
                                                 uint32_t a0, uint32_t a1,
                                                 uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

template <int WARPS_M>
struct alignas(16) Q4kMmqSmem {
  union {
    struct {
      alignas(16) uint4 xsm[8][16][8];     // 16,384 B: 64 tokens x 128 cols in m8n8k4 B-fragment order

      uint32_t sw[WARPS_M][32][37];        // 18,944 B (WARPS_M=4) or 9,472 B (WARPS_M=2), odd stride 37
    } kloop;
    float sm_out[2 * WARPS_M][32][33];     // 33,792 B (WARPS_M=4) or 16,896 B (WARPS_M=2), odd stride 33
  };
  float s_scale[64];                       //    256 B: token inverse scales (live across epilogue)
};

static_assert(sizeof(Q4kMmqSmem<4>) <= 49152, "WARPS_M=4 static SMEM must fit <= 48 KiB default limit");
static_assert(sizeof(Q4kMmqSmem<2>) <= 49152, "WARPS_M=2 static SMEM must fit <= 48 KiB default limit");

template <int WARPS_M, int MIN_BLOCKS, typename OutSegT>
__global__ void __launch_bounds__(64 * WARPS_M, MIN_BLOCKS) k_q4k_mmq_gemm_sm70(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K,
    const __half* __restrict__ d_xh, const float* __restrict__ d_xs,
    int m_chunk, int m_offset, OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int kThreads = 64 * WARPS_M;
  constexpr int kTileRows = 32 * WARPS_M;

  __shared__ Q4kMmqSmem<WARPS_M> sm;

  // Group-4 L2 CTA swizzling so concurrent CTAs on V100's 80 SMs share 4 weight tiles (`<= 1.9 MiB` in 6 MiB L2)
  // across all token tiles before advancing to the next weight tile group.
  const int gm = static_cast<int>(gridDim.x);
  const int gn = static_cast<int>(gridDim.y);
  const int pid = static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * gm;
  const int group_ctas = kSwizzleGroupM * gn;
  const int group_id = pid / group_ctas;
  const int first_m = group_id * kSwizzleGroupM;
  const int group_m = min(kSwizzleGroupM, gm - first_m);
  const int in_group = pid - first_m * gn;
  const int tile_m = first_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int t0 = tile_n * kTileToks;
  const int ntok = min(kTileToks, m_chunk - t0);
  if (ntok <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp >> 1;  // 0 .. WARPS_M - 1
  const int warp_n = warp & 1;   // 0 (tokens 0..31) or 1 (tokens 32..63)
  const int tid_m = warp_n * 32 + lane;  // 0 .. 63 cooperative loader index per `warp_m`

  if (tid < kTileToks) {
    sm.s_scale[tid] = (tid < ntok) ? __ldg(d_xs + t0 + tid) : 0.0f;
  }

  const int wr0 = tile_m * kTileRows + warp_m * 32;
  const int q = (lane >> 2) & 3;
  const int j = (lane & 3) + 4 * (lane >> 4);
  const int my = 8 * q + j;
  const int rowA = wr0 + my;
  const bool rv = (rowA < N);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.0f;
  }

  const int n_sb = K >> 8;

  const int m8_blocks = round_up_8(m_chunk) >> 3;
  const int t_blk0 = t0 >> 3;
  const uint4* xh_u4 = reinterpret_cast<const uint4*>(d_xh);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(d_w) | rb) & 15u) == 0u;
  const uint8_t* w_group_base = d_w + static_cast<size_t>(wr0 < N ? wr0 : 0) * rb;

  for (int sb = 0; sb < n_sb; ++sb) {
    // 1. Stage 32 rows x 144B Q4_K superblock per `warp_m` into `sm.kloop.sw[warp_m]`.
    if (w_aligned16) {
      const int sub_r = tid_m >> 3;   // 0..7
      const int u4_idx = tid_m & 7;   // 0..7 (first 128B of row)
#pragma unroll
      for (int r0 = 0; r0 < 32; r0 += 8) {
        const int r = r0 + sub_r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (wr0 + r < N) {
          const uint8_t* p = w_group_base + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * 144u;
          v = __ldg(reinterpret_cast<const uint4*>(p) + u4_idx);
        }
        uint32_t* dst = &sm.kloop.sw[warp_m][r][4 * u4_idx];
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
      }
      if (tid_m < 32) {
        const int r = tid_m;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (wr0 + r < N) {
          const uint8_t* p = w_group_base + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * 144u;
          v = __ldg(reinterpret_cast<const uint4*>(p) + 8);
        }
        uint32_t* dst = &sm.kloop.sw[warp_m][r][32];
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
      }
    } else {
      for (int r = 0; r < 32; ++r) {
        if (wr0 + r < N) {
          const uint8_t* p = w_group_base + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * 144u;
          const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3u);
          const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - mis);
          const uint32_t sh = mis * 8u;
          if (warp_n == 0) {
            const uint32_t lo = __ldg(p4 + lane);
            const uint32_t hi = (mis != 0u) ? __ldg(p4 + lane + 1) : 0u;
            sm.kloop.sw[warp_m][r][lane] = (mis != 0u) ? __funnelshift_r(lo, hi, sh) : lo;
          } else if (lane < 4) {
            const int w = 32 + lane;
            const uint32_t lo = __ldg(p4 + w);
            uint32_t hi = 0u;
            if (mis != 0u) {
              if (w < 35) {
                hi = __ldg(p4 + w + 1);
              } else {
                const uint8_t* tail_b = reinterpret_cast<const uint8_t*>(p4 + 36);
                for (uint32_t bi = 0; bi < mis; ++bi) {
                  hi |= static_cast<uint32_t>(__ldg(tail_b + bi)) << (8u * bi);
                }
              }
            }
            sm.kloop.sw[warp_m][r][w] = (mis != 0u) ? __funnelshift_r(lo, hi, sh) : lo;
          }
        } else {
          if (warp_n == 0) sm.kloop.sw[warp_m][r][lane] = 0u;
          else if (lane < 4) sm.kloop.sw[warp_m][r][32 + lane] = 0u;
        }
      }
    }

    // 2. Process the two 128-col halves (`half_sb = 0, 1`) of superblock `sb`.
#pragma unroll 1
    for (int half_sb = 0; half_sb < 2; ++half_sb) {
      uint4* xsm_flat = &sm.kloop.xsm[0][0][0];
      const int k8_base = sb * 32 + half_sb * 16;
      for (int idx = tid; idx < 1024; idx += kThreads) {
        const int nb_g = idx >> 7;
        const int rem = idx & 127;
        const int t_blk = t_blk0 + nb_g;
        xsm_flat[idx] = (t_blk < m8_blocks)
                            ? __ldg(xh_u4 + static_cast<size_t>(t_blk) * static_cast<size_t>(K) +
                                    static_cast<size_t>(k8_base) * 8u + static_cast<size_t>(rem))
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      const uint32_t* w_my = &sm.kloop.sw[warp_m][my][0];
      const uint32_t w0 = w_my[0];
      const uint32_t w1 = w_my[1];
      const uint32_t w2 = w_my[2];
      const uint32_t w3 = w_my[3];
      const float d_f = rv ? q4k_f16_to_f32(w0 & 0xffffu) : 0.0f;
      const float mn_f = rv ? q4k_f16_to_f32(w0 >> 16) : 0.0f;

#pragma unroll
      for (int cp = 0; cp < 2; ++cp) {
        const int c_pair = 2 * half_sb + cp;  // 0..3
        const uint32_t* q_ptr = w_my + 4 + 8 * c_pair;

#pragma unroll
        for (int sub_half = 0; sub_half < 2; ++sub_half) {
          const int g_sub = 2 * c_pair + sub_half;  // 0..7
          uint32_t sc_u = 0u, mn_u = 0u;
          q4k_sub_scale_min(g_sub, w1, w2, w3, sc_u, mn_u);
          const float s0 = __fmul_rn(d_f, static_cast<float>(sc_u));
          const float mm = __fmul_rn(mn_f, static_cast<float>(mn_u));

          const int k8_sub = 4 * (2 * cp + sub_half);  // 0, 4, 8, 12 within `xsm`
          const int shift = sub_half * 4;

#pragma unroll
          for (int np = 0; np < 2; ++np) {
            if (warp_n * 32 + 16 * np >= ntok) break;
            const int nb0 = 2 * np;
            const int nb1 = 2 * np + 1;

#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
              const uint32_t qw0 = (q_ptr[2 * c4] >> shift) & 0x0f0f0f0fu;
              const uint32_t qw1 = (q_ptr[2 * c4 + 1] >> shift) & 0x0f0f0f0fu;
              const uint32_t a0 = q4k_weight_pair(qw0, s0, mm);
              const uint32_t a1 = q4k_weight_pair(qw0 >> 16, s0, mm);
              const uint32_t a2 = q4k_weight_pair(qw1, s0, mm);
              const uint32_t a3 = q4k_weight_pair(qw1 >> 16, s0, mm);

              const uint4 b0 = sm.kloop.xsm[warp_n * 4 + nb0][k8_sub + c4][j];
              const uint4 b1 = sm.kloop.xsm[warp_n * 4 + nb1][k8_sub + c4][j];
              volta_mma_m8n8k4(acc[nb0], a0, a1, b0.x, b0.y);
              volta_mma_m8n8k4(acc[nb1], a0, a1, b1.x, b1.y);
              volta_mma_m8n8k4(acc[nb0], a2, a3, b0.z, b0.w);
              volta_mma_m8n8k4(acc[nb1], a2, a3, b1.z, b1.w);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // 3. SMEM-transposed 128B-coalesced epilogue (`[32 tokens x 32 contiguous rows]` per warp).
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int s32 = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int r32 = 8 * q + ((i & 2) ? rDb : rDa);
      sm.sm_out[warp][s32][r32] = __fmul_rn(acc[nb][i], sm.s_scale[warp_n * 32 + s32]);
    }
  }
  __syncwarp();

  const int g_row = wr0 + lane;
  const bool row_valid = (g_row < N);
  const float out_sc = row_valid ? out_segs.scale_at(g_row) : 1.0f;
  const int warp_tok0 = warp_n * 32;
  for (int s32 = 0; s32 < 32; ++s32) {
    const int tok_in_tile = warp_tok0 + s32;
    if (tok_in_tile >= ntok) break;
    if (row_valid) {
      const float val = __fmul_rn(sm.sm_out[warp][s32][lane], out_sc);
      float* dst = out_segs.ptr(m_offset + t0 + tok_in_tile, g_row);
      *dst = accumulate ? __fadd_rn(*dst, val) : val;
    }
  }
#else
  (void)d_w;
  (void)rb;
  (void)N;
  (void)K;
  (void)d_xh;
  (void)d_xs;

  (void)m_chunk;
  (void)m_offset;
  (void)out_segs;
  (void)accumulate;
#endif
}

template <typename OutSegT>
inline bool compiled_sm70_binary() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, k_q4k_mmq_gemm_sm70<4, 2, OutSegT>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = (fa.binaryVersion == 70);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <int WARPS_M, int MIN_BLOCKS, typename OutSegT>
inline void maybe_set_max_smem_carveout(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  static std::atomic<uint64_t> s_mask{0};
  const uint64_t bit = uint64_t{1} << dev;
  if ((s_mask.load(std::memory_order_acquire) & bit) != 0u) return;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
  if (cudaFuncSetAttribute(k_q4k_mmq_gemm_sm70<WARPS_M, MIN_BLOCKS, OutSegT>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess) {
    s_mask.fetch_or(bit, std::memory_order_release);
  } else {
    (void)cudaGetLastError();
  }
}

inline bool ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) {
  if (!a || !b || ab == 0 || bb == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  return (a0 < b0 + bb) && (b0 < a0 + ab);
}

template <typename OutSegT>
inline bool scratch_is_disjoint(const void* scratch, size_t scratch_bytes,
                                const float* d_x, int ldx, int M, int K,
                                const OutSegT& out_segs) {
  if (!scratch || scratch_bytes == 0) return false;
  if ((reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) return false;
  const size_t x_bytes = (M > 1)
                             ? (static_cast<size_t>(M - 1) * static_cast<size_t>(ldx) + static_cast<size_t>(K)) *
                                   sizeof(float)
                             : static_cast<size_t>(K) * sizeof(float);
  if (ranges_overlap(scratch, scratch_bytes, d_x, x_bytes)) return false;
  for (int s = 0; s < out_segs.nseg; ++s) {
    if (!out_segs.y[s]) continue;
    const int seg_start = (s == 0) ? 0 : out_segs.end_row[s - 1];
    const int seg_rows = out_segs.end_row[s] - seg_start;
    if (seg_rows <= 0) continue;
    const size_t y_bytes =
        (M > 1)
            ? (static_cast<size_t>(M - 1) * static_cast<size_t>(out_segs.ldy[s]) + static_cast<size_t>(seg_rows)) *
                  sizeof(float)
            : static_cast<size_t>(seg_rows) * sizeof(float);
    if (ranges_overlap(scratch, scratch_bytes, out_segs.y[s], y_bytes)) return false;
  }
  return true;
}

inline bool supported(const uint8_t* d_w, size_t rb, int N, int K,
                      const float* d_x, int ldx, int M) {
  if (!d_w || !d_x || N <= 0 || M <= 0 || K <= 0 || (K & 255) != 0) return false;
  if (ldx < K) return false;
  if ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u) return false;
  const size_t min_rb = static_cast<size_t>(K >> 8) * static_cast<size_t>(kQ4kSuperBlockBytes);
  if (rb < min_rb) return false;
  return true;
}

template <typename OutSegT>
inline bool launch(cudaStream_t stream,
                   const uint8_t* d_w, size_t rb, int N, int K,
                   const float* d_x, int ldx, int M,
                   const OutSegT& out_segs, bool accumulate,
                   void* scratch, size_t scratch_bytes) {
  if (!supported(d_w, rb, N, K, d_x, ldx, M)) return false;
  if (!compiled_sm70_binary<OutSegT>()) return false;
  if (!scratch_is_disjoint(scratch, scratch_bytes, d_x, ldx, M, K, out_segs)) return false;

  const int max_m = max_tokens_for_scratch(scratch_bytes, K);
  if (max_m < kTileToks) return false;

  uint8_t* sc_base = static_cast<uint8_t*>(scratch);
  for (int m0 = 0; m0 < M; m0 += max_m) {
    const int mc = std::min(max_m, M - m0);
    size_t xs_off = 0;
    (void)scratch_layout(mc, K, xs_off);
    __half* d_xh = reinterpret_cast<__half*>(sc_base);

    float* d_xs = reinterpret_cast<float*>(sc_base + xs_off);

    const float* x_sub = d_x + static_cast<size_t>(m0) * static_cast<size_t>(ldx);
    const int m8 = round_up_8(mc);
    k_q4k_mmq_prep_x<><<<static_cast<unsigned>(m8), kPrepThreads, 0, stream>>>(
        x_sub, ldx, K, mc, d_xh, d_xs);

    const int gn = (mc + kTileToks - 1) / kTileToks;
    const int gm128 = (N + 127) / 128;
    // Choose BM=64 (`WARPS_M=2`, 2x more CTAs) when BM=128 would under-fill V100's 80 SMs; otherwise BM=128 (`WARPS_M=4`).
    if (gm128 * gn < 80 && N > 64) {
      maybe_set_max_smem_carveout<2, 3, OutSegT>(stream);
      const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(gn));
      k_q4k_mmq_gemm_sm70<2, 3, OutSegT><<<grid, 128, 0, stream>>>(
          d_w, rb, N, K, d_xh, d_xs, mc, m0, out_segs, accumulate);
    } else {
      maybe_set_max_smem_carveout<4, 2, OutSegT>(stream);
      const dim3 grid(static_cast<unsigned>(gm128), static_cast<unsigned>(gn));
      k_q4k_mmq_gemm_sm70<4, 2, OutSegT><<<grid, 256, 0, stream>>>(
          d_w, rb, N, K, d_xh, d_xs, mc, m0, out_segs, accumulate);
    }
  }
  return true;
}

}  // namespace axd::kern::gpu::ggml_gpu::q4k_mmq
