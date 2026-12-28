#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "kern/dense_gemv_dec.cuh"
#include "kern/dense_tc2_mma.cuh"

namespace axd::kern::gpu::ggml_gpu::q4k_tc {

using vx::kern::dense::Tc2A8;
using vx::kern::dense::Tc2Acc;
using vx::kern::dense::tc2_mma2_acc;
using vx::kern::dense::tc2_mma_unpack;
using vx::kern::dense::tc2_mma_zero;
using vx::kern::dense::tc2_prep_a8;
using vx::kern::dense::tc2x::Tx;
using vx::kern::wld;

using D = Tx<vx::kern::T_Q4_K>;

inline constexpr int kThreads = 256;
inline constexpr int kPrepThreads = 1024;
inline constexpr int kWarps = 8;
inline constexpr int kBlocksPerSm = 2;
inline constexpr int kTileRows = 64;
inline constexpr int kMaxTiles = 1024;
inline constexpr int kPartFloats = 1 << 20;
inline constexpr int kScaleFloats = 16;

inline constexpr int kSplitSuperBlocks = 4;

__host__ __device__ constexpr int piece_sbs(int np) {
  return np == 1 ? 4 : 2;
}

__host__ __device__ constexpr int piece_cols(int np) {
  return piece_sbs(np) * D::QK;
}

__host__ __device__ constexpr int act_stride(int np) {
  return piece_cols(np) + 4;
}

__host__ __device__ constexpr int piece_groups(int np) {
  return piece_sbs(np) * 16;
}

__host__ __device__ constexpr size_t piece_bytes(int NP) {
  const size_t act_bytes = static_cast<size_t>(8) * NP * act_stride(NP) * sizeof(__half);
  const size_t sum_bytes = static_cast<size_t>(piece_sbs(NP)) * 16 * 8 * NP * sizeof(float);
  return act_bytes + sum_bytes;
}

static_assert(piece_bytes(1) % 16 == 0, "piece bytes must be 16-byte aligned");
static_assert(piece_bytes(2) % 16 == 0, "piece bytes must be 16-byte aligned");
static_assert(kScaleFloats % 4 == 0, "staged data must be 16-byte aligned");

__host__ __device__ inline size_t staged_floats(int ncols) {
  const int p1 = (ncols + piece_cols(1) - 1) / piece_cols(1);
  const int p2 = (ncols + piece_cols(2) - 1) / piece_cols(2);
  const size_t b1 = static_cast<size_t>(p1) * piece_bytes(1);
  const size_t b2 = static_cast<size_t>(p2) * piece_bytes(2);
  return (b1 > b2 ? b1 : b2) / sizeof(float);
}

__host__ __device__ inline size_t scratch_offsets(int ncols, size_t& staged, size_t& parts) {
  staged = kScaleFloats;
  parts = staged + staged_floats(ncols);
  return parts + static_cast<size_t>(kPartFloats);
}

__device__ __forceinline__ float warp_max_pos_f32(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

template <int B>
__device__ __forceinline__ float block_max(float v, float* warp_max, float* total) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_max_pos_f32(v);
  if (lane == 0) warp_max[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = lane < B / 32 ? warp_max[lane] : 0.f;
    w = warp_max_pos_f32(w);
    if (lane == 0) *total = w;
  }
  __syncthreads();
  return *total;
}

__device__ __forceinline__ void row_scale(float m, float& scale, float& inv) {
  int e = 0;
  if (m > 0.f && isfinite(m)) frexpf(m, &e);
  e = max(min(e, 120), -110);
  scale = ldexpf(1.f, e - 14);
  inv = ldexpf(1.f, 14 - e);
}

__device__ __forceinline__ void stage_group(const float* x, int ncols, int t, int NP, float* scratch, float inv, int g) {
  const int piece = g / piece_groups(NP);
  const int r = g % piece_groups(NP);
  const int k0 = 16 * g;
  size_t staged_offset, parts_offset;
  scratch_offsets(ncols, staged_offset, parts_offset);
  (void)parts_offset;
  float* staged = scratch + staged_offset;
  const size_t piece_stride = piece_bytes(NP) / sizeof(float);
  const size_t act_floats = static_cast<size_t>(8) * NP * act_stride(NP) * sizeof(__half) / sizeof(float);
  float* piece_base = staged + static_cast<size_t>(piece) * piece_stride;
  __half* act = reinterpret_cast<__half*>(piece_base);
  float* sums = piece_base + act_floats;
  __half* dst = act + static_cast<int64_t>(t) * act_stride(NP) + 16 * r;

  float v[16];
  if (k0 < ncols) {
    const float4* x4 = reinterpret_cast<const float4*>(x + k0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 f = x4[k];
      v[4 * k] = f.x;
      v[4 * k + 1] = f.y;
      v[4 * k + 2] = f.z;
      v[4 * k + 3] = f.w;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = 0.f;
  }

  __align__(16) __half hv[16];
  __align__(16) uint32_t packed[8];
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const __half h = __float2half_rn(v[k] * inv);
    hv[k] = h;
    sum += __half2float(h);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    packed[k] = static_cast<uint32_t>(__half_as_ushort(hv[2 * k])) |
                (static_cast<uint32_t>(__half_as_ushort(hv[2 * k + 1])) << 16);
  }
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(packed);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(packed + 4);
  } else {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(packed);
    *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<const uint2*>(packed + 2);
    *reinterpret_cast<uint2*>(dst + 8) = *reinterpret_cast<const uint2*>(packed + 4);
    *reinterpret_cast<uint2*>(dst + 12) = *reinterpret_cast<const uint2*>(packed + 6);
  }
  sums[r * 8 * NP + t] = sum;
}

template <typename Tag = void>
__global__ void __launch_bounds__(kPrepThreads) k_q4k_tc_prep(const float* __restrict__ d_x, int ldx, int K,
                                                               float* __restrict__ ws, int NP) {
  __shared__ float warp_max[kPrepThreads / 32];
  __shared__ float row_max;

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int ncols = K;
  const float* x = d_x + static_cast<int64_t>(t) * ldx;

  float m = 0.f;
  const int ncols4 = ncols / 4;
  for (int k = tid; k < ncols4; k += kPrepThreads) {
    const float4 v = reinterpret_cast<const float4*>(x)[k];
    m = fmaxf(m, fabsf(v.x));
    m = fmaxf(m, fabsf(v.y));
    m = fmaxf(m, fabsf(v.z));
    m = fmaxf(m, fabsf(v.w));
  }
  m = block_max<kPrepThreads>(m, warp_max, &row_max);
  float scale, inv;
  row_scale(m, scale, inv);
  if (tid == 0) ws[t] = scale;

  const int npc = (ncols + piece_cols(NP) - 1) / piece_cols(NP);
  const int groups = npc * piece_groups(NP);
  for (int g = tid; g < groups; g += kPrepThreads) stage_group(x, ncols, t, NP, ws, inv, g);
}

// How a warp reads the blocks of its 8 rows: lane's row and element of step j; false if the lane has nothing to do.
template <int NP>
struct BlockLoad {
  using Word = uint32_t;
  static constexpr int STEPS = 9;
  static __device__ __forceinline__ bool at(int j, int lane, int& r, int& w) {
    if (j < 8) {
      r = j;
      w = lane;
      return true;
    }
    r = lane >> 2;
    w = 32 + (lane & 3);
    return true;
  }
};

template <>
struct BlockLoad<1> {
  using Word = uint2;
  static constexpr int STEPS = 5;
  static __device__ __forceinline__ bool at(int j, int lane, int& r, int& w) {
    if (j < 4) {
      r = 2 * j + (lane >> 4);
      w = lane & 15;
      return true;
    }
    if (lane >= 16) return false;
    r = lane >> 1;
    w = 16 + (lane & 1);
    return true;
  }
};

static_assert(D::WORDS == 36 && D::RS % 2 == 0, "Q4_K blocks need 36 words and even row strides");

template <typename OutSegT>
__device__ __forceinline__ void store_out(const OutSegT& out, int tok, int row, float v, bool accumulate) {
  const float scaled = __fmul_rn(v, out.scale_at(row));
  float* dst = out.ptr(tok, row);
  *dst = accumulate ? __fadd_rn(*dst, scaled) : scaled;
}

template <int NP, typename OutSegT>
__global__ void __launch_bounds__(kThreads, kBlocksPerSm) k_q4k_tc_gemv(
    const uint8_t* __restrict__ d_w, size_t rb, int N, int K, int M, int m_offset, OutSegT out, bool accumulate,
    float* ws, unsigned int* cnt, int S) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
  using Raw = typename D::Raw;
  using Load = BlockLoad<NP>;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float scl[8 * NP];
  __shared__ int last;

  const int nb = K / D::QK;
  const int nsplit_chunks = (nb + kSplitSuperBlocks - 1) / kSplitSuperBlocks;
  const int tile_rows = kTileRows;
  const int ntiles = (N + tile_rows - 1) / tile_rows;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = kSplitSuperBlocks * ((s * nsplit_chunks) / S);
  const int sb1 = min(nb, kSplitSuperBlocks * (((s + 1) * nsplit_chunks) / S));
  const int nsb = sb1 - sb0;
  const int kPsb = piece_sbs(NP);
  const int first_piece = sb0 / kPsb;
  const int slice_pieces = (nsb + kPsb - 1) / kPsb;
  const int KRP = act_stride(NP);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int rr = t4 + 4 * h;
  const int n = M;
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  const bool single_piece = slice_pieces == 1;

  size_t staged_offset, parts_offset;
  scratch_offsets(K, staged_offset, parts_offset);
  float* part = ws + parts_offset;
  const uint8_t* staged_src = reinterpret_cast<const uint8_t*>(ws + staged_offset) +
                              static_cast<size_t>(first_piece) * piece_bytes(NP);

  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm) + warp * 8 * D::RS;
  uint8_t* xsm_bytes = sm + static_cast<size_t>(kWarps) * 8 * D::RS * 4;
  __half* xsm = reinterpret_cast<__half*>(xsm_bytes);
  float* sxt = reinterpret_cast<float*>(xsm_bytes +
                                        static_cast<size_t>(8) * NP * KRP * sizeof(__half));

  struct Grp {
    const uint8_t* p;
    int64_t rb;
  };
  auto grp = [&](int tile) {
    int r0 = tile * tile_rows + warp * 8;
    r0 = min(r0, N - 8);
    return Grp{d_w + static_cast<size_t>(r0) * rb + static_cast<int64_t>(sb0) * D::BLOCK,
               static_cast<int64_t>(rb)};
  };

  typename Load::Word raw[Load::STEPS];
  int lt = tb, lpiece = 0, lpsb = 0;
  auto load_next = [&]() {
    const int piece_nsb = min(kPsb, nsb - lpiece);
    const Grp g = grp(lt);
    const int lsb = lpiece + lpsb;
#pragma unroll
    for (int j = 0; j < Load::STEPS; ++j) {
      int r, w;
      if (Load::at(j, lane, r, w)) {
        const uint8_t* block = g.p + r * g.rb + lsb * D::BLOCK;
        raw[j] = wld(reinterpret_cast<const typename Load::Word*>(block) + w);
      }
    }
    if (++lpsb < piece_nsb) return;
    lpsb = 0;
    lpiece += kPsb;
    if (lpiece < nsb) return;
    lpiece = 0;
    lt += tstep;
  };

  auto stage_piece = [&](int piece) {
    const uint4* src = reinterpret_cast<const uint4*>(staged_src +
                                                      static_cast<size_t>(piece) * piece_bytes(NP)) +
                       threadIdx.x;
    uint4* dst = reinterpret_cast<uint4*>(xsm_bytes) + threadIdx.x;
    constexpr int chunks = piece_bytes(NP) / 16;
    for (int e = threadIdx.x; e < chunks; e += kThreads) {
      *dst = *src;
      dst += kThreads;
      src += kThreads;
    }
  };

  if (threadIdx.x < 8 * NP) scl[threadIdx.x] = ws[threadIdx.x];
  if (single_piece) stage_piece(0);
  __syncthreads();
  if (ni > 0) load_next();

  const int btok = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h;
  const int src1 = src0 + 2;
  const __half* xl = xsm + static_cast<int64_t>(btok) * KRP;
  float acc[NP][8];
  int it = 0;

  for (int tile_index = 0; tile_index < nt_b; ++tile_index) {
    const int tile = tb + tile_index * tstep;
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;

    for (int piece = 0; piece < slice_pieces; ++piece) {
      const int piece_nsb = min(kPsb, nsb - kPsb * piece);
      if (!single_piece) {
        __syncthreads();
        stage_piece(piece);
      }
      __syncthreads();

      const int row0 = tile * tile_rows + warp * 8;
      const bool valid = row0 < N;
#pragma unroll 1
      for (int psb = 0; psb < piece_nsb; ++psb, ++it) {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < Load::STEPS; ++j) {
          int r, w;
          if (Load::at(j, lane, r, w))
            reinterpret_cast<typename Load::Word*>(wsm + r * D::RS)[w] = raw[j];
        }
        __syncwarp();
        if (it + 1 < ni) load_next();
        if (!valid) continue;

        const uint32_t* srow = wsm + rr * D::RS;
#pragma unroll
        for (int half = 0; half < D::HALVES; ++half) {
          Raw cur;
          D::read(srow, half, qp, 0u, cur);  // blocks are 4-byte aligned
          float sa_lo, sa_hi, ma_lo, ma_hi;
          D::scales(cur, sa_lo, sa_hi, ma_lo, ma_hi);
          const float c0_lo = __shfl_sync(0xffffffffu, sa_lo, src0);
          const float c1_lo = __shfl_sync(0xffffffffu, sa_lo, src1);
          const float c0_hi = __shfl_sync(0xffffffffu, sa_hi, src0);
          const float c1_hi = __shfl_sync(0xffffffffu, sa_hi, src1);
          float n0_lo = 0.f, n1_lo = 0.f, n0_hi = 0.f, n1_hi = 0.f;
          if constexpr (D::MIN) {
            n0_lo = __shfl_sync(0xffffffffu, ma_lo, src0);
            n1_lo = __shfl_sync(0xffffffffu, ma_lo, src1);
            n0_hi = __shfl_sync(0xffffffffu, ma_hi, src0);
            n1_hi = __shfl_sync(0xffffffffu, ma_hi, src1);
          }
          const __half* xb = xl + (psb * D::HALVES + half) * D::KH;
#pragma unroll
          for (int hs = 0; hs < 2; ++hs) {
            Tc2Acc cs_acc[NP];
#pragma unroll
            for (int p = 0; p < NP; ++p) tc2_mma_zero(cs_acc[p]);
#pragma unroll
            for (int m2 = 0; m2 < 2; ++m2) {
              uint32_t a0, a1, a2, a3;
              D::frag(cur, qp, 2 * m2, hs, a0, a1);
              D::frag(cur, qp, 2 * m2 + 1, hs, a2, a3);
              Tc2A8 A;
              tc2_prep_a8(A, a0, a1, a2, a3);
              const int c0 = D::col(qp, 2 * m2, hs);
              const int c1 = D::col(qp, 2 * m2 + 1, hs);
#pragma unroll
              for (int p = 0; p < NP; ++p) {
                const uint2 bb0 =
                    *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c0);
                const uint2 bb1 =
                    *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c1);
                tc2_mma2_acc(cs_acc[p], A, bb0.x, bb0.y, bb1.x, bb1.y);
              }
            }
            const float s0 = hs ? c0_hi : c0_lo, s1 = hs ? c1_hi : c1_lo;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              float cs[8];
              tc2_mma_unpack(cs, cs_acc[p]);
#pragma unroll
              for (int i = 0; i < 8; ++i)
                acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
            }
            if constexpr (D::MIN) {
              const float m0 = hs ? n0_hi : n0_lo, m1 = hs ? n1_hi : n1_lo;
              const float* sg = sxt + (((psb * D::HALVES + half) * 8 + hs * 4 + qp) * 8 * NP);
#pragma unroll
              for (int p = 0; p < NP; ++p)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                  const float sx = sg[8 * p + (i & 4) + (lane & 2) + (i & 1)];
                  acc[p][i] = fmaf(-((i & 2) ? m1 : m0), sx, acc[p][i]);
                }
            }
          }
        }
      }
    }

#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    if (qp == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row0 = tile * tile_rows + warp * 8;
          const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
          const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
          const float v = __fmul_rn(acc[p][i], scl[t]);
          if (r < N && t < n) {
            if (S == 1) {
              store_out(out, m_offset + t, r, v, accumulate);
            } else {
              part[(static_cast<int64_t>(s) * 8 * NP + t) * N + r] = v;
            }
          }
        }
    }

    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&cnt[tile], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (last) {
        __threadfence();
        for (int e = threadIdx.x; e < tile_rows * 8 * NP; e += kThreads) {
          const int t = e / tile_rows;
          const int r = tile * tile_rows + e % tile_rows;
          if (r >= N || t >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k)
            v += __ldcg(part + (static_cast<int64_t>(k) * 8 * NP + t) * N + r);
          store_out(out, m_offset + t, r, v, accumulate);
        }
        if (threadIdx.x == 0) cnt[tile] = 0u;
      }
    }
  }
#endif
}

template <int NP>
constexpr size_t tc_smem() {
  return static_cast<size_t>(kWarps) * 8 * D::RS * 4 + piece_bytes(NP);
}

static_assert(tc_smem<1>() <= 48 * 1024, "NP=1 shared memory exceeds 48 KB");
static_assert(tc_smem<2>() <= 48 * 1024, "NP=2 shared memory exceeds 48 KB");

// Column slices of a matrix. They change the order of the additions, so they depend on N, K and the device only.
inline int k_splits(int npc, int N, int slots) {
  const int tiles = (N + kTileRows - 1) / kTileRows;
  int best_s = 1;
  int best_cost = 0x7fffffff;
  int best_blocks = 0;
  int best_waves = 0;
  const int max_s = std::min(6, npc);
  for (int s = 1; s <= max_s; ++s) {
    if (s > 1 && (static_cast<int64_t>(s) * 16 * N > kPartFloats || tiles > kMaxTiles)) continue;
    const int blocks = tiles * s;
    const int waves = (blocks + slots - 1) / slots;
    const int cost = waves * ((npc + s - 1) / s);
    if (cost < best_cost ||
        (cost == best_cost &&
         4 * static_cast<int64_t>(blocks) * best_waves > 5 * static_cast<int64_t>(best_blocks) * waves)) {
      best_cost = cost;
      best_s = s;
      best_blocks = blocks;
      best_waves = waves;
    }
  }
  return best_s;
}

inline size_t ws_floats(int K) {
  size_t staged, parts;
  return scratch_offsets(K, staged, parts);
}

inline bool supported(const uint8_t* d_w, size_t rb, int N, int K, const float* d_x, int ldx, int M) {
  if (N < 8 || N % 8 != 0 || K < 256 || K % 256 != 0 || M < 1) return false;
  if (reinterpret_cast<uintptr_t>(d_x) % 16 != 0 || reinterpret_cast<uintptr_t>(d_w) % 8 != 0 || rb % 8 != 0)
    return false;
  return M == 1 || (ldx >= K && ldx % 4 == 0);
}

template <int NP, typename OutSegT>
inline bool prepare(int& sms, int& bps) {
  static std::atomic<int> sms_cache[16] = {};
  static std::atomic<int> bps_cache[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev >= 0 && dev < 16) {
    int cached_sms = sms_cache[dev].load(std::memory_order_relaxed);
    int cached_bps = bps_cache[dev].load(std::memory_order_relaxed);
    if (cached_sms != 0 && cached_bps != 0) {
      sms = cached_sms;
      bps = cached_bps;
      return true;
    }
  }

  int device_sms = 0;
  if (cudaDeviceGetAttribute(&device_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int device_bps = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&device_bps, k_q4k_tc_gemv<NP, OutSegT>, kThreads,
                                                    tc_smem<NP>()) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  device_bps = std::max(device_bps, 1);
  sms = device_sms;
  bps = device_bps;
  if (dev >= 0 && dev < 16) {
    sms_cache[dev].store(device_sms, std::memory_order_relaxed);
    bps_cache[dev].store(device_bps, std::memory_order_relaxed);
  }
  return true;
}

template <typename OutSegT>
inline bool launch(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K, const float* d_x, int ldx, int M,
                   const OutSegT& out, bool accumulate, float* ws, unsigned int* cnt) {
  int sms = 0;
  int bps1 = 0;
  int bps2 = 0;
  const int tail = M % 16;
  const bool need1 = tail >= 1 && tail <= 8;  // the last group has at most 8 rows
  const bool need2 = M > 8;
  if (need1 && !prepare<1, OutSegT>(sms, bps1)) return false;
  if (need2 && !prepare<2, OutSegT>(sms, bps2)) return false;

  const int nb = K / D::QK;
  const int npc = (nb + kSplitSuperBlocks - 1) / kSplitSuperBlocks;
  const int S = k_splits(npc, N, kBlocksPerSm * sms);
  const int tiles = (N + kTileRows - 1) / kTileRows;

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m = std::min(16, M - m0);
    const bool one = m <= 8;
    const int bps = one ? bps1 : bps2;
    const int blocks = std::min(tiles, std::max(1, bps * sms / S));
    const int grid = S * blocks;
    k_q4k_tc_prep<><<<m, kPrepThreads, 0, stream>>>(d_x + static_cast<int64_t>(m0) * ldx, ldx, K, ws, one ? 1 : 2);
    if (one)
      k_q4k_tc_gemv<1, OutSegT><<<grid, kThreads, tc_smem<1>(), stream>>>(
          d_w, rb, N, K, m, m0, out, accumulate, ws, cnt, S);
    else
      k_q4k_tc_gemv<2, OutSegT><<<grid, kThreads, tc_smem<2>(), stream>>>(
          d_w, rb, N, K, m, m0, out, accumulate, ws, cnt, S);
  }
  return true;
}

}  // namespace axd::kern::gpu::ggml_gpu::q4k_tc
