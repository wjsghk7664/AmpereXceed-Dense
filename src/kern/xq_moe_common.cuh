#pragma once
// Shared host/device helpers for XQ v2.2 (VXQ v2.1 IDs 80..92 + ATXQ v2 IDs 96..108) MoE engines.
// Both families use self-contained 128-element Blk128F16 superblocks in the exact R_128 = D(s_128)*H_128 basis
// (identical sign128 vector to FITQ), with exact integer center_u8 -> zero-xsum symmetric s8 & zero-residual HMMA!
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/ggml_types.h"
#include "kern/kcommon.cuh"
#include "quant/xq/atxq.h"
#include "quant/xq/vxq.h"

namespace vx::kern::xq_k {

__device__ __forceinline__ uint32_t xq_wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void xq_fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (xq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;
  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= xq::kInvSqrt128;
  v1 *= xq::kInvSqrt128;
  v2 *= xq::kInvSqrt128;
  v3 *= xq::kInvSqrt128;
}

__host__ __device__ inline constexpr bool is_xq_blk128(int type) noexcept {
  return type >= 0 && (vx::ggml_is_vxq2(static_cast<uint32_t>(type)) ||
                       vx::ggml_is_atxq(static_cast<uint32_t>(type)));
}

__host__ __device__ inline constexpr bool xq_blk128_is_atxq(int type) noexcept {
  return type >= 0 && vx::ggml_is_atxq(static_cast<uint32_t>(type));
}

__host__ __device__ inline constexpr int xq_blk128_tier_idx(int type) noexcept {
  return xq_blk128_is_atxq(type) ? (type - 96) : (type - 80);
}

__host__ __device__ inline constexpr int xq_blk128_block_bytes(int tier_idx) noexcept {
  return 2 + 4 * xq::trellis_tier_spec(tier_idx).qtr_bytes;
}

inline constexpr int kXqMaxBlockBytes = 98;  // T6.0: 2 + 4 * 24 = 98 B

__device__ __forceinline__ int32_t dp4a_s8s8(int32_t a_s8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_s8), "r"(b_s8), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(a_s8) >> (8 * k)) & 0xFFu));
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int xq_step_col128(bool is_atxq, int q, int st) {
  return is_atxq ? xq::atxq::adapair_step_col128(q, st) : xq::vxq::slice_step_col128(q, st);
}

// Half-warp (16 lanes, l16 in 0..15) zero-over-read coalesced load of 2-byte aligned nbytes into sm_u32.
template <bool STREAM_CS = false>
__device__ __forceinline__ int xq_stage_bytes_halfwarp(const uint8_t* src, int nbytes, int l16, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && l16 == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + l16; i < nw_full; i += 16) {
    sm_u32[i] = STREAM_CS ? xq_wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && l16 == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

// Convergent warp-chained canonical-block quarter decoder:
//   - All 32 lanes MUST call this together (even if `active == false`) so `__shfl_sync(0xFFFFFFFFu, ...)` is convergent.
//   - Quarter lanes are consecutive `q = lane & 3` within each 4-lane block group -> `lane - 1` is quarter `q - 1`!
//   - When `TIER_IDX >= 0`, all shifts, `kS_c`, `f_bits`, `Q2`/`Q4`, `sc`, `delta` fold at compile time (0 branches, 0 spill!).
template <int TIER_IDX, bool EMIT_S8 = false>
__device__ __forceinline__ void xq_decode_canonical_quarter_smem(
    const uint8_t* blk_ptr, int tier_idx_rt, bool active, int q, int lane,
    float& d_out, uint32_t (&qw)[8]) {
  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(eff_tier);
  const uint8_t* qtr = active ? (blk_ptr + 2 + q * sp.qtr_bytes) : nullptr;
  uint32_t my_tail = 0u;
  if (active) {
    if constexpr (TIER_IDX >= 0) {
      constexpr xq::TrellisTierSpec csp = xq::trellis_tier_spec(TIER_IDX);
      my_tail = xq::quarter_coarse_tail(qtr, csp.kS_c);
    } else {
      my_tail = xq::quarter_coarse_tail(qtr, sp.kS_c);
    }
  }
  const uint32_t shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, (lane > 0) ? (lane - 1) : 0);
  const uint32_t prev_tail = (q == 0) ? 0u : shfl_tail;

  if (!active) {
    d_out = 0.0f;
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = 0u;
    return;
  }

  d_out = xq::f16_to_f32(xq::rd_u16_le(blk_ptr));

  if constexpr (TIER_IDX >= 0) {
    constexpr xq::TrellisTierSpec csp = xq::trellis_tier_spec(TIER_IDX);
    uint32_t xs[8];
    xq::quarter_coarse_states(qtr, prev_tail, csp.kS_c, xs);
    const uint8_t* fpay = qtr + csp.qtr_coarse_b;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const uint32_t fv = xq::quarter_fine_word(fpay, csp.f_bits, st);
      uint32_t u = xq::decode_step_u8x4(TIER_IDX, xs[st], fv, st);
      if constexpr (EMIT_S8) u = xq::u8x4_to_s8x4(TIER_IDX, u);
      qw[st] = u;
    }
  } else {
    uint32_t xs[8];
    xq::quarter_coarse_states(qtr, prev_tail, sp.kS_c, xs);
    const uint8_t* fpay = qtr + sp.qtr_coarse_b;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const uint32_t fv = xq::quarter_fine_word(fpay, sp.f_bits, st);
      uint32_t u = xq::decode_step_u8x4(tier_idx_rt, xs[st], fv, st);
      if constexpr (EMIT_S8) u = xq::u8x4_to_s8x4(tier_idx_rt, u);
      qw[st] = u;
    }
  }
}

// Single-step quarter decoder for pf_gemm_xq_kernel (0 `[4][8]` register array -> 0 B spill!).
template <int TIER_IDX>
__device__ __forceinline__ uint32_t xq_decode_single_step_u8(
    const uint8_t* qtr_pay, uint32_t prev_tail, int st, int tier_idx_rt) {
  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(eff_tier);
  const int kS_c = (TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).kS_c : sp.kS_c;
  uint32_t x_st = 0u;
  if (kS_c == 8) {
    const uint32_t w0 = xq::rd_u32_le(qtr_pay);
    const uint32_t w1 = xq::rd_u32_le(qtr_pay + 4);
    switch (st & 7) {
      case 0: x_st = xq::prmt_u32(prev_tail, w0, 0x1234u); break;
      case 1: x_st = xq::prmt_u32(prev_tail, w0, 0x2345u); break;
      case 2: x_st = xq::prmt_u32(prev_tail, w0, 0x3456u); break;
      case 3: x_st = xq::prmt_u32(w0,        w1, 0x0123u); break;
      case 4: x_st = xq::prmt_u32(w0,        w1, 0x1234u); break;
      case 5: x_st = xq::prmt_u32(w0,        w1, 0x2345u); break;
      case 6: x_st = xq::prmt_u32(w0,        w1, 0x3456u); break;
      default: x_st = xq::prmt_u32(w0,       w1, 0x4567u); break;
    }
  } else if (kS_c == 4) {
    const uint32_t cur_be = xq::rd_u32_be(qtr_pay);
    const unsigned sh = static_cast<unsigned>((st & 7) + 1) * 4u;
    x_st = (sh == 32u) ? cur_be : xq::fshl_u32(cur_be, prev_tail, sh);
  } else if (kS_c == 2) {
    const uint32_t cur16 = static_cast<uint32_t>(xq::rd_u16_be(qtr_pay));
    const uint32_t pair = (prev_tail << 16) | cur16;
    const uint32_t s16 = (pair >> static_cast<unsigned>(14 - 2 * (st & 7))) & 0xFFFFu;
    x_st = s16 | (s16 << 16);
  } else {
    const uint32_t hi24 = (static_cast<uint32_t>(qtr_pay[0]) << 16) | (static_cast<uint32_t>(qtr_pay[1]) << 8) |
                          static_cast<uint32_t>(qtr_pay[2]);
    const uint32_t lo24 = (static_cast<uint32_t>(qtr_pay[3]) << 16) | (static_cast<uint32_t>(qtr_pay[4]) << 8) |
                          static_cast<uint32_t>(qtr_pay[5]);
    uint32_t s24 = 0u;
    switch (st & 7) {
      case 0: s24 = ((prev_tail << 6)  | (hi24 >> 18)) & 0xFFFFFFu; break;
      case 1: s24 = ((prev_tail << 12) | (hi24 >> 12)) & 0xFFFFFFu; break;
      case 2: s24 = ((prev_tail << 18) | (hi24 >> 6))  & 0xFFFFFFu; break;
      case 3: s24 = hi24; break;
      case 4: s24 = ((hi24 << 6)  | (lo24 >> 18)) & 0xFFFFFFu; break;
      case 5: s24 = ((hi24 << 12) | (lo24 >> 12)) & 0xFFFFFFu; break;
      case 6: s24 = ((hi24 << 18) | (lo24 >> 6))  & 0xFFFFFFu; break;
      default: s24 = lo24; break;
    }
    x_st = s24 | ((s24 & 0xFFu) << 24);
  }
  const int c_b = (TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).qtr_coarse_b : sp.qtr_coarse_b;
  const int f_b = (TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).f_bits : sp.f_bits;
  const uint32_t fv = xq::quarter_fine_word(qtr_pay + c_b, f_b, st);
  return xq::decode_step_u8x4(eff_tier, x_st, fv, st);
}

// Compile-time hot-tier dispatch macro (8 production tiers folded at compile time + `-1` universal runtime fallback):
// Covers ALL 13 tiers (T0.5..T6.0 + T4.0-Fast) across both VXQ v2.1 (80..92) and ATXQ v2 (96..108) with low compile time!
#define VX_XQ_DISPATCH_TIER(TIER_VAR, CALL_MACRO) \
  switch (TIER_VAR) {                             \
    case  3: CALL_MACRO(3);  break; /* T2.0 */    \
    case  4: CALL_MACRO(4);  break; /* T2.5 */    \
    case  5: CALL_MACRO(5);  break; /* T3.0 */    \
    case  6: CALL_MACRO(6);  break; /* T3.5 */    \
    case  7: CALL_MACRO(7);  break; /* T4.0 */    \
    case  9: CALL_MACRO(9);  break; /* T5.0 */    \
    case 11: CALL_MACRO(11); break; /* T6.0 */    \
    case 12: CALL_MACRO(12); break; /* T4.0F */   \
    default: CALL_MACRO(-1); break;               \
  }

}  // namespace vx::kern::xq_k
