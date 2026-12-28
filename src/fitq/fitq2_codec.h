#pragma once
// FITQ 2.0 Core Codec (header-only C++20, __host__ __device__ compatible).
//
// Implements the normative FITQ 2.0 specification (FORMAT.md §§2–4, Copyright 2026 Morrowmake):
//   - All 15 unified fq trellis codes (fq0p5 .. fq6, 0.50–6.00 bpw) across all 6 families
//     (V16_LIN, V16_TERN, U4_V8, Q2, Q3, Q4) + Vernier fine combination (f_bits = 0..4).
//   - Strict refusal of legacy FITQ 1.0 trellis codes (t2 .. t6).
//   - Separate [coarse][fine] ring layout, planar fine extraction, and strict pad-bit checks.
//   - Signed-i8 lowering (q ^ 0x80 for fq5/fq5p5/fq6) and factored-centre epilogue.
//   - Block-128 dynamic INT8 activation quantization (FP32 1e-8 floor, ties-to-even, [-127, 127]).
//   - Reference FP64 Sylvester Hadamard transform and +/-1 diagonal sign unrotation.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if !defined(__CUDA_ARCH__)
#include <vector>
#endif

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define VX_FITQ2_HD __host__ __device__
#define VX_FITQ2_FI __forceinline__
#else
#define VX_FITQ2_HD
#define VX_FITQ2_FI inline
#endif

namespace vx::fitq2 {

enum class Fitq2Code : uint8_t {
  None = 0,
  FQ0P5 = 1,
  FQ0P75 = 2,
  FQ1 = 3,
  FQ1P25 = 4,
  FQ1P5 = 5,
  FQ1P75 = 6,
  FQ2 = 7,
  FQ2P5 = 8,
  FQ3 = 9,
  FQ3P5 = 10,
  FQ4 = 11,
  FQ4P5 = 12,
  FQ5 = 13,
  FQ5P5 = 14,
  FQ6 = 15,
};

inline constexpr int kNumFitq2Codes = 15;

enum class Fitq2Family : uint8_t {
  V16_LIN = 0,
  V16_TERN = 1,
  U4_V8 = 2,
  Q2 = 3,
  Q3 = 4,
  Q4 = 5,
};

struct Fitq2CodeSpec {
  Fitq2Code code = Fitq2Code::None;
  const char* name = "";
  float bits_per_weight = 0.0f;
  Fitq2Family family = Fitq2Family::Q2;
  int V = 0;                  // weights per trellis step (4, 8, or 16)
  int L = 0;                  // circular window bit width (24 or 32)
  int kS_c = 0;               // coarse bits per step
  int f_bits = 0;             // fine bits per weight (0..4)
  int kS = 0;                 // total effective bits per step = kS_c + V * f_bits
  int sc = 1;                 // coarse Vernier multiplier
  int delta = 0;              // fine Vernier multiplier
  int W = 0;                  // uint32 words per full 256-value tile
  int q_max = 0;              // maximum unsigned code value q
  int c256 = 0;               // exact integer numerator of centre = c256 / 256.0
  float centre = 0.0f;        // exact binary float centre
  uint32_t default_unit_hex = 0u;  // informative default IEEE-754 binary32 unit bit pattern

  VX_FITQ2_HD constexpr bool is_split() const { return f_bits > 0; }
  VX_FITQ2_HD constexpr bool needs_xor_128() const { return q_max > 127; }
};

// Normative FITQ 2.0 15-code table (FORMAT.md §2).
inline constexpr Fitq2CodeSpec kFitq2CodeSpecs[kNumFitq2Codes] = {
    {Fitq2Code::FQ0P5,  "fq0p5",  0.50f, Fitq2Family::V16_LIN,  16, 32,  8, 0,  8, 1, 0,  4,   3,   384,   1.5f, 0x3F40BFF2u},
    {Fitq2Code::FQ0P75, "fq0p75", 0.75f, Fitq2Family::V16_TERN, 16, 32, 12, 0, 12, 1, 0,  6,   2,   256,   1.0f, 0x3FA43882u},
    {Fitq2Code::FQ1,    "fq1",    1.00f, Fitq2Family::U4_V8,     8, 32,  8, 0,  8, 1, 0,  8,  15,  1920,   7.5f, 0x3E56958Au},
    {Fitq2Code::FQ1P25, "fq1p25", 1.25f, Fitq2Family::Q2,        8, 32, 10, 0, 10, 1, 0, 10,  30,  3840,  15.0f, 0x3E18AD25u},
    {Fitq2Code::FQ1P5,  "fq1p5",  1.50f, Fitq2Family::Q2,        8, 32, 12, 0, 12, 1, 0, 12,  30,  3840,  15.0f, 0x3E19EED5u},
    {Fitq2Code::FQ1P75, "fq1p75", 1.75f, Fitq2Family::Q2,        4, 32,  7, 0,  7, 1, 0, 14,  30,  3840,  15.0f, 0x3E24ED9Bu},
    {Fitq2Code::FQ2,    "fq2",    2.00f, Fitq2Family::Q3,        4, 32,  8, 0,  8, 1, 0, 16,  45,  5760,  22.5f, 0x3E004030u},
    {Fitq2Code::FQ2P5,  "fq2p5",  2.50f, Fitq2Family::Q3,        4, 32, 10, 0, 10, 1, 0, 20,  45,  5760,  22.5f, 0x3E05617Au},
    {Fitq2Code::FQ3,    "fq3",    3.00f, Fitq2Family::Q2,        4, 32,  8, 1, 12, 1, 8, 24,  38,  4864,  19.0f, 0x3E18A01Cu},
    {Fitq2Code::FQ3P5,  "fq3p5",  3.50f, Fitq2Family::Q2,        4, 24,  6, 2, 14, 1, 4, 28,  42,  5376,  21.0f, 0x3E14F4B8u},
    {Fitq2Code::FQ4,    "fq4",    4.00f, Fitq2Family::Q3,        4, 32,  8, 2, 16, 1, 4, 32,  57,  7296,  28.5f, 0x3DF62ACFu},
    {Fitq2Code::FQ4P5,  "fq4p5",  4.50f, Fitq2Family::Q3,        4, 32, 10, 2, 18, 1, 4, 36,  57,  7296,  28.5f, 0x3DFCE181u},
    {Fitq2Code::FQ5,    "fq5",    5.00f, Fitq2Family::Q3,        4, 32,  8, 3, 20, 4, 7, 40, 229, 29312, 114.5f, 0x3D073D59u},
    {Fitq2Code::FQ5P5,  "fq5p5",  5.50f, Fitq2Family::Q3,        4, 24,  6, 4, 22, 3, 4, 44, 195, 24960,  97.5f, 0x3D1DDC2Bu},
    {Fitq2Code::FQ6,    "fq6",    6.00f, Fitq2Family::Q4,        4, 32,  8, 4, 24, 3, 4, 48, 240, 30720, 120.0f, 0x3D116618u},
};

// Device-safe by-value spec lookup (avoids taking the address of a host constexpr table in __device__ code).
VX_FITQ2_HD constexpr Fitq2CodeSpec fitq2_code_spec_value(Fitq2Code code) {
  switch (code) {
    case Fitq2Code::FQ0P5:  return {Fitq2Code::FQ0P5,  "fq0p5",  0.50f, Fitq2Family::V16_LIN,  16, 32,  8, 0,  8, 1, 0,  4,   3,   384,   1.5f, 0x3F40BFF2u};
    case Fitq2Code::FQ0P75: return {Fitq2Code::FQ0P75, "fq0p75", 0.75f, Fitq2Family::V16_TERN, 16, 32, 12, 0, 12, 1, 0,  6,   2,   256,   1.0f, 0x3FA43882u};
    case Fitq2Code::FQ1:    return {Fitq2Code::FQ1,    "fq1",    1.00f, Fitq2Family::U4_V8,     8, 32,  8, 0,  8, 1, 0,  8,  15,  1920,   7.5f, 0x3E56958Au};
    case Fitq2Code::FQ1P25: return {Fitq2Code::FQ1P25, "fq1p25", 1.25f, Fitq2Family::Q2,        8, 32, 10, 0, 10, 1, 0, 10,  30,  3840,  15.0f, 0x3E18AD25u};
    case Fitq2Code::FQ1P5:  return {Fitq2Code::FQ1P5,  "fq1p5",  1.50f, Fitq2Family::Q2,        8, 32, 12, 0, 12, 1, 0, 12,  30,  3840,  15.0f, 0x3E19EED5u};
    case Fitq2Code::FQ1P75: return {Fitq2Code::FQ1P75, "fq1p75", 1.75f, Fitq2Family::Q2,        4, 32,  7, 0,  7, 1, 0, 14,  30,  3840,  15.0f, 0x3E24ED9Bu};
    case Fitq2Code::FQ2:    return {Fitq2Code::FQ2,    "fq2",    2.00f, Fitq2Family::Q3,        4, 32,  8, 0,  8, 1, 0, 16,  45,  5760,  22.5f, 0x3E004030u};
    case Fitq2Code::FQ2P5:  return {Fitq2Code::FQ2P5,  "fq2p5",  2.50f, Fitq2Family::Q3,        4, 32, 10, 0, 10, 1, 0, 20,  45,  5760,  22.5f, 0x3E05617Au};
    case Fitq2Code::FQ3:    return {Fitq2Code::FQ3,    "fq3",    3.00f, Fitq2Family::Q2,        4, 32,  8, 1, 12, 1, 8, 24,  38,  4864,  19.0f, 0x3E18A01Cu};
    case Fitq2Code::FQ3P5:  return {Fitq2Code::FQ3P5,  "fq3p5",  3.50f, Fitq2Family::Q2,        4, 24,  6, 2, 14, 1, 4, 28,  42,  5376,  21.0f, 0x3E14F4B8u};
    case Fitq2Code::FQ4:    return {Fitq2Code::FQ4,    "fq4",    4.00f, Fitq2Family::Q3,        4, 32,  8, 2, 16, 1, 4, 32,  57,  7296,  28.5f, 0x3DF62ACFu};
    case Fitq2Code::FQ4P5:  return {Fitq2Code::FQ4P5,  "fq4p5",  4.50f, Fitq2Family::Q3,        4, 32, 10, 2, 18, 1, 4, 36,  57,  7296,  28.5f, 0x3DFCE181u};
    case Fitq2Code::FQ5:    return {Fitq2Code::FQ5,    "fq5",    5.00f, Fitq2Family::Q3,        4, 32,  8, 3, 20, 4, 7, 40, 229, 29312, 114.5f, 0x3D073D59u};
    case Fitq2Code::FQ5P5:  return {Fitq2Code::FQ5P5,  "fq5p5",  5.50f, Fitq2Family::Q3,        4, 24,  6, 4, 22, 3, 4, 44, 195, 24960,  97.5f, 0x3D1DDC2Bu};
    case Fitq2Code::FQ6:    return {Fitq2Code::FQ6,    "fq6",    6.00f, Fitq2Family::Q4,        4, 32,  8, 4, 24, 3, 4, 48, 240, 30720, 120.0f, 0x3D116618u};
    default:                return Fitq2CodeSpec{};
  }
}

constexpr const Fitq2CodeSpec* fitq2_code_spec(Fitq2Code code) {
  const auto idx = static_cast<size_t>(code);
  if (idx == 0 || idx > static_cast<size_t>(kNumFitq2Codes)) return nullptr;
  return &kFitq2CodeSpecs[idx - 1];
}

constexpr bool is_legacy_fitq1_code_name(std::string_view name) {
  return name == "t2" || name == "t2p5" || name == "t3" || name == "t3p5" ||
         name == "t4" || name == "t5" || name == "t6";
}

// Parses a canonical FITQ 2.0 code name (fq0p5..fq6). Strictly refuses legacy FITQ 1.0 codes (t2..t6).
constexpr Fitq2Code fitq2_code_from_name(std::string_view name) {
  if (is_legacy_fitq1_code_name(name)) return Fitq2Code::None;
  if (name == "fq0p5")  return Fitq2Code::FQ0P5;
  if (name == "fq0p75") return Fitq2Code::FQ0P75;
  if (name == "fq1")    return Fitq2Code::FQ1;
  if (name == "fq1p25") return Fitq2Code::FQ1P25;
  if (name == "fq1p5")  return Fitq2Code::FQ1P5;
  if (name == "fq1p75") return Fitq2Code::FQ1P75;
  if (name == "fq2")    return Fitq2Code::FQ2;
  if (name == "fq2p5")  return Fitq2Code::FQ2P5;
  if (name == "fq3")    return Fitq2Code::FQ3;
  if (name == "fq3p5")  return Fitq2Code::FQ3P5;
  if (name == "fq4")    return Fitq2Code::FQ4;
  if (name == "fq4p5")  return Fitq2Code::FQ4P5;
  if (name == "fq5")    return Fitq2Code::FQ5;
  if (name == "fq5p5")  return Fitq2Code::FQ5P5;
  if (name == "fq6")    return Fitq2Code::FQ6;
  return Fitq2Code::None;
}

constexpr const Fitq2CodeSpec* fitq2_code_spec_by_name(std::string_view name) {
  return fitq2_code_spec(fitq2_code_from_name(name));
}

constexpr const char* fitq2_code_name(Fitq2Code code) {
  const auto* s = fitq2_code_spec(code);
  return s ? s->name : "";
}

// Frozen FITQ 2.0 32-bit hash multiplier tables (FORMAT.md §2).
inline constexpr uint32_t kFitq2K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitq2K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

VX_FITQ2_HD VX_FITQ2_FI uint32_t fitq2_k0(int ph) {
  constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  return K0[ph & 3];
}

VX_FITQ2_HD VX_FITQ2_FI uint32_t fitq2_k1(int ph) {
  constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  return K1[ph & 3];
}

VX_FITQ2_HD VX_FITQ2_FI float u32_bits_to_f32(uint32_t b) {
  float f = 0.0f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}

VX_FITQ2_HD VX_FITQ2_FI uint32_t f32_to_u32_bits(float f) {
  uint32_t b = 0u;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

VX_FITQ2_HD VX_FITQ2_FI float default_unit_f32(const Fitq2CodeSpec& spec) {
  return u32_bits_to_f32(spec.default_unit_hex);
}

// Exact FP32 dequantization chain (FORMAT.md §2): w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row).
VX_FITQ2_HD VX_FITQ2_FI float dequant_q_f32(uint8_t q, const Fitq2CodeSpec& spec, float unit, float s_row) {
#if defined(__CUDA_ARCH__)
  const float d = __fsub_rn(static_cast<float>(q), spec.centre);
  return __fmul_rn(__fmul_rn(d, unit), s_row);
#else
  const float d = (static_cast<float>(q) - spec.centre) * unit;
  return d * s_row;
#endif
}

// ---- Ring word counts, planar fine extraction, and strict pad-bit checks (FORMAT.md §3) ----

struct RingWordCounts {
  int w_c = 0;
  int w_f = 0;
  VX_FITQ2_HD constexpr int total() const { return w_c + w_f; }
};

VX_FITQ2_HD constexpr RingWordCounts ring_word_counts(int ns, const Fitq2CodeSpec& spec) {
  const int wc = (ns * spec.kS_c + 31) / 32;
  int wf = 0;
  if (spec.f_bits == 0) {
    wf = 0;
  } else if (spec.f_bits == 1) {
    wf = (ns + 7) / 8;
  } else if (spec.f_bits == 2) {
    wf = ns / 4;
  } else if (spec.f_bits == 3) {
    wf = (3 * ns + 7) / 8;
  } else if (spec.f_bits == 4) {
    wf = ns / 2;
  }
  return {wc, wf};
}

VX_FITQ2_HD constexpr int row_words(int d, const Fitq2CodeSpec& spec) {
  const int nfull = d / 256;
  const int r = d % 256;
  if (r == 0) return nfull * spec.W;
  const RingWordCounts rc = ring_word_counts(r / spec.V, spec);
  return nfull * spec.W + rc.w_c + rc.w_f;
}

// Extracts the L-bit MSB-first tail-biting circular window at step t of an ns-step ring (B = ns * kS_c bits).
VX_FITQ2_HD VX_FITQ2_FI uint32_t extract_coarse_window(
    const uint32_t* words, int w_c, int ns, int kS_c, int L, int t) {
  const int B = ns * kS_c;
  int s0 = ((t + 1) * kS_c - L) % B;
  if (s0 < 0) s0 += B;
  if (B == 32 * w_c) {
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint64_t hi = static_cast<uint64_t>(words[j]);
    const uint64_t lo = static_cast<uint64_t>(words[(j + 1 == w_c) ? 0 : (j + 1)]);
    const uint64_t comb = (hi << 32) | lo;
    const uint64_t mask = (L == 32) ? 0xFFFFFFFFULL : ((1ULL << L) - 1ULL);
    return static_cast<uint32_t>((comb >> (64 - off - L)) & mask);
  }
  uint32_t acc = 0u;
  for (int k = 0; k < L; ++k) {
    int pos = s0 + k;
    if (pos >= B) pos -= B;
    const uint32_t bit = (words[pos >> 5] >> (31 - (pos & 31))) & 1u;
    acc = (acc << 1) | bit;
  }
  return acc;
}

// Extracts the 4-lane planar fine word (byte e holds lane e) for step t (f_bits in {0, 1, 2, 3, 4}).
// Safe for half-group tails (ns % 8 == 4) without reading past W_f.
VX_FITQ2_HD VX_FITQ2_FI uint32_t extract_fine_word(const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 0) return 0u;
  if (f_bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
  if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 4) return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  // f_bits == 3: 8 steps packed across 3 words per full group, or 4 steps across 2 words in half-group tail.
  const int g = t >> 3;
  const int s = t & 7;
  switch (s) {
    case 0: return wf[3 * g + 0] & 0x07070707u;
    case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
    case 2: return wf[3 * g + 1] & 0x07070707u;
    case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
    case 4: return wf[3 * g + 2] & 0x07070707u;
    case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
    case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
    default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
  }
}

// Evaluates one 4-lane coarse packed word `cw` for quad `q in 0 .. (V/4) - 1` (FORMAT.md §2.1).
VX_FITQ2_HD VX_FITQ2_FI uint32_t decode_coarse_quad(
    Fitq2Family family, uint32_t A, uint32_t B, int q) {
  switch (family) {
    case Fitq2Family::V16_LIN:
      return (A >> (2 * q)) & 0x03030303u;
    case Fitq2Family::V16_TERN: {
      const uint32_t S = A - ((A >> 1) & 0x55555555u);
      return (S >> (2 * q)) & 0x03030303u;
    }
    case Fitq2Family::U4_V8:
      return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    case Fitq2Family::Q2: {
      const uint32_t X = (q == 0) ? A : B;
      return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    }
    case Fitq2Family::Q3:
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    case Fitq2Family::Q4:
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  }
  return 0u;
}

// Strict pad-bit validator parameterized by step count `ns` (checks coarse tail + f_bits=1/3 half-group tails).
VX_FITQ2_HD inline bool check_ring_pad_bits_steps(
    const uint32_t* words, size_t n_rings, int ns, const Fitq2CodeSpec& spec) {
  if (spec.code == Fitq2Code::None || spec.V <= 0) return false;
  if (ns <= 0 || ns * spec.V > 256) return false;
  if (ns * spec.kS_c < spec.L || (ns % 4) != 0) return false;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const int nw = rc.total();
  const int cpad = 32 * rc.w_c - ns * spec.kS_c;
  const uint32_t cmask = (cpad > 0) ? ((1u << cpad) - 1u) : 0u;
  for (size_t r = 0; r < n_rings; ++r) {
    const uint32_t* w = words + r * static_cast<size_t>(nw);
    if (cpad > 0 && (w[rc.w_c - 1] & cmask) != 0u) return false;
    if (spec.f_bits == 1 && (ns % 8) == 4) {
      if ((w[rc.w_c + rc.w_f - 1] & 0xF0F0F0F0u) != 0u) return false;
    } else if (spec.f_bits == 3 && (ns % 8) == 4) {
      if (((w[rc.w_c + rc.w_f - 2] | w[rc.w_c + rc.w_f - 1]) & 0xC0C0C0C0u) != 0u) return false;
    }
  }
  return true;
}

// Normative ring width + pad-bit validator (FORMAT.md §3).
VX_FITQ2_HD inline bool check_ring_pad_bits(
    const uint32_t* words, size_t n_rings, int nvals, const Fitq2CodeSpec& spec) {
  if (spec.code == Fitq2Code::None || spec.V <= 0) return false;
  if (nvals <= 0 || nvals > 256 || (nvals % 32) != 0) return false;
  if (spec.V == 16 && (nvals % 64) != 0) return false;
  return check_ring_pad_bits_steps(words, n_rings, nvals / spec.V, spec);
}

VX_FITQ2_HD inline bool check_ring_pad_bits(
    const uint32_t* words, size_t n_rings, int nvals, Fitq2Code code) {
  const Fitq2CodeSpec spec = fitq2_code_spec_value(code);
  return check_ring_pad_bits(words, n_rings, nvals, spec);
}

// Decodes one circular / split-trellis ring of `nvals` weights into `q_out[0..nvals-1]` (unsigned u8 in [0, 240]).
VX_FITQ2_HD inline void decode_ring(
    const uint32_t* words, int nvals, const Fitq2CodeSpec& spec, uint8_t* q_out) {
  const int ns = nvals / spec.V;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const uint32_t* wf = words + rc.w_c;
  const int nq = spec.V / 4;
  for (int t = 0; t < ns; ++t) {
    const uint32_t st = extract_coarse_window(words, rc.w_c, ns, spec.kS_c, spec.L, t);
    const int ph = t & 3;
    const uint32_t A = st * fitq2_k0(ph);
    const uint32_t B = st * fitq2_k1(ph);
    const uint32_t fw = spec.is_split() ? extract_fine_word(wf, t, spec.f_bits) : 0u;
    for (int qi = 0; qi < nq; ++qi) {
      const uint32_t cw = decode_coarse_quad(spec.family, A, B, qi);
      for (int e = 0; e < 4; ++e) {
        const int v = 4 * qi + e;
        const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        if (spec.is_split()) {
          const uint32_t fv = (fw >> (8 * e)) & 0xFFu;
          q_out[t * spec.V + v] = static_cast<uint8_t>(
              static_cast<uint32_t>(spec.sc) * cv + static_cast<uint32_t>(spec.delta) * fv);
        } else {
          q_out[t * spec.V + v] = static_cast<uint8_t>(cv);
        }
      }
    }
  }
}

VX_FITQ2_HD inline void decode_rings(
    const uint32_t* words, size_t n_rings, int nvals, const Fitq2CodeSpec& spec, uint8_t* q_out) {
  const int ns = nvals / spec.V;
  const int nw = ring_word_counts(ns, spec).total();
  for (size_t ri = 0; ri < n_rings; ++ri) {
    decode_ring(words + ri * static_cast<size_t>(nw), nvals, spec, q_out + ri * static_cast<size_t>(nvals));
  }
}

VX_FITQ2_HD inline void decode_rings(
    const uint32_t* words, size_t n_rings, int nvals, Fitq2Code code, uint8_t* q_out) {
  const Fitq2CodeSpec spec = fitq2_code_spec_value(code);
  decode_rings(words, n_rings, nvals, spec, q_out);
}

// ---- Signed-i8 lowering & factored-centre epilogue (FORMAT.md §2.2) ----

VX_FITQ2_HD constexpr bool needs_xor_128(const Fitq2CodeSpec& spec) {
  return spec.q_max > 127;
}

VX_FITQ2_HD constexpr bool needs_xor_128(Fitq2Code code) {
  return fitq2_code_spec_value(code).q_max > 127;
}

VX_FITQ2_HD constexpr int8_t q_to_s8(uint8_t q, bool xor_128) {
  return xor_128 ? static_cast<int8_t>(q ^ 0x80u) : static_cast<int8_t>(q);
}

VX_FITQ2_HD constexpr int8_t q_to_s8(uint8_t q, const Fitq2CodeSpec& spec) {
  return q_to_s8(q, needs_xor_128(spec));
}

VX_FITQ2_HD constexpr float effective_centre_s8(const Fitq2CodeSpec& spec) {
  return needs_xor_128(spec) ? (spec.centre - 128.0f) : spec.centre;
}

VX_FITQ2_HD constexpr float effective_centre_s8(Fitq2Code code) {
  return effective_centre_s8(fitq2_code_spec_value(code));
}

VX_FITQ2_HD constexpr double effective_centre_s8_f64(const Fitq2CodeSpec& spec) {
  const double c = static_cast<double>(spec.c256) / 256.0;
  return needs_xor_128(spec) ? (c - 128.0) : c;
}

VX_FITQ2_HD inline double compute_weighted_sum_a_f64(
    const float* scale, const int32_t* sum_a, int n_blocks) {
  double ws = 0.0;
  for (int b = 0; b < n_blocks; ++b) {
    ws += static_cast<double>(sum_a[b]) * static_cast<double>(scale[b]);
  }
  return ws;
}

VX_FITQ2_HD inline float factored_centre_epilogue_precomputed_f64_to_f32(
    const int32_t* acc, const float* scale, double weighted_sum_a, int n_blocks,
    float s_row, float unit, double eff_centre) {
  double weighted_acc = 0.0;
  for (int b = 0; b < n_blocks; ++b) {
    weighted_acc += static_cast<double>(acc[b]) * static_cast<double>(scale[b]);
  }
  return static_cast<float>(
      static_cast<double>(s_row) * static_cast<double>(unit) *
      (weighted_acc - eff_centre * weighted_sum_a));
}

VX_FITQ2_HD inline float factored_centre_epilogue_f64_to_f32(
    const int32_t* acc, const float* scale, const int32_t* sum_a, int n_blocks,
    float s_row, float unit, double eff_centre) {
  const double weighted_sum_a = compute_weighted_sum_a_f64(scale, sum_a, n_blocks);
  return factored_centre_epilogue_precomputed_f64_to_f32(
      acc, scale, weighted_sum_a, n_blocks, s_row, unit, eff_centre);
}

// ---- Block-128 Dynamic INT8 Activation Quantization (FORMAT.md §4) ----

VX_FITQ2_HD constexpr int64_t largest_pow2_divisor(int64_t k) {
  return (k > 0) ? (k & -k) : 0;
}

// Resolves b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K)), or K if manifest_block_size <= 0 (null).
VX_FITQ2_HD constexpr int64_t effective_a8_block_size(int64_t K, int manifest_block_size) {
  if (manifest_block_size <= 0) return K;
  const int64_t d = largest_pow2_divisor(K);
  const int64_t mb = static_cast<int64_t>(manifest_block_size);
  return (mb < d) ? mb : d;
}

// Normative FP32 operation order (ties-to-even, 1e-8 floor, [-127, 127] clamp).
// Caller must execute in standard IEEE-754 FE_TONEAREST rounding mode on host.
VX_FITQ2_HD inline void quantize_a8_blocks(
    const float* x, int n, int block_size,
    int8_t* a_out, float* scale_out, int32_t* block_sum_out = nullptr) {
  for (int b0 = 0, bi = 0; b0 < n; b0 += block_size, ++bi) {
    float amax = 0.0f;
    for (int i = 0; i < block_size; ++i) {
      const float v = (x[b0 + i] < 0.0f) ? -x[b0 + i] : x[b0 + i];
      if (v > amax) amax = v;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    scale_out[bi] = amax / 127.0f;
    int32_t bsum = 0;
    for (int i = 0; i < block_size; ++i) {
#if defined(__CUDA_ARCH__)
      float r = rintf(__fmul_rn(x[b0 + i], s_inv));
#else
      float r = std::nearbyintf(x[b0 + i] * s_inv);
#endif
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      const int8_t q = static_cast<int8_t>(static_cast<int>(r));
      a_out[b0 + i] = q;
      bsum += static_cast<int32_t>(q);
    }
    if (block_sum_out) block_sum_out[bi] = bsum;
  }
}

VX_FITQ2_HD inline void quantize_a8_block128(
    const float* x, int n, int8_t* a_out, float* scale_out, int32_t* block_sum_out = nullptr) {
  quantize_a8_blocks(x, n, 128, a_out, scale_out, block_sum_out);
}

// ---- Reference FP64 Sylvester Hadamard & +/-1 Diagonal Sign Unrotation (FORMAT.md §1.3) ----

#if !defined(__CUDA_ARCH__)

inline void fwht_rows_f64(double* data, int64_t m, int64_t n, int b) {
  if (b <= 1) return;
  const double denom = std::sqrt(static_cast<double>(b));
  for (int64_t r = 0; r < m; ++r) {
    double* row = data + r * n;
    for (int64_t blk = 0; blk < n; blk += b) {
      double* p = row + blk;
      for (int h = 1; h < b; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < b; i += step) {
          for (int j = 0; j < h; ++j) {
            const double a = p[i + j];
            const double c = p[i + j + h];
            p[i + j] = a + c;
            p[i + j + h] = a - c;
          }
        }
      }
      for (int j = 0; j < b; ++j) p[j] /= denom;
    }
  }
}

// Forward input rotation: X_rot = had_{rot_in}(X * diag(s_in)) in FP64, rounded once to FP32.
inline void rotate_activations_fp64_to_fp32(
    const float* x, int64_t M, int64_t K,
    const uint32_t* sig_in_bits, int rot_in, float* x_rot_out) {
  std::vector<double> buf(static_cast<size_t>(M * K));
  for (int64_t r = 0; r < M; ++r) {
    for (int64_t c = 0; c < K; ++c) {
      const double v = static_cast<double>(x[r * K + c]);
      const bool neg = (rot_in > 1 && sig_in_bits != nullptr) &&
                       (((sig_in_bits[c >> 5] >> (c & 31)) & 1u) != 0u);
      buf[static_cast<size_t>(r * K + c)] = neg ? -v : v;
    }
  }
  if (rot_in > 1) {
    fwht_rows_f64(buf.data(), M, K, rot_in);
  }
  for (int64_t i = 0; i < M * K; ++i) {
    x_rot_out[i] = static_cast<float>(buf[static_cast<size_t>(i)]);
  }
}

// Inverse output rotation: Y = diag(s_out) * had_{rot_out}(Y_rot) in FP64, rounded once to FP32.
inline void unrotate_activations_fp64_to_fp32(
    const float* y_rot, int64_t M, int64_t N,
    const uint32_t* sig_out_bits, int rot_out, float* y_out) {
  std::vector<double> buf(static_cast<size_t>(M * N));
  for (int64_t i = 0; i < M * N; ++i) {
    buf[static_cast<size_t>(i)] = static_cast<double>(y_rot[i]);
  }
  if (rot_out > 1) {
    fwht_rows_f64(buf.data(), M, N, rot_out);
  }
  for (int64_t r = 0; r < M; ++r) {
    for (int64_t c = 0; c < N; ++c) {
      const double v = buf[static_cast<size_t>(r * N + c)];
      const bool neg = (rot_out > 1 && sig_out_bits != nullptr) &&
                       (((sig_out_bits[c >> 5] >> (c & 31)) & 1u) != 0u);
      y_out[r * N + c] = static_cast<float>(neg ? -v : v);
    }
  }
}

// Matrix unrotation: W = diag(s_out) * H_{rot_out} * W_tilde * H_{rot_in} * diag(s_in) in FP64, rounded once to FP32.
inline void unrotate_matrix_fp64_to_fp32(
    const float* w_rot, int64_t N, int64_t K,
    const uint32_t* sig_in_bits, int rot_in,
    const uint32_t* sig_out_bits, int rot_out,
    float* w_orig_out) {
  std::vector<double> x(static_cast<size_t>(N * K));
  for (int64_t i = 0; i < N * K; ++i) x[static_cast<size_t>(i)] = static_cast<double>(w_rot[i]);

  if (rot_in > 1) {
    fwht_rows_f64(x.data(), N, K, rot_in);
    if (sig_in_bits != nullptr) {
      for (int64_t r = 0; r < N; ++r) {
        double* row = x.data() + r * K;
        for (int64_t c = 0; c < K; ++c) {
          if ((sig_in_bits[c >> 5] >> (c & 31)) & 1u) row[c] = -row[c];
        }
      }
    }
  }
  if (rot_out > 1) {
    std::vector<double> xt(static_cast<size_t>(K * N));
    for (int64_t r = 0; r < N; ++r) {
      for (int64_t c = 0; c < K; ++c) {
        xt[static_cast<size_t>(c * N + r)] = x[static_cast<size_t>(r * K + c)];
      }
    }
    fwht_rows_f64(xt.data(), K, N, rot_out);
    for (int64_t r = 0; r < N; ++r) {
      const double s = (sig_out_bits != nullptr && ((sig_out_bits[r >> 5] >> (r & 31)) & 1u)) ? -1.0 : 1.0;
      for (int64_t c = 0; c < K; ++c) {
        w_orig_out[r * K + c] = static_cast<float>(xt[static_cast<size_t>(c * N + r)] * s);
      }
    }
    return;
  }
  for (int64_t i = 0; i < N * K; ++i) {
    w_orig_out[i] = static_cast<float>(x[static_cast<size_t>(i)]);
  }
}

#endif  // !defined(__CUDA_ARCH__)

}  // namespace vx::fitq2
