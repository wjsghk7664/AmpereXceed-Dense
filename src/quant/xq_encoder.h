#pragma once
// CUDA GPU Encoder ABI for XQ v2.2 (VXQ v2.1 IDs 80..92, ATXQ v2 IDs 96..108, TXQ v1 IDs 112..117).
#include <cstdint>

extern "C" {

// Encodes `n_blocks` 128-element blocks (raw FP32 weights) into canonical Blk128F16 VXQ v2.1 (80..92)
// or ATXQ v2 (96..108) blocks (applies exact R_128 rotation internally). Returns 0 on success.
int xq_v22_encode_trellis128_f32(int device, int type, const float* f32_host, int64_t n_blocks,
                                 uint8_t* out_host, double* out_sqnr_db);

// Encodes `[nrows, ncols]` raw FP32 matrix (`nrows % 16 == 0`, `ncols % 128 == 0`) into TXQ v1 (112..117)
// `[nrows/16, ncols/16]` tiles (`out_tiles_host`) + per-row FP32 scales (`out_row_scales_host[nrows]`).
// Applies exact 1D R_128 input rotation + per-row RMS scaling + exact W=16 tail-biting Viterbi on GPU.
int xq_v22_encode_txq_f32(int device, int type, const float* f32_host, int nrows, int ncols,
                          uint8_t* out_tiles_host, float* out_row_scales_host, double* out_sqnr_db);

}  // extern "C"
