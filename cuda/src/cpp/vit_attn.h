// Non-causal attention for the vision tower: 12 heads (Surya 2.5), head_dim 64, whole images
// (tens of thousands of patches), several images per call (cu_seqlens).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace surya {

constexpr int kVitHeads = 12;
constexpr int kVitDim = 64;
constexpr int kVitHidden = kVitHeads * kVitDim;  // 768

struct VitAttnArgs {
  // Row i of q, k, v, out is patch i of the packed images; head h at column h * 64.
  const void* q;
  const void* k;
  const void* v;
  int64_t qkv_stride;  // elements between rows (3 * kVitHidden = 2,304 for a fused [q | k | v] GEMM output)
  void* out;
  int64_t out_stride;
  const int* cu_seqlens;  // [n_seq + 1] row offsets of the images
  int n_seq;
  int max_len;
  // versions 3 and 5 (class G): INT8 QK^T. Workspaces: k8 [rows][kVitHeads][64] INT8, k_scale
  // [n_seq][max_tiles][kVitHeads] and k_mean [n_seq][kVitHeads][64] FP32; max_tiles = ceil(max_len / 64).
  int8_t* k8;
  float* k_scale;
  float* k_mean;
  int max_tiles;
  int version;  // 1 (default): 8 warps x 16 rows; 2: QK of the next tile overlapped; 3: INT8 QK; 4: 4 warps x 32 rows; 5: 4 + INT8 QK
};

cudaError_t vit_attn(const VitAttnArgs& a, cudaStream_t stream);

}  // namespace surya
