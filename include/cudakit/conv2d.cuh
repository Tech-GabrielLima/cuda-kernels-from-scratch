// conv2d.cuh — single-channel 2D convolution (cross-correlation), "valid"
// padding. Output is (H-R+1) x (W-S+1). The filter is uploaded to constant
// memory by the launcher (filter size up to 32x32).
#pragma once

#include <cuda_runtime.h>

namespace ck {

constexpr int kMaxFilter = 32;  // max filter side length (kMaxFilter^2 floats)

// One thread per output pixel, filter read from constant memory.
void conv2d_naive(const float* in, int H, int W, const float* filt, int R,
                  int S, float* out, cudaStream_t stream = 0);

// Shared-memory tiling: each block stages an input tile + halo into smem,
// so every input element is read from global memory exactly once per block.
void conv2d_tiled(const float* in, int H, int W, const float* filt, int R,
                  int S, float* out, cudaStream_t stream = 0);

}  // namespace ck
