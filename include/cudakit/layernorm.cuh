// layernorm.cuh — row-wise LayerNorm with optional affine parameters.
// One block per row; mean and variance are obtained in a single pass over the
// row (sum + sum-of-squares) using warp-shuffle reductions.
#pragma once

#include <cuda_runtime.h>

namespace ck {

// x, y: rows x cols, row-major. gamma/beta are length-`cols` (may be nullptr).
void layernorm_rows(const float* x, int rows, int cols, const float* gamma,
                    const float* beta, float eps, float* y,
                    cudaStream_t stream = 0);

}  // namespace ck
