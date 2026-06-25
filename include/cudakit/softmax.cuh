// softmax.cuh — numerically-stable (safe) row-wise softmax over the last
// dimension. One block per row; intra-block reductions use warp shuffles.
#pragma once

#include <cuda_runtime.h>

namespace ck {

// x, y: rows x cols, row-major. Computes softmax along each row.
void softmax_rows(const float* x, int rows, int cols, float* y,
                  cudaStream_t stream = 0);

}  // namespace ck
