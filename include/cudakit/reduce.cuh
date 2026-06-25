// reduce.cuh — parallel reductions over a flat array using warp-shuffle
// intrinsics + a grid-stride loop. The launchers initialise the output, so the
// caller only needs to allocate a single float for the result.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace ck {

// d_out must point to a single float on the device. Result = sum(d_in[0..n)).
void reduce_sum(const float* d_in, size_t n, float* d_out,
                cudaStream_t stream = 0);

// d_out must point to a single float on the device. Result = max(d_in[0..n)).
void reduce_max(const float* d_in, size_t n, float* d_out,
                cudaStream_t stream = 0);

}  // namespace ck
