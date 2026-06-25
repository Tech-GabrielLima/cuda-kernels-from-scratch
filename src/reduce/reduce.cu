// reduce.cu — full-array sum and max reductions.
//
// Strategy: a grid-stride loop gives every thread a private partial; a block
// reduction (warp shuffles, see warp_reduce.cuh) collapses the block to one
// value; thread 0 commits it to the global result with an atomic. Two levels of
// parallel reduction + one atomic per block — no second kernel launch needed.
#include "cudakit/reduce.cuh"
#include "cudakit/warp_reduce.cuh"
#include "cudakit/common.cuh"

namespace ck {

namespace {
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

int grid_for(size_t n) {
  size_t blocks = (n + kThreads - 1) / kThreads;
  return (int)(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}
}  // namespace

__global__ void reduce_sum_kernel(const float* __restrict__ in, size_t n,
                                  float* __restrict__ out) {
  float v = 0.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    v += in[i];
  v = blockReduceSum(v);
  if (threadIdx.x == 0) atomicAdd(out, v);
}

__global__ void reduce_max_kernel(const float* __restrict__ in, size_t n,
                                  float* __restrict__ out) {
  float v = -FLT_MAX;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    v = fmaxf(v, in[i]);
  v = blockReduceMax(v);
  if (threadIdx.x == 0) atomicMaxFloat(out, v);
}

__global__ void set_kernel(float* p, float val) { *p = val; }

void reduce_sum(const float* d_in, size_t n, float* d_out, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float), stream));  // 0.0f
  reduce_sum_kernel<<<grid_for(n), kThreads, 0, stream>>>(d_in, n, d_out);
}

void reduce_max(const float* d_in, size_t n, float* d_out, cudaStream_t stream) {
  set_kernel<<<1, 1, 0, stream>>>(d_out, -FLT_MAX);
  reduce_max_kernel<<<grid_for(n), kThreads, 0, stream>>>(d_in, n, d_out);
}

}  // namespace ck
