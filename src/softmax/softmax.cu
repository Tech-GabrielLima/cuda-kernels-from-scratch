// softmax.cu — numerically-stable row-wise softmax.
//
// One block owns one row. The block makes three light passes over the row:
//   1. reduce the row maximum            (blockReduceMax, warp shuffles)
//   2. reduce sum of exp(x - max)        (blockReduceSum)
//   3. write exp(x - max) / sum
// Subtracting the row max before exp is what keeps the exponentials in range
// (the "safe softmax") — without it large logits overflow to +inf.
#include "cudakit/softmax.cuh"
#include "cudakit/warp_reduce.cuh"

namespace ck {

__global__ void softmax_kernel(const float* __restrict__ x, int rows, int cols,
                               float* __restrict__ y) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * cols;
  float* yr = y + (size_t)row * cols;

  __shared__ float s_max, s_sum;

  // Pass 1: row maximum.
  float m = -FLT_MAX;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
  m = blockReduceMax(m);
  if (threadIdx.x == 0) s_max = m;
  __syncthreads();
  m = s_max;

  // Pass 2: normaliser.
  float sum = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += __expf(xr[c] - m);
  sum = blockReduceSum(sum);
  if (threadIdx.x == 0) s_sum = sum;
  __syncthreads();
  const float inv = 1.f / s_sum;

  // Pass 3: write normalised probabilities.
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    yr[c] = __expf(xr[c] - m) * inv;
}

static int threads_for(int cols) {
  int t = 32;
  while (t < cols && t < 1024) t <<= 1;
  return t;
}

void softmax_rows(const float* x, int rows, int cols, float* y,
                  cudaStream_t stream) {
  const int threads = threads_for(cols);
  softmax_kernel<<<rows, threads, 0, stream>>>(x, rows, cols, y);
}

}  // namespace ck
