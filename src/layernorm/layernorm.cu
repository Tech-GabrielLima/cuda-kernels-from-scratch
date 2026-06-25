// layernorm.cu — row-wise LayerNorm: y = (x - mean) / sqrt(var + eps) * g + b.
//
// One block per row. Mean and variance are each obtained with a warp-shuffle
// block reduction. We use the two-pass formulation (reduce sum -> mean, then
// reduce sum of (x-mean)^2 -> var) rather than the sum/sum-of-squares shortcut:
// it costs one extra read of the row but is far more numerically stable, since
// var = E[x^2] - E[x]^2 catastrophically cancels for large-magnitude inputs.
#include "cudakit/layernorm.cuh"
#include "cudakit/warp_reduce.cuh"

namespace ck {

__global__ void layernorm_kernel(const float* __restrict__ x, int rows, int cols,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta, float eps,
                                 float* __restrict__ y) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * cols;
  float* yr = y + (size_t)row * cols;

  __shared__ float s_mean, s_inv;

  // Pass 1: mean.
  float s = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
  s = blockReduceSum(s);
  if (threadIdx.x == 0) s_mean = s / cols;
  __syncthreads();
  const float mean = s_mean;

  // Pass 2: variance.
  float v = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = xr[c] - mean;
    v += d * d;
  }
  v = blockReduceSum(v);
  if (threadIdx.x == 0) s_inv = rsqrtf(v / cols + eps);
  __syncthreads();
  const float inv = s_inv;

  // Pass 3: normalise + affine.
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float g = gamma ? gamma[c] : 1.f;
    const float b = beta ? beta[c] : 0.f;
    yr[c] = (xr[c] - mean) * inv * g + b;
  }
}

static int threads_for(int cols) {
  int t = 32;
  while (t < cols && t < 1024) t <<= 1;
  return t;
}

void layernorm_rows(const float* x, int rows, int cols, const float* gamma,
                    const float* beta, float eps, float* y,
                    cudaStream_t stream) {
  const int threads = threads_for(cols);
  layernorm_kernel<<<rows, threads, 0, stream>>>(x, rows, cols, gamma, beta, eps,
                                                 y);
}

}  // namespace ck
