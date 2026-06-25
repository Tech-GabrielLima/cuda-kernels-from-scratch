// gemm_smem.cu — v3. Classic shared-memory tiling.
//
// The block cooperatively loads a BSxBS tile of A and of B into shared memory,
// then every thread computes its partial dot-product from smem before sliding
// to the next K-tile. Each A/B element is fetched from global memory once per
// BS outputs instead of once per output: arithmetic intensity rises from ~O(1)
// to ~O(BS) FLOPs/byte, moving the kernel off the DRAM-bandwidth wall.
//
// Layout note: threadIdx.x -> column, so global loads of A, B and the store of
// C are all coalesced, and As[ty][k] is broadcast while Bs[k][tx] is conflict
// free (consecutive tx -> consecutive banks).
#include "cudakit/gemm.cuh"

namespace ck {

template <int BS>
__global__ void gemm_smem_kernel(int M, int N, int K,
                                 const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C) {
  __shared__ float As[BS][BS];
  __shared__ float Bs[BS][BS];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * BS + ty;  // -> M
  const int col = blockIdx.x * BS + tx;  // -> N

  float acc = 0.f;
  for (int t = 0; t < K; t += BS) {
    As[ty][tx] = (row < M && (t + tx) < K) ? A[row * K + (t + tx)] : 0.f;
    Bs[ty][tx] = ((t + ty) < K && col < N) ? B[(t + ty) * N + col] : 0.f;
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BS; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

void gemm_smem(int M, int N, int K, const float* A, const float* B, float* C,
               cudaStream_t stream) {
  constexpr int BS = 32;
  dim3 block(BS, BS);
  dim3 grid((N + BS - 1) / BS, (M + BS - 1) / BS);
  gemm_smem_kernel<BS><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

}  // namespace ck
