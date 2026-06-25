// gemm_naive.cu — v1. The textbook one-thread-per-output kernel.
//
// Thread (x,y) computes C[x][y]. Crucially threadIdx.x maps to the ROW of C,
// so the 32 threads of a warp (consecutive threadIdx.x) touch 32 DIFFERENT
// rows. Their reads of A (stride K) and writes of C (stride N) therefore land
// in 32 separate cache lines -> fully uncoalesced. This kernel exists to be
// the baseline that every later version beats.
#include "cudakit/gemm.cuh"

namespace ck {

__global__ void gemm_naive_kernel(int M, int N, int K, const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;  // -> M
  const int col = blockIdx.y * blockDim.y + threadIdx.y;  // -> N
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

void gemm_naive(int M, int N, int K, const float* A, const float* B, float* C,
                cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
  gemm_naive_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

}  // namespace ck
