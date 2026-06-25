// gemm_coalesced.cu — v2. Same arithmetic as v1, one change: the thread->output
// mapping. We linearise a 32x32 block and derive (row,col) so that consecutive
// threadIdx.x map to consecutive COLUMNS of C. Now a warp accesses
// B[k*N + col..col+31] and C[row*N + col..col+31] as one contiguous 128-byte
// transaction (coalesced), while A[row*K + k] is broadcast to the whole warp.
// Identical FLOPs, but global-load efficiency jumps from ~1/32 to ~1.
#include "cudakit/gemm.cuh"

namespace ck {

template <int BS>
__global__ void gemm_coalesced_kernel(int M, int N, int K,
                                      const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* __restrict__ C) {
  const int row = blockIdx.y * BS + threadIdx.x / BS;
  const int col = blockIdx.x * BS + threadIdx.x % BS;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

void gemm_coalesced(int M, int N, int K, const float* A, const float* B,
                    float* C, cudaStream_t stream) {
  constexpr int BS = 32;
  dim3 block(BS * BS);
  dim3 grid((N + BS - 1) / BS, (M + BS - 1) / BS);
  gemm_coalesced_kernel<BS><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

}  // namespace ck
