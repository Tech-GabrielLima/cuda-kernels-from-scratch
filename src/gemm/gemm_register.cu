// gemm_register.cu — v4. 2D register blocking (a.k.a. register tiling).
//
// The bottleneck of v3 is shared-memory bandwidth: every FMA still costs two
// smem loads. Here each thread computes a TM x TN micro-tile of C held entirely
// in registers. Within the inner K-loop a thread loads TM values of A and TN
// values of B from smem (TM+TN loads) and produces TM*TN FMAs from them — the
// smem-load : FMA ratio drops from 2:1 to (TM+TN):(TM*TN) = 16:64 = 1:4. This
// is the optimisation that turns a memory-bound kernel into a compute-bound one
// and lets a hand-written FP32 GEMM reach a large fraction of cuBLAS.
//
// Tiling parameters (BM=BN=128, BK=8, TM=TN=8) -> 256 threads/block, each
// owning an 8x8 output tile. Requires M,N % 128 == 0 and K % 8 == 0.
#include "cudakit/gemm.cuh"

namespace ck {

template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_register_kernel(int M, int N, int K,
                                     const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C) {
  const int cRow = blockIdx.y;  // block row in C
  const int cCol = blockIdx.x;  // block col in C

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // This thread's position inside the (BM/TM) x (BN/TN) grid of micro-tiles.
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);
  constexpr int numThreads = BM * BN / (TM * TN);

  // Advance the base pointers to this block's tile.
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // Indices used to stream global memory into shared memory (coalesced).
  const int innerRowA = threadIdx.x / BK;
  const int innerColA = threadIdx.x % BK;
  constexpr int strideA = numThreads / BK;
  const int innerRowB = threadIdx.x / BN;
  const int innerColB = threadIdx.x % BN;
  constexpr int strideB = numThreads / BN;

  float acc[TM * TN] = {0.f};
  float regM[TM];
  float regN[TN];

  for (int bk = 0; bk < K; bk += BK) {
#pragma unroll
    for (int off = 0; off < BM; off += strideA)
      As[(innerRowA + off) * BK + innerColA] = A[(innerRowA + off) * K + innerColA];
#pragma unroll
    for (int off = 0; off < BK; off += strideB)
      Bs[(innerRowB + off) * BN + innerColB] = B[(innerRowB + off) * N + innerColB];
    __syncthreads();

    A += BK;
    B += BK * N;

#pragma unroll
    for (int dot = 0; dot < BK; ++dot) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + dot];
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      C[(threadRow * TM + i) * N + threadCol * TN + j] = acc[i * TN + j];
}

void gemm_register(int M, int N, int K, const float* A, const float* B,
                   float* C, cudaStream_t stream) {
  constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
  dim3 block(BM * BN / (TM * TN));  // 256
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_register_kernel<BM, BN, BK, TM, TN>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

}  // namespace ck
