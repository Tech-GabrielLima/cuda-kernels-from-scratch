// gemm_wmma.cu — v5. Tensor Cores through the WMMA (warp matrix multiply
// accumulate) API.
//
// On Volta+ each warp can issue a 16x16x16 matrix multiply-accumulate as a
// single hardware instruction running on the Tensor Cores, which deliver
// several times the FP32-CUDA-core throughput. Inputs are FP16, accumulation
// is FP32 (the standard mixed-precision GEMM used inside transformers).
//
// Each warp owns one 16x16 output tile and marches along K in steps of 16,
// loading A/B fragments straight from global memory. This is the canonical
// "intro" Tensor-Core GEMM; staging tiles through shared memory and giving each
// warp several fragments would push it further toward cuBLAS's TC throughput.
//
// Requires M, N, K divisible by 16 and SM >= 7.0.
#include "cudakit/gemm.cuh"
#include <mma.h>

namespace ck {

constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;

__global__ void gemm_wmma_kernel(int M, int N, int K, const half* __restrict__ A,
                                 const half* __restrict__ B,
                                 float* __restrict__ C) {
#if __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  // Each warp computes one WMMA_M x WMMA_N output tile.
  const int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int warpN = blockIdx.y * blockDim.y + threadIdx.y;

  wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  const int aRow = warpM * WMMA_M;
  const int bCol = warpN * WMMA_N;
  if (aRow >= M || bCol >= N) return;

  for (int k = 0; k < K; k += WMMA_K) {
    // A is MxK row-major (leading dim K), B is KxN row-major (leading dim N).
    wmma::load_matrix_sync(a_frag, A + aRow * K + k, K);
    wmma::load_matrix_sync(b_frag, B + k * N + bCol, N);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }
  wmma::store_matrix_sync(C + aRow * N + bCol, c_frag, N, wmma::mem_row_major);
#else
  // Tensor Cores require SM >= 7.0; compiled out on older targets.
  (void)M; (void)N; (void)K; (void)A; (void)B; (void)C;
#endif
}

void gemm_wmma(int M, int N, int K, const half* A, const half* B, float* C,
               cudaStream_t stream) {
  // blockDim.x = 128 -> 4 warps along M; blockDim.y = 4 warps along N.
  dim3 block(128, 4);
  dim3 grid((M + (WMMA_M * 4) - 1) / (WMMA_M * 4),
            (N + (WMMA_N * 4) - 1) / (WMMA_N * 4));
  gemm_wmma_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

}  // namespace ck
