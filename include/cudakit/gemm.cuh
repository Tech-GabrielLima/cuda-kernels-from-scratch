// gemm.cuh — single-precision GEMM (C = A*B, row-major) in five flavours,
// each one a deliberate optimisation step over the previous.
//
//   v1 gemm_naive       : one thread per output, non-coalesced global access
//   v2 gemm_coalesced   : remap threads so a warp writes a contiguous row span
//   v3 gemm_smem        : shared-memory tiling (classic blocked GEMM)
//   v4 gemm_register    : 2D register blocking (each thread computes TMxTN)
//   v5 gemm_wmma        : Tensor Cores via the WMMA API (FP16 in, FP32 acc)
//
// All launchers compute C(MxN) = A(MxK) * B(KxN), alpha=1, beta=0.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace ck {

void gemm_naive(int M, int N, int K, const float* A, const float* B, float* C,
                cudaStream_t stream = 0);

void gemm_coalesced(int M, int N, int K, const float* A, const float* B,
                    float* C, cudaStream_t stream = 0);

void gemm_smem(int M, int N, int K, const float* A, const float* B, float* C,
               cudaStream_t stream = 0);

// Requires M, N divisible by 128 and K divisible by 8.
void gemm_register(int M, int N, int K, const float* A, const float* B,
                   float* C, cudaStream_t stream = 0);

// Tensor Cores. Requires M, N, K divisible by 16 and SM >= 7.0.
// A, B are FP16; C accumulates in FP32.
void gemm_wmma(int M, int N, int K, const half* A, const half* B, float* C,
               cudaStream_t stream = 0);

}  // namespace ck
