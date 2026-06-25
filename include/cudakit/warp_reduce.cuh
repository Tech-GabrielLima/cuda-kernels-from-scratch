// warp_reduce.cuh — device-side reduction primitives built on warp-shuffle
// intrinsics. Reused by the reduction, softmax and layernorm kernels.
//
// Warp shuffles (__shfl_down_sync) let the 32 lanes of a warp exchange
// registers directly through the register file — no shared memory, no
// __syncthreads, no bank conflicts. A full block reduction is then just:
// reduce within each warp -> write one partial per warp to a tiny smem buffer
// -> reduce those partials in the first warp.
#pragma once

#include <cuda_runtime.h>
#include <cfloat>

namespace ck {

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float warpReduceSum(float v) {
#pragma unroll
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    v += __shfl_down_sync(kFullMask, v, offset);
  return v;
}

__device__ __forceinline__ float warpReduceMax(float v) {
#pragma unroll
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, offset));
  return v;
}

// Block-wide sum. Returns the full result in thread 0 (others get partials).
__device__ __forceinline__ float blockReduceSum(float v) {
  __shared__ float partials[32];  // one slot per warp (max 1024 threads)
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;

  v = warpReduceSum(v);
  if (lane == 0) partials[wid] = v;
  __syncthreads();

  const int nWarps = (blockDim.x + warpSize - 1) / warpSize;
  v = (lane < nWarps) ? partials[lane] : 0.f;
  if (wid == 0) v = warpReduceSum(v);
  return v;
}

// Block-wide max. Returns the full result in thread 0.
__device__ __forceinline__ float blockReduceMax(float v) {
  __shared__ float partials[32];
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;

  v = warpReduceMax(v);
  if (lane == 0) partials[wid] = v;
  __syncthreads();

  const int nWarps = (blockDim.x + warpSize - 1) / warpSize;
  v = (lane < nWarps) ? partials[lane] : -FLT_MAX;
  if (wid == 0) v = warpReduceMax(v);
  return v;
}

// atomicMax for floats (no native instruction): CAS on the bit pattern.
__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
  int* iaddr = reinterpret_cast<int*>(addr);
  int old = *iaddr, assumed;
  do {
    assumed = old;
    old = atomicCAS(iaddr, assumed,
                    __float_as_int(fmaxf(val, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}

}  // namespace ck
