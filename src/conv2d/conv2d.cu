// conv2d.cu — single-channel 2D convolution (cross-correlation), valid padding.
//
// Two kernels:
//   conv2d_naive  — one thread per output pixel; the filter lives in constant
//                   memory (broadcast to every thread in a warp through the
//                   constant cache). Input pixels in the overlapping receptive
//                   fields are re-read from global memory many times.
//   conv2d_tiled  — each block stages its input tile + halo into shared memory
//                   once, then all of its threads read their receptive fields
//                   from smem. Global traffic drops to ~one read per input
//                   pixel regardless of filter size.
#include "cudakit/conv2d.cuh"
#include "cudakit/common.cuh"

namespace ck {

// Filter in constant memory: cached and broadcast, ideal for read-only data
// that every thread accesses uniformly.
__constant__ float c_filter[kMaxFilter * kMaxFilter];

__global__ void conv2d_naive_kernel(const float* __restrict__ in, int H, int W,
                                    int R, int S, float* __restrict__ out) {
  const int OW = W - S + 1, OH = H - R + 1;
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= OW || oy >= OH) return;

  float acc = 0.f;
  for (int r = 0; r < R; ++r)
    for (int s = 0; s < S; ++s)
      acc += in[(oy + r) * W + (ox + s)] * c_filter[r * S + s];
  out[oy * OW + ox] = acc;
}

// Dynamic shared memory holds a (blockDim.y + R - 1) x (blockDim.x + S - 1)
// input tile (block footprint + halo).
__global__ void conv2d_tiled_kernel(const float* __restrict__ in, int H, int W,
                                    int R, int S, float* __restrict__ out) {
  extern __shared__ float tile[];
  const int bx = blockDim.x, by = blockDim.y;
  const int sw = bx + S - 1;  // shared-tile width
  const int sh = by + R - 1;  // shared-tile height
  const int ox0 = blockIdx.x * bx;  // output/input tile origin
  const int oy0 = blockIdx.y * by;

  // Cooperatively load the input tile (+ halo) into shared memory.
  for (int ly = threadIdx.y; ly < sh; ly += by)
    for (int lx = threadIdx.x; lx < sw; lx += bx) {
      const int gx = ox0 + lx, gy = oy0 + ly;
      tile[ly * sw + lx] = (gx < W && gy < H) ? in[gy * W + gx] : 0.f;
    }
  __syncthreads();

  const int OW = W - S + 1, OH = H - R + 1;
  const int ox = ox0 + threadIdx.x, oy = oy0 + threadIdx.y;
  if (ox >= OW || oy >= OH) return;

  float acc = 0.f;
  for (int r = 0; r < R; ++r)
    for (int s = 0; s < S; ++s)
      acc += tile[(threadIdx.y + r) * sw + (threadIdx.x + s)] * c_filter[r * S + s];
  out[oy * OW + ox] = acc;
}

static void upload_filter(const float* filt, int R, int S) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_filter, filt, sizeof(float) * R * S));
}

void conv2d_naive(const float* in, int H, int W, const float* filt, int R, int S,
                  float* out, cudaStream_t stream) {
  upload_filter(filt, R, S);
  const int OW = W - S + 1, OH = H - R + 1;
  dim3 block(16, 16);
  dim3 grid((OW + block.x - 1) / block.x, (OH + block.y - 1) / block.y);
  conv2d_naive_kernel<<<grid, block, 0, stream>>>(in, H, W, R, S, out);
}

void conv2d_tiled(const float* in, int H, int W, const float* filt, int R, int S,
                  float* out, cudaStream_t stream) {
  upload_filter(filt, R, S);
  const int OW = W - S + 1, OH = H - R + 1;
  dim3 block(16, 16);
  dim3 grid((OW + block.x - 1) / block.x, (OH + block.y - 1) / block.y);
  const size_t smem = sizeof(float) * (block.x + S - 1) * (block.y + R - 1);
  conv2d_tiled_kernel<<<grid, block, smem, stream>>>(in, H, W, R, S, out);
}

}  // namespace ck
