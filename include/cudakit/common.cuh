// common.cuh — shared utilities: error checking, GPU timing, CPU reference
// implementations and numeric comparison helpers. Header-only.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <string>
#include <algorithm>

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s:%d: '%s' -> %s\n", __FILE__,         \
                   __LINE__, #call, cudaGetErrorString(err__));                \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// Check the error flag of the most recently launched kernel.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// cuBLAS check (only used in translation units that include <cublas_v2.h>).
// Defined as a macro so common.cuh itself does not need the cuBLAS header.
#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t st__ = (call);                                             \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
      std::fprintf(stderr, "cuBLAS error %s:%d: '%s' -> code %d\n", __FILE__,  \
                   __LINE__, #call, (int)st__);                                \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

namespace ck {

// ---------------------------------------------------------------------------
// GPU timing with CUDA events (measures device-side elapsed time, in ms).
// ---------------------------------------------------------------------------
struct GpuTimer {
  cudaEvent_t beg_, end_;
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&beg_));
    CUDA_CHECK(cudaEventCreate(&end_));
  }
  ~GpuTimer() {
    cudaEventDestroy(beg_);
    cudaEventDestroy(end_);
  }
  void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(beg_, s)); }
  void stop(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(end_, s)); }
  float elapsed_ms() {
    CUDA_CHECK(cudaEventSynchronize(end_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, beg_, end_));
    return ms;
  }
};

// Time a callable over `iters` iterations after `warmup` warmups.
// Returns the average milliseconds per iteration.
template <typename F>
float time_ms(F&& fn, int iters = 50, int warmup = 10) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  GpuTimer t;
  t.start();
  for (int i = 0; i < iters; ++i) fn();
  t.stop();
  return t.elapsed_ms() / iters;
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
inline void fill_random(std::vector<float>& v, unsigned seed = 1234,
                        float lo = -1.f, float hi = 1.f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (auto& x : v) x = dist(gen);
}

// Largest absolute and relative error between two host arrays.
struct ErrStats {
  double max_abs = 0.0;
  double max_rel = 0.0;
};

inline ErrStats compare(const std::vector<float>& a,
                        const std::vector<float>& b) {
  ErrStats e;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    double abs_err = std::fabs((double)a[i] - (double)b[i]);
    double denom = std::max(std::fabs((double)a[i]), std::fabs((double)b[i]));
    double rel_err = denom > 1e-8 ? abs_err / denom : abs_err;
    e.max_abs = std::max(e.max_abs, abs_err);
    e.max_rel = std::max(e.max_rel, rel_err);
  }
  return e;
}

inline bool allclose(const std::vector<float>& a, const std::vector<float>& b,
                     double rtol = 1e-2, double atol = 1e-3) {
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    double diff = std::fabs((double)a[i] - (double)b[i]);
    if (diff > atol + rtol * std::fabs((double)b[i])) return false;
  }
  return a.size() == b.size();
}

// ---------------------------------------------------------------------------
// CPU reference implementations (used by tests; small sizes only)
// ---------------------------------------------------------------------------

// Row-major C(MxN) = A(MxK) * B(KxN).
inline void gemm_ref(int M, int N, int K, const float* A, const float* B,
                     float* C) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += (double)A[m * K + k] * B[k * N + n];
      C[m * N + n] = (float)acc;
    }
}

inline float reduce_sum_ref(const float* x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += x[i];
  return (float)s;
}

inline float reduce_max_ref(const float* x, size_t n) {
  float m = -INFINITY;
  for (size_t i = 0; i < n; ++i) m = std::max(m, x[i]);
  return m;
}

// Valid 2D convolution (cross-correlation), single channel.
// in: HxW, filter: RxS, out: (H-R+1)x(W-S+1).
inline void conv2d_ref(const float* in, int H, int W, const float* filt, int R,
                       int S, float* out) {
  const int OH = H - R + 1, OW = W - S + 1;
  for (int oy = 0; oy < OH; ++oy)
    for (int ox = 0; ox < OW; ++ox) {
      double acc = 0.0;
      for (int r = 0; r < R; ++r)
        for (int s = 0; s < S; ++s)
          acc += (double)in[(oy + r) * W + (ox + s)] * filt[r * S + s];
      out[oy * OW + ox] = (float)acc;
    }
}

// Row-wise safe softmax over the last dimension. x: rows x cols.
inline void softmax_ref(const float* x, int rows, int cols, float* y) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float mx = -INFINITY;
    for (int c = 0; c < cols; ++c) mx = std::max(mx, xr[c]);
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += std::exp((double)xr[c] - mx);
    for (int c = 0; c < cols; ++c) yr[c] = (float)(std::exp((double)xr[c] - mx) / sum);
  }
}

// Row-wise LayerNorm with optional affine (gamma/beta may be null).
inline void layernorm_ref(const float* x, int rows, int cols, const float* gamma,
                          const float* beta, float eps, float* y) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += xr[c];
    mean /= cols;
    double var = 0.0;
    for (int c = 0; c < cols; ++c) {
      double d = xr[c] - mean;
      var += d * d;
    }
    var /= cols;
    double inv = 1.0 / std::sqrt(var + eps);
    for (int c = 0; c < cols; ++c) {
      double norm = (xr[c] - mean) * inv;
      float g = gamma ? gamma[c] : 1.f;
      float b = beta ? beta[c] : 0.f;
      yr[c] = (float)(norm * g + b);
    }
  }
}

}  // namespace ck
