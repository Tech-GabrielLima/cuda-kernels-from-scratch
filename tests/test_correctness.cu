// test_correctness.cu — validates every kernel against the CPU reference
// implementations in common.cuh. Exit code is non-zero if any test fails.
#include <cstdio>
#include <functional>
#include <vector>
#include <cuda_fp16.h>

#include "cudakit/common.cuh"
#include "cudakit/gemm.cuh"
#include "cudakit/reduce.cuh"
#include "cudakit/conv2d.cuh"
#include "cudakit/softmax.cuh"
#include "cudakit/layernorm.cuh"

using namespace ck;

static int g_fail = 0;

static void report(const char* name, const ErrStats& e, double atol) {
  const bool ok = e.max_abs <= atol;
  std::printf("[%s] %-26s max_abs=%.3e  max_rel=%.3e  (atol=%.1e)\n",
              ok ? "PASS" : "FAIL", name, e.max_abs, e.max_rel, atol);
  if (!ok) ++g_fail;
}

template <class T>
static T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

__global__ void f2h(const float* in, half* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}

// ---------------------------------------------------------------------------
static void test_gemm() {
  std::printf("\n--- GEMM (C = A*B, M=N=K=512) ---\n");
  const int M = 512, N = 512, K = 512;
  std::vector<float> A(M * K), B(K * N), Cref(M * N), Cgpu(M * N);
  fill_random(A, 1);
  fill_random(B, 2);
  gemm_ref(M, N, K, A.data(), B.data(), Cref.data());

  float* dA = dmalloc<float>(M * K);
  float* dB = dmalloc<float>(K * N);
  float* dC = dmalloc<float>(M * N);
  CUDA_CHECK(cudaMemcpy(dA, A.data(), sizeof(float) * M * K, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, B.data(), sizeof(float) * K * N, cudaMemcpyHostToDevice));

  auto run = [&](const char* name, std::function<void()> launch, double atol) {
    CUDA_CHECK(cudaMemset(dC, 0, sizeof(float) * M * N));
    launch();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(Cgpu.data(), dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost));
    report(name, compare(Cgpu, Cref), atol);
  };

  run("gemm_naive", [&] { gemm_naive(M, N, K, dA, dB, dC); }, 1e-2);
  run("gemm_coalesced", [&] { gemm_coalesced(M, N, K, dA, dB, dC); }, 1e-2);
  run("gemm_smem", [&] { gemm_smem(M, N, K, dA, dB, dC); }, 1e-2);
  run("gemm_register", [&] { gemm_register(M, N, K, dA, dB, dC); }, 1e-2);

  // Tensor Cores (FP16 inputs) — only on SM >= 7.0.
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major >= 7) {
    half* dAh = dmalloc<half>(M * K);
    half* dBh = dmalloc<half>(K * N);
    f2h<<<(M * K + 255) / 256, 256>>>(dA, dAh, (size_t)M * K);
    f2h<<<(K * N + 255) / 256, 256>>>(dB, dBh, (size_t)K * N);
    CUDA_CHECK(cudaDeviceSynchronize());
    // FP16 rounding => looser tolerance.
    CUDA_CHECK(cudaMemset(dC, 0, sizeof(float) * M * N));
    gemm_wmma(M, N, K, dAh, dBh, dC);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(Cgpu.data(), dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost));
    report("gemm_wmma (fp16)", compare(Cgpu, Cref), 1.0);
    cudaFree(dAh);
    cudaFree(dBh);
  } else {
    std::printf("[SKIP] gemm_wmma                 (needs SM >= 7.0)\n");
  }
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
}

// ---------------------------------------------------------------------------
static void test_reduce() {
  std::printf("\n--- Reductions (n = 1<<20) ---\n");
  const size_t n = 1u << 20;
  std::vector<float> x(n);
  fill_random(x, 7);
  const float sref = reduce_sum_ref(x.data(), n);
  const float mref = reduce_max_ref(x.data(), n);

  float* dx = dmalloc<float>(n);
  float* dout = dmalloc<float>(1);
  CUDA_CHECK(cudaMemcpy(dx, x.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

  float hsum = 0.f, hmax = 0.f;
  reduce_sum(dx, n, dout);
  CUDA_CHECK(cudaMemcpy(&hsum, dout, sizeof(float), cudaMemcpyDeviceToHost));
  reduce_max(dx, n, dout);
  CUDA_CHECK(cudaMemcpy(&hmax, dout, sizeof(float), cudaMemcpyDeviceToHost));

  report("reduce_sum", {std::fabs((double)hsum - sref), 0.0}, 1.0);
  report("reduce_max", {std::fabs((double)hmax - mref), 0.0}, 1e-6);
  cudaFree(dx);
  cudaFree(dout);
}

// ---------------------------------------------------------------------------
static void test_conv2d() {
  std::printf("\n--- Conv2D (130x130, 3x3 valid) ---\n");
  const int H = 130, W = 130, R = 3, S = 3;
  const int OH = H - R + 1, OW = W - S + 1;
  std::vector<float> in(H * W), filt(R * S), ref(OH * OW), gpu(OH * OW);
  fill_random(in, 11);
  fill_random(filt, 13);
  conv2d_ref(in.data(), H, W, filt.data(), R, S, ref.data());

  float* din = dmalloc<float>(H * W);
  float* dfilt = dmalloc<float>(R * S);
  float* dout = dmalloc<float>(OH * OW);
  CUDA_CHECK(cudaMemcpy(din, in.data(), sizeof(float) * H * W, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dfilt, filt.data(), sizeof(float) * R * S, cudaMemcpyHostToDevice));

  conv2d_naive(din, H, W, dfilt, R, S, dout);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(gpu.data(), dout, sizeof(float) * OH * OW, cudaMemcpyDeviceToHost));
  report("conv2d_naive", compare(gpu, ref), 1e-3);

  conv2d_tiled(din, H, W, dfilt, R, S, dout);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(gpu.data(), dout, sizeof(float) * OH * OW, cudaMemcpyDeviceToHost));
  report("conv2d_tiled", compare(gpu, ref), 1e-3);

  cudaFree(din);
  cudaFree(dfilt);
  cudaFree(dout);
}

// ---------------------------------------------------------------------------
static void test_softmax() {
  std::printf("\n--- Softmax (64 x 1024) ---\n");
  const int rows = 64, cols = 1024;
  std::vector<float> x(rows * cols), ref(rows * cols), gpu(rows * cols);
  fill_random(x, 17, -10.f, 10.f);  // wide range to exercise the safe-softmax
  softmax_ref(x.data(), rows, cols, ref.data());

  float* dx = dmalloc<float>(rows * cols);
  float* dy = dmalloc<float>(rows * cols);
  CUDA_CHECK(cudaMemcpy(dx, x.data(), sizeof(float) * rows * cols, cudaMemcpyHostToDevice));
  softmax_rows(dx, rows, cols, dy);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(gpu.data(), dy, sizeof(float) * rows * cols, cudaMemcpyDeviceToHost));
  report("softmax_rows", compare(gpu, ref), 1e-4);
  cudaFree(dx);
  cudaFree(dy);
}

// ---------------------------------------------------------------------------
static void test_layernorm() {
  std::printf("\n--- LayerNorm (64 x 1024) ---\n");
  const int rows = 64, cols = 1024;
  const float eps = 1e-5f;
  std::vector<float> x(rows * cols), g(cols), b(cols), ref(rows * cols), gpu(rows * cols);
  fill_random(x, 19, -5.f, 5.f);
  fill_random(g, 23, 0.5f, 1.5f);
  fill_random(b, 29, -0.5f, 0.5f);
  layernorm_ref(x.data(), rows, cols, g.data(), b.data(), eps, ref.data());

  float* dx = dmalloc<float>(rows * cols);
  float* dy = dmalloc<float>(rows * cols);
  float* dg = dmalloc<float>(cols);
  float* db = dmalloc<float>(cols);
  CUDA_CHECK(cudaMemcpy(dx, x.data(), sizeof(float) * rows * cols, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dg, g.data(), sizeof(float) * cols, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), sizeof(float) * cols, cudaMemcpyHostToDevice));
  layernorm_rows(dx, rows, cols, dg, db, eps, dy);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(gpu.data(), dy, sizeof(float) * rows * cols, cudaMemcpyDeviceToHost));
  report("layernorm_rows (affine)", compare(gpu, ref), 1e-3);
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dg);
  cudaFree(db);
}

int main() {
  std::printf("cudakit — correctness tests\n");
  test_gemm();
  test_reduce();
  test_conv2d();
  test_softmax();
  test_layernorm();
  std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED",
              g_fail, g_fail == 1 ? "" : "s");
  return g_fail == 0 ? 0 : 1;
}
