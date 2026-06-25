// bench_gemm.cu — benchmark the five GEMM kernels against cuBLAS.
//
// For each square size it reports time, achieved GFLOP/s, the fraction of the
// GPU's theoretical FP32 peak, and the fraction of cuBLAS SGEMM throughput;
// results are also written to results/gemm.csv for plotting. The FP16/Tensor-
// Core kernel is compared against cuBLAS run in Tensor-Core mode (GemmEx).
//
// Usage: ./bench_gemm [size1 size2 ...]   (defaults to 256..4096)
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <functional>
#include <string>
#include <vector>

#include "cudakit/gemm.cuh"
#include "bench_util.cuh"

using namespace ck;

__global__ void f2h_kernel(const float* in, half* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}

struct Row {
  std::string name;
  double ms, gflops, max_abs;
  bool fp16;
};

int main(int argc, char** argv) {
  print_device_banner();
  const DevicePeak peak = query_peak(0);

  std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
  }

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  FILE* csv = open_csv("results/gemm.csv",
                       "kernel,M,N,K,time_ms,gflops,pct_peak,pct_cublas");

  for (int Sz : sizes) {
    const int M = Sz, N = Sz, K = Sz;
    const size_t na = (size_t)M * K, nb = (size_t)K * N, nc = (size_t)M * N;
    const double flops = 2.0 * M * N * K;

    std::vector<float> hA(na), hB(nb), ref(nc), got(nc);
    fill_random(hA, 1);
    fill_random(hB, 2);

    float *dA, *dB, *dC, *dRef;
    half *dAh, *dBh;
    CUDA_CHECK(cudaMalloc(&dA, na * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, nc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, nc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dAh, na * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dBh, nb * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), na * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    f2h_kernel<<<(na + 255) / 256, 256>>>(dA, dAh, na);
    f2h_kernel<<<(nb + 255) / 256, 256>>>(dB, dBh, nb);
    CUDA_CHECK(cudaDeviceSynchronize());

    const float alpha = 1.f, beta = 0.f;

    // cuBLAS SGEMM (row-major C = A*B via the column-major swap trick) — this
    // is both the FP32 baseline and the ground truth for correctness.
    auto cublas_sgemm = [&](float* out) {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                               dB, N, dA, K, &beta, out, N));
    };
    cublas_sgemm(dRef);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ref.data(), dRef, nc * sizeof(float), cudaMemcpyDeviceToHost));

    auto bench = [&](std::function<void()> fn) -> double {
      int it = (int)(5e10 / flops);
      it = it < 3 ? 3 : (it > 50 ? 50 : it);
      return time_ms(fn, it, 2);
    };

    std::vector<Row> rows;
    auto add = [&](const char* name, std::function<void()> fn, bool fp16) {
      CUDA_CHECK(cudaMemset(dC, 0, nc * sizeof(float)));
      fn();
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(got.data(), dC, nc * sizeof(float), cudaMemcpyDeviceToHost));
      const double err = compare(got, ref).max_abs;
      const double ms = bench(fn);
      rows.push_back({name, ms, flops / (ms * 1e6), err, fp16});
    };

    add("cublas", [&] { cublas_sgemm(dC); }, false);
    add("naive", [&] { gemm_naive(M, N, K, dA, dB, dC); }, false);
    add("coalesced", [&] { gemm_coalesced(M, N, K, dA, dB, dC); }, false);
    add("smem", [&] { gemm_smem(M, N, K, dA, dB, dC); }, false);
    add("register", [&] { gemm_register(M, N, K, dA, dB, dC); }, false);

    // Tensor-Core comparison (only meaningful on SM >= 7.0).
    if (peak.major >= 7) {
      add("cublas_tc",
          [&] {
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dBh,
                CUDA_R_16F, N, dAh, CUDA_R_16F, K, &beta, dC, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          },
          true);
      add("wmma", [&] { gemm_wmma(M, N, K, dAh, dBh, dC); }, true);
    }

    // cuBLAS SGEMM throughput for this size = the "100%" reference.
    double cublas_gflops = 1.0;
    for (auto& r : rows)
      if (r.name == "cublas") cublas_gflops = r.gflops;

    std::printf("== %d x %d x %d ==\n", M, N, K);
    std::printf("  %-11s %10s %10s %8s %9s %10s\n", "kernel", "time(ms)",
                "GFLOP/s", "%peak", "%cuBLAS", "max_abs");
    for (auto& r : rows) {
      const double pct_peak = 100.0 * r.gflops / peak.fp32_gflops;
      const double pct_cublas = 100.0 * r.gflops / cublas_gflops;
      std::printf("  %-11s %10.3f %10.1f %7.1f%% %8.1f%% %10.2e\n",
                  r.name.c_str(), r.ms, r.gflops, pct_peak, pct_cublas, r.max_abs);
      std::fprintf(csv, "%s,%d,%d,%d,%.5f,%.2f,%.2f,%.2f\n", r.name.c_str(), M, N,
                   K, r.ms, r.gflops, pct_peak, pct_cublas);
    }
    std::printf("\n");

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    cudaFree(dAh); cudaFree(dBh);
  }

  std::fclose(csv);
  cublasDestroy(handle);
  std::printf("wrote results/gemm.csv\n");
  return 0;
}
