// bench_conv2d.cu — naive vs shared-memory-tiled 2D convolution. The tiled
// kernel's win grows with filter size, because the naive kernel re-reads each
// input pixel R*S times from global memory while the tiled one reads it ~once.
#include <functional>
#include <string>
#include <vector>

#include "cudakit/conv2d.cuh"
#include "bench_util.cuh"

using namespace ck;

int main() {
  print_device_banner();
  // {image side, filter side}
  const int configs[][2] = {{1024, 3}, {1024, 5}, {2048, 3}, {2048, 7}, {4096, 3}};

  FILE* csv = open_csv("results/conv2d.csv", "kernel,H,W,R,S,time_ms,gflops");
  std::printf("  %-8s %6s %6s %10s %10s %10s\n", "kernel", "img", "filt",
              "time(ms)", "GFLOP/s", "speedup");

  for (auto& cfg : configs) {
    const int H = cfg[0], W = cfg[0], R = cfg[1], S = cfg[1];
    const int OH = H - R + 1, OW = W - S + 1;
    std::vector<float> in((size_t)H * W), filt((size_t)R * S);
    fill_random(in, 11);
    fill_random(filt, 13);
    const double flops = 2.0 * OH * OW * R * S;

    float *din, *dfilt, *dout;
    CUDA_CHECK(cudaMalloc(&din, (size_t)H * W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dfilt, (size_t)R * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)OH * OW * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(din, in.data(), (size_t)H * W * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dfilt, filt.data(), (size_t)R * S * sizeof(float), cudaMemcpyHostToDevice));

    double naive_ms = 0;
    auto run = [&](const char* name, std::function<void()> fn) {
      const double ms = time_ms(fn, 30, 5);
      if (std::string(name) == "naive") naive_ms = ms;
      const double gflops = flops / (ms * 1e6);
      const double speedup = naive_ms / ms;
      std::printf("  %-8s %6d %6d %10.4f %10.1f %9.2fx\n", name, H, R, ms, gflops, speedup);
      std::fprintf(csv, "%s,%d,%d,%d,%d,%.5f,%.2f\n", name, H, W, R, S, ms, gflops);
    };

    run("naive", [&] { conv2d_naive(din, H, W, dfilt, R, S, dout); });
    run("tiled", [&] { conv2d_tiled(din, H, W, dfilt, R, S, dout); });

    cudaFree(din);
    cudaFree(dfilt);
    cudaFree(dout);
  }
  std::fclose(csv);
  std::printf("\nwrote results/conv2d.csv\n");
  return 0;
}
