// bench_reduce.cu — reductions are memory-bound, so the figure of merit is
// achieved DRAM bandwidth (GB/s) and its fraction of the theoretical peak.
#include <functional>
#include <vector>

#include "cudakit/reduce.cuh"
#include "bench_util.cuh"

using namespace ck;

int main() {
  print_device_banner();
  const DevicePeak peak = query_peak(0);
  const std::vector<size_t> sizes = {1u << 20, 1u << 22, 1u << 24, 1u << 26};

  FILE* csv = open_csv("results/reduce.csv", "op,n,time_ms,gbps,pct_peak,abs_err");
  std::printf("  %-10s %12s %10s %10s %8s %10s\n", "op", "n", "time(ms)",
              "GB/s", "%peak", "abs_err");

  for (size_t n : sizes) {
    std::vector<float> h(n);
    fill_random(h, 5);
    const float sref = reduce_sum_ref(h.data(), n);
    const float mref = reduce_max_ref(h.data(), n);

    float *d, *dout;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    const double bytes = (double)n * sizeof(float);

    auto measure = [&](const char* op, std::function<void()> fn, float ref) {
      fn();
      CUDA_CHECK_LAST();
      float out = 0.f;
      CUDA_CHECK(cudaMemcpy(&out, dout, sizeof(float), cudaMemcpyDeviceToHost));
      const double err = std::fabs((double)out - (double)ref);
      const double ms = time_ms(fn, 30, 5);
      const double gbps = bytes / (ms * 1e6);
      const double pct = 100.0 * gbps / peak.dram_gbs;
      std::printf("  %-10s %12zu %10.4f %10.1f %7.1f%% %10.2e\n", op, n, ms, gbps,
                  pct, err);
      std::fprintf(csv, "%s,%zu,%.5f,%.2f,%.2f,%.3e\n", op, n, ms, gbps, pct, err);
    };

    measure("sum", [&] { reduce_sum(d, n, dout); }, sref);
    measure("max", [&] { reduce_max(d, n, dout); }, mref);

    cudaFree(d);
    cudaFree(dout);
  }
  std::fclose(csv);
  std::printf("\nwrote results/reduce.csv\n");
  return 0;
}
