// bench_softmax.cu — row-wise softmax. Memory-bound (it touches each element a
// few times), so we report effective DRAM bandwidth: bytes moved = read x + write y.
#include <vector>

#include "cudakit/softmax.cuh"
#include "bench_util.cuh"

using namespace ck;

int main() {
  print_device_banner();
  const DevicePeak peak = query_peak(0);
  // {rows, cols} — cols sweeps a transformer-like attention/logits width.
  const int configs[][2] = {{8192, 256}, {8192, 1024}, {8192, 4096}, {4096, 16384}};

  FILE* csv = open_csv("results/softmax.csv", "rows,cols,time_ms,gbps,pct_peak,max_abs");
  std::printf("  %8s %8s %10s %10s %8s %10s\n", "rows", "cols", "time(ms)",
              "GB/s", "%peak", "max_abs");

  for (auto& cfg : configs) {
    const int rows = cfg[0], cols = cfg[1];
    const size_t n = (size_t)rows * cols;
    std::vector<float> x(n), ref(n), got(n);
    fill_random(x, 17, -10.f, 10.f);
    softmax_ref(x.data(), rows, cols, ref.data());

    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    auto fn = [&] { softmax_rows(dx, rows, cols, dy); };
    fn();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(got.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    const double err = compare(got, ref).max_abs;

    const double ms = time_ms(fn, 30, 5);
    const double bytes = 2.0 * n * sizeof(float);  // read x + write y
    const double gbps = bytes / (ms * 1e6);
    const double pct = 100.0 * gbps / peak.dram_gbs;
    std::printf("  %8d %8d %10.4f %10.1f %7.1f%% %10.2e\n", rows, cols, ms, gbps, pct, err);
    std::fprintf(csv, "%d,%d,%.5f,%.2f,%.2f,%.3e\n", rows, cols, ms, gbps, pct, err);

    cudaFree(dx);
    cudaFree(dy);
  }
  std::fclose(csv);
  std::printf("\nwrote results/softmax.csv\n");
  return 0;
}
