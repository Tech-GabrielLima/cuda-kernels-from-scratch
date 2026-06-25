// bench_util.cuh — small helpers shared by the benchmark drivers: CSV output
// and a couple of formatting conveniences.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include "cudakit/common.cuh"
#include "cudakit/device_peak.cuh"

namespace ck {

inline FILE* open_csv(const std::string& path, const char* header) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "error: cannot open '%s' for writing\n", path.c_str());
    std::exit(EXIT_FAILURE);
  }
  std::fprintf(f, "%s\n", header);
  return f;
}

inline void print_device_banner() {
  DevicePeak d = query_peak(0);
  std::printf("GPU: %s (SM %d.%d, %d SMs, %ld CUDA cores @ %.2f GHz)\n", d.name,
              d.major, d.minor, d.sms, d.cuda_cores, d.clock_ghz);
  std::printf("Theoretical peaks: %.1f TFLOP/s FP32  |  %.0f GB/s DRAM\n\n",
              d.fp32_gflops / 1000.0, d.dram_gbs);
}

}  // namespace ck
