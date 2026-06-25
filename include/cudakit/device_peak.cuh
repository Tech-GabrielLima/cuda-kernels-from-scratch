// device_peak.cuh — estimate a GPU's theoretical FP32 throughput and DRAM
// bandwidth from its runtime properties + a per-architecture cores/SM table.
// Header-only so both the benchmarks and the device_info tool can use it.
#pragma once

#include <cuda_runtime.h>
#include <cstring>

namespace ck {

// FP32 CUDA cores per SM, by compute capability (a fixed architectural value).
inline int cores_per_sm(int major, int minor) {
  switch (major * 10 + minor) {
    case 30: case 35: case 37: return 192;  // Kepler
    case 50: case 52: case 53: return 128;  // Maxwell
    case 60:                   return 64;   // Pascal GP100
    case 61: case 62:          return 128;  // Pascal GP10x
    case 70: case 72:          return 64;   // Volta
    case 75:                   return 64;   // Turing
    case 80:                   return 64;   // Ampere GA100
    case 86: case 87: case 89: return 128;  // Ampere GA10x / Ada
    case 90:                   return 128;  // Hopper
    default:                   return 128;  // newer: best guess
  }
}

struct DevicePeak {
  char name[256];
  int major, minor, sms, cores_sm;
  long cuda_cores;
  double clock_ghz;
  double fp32_gflops;  // theoretical FP32 peak (CUDA cores, no Tensor Cores)
  double dram_gbs;     // theoretical DRAM bandwidth
};

inline DevicePeak query_peak(int dev = 0) {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, dev);
  DevicePeak d{};
  std::strncpy(d.name, p.name, sizeof(d.name) - 1);
  d.major = p.major;
  d.minor = p.minor;
  d.sms = p.multiProcessorCount;
  d.cores_sm = cores_per_sm(p.major, p.minor);
  d.cuda_cores = (long)d.cores_sm * d.sms;
  d.clock_ghz = p.clockRate * 1e-6;  // clockRate is kHz
  d.fp32_gflops = 2.0 * d.cuda_cores * d.clock_ghz;  // 2 = FMA
  d.dram_gbs = 2.0 * (p.memoryClockRate * 1e3) * (p.memoryBusWidth / 8.0) / 1e9;
  return d;
}

}  // namespace ck
