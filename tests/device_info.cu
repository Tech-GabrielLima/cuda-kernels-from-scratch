// device_info.cu — print GPU properties and an estimate of the theoretical
// FP32 peak (GFLOP/s) and DRAM bandwidth (GB/s). Used to put benchmark numbers
// into context: "we reached X% of this GPU's peak".
#include <cstdio>
#include <cuda_runtime.h>

// FP32 CUDA cores per SM, indexed by compute capability. These are fixed
// per-architecture constants (not queryable at runtime).
static int cores_per_sm(int major, int minor) {
  switch (major * 10 + minor) {
    case 30: case 35: case 37: return 192;           // Kepler
    case 50: case 52: case 53: return 128;           // Maxwell
    case 60:                   return 64;            // Pascal GP100
    case 61: case 62:          return 128;           // Pascal GP10x
    case 70: case 72:          return 64;            // Volta
    case 75:                   return 64;            // Turing
    case 80:                   return 64;            // Ampere GA100
    case 86: case 87: case 89: return 128;           // Ampere GA10x / Ada
    case 90:                   return 128;           // Hopper
    default:                   return 128;           // newer: best guess
  }
}

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("No CUDA device found.\n");
    return 1;
  }
  for (int d = 0; d < n; ++d) {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, d);

    const int cps = cores_per_sm(p.major, p.minor);
    const double ghz = p.clockRate * 1e-6;  // clockRate is in kHz
    const long cores = (long)cps * p.multiProcessorCount;
    const double fp32_tflops = 2.0 * cores * ghz / 1000.0;  // 2 = FMA
    // DDR effective rate => factor 2; memoryClockRate is in kHz.
    const double bw_gbs =
        2.0 * (p.memoryClockRate * 1e3) * (p.memoryBusWidth / 8.0) / 1e9;

    std::printf("==================================================\n");
    std::printf("Device %d: %s\n", d, p.name);
    std::printf("  Compute capability     : %d.%d\n", p.major, p.minor);
    std::printf("  SMs                     : %d\n", p.multiProcessorCount);
    std::printf("  FP32 cores/SM (arch)    : %d  -> %ld CUDA cores\n", cps, cores);
    std::printf("  GPU boost clock         : %.0f MHz\n", ghz * 1000.0);
    std::printf("  Memory                  : %.1f GB, bus %d-bit @ %.0f MHz\n",
                p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.memoryBusWidth,
                p.memoryClockRate / 1e3);
    std::printf("  L2 cache                : %.1f MB\n", p.l2CacheSize / (1024.0 * 1024.0));
    std::printf("  Shared mem / block      : %zu KB\n", p.sharedMemPerBlock / 1024);
    std::printf("  Shared mem / SM         : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
    std::printf("  Registers / block       : %d\n", p.regsPerBlock);
    std::printf("  Max threads / block     : %d\n", p.maxThreadsPerBlock);
    std::printf("  Max threads / SM        : %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("  Warp size               : %d\n", p.warpSize);
    std::printf("  --------------------------------------------\n");
    std::printf("  Est. peak FP32 (CUDA cores): %.1f TFLOP/s\n", fp32_tflops);
    std::printf("  Est. peak DRAM bandwidth   : %.0f GB/s\n", bw_gbs);
    std::printf("  (Tensor-Core peak is several x higher; see your GPU's\n");
    std::printf("   datasheet for the FP16/TF32 figure.)\n");
  }
  std::printf("==================================================\n");
  return 0;
}
