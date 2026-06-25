cmake_minimum_required(VERSION 3.24)

# ---------------------------------------------------------------------------
# cudakit — a hand-written CUDA kernel library (GEMM, reductions, conv2d,
# softmax, layernorm) built from scratch, benchmarked against cuBLAS.
# ---------------------------------------------------------------------------
project(cudakit LANGUAGES CXX CUDA)

# Detect the architecture of the GPU actually installed in this machine.
# `native` requires CMake >= 3.24. Override on the command line with e.g.
#   cmake -DCMAKE_CUDA_ARCHITECTURES=80 ..   (A100)
#   cmake -DCMAKE_CUDA_ARCHITECTURES=86 ..   (RTX 30xx)
#   cmake -DCMAKE_CUDA_ARCHITECTURES=89 ..   (RTX 40xx)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Aggressive host + device optimisation; lineinfo lets Nsight Compute map
# SASS back to source without the overhead of full -G debug builds.
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)

# --- Core library --------------------------------------------------------
file(GLOB_RECURSE CUDAKIT_SRC CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cu")
add_library(cudakit STATIC ${CUDAKIT_SRC})
target_include_directories(cudakit PUBLIC "${CMAKE_SOURCE_DIR}/include")
# Each .cu is self-contained (device helpers are header-only/inlined), so no
# relocatable device code / separate device-link step is needed.

# --- Helper to declare an executable -------------------------------------
function(cudakit_exe name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE cudakit CUDA::cublas CUDA::cudart)
  target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/include")
endfunction()

# Benchmarks (linked against cuBLAS as the reference baseline)
cudakit_exe(bench_gemm       bench/bench_gemm.cu)
cudakit_exe(bench_reduce     bench/bench_reduce.cu)
cudakit_exe(bench_conv2d     bench/bench_conv2d.cu)
cudakit_exe(bench_softmax    bench/bench_softmax.cu)
cudakit_exe(bench_layernorm  bench/bench_layernorm.cu)

# Correctness tests
cudakit_exe(tests            tests/test_correctness.cu)

# Device introspection / theoretical-peak estimator
cudakit_exe(device_info      tests/device_info.cu)

message(STATUS "cudakit: building for CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
