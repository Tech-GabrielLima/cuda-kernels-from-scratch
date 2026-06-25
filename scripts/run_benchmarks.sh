#!/usr/bin/env bash
# run_benchmarks.sh — run every benchmark and collect CSVs + logs into results/.
# Works whether you built with CMake (./build) or the Makefile (./bin).
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results

# Locate the benchmark binaries.
if   [ -d build ]   && ls build/bench_gemm        >/dev/null 2>&1; then BIN=build
elif [ -d bin ]     && ls bin/bench_gemm          >/dev/null 2>&1; then BIN=bin
else
  echo "error: benchmark binaries not found."
  echo "Build first, e.g.:  cmake -B build && cmake --build build -j   (or: make)"
  exit 1
fi
echo "Using binaries in ./$BIN"

echo "== device_info =="
"./$BIN/device_info" | tee results/device_info.txt
echo

echo "== correctness tests =="
"./$BIN/tests" | tee results/tests.txt
echo

for b in gemm reduce conv2d softmax layernorm; do
  echo "== bench_$b =="
  "./$BIN/bench_$b" | tee "results/bench_$b.log"
  echo
done

echo "All benchmarks done. CSVs are in results/. Now run:"
echo "  python3 scripts/plot_results.py"
