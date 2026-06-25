# ---------------------------------------------------------------------------
# Simple Makefile fallback (use CMake for the canonical build).
#
#   make            # build everything into ./bin
#   make bench      # run all benchmarks, write CSVs into ./results
#   make test       # run correctness tests
#   make plots      # generate GFLOPS/roofline plots from the CSVs
#   make info       # print GPU properties + estimated theoretical peak
#   make clean
#
# Override the target arch if `-arch=native` is unsupported by your nvcc:
#   make ARCH=sm_86
# ---------------------------------------------------------------------------

NVCC      ?= nvcc
ARCH      ?= native
NVCCFLAGS := -std=c++17 -O3 --use_fast_math -lineinfo -arch=$(ARCH) -Iinclude
LDLIBS    := -lcublas

BIN := bin
SRC := $(wildcard src/*/*.cu)

BENCHES := bench_gemm bench_reduce bench_conv2d bench_softmax bench_layernorm
TOOLS   := tests device_info

ALL := $(addprefix $(BIN)/,$(BENCHES) $(TOOLS))

.PHONY: all bench test plots info clean dirs

all: dirs $(ALL)

dirs:
	@mkdir -p $(BIN) results

$(BIN)/bench_%: bench/bench_%.cu $(SRC) | dirs
	$(NVCC) $(NVCCFLAGS) $< $(SRC) -o $@ $(LDLIBS)

$(BIN)/tests: tests/test_correctness.cu $(SRC) | dirs
	$(NVCC) $(NVCCFLAGS) $< $(SRC) -o $@ $(LDLIBS)

$(BIN)/device_info: tests/device_info.cu | dirs
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDLIBS)

bench: all
	@bash scripts/run_benchmarks.sh

test: $(BIN)/tests
	@./$(BIN)/tests

info: $(BIN)/device_info
	@./$(BIN)/device_info

plots:
	@python3 scripts/plot_results.py

clean:
	rm -rf $(BIN)
