# cudakit — a CUDA kernel library written from scratch

> **Languages:** **English** · [Português](README.pt-BR.md)

> GEMM, reductions, 2D convolution, softmax and layernorm implemented by hand in
> CUDA C++, **without using cuBLAS/cuDNN for the core logic** — and benchmarked
> against cuBLAS to show how close to the hardware you can get.

This project exists to answer a GPU systems interview question: *"do you know
**why** `torch.matmul` is fast, or do you just know how to call it?"*. Each
kernel is rewritten in successive versions, and every version attacks **one
specific GPU-architecture bottleneck** (global memory access, shared-memory
bandwidth, occupancy, bank conflicts, Tensor Cores). cuBLAS shows up only as the
**ruler** to measure against.

---

## TL;DR — what's inside

| Operation | What was implemented | GPU technique demonstrated |
|---|---|---|
| **GEMM** (`C = A·B`) | 5 versions: `naive → coalesced → shared-memory tiling → register blocking → Tensor Cores (WMMA)` | coalescing, tiling, register blocking, FP16/FP32 mixed precision |
| **Reductions** (sum, max) | grid-stride + block reduction | `__shfl_down_sync` (warp shuffle), `atomicCAS` for `atomicMax(float)` |
| **Conv2D** | `naive` vs `tiled` (shared-memory halo) | constant memory, data reuse via shared memory |
| **Softmax** | row-wise safe softmax | warp/block reductions, numerical stability (`x - max`) |
| **LayerNorm** | row-wise normalization + affine (γ, β) | two-pass mean/variance reduction |

Everything is validated against CPU reference implementations
(`tests/test_correctness.cu`) and measured by a harness that writes CSVs and
generates plots (GFLOP/s and GB/s vs your GPU's **theoretical peak**).

---

## Why this is impressive

- **It is not a wrapper.** The kernel math is written by hand. cuBLAS is only
  called in the benchmark, as the baseline to chase.
- **It shows the *journey*, not just the result.** The 5 GEMM versions make the
  isolated effect of each optimization visible — exactly the reasoning a
  performance engineer is expected to do.
- **It measures against the physical ceiling.** Benchmarks report GFLOP/s and the
  fraction of the GPU's theoretical FP32 peak and DRAM bandwidth, not loose
  numbers.
- **It is profilable.** Ready-made Nsight Compute/Systems scripts target exactly
  the metrics that explain each gain (coalescing, bank conflicts, occupancy, DRAM
  throughput).

---

## Repository layout

```
cudakit/
├── include/cudakit/        # public API + header-only helpers
│   ├── common.cuh          #   error checking, timer (cudaEvent), CPU refs
│   ├── warp_reduce.cuh     #   reduction primitives (warp shuffle)
│   ├── device_peak.cuh     #   theoretical-peak estimate (FP32 / bandwidth)
│   ├── gemm.cuh  reduce.cuh  conv2d.cuh  softmax.cuh  layernorm.cuh
├── src/
│   ├── gemm/                # gemm_naive / coalesced / smem / register / wmma
│   ├── reduce/  conv2d/  softmax/  layernorm/
├── bench/                   # 1 driver per operation (measures + writes CSV)
├── tests/                   # test_correctness.cu  +  device_info.cu
├── scripts/                 # run_benchmarks.sh, plot_results.py, profile_nsight.sh
├── docs/                    # OPTIMIZATIONS.md (the why)  +  PROFILING.md (Nsight)
├── results/                 # locally generated CSVs and PNGs (git-ignored)
├── CMakeLists.txt  Makefile
```

---

## Requirements

- **NVIDIA GPU** with Compute Capability ≥ 6.0 (≥ **7.0** for the WMMA/Tensor-Core version).
- **CUDA Toolkit ≥ 11.0** (uses `cublasGemmEx` with `CUBLAS_COMPUTE_32F`).
- CMake ≥ 3.24 (to auto-detect the arch via `native`) **or** `make`.
- Python 3 + `matplotlib` (only for the plots).
- Optional: **Nsight Compute** (`ncu`) and **Nsight Systems** (`nsys`) for profiling.

---

## Build & run

```bash
# 1) build (CMake auto-detects your GPU's architecture)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2) inspect the GPU and its theoretical peaks
./build/device_info

# 3) check correctness (compares each kernel against the CPU reference)
./build/tests

# 4) run all benchmarks -> writes results/*.csv
bash scripts/run_benchmarks.sh

# 5) generate the plots -> results/*.png
python3 scripts/plot_results.py
```

Without CMake:

```bash
make             # builds into ./bin (use ARCH=sm_86 if -arch=native fails)
make info        # device_info
make test        # correctness
make bench       # benchmarks
make plots       # plots
```

Profiling with Nsight (optional):

```bash
bash scripts/profile_nsight.sh 4096     # generates results/*.ncu-rep and an nsys timeline
```

---

## The GEMM optimization journey

This is the core of the project. Computing `C(M×N) = A(M×K)·B(K×N)` performs
`2·M·N·K` FLOPs while reading only `(M·K + K·N)` elements — i.e. an operation
with **very high potential arithmetic intensity**, but the naive implementation
wastes almost all of it on memory traffic. The five versions close that gap step
by step.

| Version | File | What changes | Bottleneck it attacks |
|---|---|---|---|
| **v1 naive** | [gemm_naive.cu](src/gemm/gemm_naive.cu) | 1 thread per output; `threadIdx.x → row` | none — it's the baseline (**uncoalesced** access) |
| **v2 coalesced** | [gemm_coalesced.cu](src/gemm/gemm_coalesced.cu) | remap threads so `threadIdx.x → column` | **coalescing**: a warp reads 128 contiguous B |
| **v3 shared tiling** | [gemm_smem.cu](src/gemm/gemm_smem.cu) | tiles of A and B in shared memory | **DRAM bandwidth**: reuses each element `BS×` |
| **v4 register blocking** | [gemm_register.cu](src/gemm/gemm_register.cu) | each thread computes an `8×8` register tile | **shared-memory bandwidth** (load:FMA ratio drops to 1:4) |
| **v5 Tensor Cores** | [gemm_wmma.cu](src/gemm/gemm_wmma.cu) | WMMA `16×16×16`, FP16 in / FP32 acc | uses the **dedicated** matmul hardware |

The detailed **why** behind each step (coalescing numbers, the arithmetic-
intensity computation, the **bank conflict** problem, and the register-blocking
model) lives in **[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)**.

One-line summary per version:

- **v1 → v2 (coalescing):** same arithmetic, only the thread→data mapping
  changes. In v1 the 32 threads of a warp land on 32 different rows (32 memory
  transactions); in v2 they land on 32 contiguous columns (1 transaction of
  128 B). Global load efficiency jumps from ~1/32 to ~1.
- **v2 → v3 (shared memory):** without tiling, each A/B element is re-read from
  DRAM once per output. With a `BS×BS` tile in shared memory it is read once per
  `BS` outputs → arithmetic intensity grows ~`BS×` and the kernel leaves the DRAM
  bandwidth wall.
- **v3 → v4 (register blocking):** in v3 each FMA still costs 2 shared-memory
  loads. Making each thread compute a `TM×TN=8×8` micro-tile in registers spends
  `TM+TN=16` smem loads to produce `TM·TN=64` FMAs — a load:FMA ratio of **1:4**.
  This is where the kernel finally becomes *compute-bound*.
- **v4 → v5 (Tensor Cores):** the Tensor Cores execute a `16×16×16` matrix
  multiply-accumulate per instruction, in FP16 with FP32 accumulation. This is
  the mixed precision actually used in transformer training/inference.

### What to expect from the numbers (orders of magnitude)

> ⚠️ **The real numbers come from running `make bench` on your GPU** — they
> depend on the model (SMs, clock, bandwidth). The table below is
> **illustrative**, in the order of magnitude typically reported in the
> literature for FP32 GEMM on Ampere/Ada GPUs, just so you can tell whether your
> result is sane. These are **not** measurements from this repository.

| Version | % of cuBLAS SGEMM (typical) | Why |
|---|---|---|
| naive | ~1–3% | uncoalesced access dominates everything |
| coalesced | ~8–15% | fixes coalescing, but still *DRAM-bound* |
| shared tiling | ~25–40% | data reuse; now limited by smem bandwidth |
| register blocking | ~60–80% | *compute-bound*; close to cuBLAS without Tensor Cores |
| WMMA vs cuBLAS-TC | ~50–70% | didactic TC version; missing smem staging to close the gap |

Reaching ~60–80% of cuBLAS with a hand-written FP32 kernel is the expected result
for stopping at *register blocking* (Simon Boehm's reference blog reaches ~93%
with a few more steps: *vectorized loads*, *warptiling*, *double buffering* —
listed under "Next steps").

---

## The other operations

### Reductions (sum, max) — [src/reduce/reduce.cu](src/reduce/reduce.cu)
Reducing a vector is the "hello world" of doing GPU parallelism right. Instead of
shared memory + `__syncthreads` at every step, we use **warp shuffle**
(`__shfl_down_sync`): the 32 lanes of a warp exchange registers directly through
the register file, with no smem and no barrier. The pattern is: *grid-stride
loop* → intra-warp reduction → 1 partial per warp in smem → reduce partials in
warp 0 → `atomicAdd`/`atomicMax` into the global result. Since there is no native
`atomicMax` for `float`, it is built with `atomicCAS` over the bit pattern.
Reductions are **memory-bound**, so the benchmark reports **GB/s vs the DRAM
peak**.

### 2D convolution — [src/conv2d/conv2d.cu](src/conv2d/conv2d.cu)
Two versions: `naive` (1 thread per output pixel, filter in **constant memory** —
cached and broadcast to the warp) and `tiled`, which loads the input tile **+
halo** into shared memory once per block. In the naive kernel each input pixel is
re-read `R×S` times from DRAM; in the tiled one, ~once. The tiled win **grows
with filter size** — visible in the `conv2d_gflops.png` plot.

### Softmax — [src/softmax/softmax.cu](src/softmax/softmax.cu)
Row-wise safe softmax (1 block = 1 row). Three light passes using the warp
reductions: (1) row maximum, (2) `Σ exp(x − max)`, (3) write
`exp(x − max) / Σ`. Subtracting the max before `exp` is what prevents overflow to
`+inf` with large logits — the difference between the textbook softmax and the
one that runs in production.

### LayerNorm — [src/layernorm/layernorm.cu](src/layernorm/layernorm.cu)
Row-wise normalization with optional affine params (γ, β). Mean and variance come
from two block reductions. I use the **two-pass** formulation (`var = E[(x−μ)²]`)
instead of the `E[x²]−E[x]²` shortcut: it costs one extra read of the row but is
far more numerically stable (the shortcut suffers catastrophic cancellation for
large-magnitude inputs).

---

## Results and benchmarks

The harness (`scripts/run_benchmarks.sh`) runs every driver and writes CSVs into
`results/`. `scripts/plot_results.py` turns the CSVs into PNGs:

| File | Content |
|---|---|
| `results/gemm_gflops.png` | GFLOP/s vs size, per kernel, with the **theoretical FP32 peak** line |
| `results/gemm_pct_cublas.png` | % of cuBLAS reached by each version at the largest size |
| `results/reduce_bandwidth.png` | reduction GB/s vs the **DRAM bandwidth peak** |
| `results/conv2d_gflops.png` | naive vs tiled, per image/filter configuration |
| `results/transformer_bw.png` | effective bandwidth of softmax and layernorm |

CSV schema (for re-analysis):

```
gemm.csv      : kernel,M,N,K,time_ms,gflops,pct_peak,pct_cublas
reduce.csv    : op,n,time_ms,gbps,pct_peak,abs_err
conv2d.csv    : kernel,H,W,R,S,time_ms,gflops
softmax.csv   : rows,cols,time_ms,gbps,pct_peak,max_abs
layernorm.csv : rows,cols,time_ms,gbps,pct_peak,max_abs
```

The **theoretical peak** used as reference comes from `device_info` /
`include/cudakit/device_peak.cuh`:

```
FP32 peak (GFLOP/s) = 2 × (FP32 cores/SM) × (# of SMs) × boost_clock(GHz)
DRAM peak (GB/s)    = 2 × mem_clock(Hz) × (bus_width / 8)
```

(The FP32 factor of 2 is the FMA; the DRAM one is double-data-rate transfer.)

> **Honesty note:** this repository was written and reviewed, but the final
> numbers must be generated **on your GPU** — I do not include fabricated
> measurements. Run steps 4–5 above and the plots/CSVs appear in `results/`. The
> ranges in the GEMM section are only sanity bounds.

---

## Performance analysis (occupancy, bandwidth, Nsight)

The document **[docs/PROFILING.md](docs/PROFILING.md)** shows:

- how to read **achieved occupancy** and why more occupancy is not always better
  (register blocking *lowers* occupancy on purpose and gets faster);
- the **roofline** model: why reductions/softmax/layernorm should hit DRAM
  bandwidth, and large GEMM should hit the FLOP peak;
- the exact `ncu` metrics that prove each optimization:
  - **coalescing** → `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio`
    (drops from ~32 to ~4 sectors/request between v1 and v2);
  - **bank conflicts** → `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`;
  - **compute/DRAM throughput** → `sm__throughput...` and `gpu__dram_throughput...`;
  - **occupancy** → `sm__warps_active.avg.pct_of_peak_sustained_active`.

`scripts/profile_nsight.sh` already fires `ncu` with these metrics for each GEMM
kernel and generates an `nsys` timeline.

---

## Limitations and next steps

Technical honesty also counts in an interview. What is **not** here yet:

- GEMM only with `alpha=1, beta=0`; v4/v5 require dimensions that are multiples of 128/16.
- The WMMA version is the didactic one (loads fragments straight from global
  memory). To close the gap with cuBLAS-TC it still needs: shared-memory tile
  *staging*, multiple fragments per warp, and *double buffering*.
- Paths to get near 90%+ of cuBLAS in FP32: **vectorized loads** (`float4`),
  **warptiling**, **double/triple buffering** of the smem pipeline, and
  *autotuning* of the tile parameters.
- Conv2D is *single-channel*; the natural next step is multi-channel NCHW and/or
  im2col+GEMM.

---

## References

- S. Boehm — *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*.
- NVIDIA — *CUDA C++ Programming Guide* (coalescing, shared memory, bank conflicts).
- NVIDIA — *Warp-Level Primitives* (`__shfl_*_sync`).
- NVIDIA — *Nsight Compute* Kernel Profiling Guide (metrics and sections).
- M. Harris — *Optimizing Parallel Reduction in CUDA*.

---

*Host/CPU code and comments in English (convention). The Portuguese README is at
[README.pt-BR.md](README.pt-BR.md). MIT License — see [LICENSE](LICENSE).*
