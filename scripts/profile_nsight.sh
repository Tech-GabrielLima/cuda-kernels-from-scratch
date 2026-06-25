#!/usr/bin/env bash
# profile_nsight.sh — drive Nsight Compute (ncu) and Nsight Systems (nsys) on
# the GEMM kernels. Captures the exact counters discussed in the README:
# global-load coalescing, shared-memory bank conflicts, achieved occupancy,
# and compute/DRAM throughput as a % of peak.
#
#   bash scripts/profile_nsight.sh            # profile all GEMM kernels @ 4096
#   bash scripts/profile_nsight.sh 2048       # custom size
#
# Reports land in results/*.ncu-rep (open with `ncu-ui`) and a timeline in
# results/gemm_timeline.nsys-rep (open with `nsys-ui`).
set -euo pipefail
cd "$(dirname "$0")/.."

SIZE="${1:-4096}"
mkdir -p results

if   [ -x build/bench_gemm ]; then BENCH=build/bench_gemm
elif [ -x bin/bench_gemm   ]; then BENCH=bin/bench_gemm
else echo "build bench_gemm first (cmake/make)"; exit 1; fi

# Counters that explain *why* each optimisation works.
METRICS=\
"sm__throughput.avg.pct_of_peak_sustained_elapsed,"\
"gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,"\
"sm__warps_active.avg.pct_of_peak_sustained_active,"\
"l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,"\
"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,"\
"smsp__inst_executed.sum"

# --- one .ncu-rep per kernel ------------------------------------------------
# Each kernel runs once per size internally; --launch-count 1 grabs the first.
for K in naive coalesced smem register wmma; do
  echo "### profiling gemm_$K ###"
  ncu --target-processes all \
      --kernel-name "regex:.*${K}.*" \
      --launch-count 1 \
      --metrics "$METRICS" \
      --csv \
      -o "results/gemm_${K}" \
      "$BENCH" "$SIZE" || echo "  (ncu failed for $K — kernel name may differ; try 'ncu --list-sets')"
  echo
done

# A quick human-readable summary for the smem & register kernels.
echo "### summary (smem vs register) ###"
ncu --kernel-name "regex:.*(smem|register).*" --launch-count 2 \
    --set basic "$BENCH" "$SIZE" || true

# --- timeline (nsys) --------------------------------------------------------
echo "### nsys timeline ###"
nsys profile --stats=true -o results/gemm_timeline --force-overwrite true \
    "$BENCH" "$SIZE" || echo "  (nsys not available)"

echo
echo "Done. Inspect with:"
echo "  ncu-ui results/gemm_register.ncu-rep"
echo "  nsys-ui results/gemm_timeline.nsys-rep"
