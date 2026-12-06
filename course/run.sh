#!/usr/bin/env bash
# Run one part of the project for the course runner: ./run.sh MODE (default: test)
#
#   test       CUDA unit tests (build/test): every kernel on awkward shapes, exact one-hot
#              checks and mutation tests; then the Python quantizer tests if NumPy is
#              installed. Ends with "ALL TESTS PASSED".
#   bandwidth  1 GiB read-only and copy bandwidth reference (build/bandwidth).
#   bench      one quick benchmark pass (the kernel ladder) over the exported Qwen3.5-4B
#              matrices, CSV in build/run_bench.csv. Needs `make data` first, which
#              downloads the 9.3 GB model (README.md, "Data").
#
# The measurements in results/ came from scripts/run_stage.sh (README.md).
set -euo pipefail
cd "$(dirname "$0")/.."

need() {
    if [[ ! -x "$1" ]]; then
        echo "$1 not found: run course/build.sh first" >&2
        exit 1
    fi
}

# OpenMP threads of the CPU reference must not spin during GPU timing: on the DGX Spark
# the CPU and the GPU share the memory bus (same setting as the Makefile).
export OMP_WAIT_POLICY=PASSIVE

mode="${1:-test}"
case "$mode" in
    test)
        need build/test
        ./build/test
        if python3 -c "import numpy" >/dev/null 2>&1; then
            python3 scripts/test_quantize.py
        else
            echo "NumPy not installed: skipped the Python quantizer tests (scripts/test_quantize.py)"
        fi
        ;;
    bandwidth)
        need build/bandwidth
        ./build/bandwidth
        ;;
    bench)
        need build/bench
        if [[ ! -f data/gate.bf16.bin ]]; then
            echo "data/gate.bf16.bin not found: download the model and run 'make data'" \
                 "first (README.md, \"Data\")" >&2
            exit 1
        fi
        ./build/bench --mode quick --out build/run_bench.csv
        ;;
    *)
        echo "usage: $0 [test|bandwidth|bench]" >&2
        exit 2
        ;;
esac
