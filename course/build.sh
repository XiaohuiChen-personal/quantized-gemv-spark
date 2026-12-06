#!/usr/bin/env bash
# Build for the course runner: `make` in the repository root writes build/bench,
# build/test and build/bandwidth. Extra arguments go to make (e.g. ARCH=-arch=sm_121
# on a machine without a GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found: install the CUDA toolkit or put it on PATH" >&2
    exit 1
fi
make "$@"
