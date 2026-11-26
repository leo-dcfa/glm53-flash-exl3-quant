#!/bin/bash
# Count calibration tokens per routed expert (tools/coverage.py): the bundled calibration text, plus any calibration
# files given as name=path. Takes about 40 s per layer on one GB10 for 850k tokens; set COV_CHUNK_TOKENS to bound memory.
# Usage: [SRC=..] [TAG=..] coverage.sh [name=/path/cal.safetensors ...]   -> $QUANT_DIR/coverage/<TAG>.pt + report
set -euo pipefail
. "$(dirname "$0")/config.sh"
mkdir -p "$Q/coverage"; MOUNTS=(); ARGS=()
for spec in "$@"; do n=${spec%%=*}; p=${spec#*=}; MOUNTS+=(-v "$p:/cal/$n.safetensors:ro"); ARGS+=("$n=/cal/$n.safetensors"); done
RUN=(docker run --rm --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 -e COV_CHUNK_TOKENS=${COV_CHUNK_TOKENS:-500000} -v "$SRC":/src_model:ro
     -v "$Q/coverage":/out -v "$HERE":/src:ro "${MOUNTS[@]}" "$IMAGE")
"${RUN[@]}" python /src/tools/coverage.py /src_model /out/$TAG.pt "${ARGS[@]}"
"${RUN[@]}" python /src/tools/coverage_report.py /out/$TAG.pt | tee "$Q/coverage/$TAG.txt"
