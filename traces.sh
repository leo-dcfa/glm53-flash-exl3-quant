#!/bin/bash
# Calibration and test traces from a model served behind an OpenAI-compatible API (the source model, or a good
# quant of it): the model answers exllamav3's prompt sets, and its answers become
#   cal   -> $TRACES/cal_trace.json + .safetensors (250 rows x 2048 tokens; the trace and mix variants)
#   eval  -> $TRACES/eval_general.json, eval_tools.json (held-out test sets for qbench.sh)
# Usage: API_BASE=http://127.0.0.1:8888/v1 API_MODEL=<name> [SRC=..] [TAG=..] [CONC=6] traces.sh cal|eval|both
# Keep CONC below the server's concurrency limit (requests are retried on rejection otherwise). SRC supplies the
# tokenizer and chat template.
set -uo pipefail
. "$(dirname "$0")/config.sh"
WHAT=${1:-both}; CONC=${CONC:-6}; T=$TRACES; mkdir -p "$T"
: ${API_BASE:?} ${API_MODEL:?}
API=(--api_model $API_MODEL --api_base $API_BASE --api_key ${API_KEY:-none} --api_concurrency $CONC ${API_EXTRA:+--api_extra "$API_EXTRA"})
run() { local name=$1 tool=$2; shift 2
  docker rm -f exl3-$name >/dev/null 2>&1
  docker run --rm --name exl3-$name --network host -u $(id -u):$(id -g) -e HOME=/tmp -v "$SRC":/model:ro -v $T:/out $IMAGE \
    python $tool -m /model "$@" "${API[@]}" > "$Q/logs/$TAG-$name.log" 2>&1
  echo "$name exit $? -> $T"; }
case $WHAT in cal|both) run cal sc_trace.py -o /out/cal_trace.json ;; esac
case $WHAT in eval|both)
  run eval-general eval/qbench_prompts.py -o /out/eval_general.json --min_tokens 60000
  run eval-tools eval/qbench_prompts.py -o /out/eval_tools.json --domain tools --min_tokens 40000 ;; esac
echo "TRACES DONE"
