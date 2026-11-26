#!/bin/bash
# Score the source model (the reference), any other quants named in COMPARE, and every finished quant of ours
# ($MODELS/<TAG>-*) on the test sets with exllamav3's qbench: KL divergence against the reference, perplexity, and
# the reference's own noise floor. Reference logits are cached, so a rerun only scores what is new.
# Usage: [SRC=..] [TAG=..] [COMPARE="dir ..."] qbench.sh [wiki general tools]
#   wiki needs nothing; general and tools need the held-out traces from `traces.sh eval`.
#   COMPARE takes model folders, including Hugging Face cache snapshots (the cache is mounted at its own path).
set -euo pipefail
. "$(dirname "$0")/config.sh"
LC=${CACHE_DIR:-$Q/logit_cache/$TAG}; RD=${RESULTS_DIR:-$Q/results/$TAG}; TOK=${TOK:-/fp8}; COMPARE=${COMPARE:-}
mkdir -p $Q/qbench "$RD" "$LC"
inq() { echo "${1/#$Q//q}"; }                                    # host path under $Q -> container path
# Traces under $Q are read through the /q mount (qbench's cache key includes the trace path); elsewhere, at /traces
TR=$(inq "$TRACES"); TRM=(); [ "${TR#/q}" = "$TR" ] && { TR=/traces; TRM=(-v "$TRACES":/traces:ro); }
SETS=${*:-wiki general tools}
for set in $SETS; do
  y=$Q/qbench/$TAG-$set.yaml
  { echo "title: $TAG ($set)"
    if [ $set = wiki ]; then printf 'test_data:\n  source: wiki2\n  rows: 16\n  length: 2048\n  stride: 2048\ntokenizer:\n  source: %s\n  template: false\n' "$TOK"
    else echo "test_trace: $TR/eval_$set.json"; fi
    printf "logit_cache:\n  dir: %s/\n  max_size_gb: 150\nmodels:\n" "$(inq "$LC")"
    printf "  - label: reference (%s)\n    group: reference\n    engine: exllamav3\n    source: /fp8\n" "$(basename "$SRC")"
    for c in $COMPARE; do
      label=$(case $c in *models--*) echo $c | sed -E 's#.*/models--([^/]+)--([^/]+)/.*#\1/\2#';; *) basename $c;; esac)
      printf "  - label: %s\n    group: compare\n    engine: exllamav3\n    source: %s\n" "$label" "$c"; done
    for d in "$MODELS/$TAG"-*/; do d=${d%/}; [ -f "$d/config.json" ] || continue; v=${d##*/$TAG-}
      printf "  - label: ours %s\n    group: ours\n    engine: exllamav3\n    source: /ours/%s\n" "$v" "$(basename "$d")"; done
    printf "output:\n  results: %s/qb_%s.json\n  plot_kld_spread: %s/qb_%s_kld_spread.png\n" "$(inq "$RD")" $set "$(inq "$RD")" $set; } > "$y"
  echo "== $set ($(grep -c 'label:' "$y") models) $(date +%T)"
  docker rm -f exl3-qbench >/dev/null 2>&1 || true
  docker run --rm --name exl3-qbench --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$SRC":/fp8:ro -v "$HF":"$HF":ro -v "$MODELS":/ours:ro "${TRM[@]}" -v "$Q":/q \
    "$IMAGE" python eval/qbench.py "/q/qbench/$TAG-$set.yaml"
done
echo "QBENCH DONE $(date +%T)"
