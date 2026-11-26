#!/bin/bash
# Early quality check (the layer swap test): the source model with ONE layer's quantised tensors swapped in, vs the
# plain source, on wikitext (model_diff.py: KL divergence, top-1 agreement). Usage: [SRC=..] layerdiff.sh <layer> <label> <dir>
# <dir> holds that layer's EXL3 tensors: another quant's snapshot, or a converter's work-<variant>/qtensors/ folder.
# Builds a merged model folder (FP8 files linked in, plus one file with the layer's EXL3 experts); exllamav3 loads
# EXL3 tensors in preference to .weight, so only that layer's experts change. (model_diff's --override cannot be
# used here: with it, the FP8 release's split q/k/v projections no longer load.)
# Use the first quantised layer (layer 3 on GLM-5.3 Flash, the first MoE layer) and compare variants on the same
# layer only. One layer's KL also moves a lot with the random sign-flip seed: rerun with base-s<n> to see how much.
set -euo pipefail
. "$(dirname "$0")/config.sh"
L=${1:?layer}; LABEL=${2:?label}; QD=${3:?folder holding the EXL3 tensors of that layer}; REF=$SRC; ROWS=${ROWS:-8}
M=$Q/merged/$LABEL-$L; rm -rf $M; mkdir -p $M $Q/layerdiff
for f in $REF/*; do ln -s /fp8/$(basename $f) $M/; done
# Reproducible runs: EXL3 experts sum with atomics unless EXL3_MOE_RECON_DET=1 (noise on the quantised side only),
# and Triton autotunes per process unless its choices are cached on disk (otherwise the reference itself drifts
# from run to run). With both pinned, the same file scores the same to every digit.
mkdir -p $Q/triton-cache
RUN=(docker run --rm --gpus all --ipc host --ulimit memlock=-1 -e EXL3_MOE_RECON_DET=1 -e EXL3_MOE_FUSED_DET=1
     -e TRITON_CACHE_AUTOTUNING=1 -e TRITON_CACHE_DIR=$Q/triton-cache -v $REF:/fp8:ro
     -v $HF:$HF:ro -v $Q:$Q -v $QD:$QD:ro $IMAGE)
"${RUN[@]}" python -c "
import glob, json, re
from safetensors import safe_open
from safetensors.torch import save_file
pat = re.compile(r'(^|\.)layers\.$L\..*\.(trellis|suh|svh|su|sv|mcg|mul1)$')
out = {}
for f in glob.glob('$QD/*.safetensors'):
    with safe_open(f, 'pt') as s:
        for k in s.keys():
            if pat.search(k): out[k] = s.get_tensor(k)
assert out, 'no EXL3 tensors found for layer $L in $QD'
save_file(out, '$M/zz-layer$L-exl3.safetensors')
print('layer $L: wrote', len(out), 'tensors')
" 2>&1 | grep -E "wrote|Error|assert"
"${RUN[@]}" python eval/model_diff.py --model_a $M --model_b /fp8 --rows $ROWS --length 2048 2>&1 \
  | tr '\r' '\n' | grep -E "KL|perplexity|K = 1:|layers.$L |Traceback|Error" > $Q/layerdiff/$LABEL-$L.txt
echo "== $LABEL layer $L"; cat $Q/layerdiff/$LABEL-$L.txt
rm -rf $M
