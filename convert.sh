#!/bin/bash
# Quantise SRC to EXL3. Usage: [SRC=..] [TAG=..] [BITS=..|RECIPE=..] convert.sh <variant> [extra convert.py args]
#   BITS     one bits-per-weight target for every linear layer (--bits), or
#   RECIPE   a per-tensor recipe in this folder (default recipe-experts.yaml: 4 bpw routed experts, the rest 16)
#   HEAD_BITS / MTP_BITS / VISION_BITS   default 16 (unquantised)
# Output: $MODELS/<TAG>-<variant>; work dir $QUANT_DIR/work-<TAG>-<variant>; log: run it under nohup ... > log.
# Rerun the same command to resume after a stop.
# Variants (each changes one thing against base, so a score difference belongs to that change):
#   base          exllamav3 defaults: bundled calibration text, one shared expert Hessian per layer
#   trace         calibration from the model's own answers ($TRACES/cal_trace.safetensors, see traces.sh)
#   mix           bundled text + trace, 500 rows ($TRACES/cal_mix.safetensors, see make-mix.py)
#   mae, mae-e<eps>   per-expert Hessians weighted by routing (--moe_affinity_eps 0.01, or <eps>)
#   nosh          one factorisation per shared Hessian (--no-scaled_hessian)
#   norefit       no post-LDLQ scale refit                                      (patched, EXL3_NO_REFIT)
#   pooled        one gate/up input scale per MoE layer, no refit               (patched, EXL3_POOLED_SU)
#   pooled-refit  the same, with the refit                                      (patched)
#   base-s<n>     base with another sign-flip seed                              (patched, EXL3_SEED_OFFSET)
# Long option names only: NVIDIA's CUTLASS DSL in the PyTorch image parses sys.argv when it loads and reads a short
# "-hb" as "-h" (help), and the converter then exits 0 at the first MoE layer, looking finished.
set -euo pipefail
. "$(dirname "$0")/config.sh"
V=${1:?variant}; shift || true
OUT=$MODELS/$TAG-$V; WORK=${WORK_DIR:-$Q/work-$TAG-$V}
if [ -n "${BITS:-}" ]; then TARGET=(--bits $BITS); else TARGET=(--recipe /src/${RECIPE:-recipe-experts.yaml}); fi
BITARGS=(--head_bits ${HEAD_BITS:-16} --mtp_bits ${MTP_BITS:-16} --vision_bits ${VISION_BITS:-16})
PATCHED=0; ENVS=()
case $V in
  base)         VARGS=() ;;
  trace)        VARGS=(--cal_data /traces/cal_trace.safetensors) ;;
  mix)          VARGS=(--cal_data /traces/cal_mix.safetensors --cal_rows 500) ;;
  mae)          VARGS=(--moe_affinity_eps 0.01) ;;
  mae-e*)       VARGS=(--moe_affinity_eps ${V#mae-e}) ;;
  nosh)         VARGS=(--no-scaled_hessian) ;;
  norefit)      VARGS=(); PATCHED=1; ENVS=(-e EXL3_NO_REFIT=1) ;;
  pooled)       VARGS=(); PATCHED=1; ENVS=(-e EXL3_POOLED_SU=1 -e EXL3_NO_REFIT=1) ;;
  pooled-refit) VARGS=(); PATCHED=1; ENVS=(-e EXL3_POOLED_SU=1) ;;
  base-s*)      VARGS=(); PATCHED=1; ENVS=(-e EXL3_SEED_OFFSET=${V#base-s}) ;;
  *) echo "unknown variant $V"; exit 2 ;;
esac
mkdir -p "$OUT" "$WORK" "$TRACES"
# exllamav3's --codebook defaults to mul1 rather than "unset", so a bare --resume silently swaps a saved mcg for
# mul1 (one warning line). Pass the saved codebook back explicitly.
if [ -f "$WORK/args.json" ]; then
  CB=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["codebook"])' "$WORK/args.json")
  ARGS=(--work_dir /work --resume --codebook "$CB" --in_dir /src_model --out_dir /out)
else
  ARGS=(--in_dir /src_model --out_dir /out --work_dir /work "${TARGET[@]}" "${BITARGS[@]}" --codebook mcg "${VARGS[@]}" "$@")
fi
PATCH=()
if [ $PATCHED = 1 ]; then
  [ -f "$HERE/patches/quantize.py" ] || IMAGE=$IMAGE "$HERE/patches/build.sh"
  X=/opt/exllamav3/exllamav3
  PATCH=(-v "$HERE/patches/quantize.py:$X/modules/quant/exl3_lib/quantize.py:ro"
         -v "$HERE/patches/convert_model.py:$X/conversion/convert_model.py:ro" "${ENVS[@]}")
fi
docker rm -f exl3-convert-$V >/dev/null 2>&1 || true
exec docker run --name exl3-convert-$V --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$SRC":/src_model:ro -v "$OUT":/out -v "$WORK":/work -v "$TRACES":/traces:ro \
  -v "$HERE":/src:ro "${PATCH[@]}" "$IMAGE" python convert.py "${ARGS[@]}"
