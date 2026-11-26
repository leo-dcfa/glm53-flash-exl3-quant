# Shared settings, sourced by every script. Each value can be set in the environment, or in local.env next to this
# file (git-ignored: your paths, image tag and node list stay out of the repository; see local.env.example).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$HERE/local.env" ] && . "$HERE/local.env"
Q=${QUANT_DIR:-$HOME/quant}                               # work dirs, logs, traces, logit caches, results
MODELS=${MODELS_DIR:-$HOME/models}                        # source models and finished quants
SRC=${SRC:-$MODELS/GLM-5.3-Flash-FP8-eb9eb208}            # the source model folder (see fetch.sh)
TAG=${TAG:-glm53-exl3-4bpw}                               # quant name: $MODELS/<TAG>-<variant>
IMAGE=${IMAGE:-exl3-quant:8c593e4e}                       # docker build -t exl3-quant:8c593e4e .
HF=${HF_CACHE:-$HOME/.cache/huggingface}                  # mounted read-only, for comparing Hugging Face snapshots
TRACES=${TRACES_DIR:-$Q/traces/$TAG}                      # traces.sh output: calibration and test traces
mkdir -p "$Q/logs"
