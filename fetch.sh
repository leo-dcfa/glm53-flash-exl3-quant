#!/bin/bash
# Download a model from Hugging Face, pinned to a revision, into $MODELS/<name>-<rev8>: a plain folder (no symlinks,
# unlike the Hugging Face cache), so it mounts cleanly into containers. Usage: fetch.sh <org/repo> <revision> [name]
# On unified-memory machines a big download fills the page cache: keep it off a machine that is serving a model.
set -euo pipefail
. "$(dirname "$0")/config.sh"
REPO=${1:?org/repo}; REV=${2:?revision (commit sha)}; NAME=${3:-$(basename $REPO)}
OUT=$MODELS/$NAME-${REV:0:8}; mkdir -p "$OUT" "$Q/hfhome"
docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/hf -e HF_HOME=/hf -v "$Q/hfhome":/hf -v "$OUT":/out \
  nvcr.io/nvidia/pytorch:26.07-py3 bash -c "pip install -q --user 'huggingface_hub[hf_xet]==1.1.4' 2>&1 | grep -v WARN | tail -2
  /hf/.local/bin/hf download $REPO --revision $REV --local-dir /out --max-workers 8"
echo "FETCHED $OUT"
