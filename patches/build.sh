#!/bin/bash
# Build the patched converter files that convert.sh mounts for the patched variants. The originals are copied out of
# the image (so the patch always matches the exllamav3 commit the image was built from), then make-patches.py edits
# them; its replacements assert, so a different exllamav3 version fails loudly instead of patching the wrong code.
set -euo pipefail
cd "$(dirname "$0")"; IMAGE=${IMAGE:?image tag}
c=$(docker create "$IMAGE"); trap 'docker rm $c >/dev/null' EXIT
docker cp $c:/opt/exllamav3/exllamav3/modules/quant/exl3_lib/quantize.py quantize.orig.py
docker cp $c:/opt/exllamav3/exllamav3/conversion/convert_model.py convert_model.orig.py
python3 make-patches.py
