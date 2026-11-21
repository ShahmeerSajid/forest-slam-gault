#!/usr/bin/env bash
# Usage: docker/run.sh <command...>   (run from the Baselines folder or anywhere)
# Mounts the repo at /work and the SSD data at /data, with the GPU enabled.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${DATA_ROOT:-/media/williambonilla/Extreme/oxford_for_finetuning}"
exec docker run --rm $([ -t 0 ] && echo -it) --gpus all --ipc=host \
    -v "$REPO":/work -v "$DATA":/data:ro \
    -u "$(id -u):$(id -g)" -e HOME=/tmp \
    logg3d:cu128 "$@"
