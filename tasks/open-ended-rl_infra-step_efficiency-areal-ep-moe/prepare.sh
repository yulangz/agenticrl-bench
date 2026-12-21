#!/usr/bin/env bash
# Create the shared offline layer from operator-provided, licensed assets.
set -euo pipefail
: "${MODEL_DIR:?local Qwen3.5-35B-A3B snapshot}"
: "${DATA_DIR:?local DAPO-Math-17k-dedup snapshot with its original root parquet}"
test -s "$MODEL_DIR/model.safetensors.index.json"
if [[ -n "${STACK_IMAGE:-}" && ! "$STACK_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]; then
    echo "Pin STACK_IMAGE by registry digest" >&2
    exit 1
fi
MODEL_DIR=$(realpath "$MODEL_DIR")
DATA_DIR=$(realpath "$DATA_DIR")
if [[ -n "${AREAL_REPO:-}" ]]; then AREAL_REPO=$(realpath "$AREAL_REPO"); fi
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rev=0d9916e5d8ea43917793aec2e192a679d79e243f
if [[ -z "${AREAL_REPO:-}" ]]; then
    git init -q "$tmp/areal"
    AREAL_REPO="$tmp/areal"
    git -C "$AREAL_REPO" fetch --depth=1 https://github.com/areal-project/AReaL.git "$rev"
fi
if [[ -z "${STACK_IMAGE:-}" ]]; then
    # Keep the online stack build outside the agent/verifier build context.
    mkdir "$tmp/stack"
    git -C "$AREAL_REPO" archive "$rev" Dockerfile pyproject.toml uv.lock | tar -x -C "$tmp/stack"
    python stack_recipe.py "$tmp/stack/Dockerfile" > "$tmp/stack/Dockerfile.sm103"
    docker build -f "$tmp/stack/Dockerfile.sm103" --target sglang-runtime \
        -t ep-bench-stack:sm103 "$tmp/stack"
    STACK_IMAGE=ep-bench-stack:sm103
fi
STACK_ID=$(docker image inspect "$STACK_IMAGE" --format '{{.Id}}' 2>/dev/null || true)
if [[ -z "$STACK_ID" ]]; then
    docker pull "$STACK_IMAGE"
    STACK_ID=$(docker image inspect "$STACK_IMAGE" --format '{{.Id}}')
fi
mkdir "$tmp/src"
git -C "$AREAL_REPO" archive "$rev" areal examples pyproject.toml README.md LICENSE | tar -x -C "$tmp/src"
# Do not include git history, HF credentials, prior training artifacts or source patches.
python stage_assets.py "$MODEL_DIR" "$DATA_DIR" "$tmp"
cp assets.lock.json "$tmp/"
printf 'areal/\nstack/\n' > "$tmp/.dockerignore"
docker build -t ep-bench-deps:sm103-v1 --build-arg STACK_IMAGE="$STACK_IMAGE" --build-arg STACK_ID="$STACK_ID" -f - "$tmp" <<'DOCKER'
ARG STACK_IMAGE
FROM ${STACK_IMAGE}
USER root
COPY src/ /opt/areal/
COPY model/ /opt/model/
COPY data/ /opt/data/
COPY assets.lock.json /opt/ep-assets.lock.json
ARG STACK_IMAGE
ARG STACK_ID
LABEL org.opencontainers.image.base.name=${STACK_IMAGE} org.opencontainers.image.base.digest=${STACK_ID}
RUN chmod -R a+rX /opt/areal /opt/model /opt/data
DOCKER
docker build -t ep-bench:local environment
docker image inspect ep-bench:local --format '{{.Id}}'
