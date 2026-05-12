#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEIGHT_ZOO="${1:-${REPO_ROOT}/weight_zoo}"
TARGET_DIR="${WEIGHT_ZOO}/vggt"

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "Error: required command not found: huggingface-cli" >&2
    echo "Install it with: pip install -U huggingface_hub" >&2
    exit 1
fi

mkdir -p "${TARGET_DIR}"

echo "Downloading VGGT weights into: ${TARGET_DIR}"
huggingface-cli download facebook/VGGT-1B config.json model.safetensors \
    --local-dir "${TARGET_DIR}"

test -f "${TARGET_DIR}/config.json"
test -f "${TARGET_DIR}/model.safetensors"

echo "VGGT weights are ready."
