#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEIGHT_ZOO="${1:-${REPO_ROOT}/weight_zoo}"
TARGET_DIR="${WEIGHT_ZOO}/liveportrait"

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "Error: required command not found: huggingface-cli" >&2
    echo "Install it with: pip install -U huggingface_hub" >&2
    exit 1
fi

mkdir -p "${TARGET_DIR}"

echo "Downloading LivePortrait weights into: ${TARGET_DIR}"
huggingface-cli download KlingTeam/LivePortrait \
    --local-dir "${TARGET_DIR}"

test -f "${TARGET_DIR}/liveportrait/base_models/appearance_feature_extractor.pth"
test -f "${TARGET_DIR}/liveportrait/base_models/motion_extractor.pth"
test -f "${TARGET_DIR}/liveportrait/base_models/spade_generator.pth"
test -f "${TARGET_DIR}/liveportrait/base_models/warping_module.pth"
test -f "${TARGET_DIR}/liveportrait/retargeting_models/stitching_retargeting_module.pth"
test -f "${TARGET_DIR}/liveportrait/landmark.onnx"
test -f "${TARGET_DIR}/insightface/models/buffalo_l/det_10g.onnx"
test -f "${TARGET_DIR}/insightface/models/buffalo_l/2d106det.onnx"

echo "LivePortrait weights are ready."
