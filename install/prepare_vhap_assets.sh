#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

WEIGHT_ZOO="${1:-${REPO_ROOT}/weight_zoo}"
DOWNLOAD_DIR="${WEIGHT_ZOO}/_downloads/thirdparty_models"
EXTRACT_DIR="${DOWNLOAD_DIR}/extracted"
TAR_PATH="${DOWNLOAD_DIR}/thirdparty_models.tar"
MODEL_ZOO="${EXTRACT_DIR}/model_zoo"

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Error: required command not found: $1" >&2
        if [[ "$1" == "huggingface-cli" ]]; then
            echo "Install it with: pip install -U huggingface_hub" >&2
        fi
        exit 1
    fi
}

copy_file() {
    local src="$1"
    local dst="$2"

    if [[ ! -f "${src}" ]]; then
        echo "Error: required file is missing: ${src}" >&2
        exit 1
    fi

    mkdir -p "$(dirname "${dst}")"
    cp -f "${src}" "${dst}"
    echo "copied: ${src} -> ${dst}"
}

require_command huggingface-cli
require_command tar

mkdir -p "${DOWNLOAD_DIR}"

echo "Downloading 3DAIGC/LAM-assets thirdparty_models.tar..."
huggingface-cli download 3DAIGC/LAM-assets thirdparty_models.tar \
    --local-dir "${DOWNLOAD_DIR}"

echo "Extracting ${TAR_PATH}..."
rm -rf "${EXTRACT_DIR}"
mkdir -p "${EXTRACT_DIR}"
tar -xf "${TAR_PATH}" -C "${EXTRACT_DIR}"

if [[ ! -d "${MODEL_ZOO}" ]]; then
    echo "Error: model_zoo directory not found after extraction: ${MODEL_ZOO}" >&2
    exit 1
fi

echo "Preparing flame_tracking_models..."
copy_file \
    "${MODEL_ZOO}/flame_tracking_models/68_keypoints_model.pkl" \
    "${WEIGHT_ZOO}/flame_tracking_models/68_keypoints_model.pkl"
copy_file \
    "${MODEL_ZOO}/flame_tracking_models/FaceBoxesV2.pth" \
    "${WEIGHT_ZOO}/flame_tracking_models/FaceBoxesV2.pth"
copy_file \
    "${MODEL_ZOO}/flame_tracking_models/matting/stylematte_synth.pt" \
    "${WEIGHT_ZOO}/flame_tracking_models/matting/stylematte_synth.pt"
copy_file \
    "${MODEL_ZOO}/flame_tracking_models/vgghead/lmks_2d.pt" \
    "${WEIGHT_ZOO}/flame_tracking_models/vgghead/lmks_2d.pt"
copy_file \
    "${MODEL_ZOO}/flame_tracking_models/vgghead/vgg_heads_l.trcd" \
    "${WEIGHT_ZOO}/flame_tracking_models/vgghead/vgg_heads_l.trcd"

echo "Preparing human_parametric_models..."
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/flame2023.pkl" \
    "${WEIGHT_ZOO}/human_parametric_models/flame2023.pkl"
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/FLAME_masks.pkl" \
    "${WEIGHT_ZOO}/human_parametric_models/FLAME_masks.pkl"
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/landmark_embedding_with_eyes.npy" \
    "${WEIGHT_ZOO}/human_parametric_models/landmark_embedding_with_eyes.npy"
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/tex_mean_painted.png" \
    "${WEIGHT_ZOO}/human_parametric_models/tex_mean_painted.png"
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/head_template_mesh.obj" \
    "${WEIGHT_ZOO}/human_parametric_models/head_template_mesh.obj"
copy_file \
    "${MODEL_ZOO}/human_parametric_models/flame_vhap/uv_masks.npz" \
    "${WEIGHT_ZOO}/human_parametric_models/uv_masks.npz"

echo "Cleaning download workspace: ${DOWNLOAD_DIR}"
rm -rf "${DOWNLOAD_DIR}"

echo "VHAP and FLAME assets are ready under: ${WEIGHT_ZOO}"
