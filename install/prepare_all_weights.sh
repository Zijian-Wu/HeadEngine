#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEIGHT_ZOO="${1:-${REPO_ROOT}/weight_zoo}"
SPHEREHEAD_PATH="${WEIGHT_ZOO}/spherehead/spherehead-ckpt-025000.pkl"
SPHEREHEAD_URL="https://cuhko365-my.sharepoint.com/:u:/g/personal/223010106_link_cuhk_edu_cn/EUU4STpe1p5HhLKIYgxuN6YBWNxVKac0WCXzoDLSJPn4RA?e=pOyGkK"

bash "${SCRIPT_DIR}/prepare_vggt.sh" "${WEIGHT_ZOO}"
bash "${SCRIPT_DIR}/prepare_liveportrait.sh" "${WEIGHT_ZOO}"
bash "${SCRIPT_DIR}/prepare_vhap_assets.sh" "${WEIGHT_ZOO}"

if [[ -f "${SPHEREHEAD_PATH}" ]]; then
    echo "SphereHead checkpoint found: ${SPHEREHEAD_PATH}"
else
    mkdir -p "$(dirname "${SPHEREHEAD_PATH}")"
    cat <<EOF
SphereHead checkpoint is not automatically downloaded.

Download it in a browser:
${SPHEREHEAD_URL}

Then place it at:
${SPHEREHEAD_PATH}
EOF
fi

echo "Automatic weight preparation finished."
