#!/usr/bin/env bash
# Create a conda environment for the evaluation code.
# Usage: bash scripts/setup_env.sh [env_name]   (default: consistency_tokens)
# Requires conda and a CUDA 13.0 toolkit (nvcc) for gsplat's first-use build.
set -euo pipefail

ENV_NAME=${1:-consistency_tokens}
cd "$(dirname "$0")/.."

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Conda environment '$ENV_NAME' already exists. Remove it or pass another name: bash scripts/setup_env.sh <env_name>"
    exit 1
fi
conda create -y -n "$ENV_NAME" python=3.10
# The environment's own interpreter (not whatever python is first on PATH)
PY="$(conda run -n "$ENV_NAME" printenv CONDA_PREFIX)/bin/python"
"$PY" -c 'import sys; print("Installing into", sys.prefix)'

"$PY" -m pip install --upgrade pip
# xformers: Depth Anything 3 uses its fused SwiGLU; without it the unposed scores shift slightly
"$PY" -m pip install torch==2.9.0 torchvision==0.24.0 xformers==0.0.33.post1 --index-url https://download.pytorch.org/whl/cu130
"$PY" -m pip install -r requirements.txt

git submodule update --init --recursive

echo "Done. Activate with: conda activate $ENV_NAME"
