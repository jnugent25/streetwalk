#!/bin/bash
# Bring a fresh Colab GPU in line with the PyTorch build this repo installs.
# Colab's default nvcc is CUDA 13. torch==2.7.1 from HY-World is CUDA 12.6.
# Extensions such as gsplat refuse to compile until those match.
set -euo pipefail

ROOT="${HYWORLD_ROOT:-/content/HY-World-2.0}"
PY="${PY:-/content/venv/bin/python}"

apt-get install -y cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-cccl-12-6 cuda-libraries-dev-12-6
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

# The vendored GLM checkout is an empty submodule. gsplat includes it by path.
GLM="$ROOT/hyworld2/worldgen/third_party/gsplat_maskgaussian/gsplat/cuda/csrc/third_party/glm"
if [[ ! -f "$GLM/glm/gtc/type_ptr.hpp" ]]; then
  rm -rf "$GLM"
  git clone --depth 1 https://github.com/g-truc/glm.git "$GLM"
fi

# cupy==13.6.0 has no wheel here and otherwise compiles for the wrong GPU.
REQ="$ROOT/requirements.txt"
if [[ -f "$REQ" ]] && grep -q '^cupy==' "$REQ"; then
  sed -i 's/^cupy==/cupy-cuda12x==/' "$REQ"
fi

echo "CUDA_HOME=$CUDA_HOME"
"$CUDA_HOME/bin/nvcc" --version
if [[ -x "$PY" ]]; then
  "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
fi
