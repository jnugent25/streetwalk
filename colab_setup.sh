#!/bin/bash
# Prepare a fresh Colab GPU for this repo. The runtime disk is empty each time.
# See COLAB.md for why each step exists.
set -euo pipefail

ROOT="${HYWORLD_ROOT:-/content/HY-World-2.0}"
PY="${PY:-/content/venv/bin/python}"
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="${CUDA_HOME}/bin:${HOME}/.local/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export FORCE_CUDA=1
export HF_HOME="${HF_HOME:-/content/hf}"

apt-get install -y cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-cccl-12-6 cuda-libraries-dev-12-6

# System nvcc is CUDA 13. Extensions must see 12.6, which matches torch 2.7.1+cu126.
if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  echo "CUDA 12.6 nvcc missing at ${CUDA_HOME}" >&2
  exit 1
fi

# traj_generate.py used to ignore HF_HOME. The patch points it at HF_HOME.
# This link covers any tool that still uses the default cache.
mkdir -p "${HOME}/.cache/huggingface" "${HF_HOME}/hub"
ln -sfn "${HF_HOME}/hub" "${HOME}/.cache/huggingface/hub"

REQ="${ROOT}/requirements.txt"
if [[ -f "${REQ}" ]] && grep -q '^cupy==' "${REQ}"; then
  # cupy==13.6.0 has no wheel and otherwise compiles for compute_120.
  sed -i 's/^cupy==/cupy-cuda12x==/' "${REQ}"
fi

GLM="${ROOT}/hyworld2/worldgen/third_party/gsplat_maskgaussian/gsplat/cuda/csrc/third_party/glm"
if [[ ! -f "${GLM}/glm/gtc/type_ptr.hpp" ]]; then
  rm -rf "${GLM}"
  git clone --depth 1 https://github.com/g-truc/glm.git "${GLM}"
fi

RECAST="${ROOT}/hyworld2/third_party/recastnavigation"
if [[ ! -f "${RECAST}/Recast/Include/Recast.h" ]]; then
  rm -rf "${RECAST}"
  git clone --depth 1 https://github.com/recastnavigation/recastnavigation.git "${RECAST}"
fi

if [[ -d "${ROOT}/hyworld2/worldgen" ]]; then
  python3 "$(dirname "$0")/patch_hyworld.py" "${ROOT}" || "${PY}" "$(dirname "$0")/patch_hyworld.py" "${ROOT}"
fi

if [[ ! -x "${PY}" ]]; then
  echo "CUDA ready. Create /content/venv with Python 3.11, then rerun this script to build the extensions."
  "${CUDA_HOME}/bin/nvcc" --version
  exit 0
fi

uv pip install --python "${PY}" pybind11 rtree
# Current utils3d main removed numpy.icosahedron. MoGe pins this commit.
# The PyPI project named utils3d is a different package.
if ! "${PY}" -c 'import utils3d; assert hasattr(utils3d.numpy, "icosahedron")' >/dev/null 2>&1; then
  uv pip install --python "${PY}" --no-deps --reinstall \
    "git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38"
fi
uv pip install --python "${PY}" --no-deps \
  "git+https://github.com/microsoft/MoGe.git@0286b495230a074aadf1c76cc5c679e943e5d1c6"

if ! "${PY}" -c 'import gsplat' >/dev/null 2>&1; then
  uv pip install --python "${PY}" --no-build-isolation -e \
    "${ROOT}/hyworld2/worldgen/third_party/gsplat_maskgaussian"
fi
if ! "${PY}" -c 'import pytorch3d' >/dev/null 2>&1; then
  uv pip install --python "${PY}" --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git"
fi
if ! "${PY}" -c 'import recast' >/dev/null 2>&1; then
  RECAST_PATH="${RECAST}" uv pip install --python "${PY}" --no-build-isolation \
    "${ROOT}/hyworld2/worldgen/third_party/navmesh"
fi

echo "CUDA_HOME=${CUDA_HOME}"
"${CUDA_HOME}/bin/nvcc" --version
"${PY}" - << 'PY'
import torch
mods = ["gsplat", "pytorch3d", "recast", "utils3d", "moge", "rtree"]
print("torch", torch.__version__, "cuda", torch.version.cuda)
for name in mods:
    __import__(name)
    print("ok", name)
import utils3d
assert hasattr(utils3d.numpy, "icosahedron")
print("SETUP_OK")
PY
