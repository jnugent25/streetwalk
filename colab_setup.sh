#!/bin/bash
# Prepare a fresh Colab GPU for this repo. The runtime disk is empty each time.
#
# Works on either machine without editing anything. The script reads the GPU
# that was assigned and matches the CUDA toolkit and torch build to it:
#
#   L4   22.5 GB, Ada sm_89        CUDA 12.6 + torch 2.7.1+cu126  arch 8.9
#   G4   95.6 GB, Blackwell sm_120 CUDA 12.8 + torch 2.7.1+cu128  arch 12.0
#
# Blackwell has no CUDA 12.6 kernels and the cu128 wheels ship no sm_89 binary,
# so the toolkit, torch tag, and arch have to agree. Override with
# HYWORLD_ARCH=8.9 or 12.0 if detection is wrong.
#
# Idempotent: a second run skips finished work. Rerun it after any command that
# reinstalls torch (for example `uv pip install -r requirements.txt`), because
# the plain PyPI torch wheel is cu126 and would replace the cu128 build.
#
# See COLAB.md for why each step exists.
set -euo pipefail

ROOT="${HYWORLD_ROOT:-/content/HY-World-2.0}"
PY="${PY:-/content/venv/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
HF_HOME="${HF_HOME:-/content/hf}"
export HF_HOME

TORCH_VERSION=2.7.1
VISION_VERSION=0.22.1

detect_arch() {
  if [[ -n "${HYWORLD_ARCH:-}" ]]; then
    echo "${HYWORLD_ARCH}"
    return
  fi
  command -v nvidia-smi >/dev/null 2>&1 || { echo "8.9"; return; }
  # compute_cap needs a recent driver; fall back to the product name.
  local cap name
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  case "${cap}" in
    12.*|10.*|9.0) echo "${cap}"; return ;;
    8.9|8.6|8.0) echo "${cap}"; return ;;
  esac
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  case "${name}" in
    *Blackwell*|*"RTX PRO 6000"*|*B200*|*GB200*|*RTX\ 50*) echo "12.0" ;;
    *) echo "8.9" ;;
  esac
}

ARCH="$(detect_arch)"
if [[ "${ARCH}" == 12* || "${ARCH}" == 10* ]]; then
  CUDA_VERSION=12.8
  TORCH_INDEX=cu128
else
  CUDA_VERSION=12.6
  TORCH_INDEX=cu126
fi
CUDA_DASH="${CUDA_VERSION//./-}"

# A usable nvcc for this toolkit. apt has the real toolkit; the pip wheel is
# only 40 MB and carries nvcc plus the headers pytorch3d needs, so it is the
# fallback when the Colab image does not offer this CUDA version.
find_nvcc_root() {
  local candidate
  for candidate in "/usr/local/cuda-${CUDA_VERSION}" "${CUDA_HOME:-}" /usr/local/cuda; do
    [[ -n "${candidate}" && -x "${candidate}/bin/nvcc" ]] || continue
    local ver
    ver="$("${candidate}/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
    [[ "${ver}" == "${CUDA_VERSION}" ]] && { echo "${candidate}"; return 0; }
  done
  return 1
}

if ! apt-get install -y \
  "cuda-nvcc-${CUDA_DASH}" "cuda-cudart-dev-${CUDA_DASH}" \
  "cuda-cccl-${CUDA_DASH}" "cuda-libraries-dev-${CUDA_DASH}" >/dev/null 2>&1; then
  echo "apt has no CUDA ${CUDA_VERSION}; will try the pip toolkit"
fi

if CUDA_HOME="$(find_nvcc_root)"; then
  :
elif [[ -x "${PY}" ]]; then
  # Colab's apt repo does not always carry the newer toolkit. The pip wheels
  # for nvcc are small and bring the headers pytorch3d needs.
  echo "installing CUDA ${CUDA_VERSION} toolkit from pip"
  PREFIX="$("${PY}" -c 'import sys; print(sys.prefix)')"
  uv pip install --python "${PY}" \
    "nvidia-cuda-nvcc-cu12==${CUDA_VERSION}.*" \
    "nvidia-cuda-runtime-cu12==${CUDA_VERSION}.*" \
    "nvidia-cuda-cccl-cu12==${CUDA_VERSION}.*"
  CUDA_HOME="$(find "${PREFIX}" -maxdepth 7 -type d -name cuda_nvcc 2>/dev/null | head -1)"
  RUNTIME_DIR="$(dirname "${CUDA_HOME}")/cuda_runtime"
  # nvcc looks for headers and libs as siblings of its own directory.
  [[ -d "${CUDA_HOME}/include" ]] || ln -sfn "${RUNTIME_DIR}/include" "${CUDA_HOME}/include"
  [[ -d "${CUDA_HOME}/lib64" ]] || ln -sfn "${RUNTIME_DIR}/lib" "${CUDA_HOME}/lib64"
fi

if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  echo "no CUDA ${CUDA_VERSION} nvcc found; install cuda-nvcc-${CUDA_DASH} and rerun" >&2
  exit 1
fi
export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${HOME}/.local/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-${ARCH}}"
export FORCE_CUDA=1

# The apt python headers are not what the venv uses, but pytorch3d wants the
# CUDA dev headers next to nvcc. cuda-libraries-dev already put them there.
# Colab's default gcc is new enough for CUDA 12.x; 14 and up is rejected.
if command -v g++-13 >/dev/null 2>&1 && [[ -z "${CXX:-}" ]]; then
  export CC=gcc-13 CXX=g++-13
fi

# traj_generate.py used to ignore HF_HOME. The patch points it at HF_HOME.
# This link covers any tool that still uses the default cache.
mkdir -p "${HOME}/.cache/huggingface" "${HF_HOME}/hub"
ln -sfn "${HF_HOME}/hub" "${HOME}/.cache/huggingface/hub"

REQ="${ROOT}/requirements.txt"
if [[ -f "${REQ}" ]] && grep -q '^cupy==' "${REQ}"; then
  # cupy==13.6.0 compiles from source and needs a compiler. The -cuda12x wheel is
  # prebuilt. Its 12.x builds carry no sm_120 kernels, which is why
  # patch_hyworld.py also adds a scipy fallback around the import.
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
  python3 "${HERE}/patch_hyworld.py" "${ROOT}" || "${PY}" "${HERE}/patch_hyworld.py" "${ROOT}"
fi

if [[ ! -x "${PY}" ]]; then
  # uv makes the interpreter without root and without the pip module Colab's
  # system python lacks.
  if command -v uv >/dev/null 2>&1; then
    echo "creating ${PY%/*} with Python 3.11"
    uv venv "${PY%/*}" --python 3.11
  fi
fi

if [[ ! -x "${PY}" ]]; then
  cat <<MSG
CUDA ${CUDA_VERSION} is ready for arch ${ARCH}.
Create the venv, then rerun this script to install torch and build the extensions:

  uv venv /content/venv --python 3.11
  uv pip install --python /content/venv/bin/python -r ${REQ}
MSG
  "${CUDA_HOME}/bin/nvcc" --version
  exit 0
fi

# Identifies the exact interpreter this script built.
WANT="torch-${TORCH_VERSION}-${TORCH_INDEX}-${ARCH}"

# requirements.txt pins torch==2.7.1 without an index, which resolves to the
# cu126 wheel. Install the project requirements first and then correct torch
# below, so the pinned torch line cannot win.
if [[ -f "${HF_HOME}/.streetwalk_requirements" ]] && \
   [[ "$(cat "${HF_HOME}/.streetwalk_requirements")" == "${WANT}" ]] && \
   "${PY}" -c 'import diffusers, omegaconf, trimesh, tyro' >/dev/null 2>&1; then
  :
else
  echo "installing HY-World requirements"
  uv pip install --python "${PY}" -r "${REQ}" || \
    echo "requirements install reported errors; continuing to the pinned pieces"
  echo "${WANT}" > "${HF_HOME}/.streetwalk_requirements"
fi

# The venv must hold the torch build for this GPU. Check the whole string, not
# just the CUDA tag: torch 2.7.1+cu126 on a G4 imports fine and then fails at
# the first kernel with "no kernel image is available".
TORCH_STATE="${HF_HOME}/.streetwalk_torch"
if [[ "$(cat "${TORCH_STATE}" 2>/dev/null)" != "${WANT}" ]]; then
  CURRENT="$("${PY}" - << 'PY' 2>/dev/null || true
import torch
print(torch.__version__, torch.version.cuda)
PY
)"
  echo "installing torch ${TORCH_VERSION}+${TORCH_INDEX} (found: ${CURRENT:-none})"
  uv pip install --python "${PY}" --reinstall \
    --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}" \
    "torch==${TORCH_VERSION}" "torchvision==${VISION_VERSION}"
  echo "${WANT}" > "${TORCH_STATE}"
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

# Stage 5 imports these at module load, so a missing one is an ImportError
# before training starts. They are in HY-World's requirements_git.txt.
if ! "${PY}" -c 'import nerfview' >/dev/null 2>&1; then
  uv pip install --python "${PY}" \
    "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787"
fi
if ! "${PY}" -c 'import fused_ssim' >/dev/null 2>&1; then
  # JIT-compiles its CUDA kernel on first import, so it needs nvcc present.
  uv pip install --python "${PY}" --no-build-isolation \
    "git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5"
fi
if ! "${PY}" -c 'import spz' >/dev/null 2>&1; then
  # Only used for --convert_to_spz, so a failure here must not stop setup.
  #
  # The build links the system libzstd.a, which Ubuntu ships without -fPIC, and
  # a non-PIC static lib cannot go into a shared object. Pointing the linker at
  # the shared libzstd.so instead avoids it.
  if ldconfig -p 2>/dev/null | grep -q 'libzstd\.so '; then
    export LDFLAGS="${LDFLAGS:-} -Wl,-Bdynamic -lzstd"
    export CMAKE_ARGS="${CMAKE_ARGS:-} -DCMAKE_EXE_LINKER_FLAGS=-lzstd -DCMAKE_SHARED_LINKER_FLAGS=-lzstd"
  fi
  uv pip install --python "${PY}" --no-build-isolation \
    "git+https://github.com/nianticlabs/spz.git@v3.0.0" \
    || echo "spz build failed; --convert_to_spz will be unavailable (PLY is still written)"
fi
uv pip install --python "${PY}" viser >/dev/null 2>&1 || true

# Stage 3 shells out to `worldrecon.pipeline`, so the sibling package has to be
# importable and its attention backend has to exist. worldrecon runs in BF16,
# which takes the flash path rather than torch's SDPA fallback.
if [[ -d "${ROOT}/hyworld2/worldrecon" ]]; then
  if ! "${PY}" -c 'import flash_attn' >/dev/null 2>&1; then
    echo "building flash-attn for ${ARCH} (sdist only, this takes a while)"
    uv pip install --python "${PY}" --no-build-isolation flash-attn || \
      echo "flash-attn build failed; worldrecon will fall back to SDPA and may OOM"
  fi
  SITE="$("${PY}" -c 'import site; print(site.getsitepackages()[0])')"
  printf '%s\n' "${ROOT}/hyworld2" > "${SITE}/streetwalk_hyworld2.pth"
fi

# Compiled extensions are arch-specific. When the arch or the torch build
# changed, the existing binaries belong to a different machine.
BUILD_STATE="${HF_HOME}/.streetwalk_build"
if [[ "$(cat "${BUILD_STATE}" 2>/dev/null)" != "${WANT}" ]]; then
  uv pip uninstall --python "${PY}" gsplat pytorch3d recast >/dev/null 2>&1 || true
  echo "${WANT}" > "${BUILD_STATE}"
fi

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

# SAM 3, for clean_panos.py. Optional: the reconstruction runs without it, the
# only cost being that cars and pedestrians stay in the panoramas. The weights
# are gated, so a token is required; without one this is skipped rather than
# failing the whole setup.
if [[ -n "${SAM_MODEL:-}" && -z "${SKIP_SAM:-}" ]]; then
  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "SAM_MODEL set but no HF_TOKEN; skipping SAM (reconstruction does not need it)"
  elif ! "${PY}" -c 'import transformers' >/dev/null 2>&1; then
    echo "transformers missing; skipping SAM"
  else
    echo "fetching ${SAM_MODEL} weights (gated, ~3.4 GB)"
    "${PY}" - "$SAM_MODEL" << 'PY' || echo "SAM download failed; reconstruction can still run without it"
import os, sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
path = snapshot_download(
    repo,
    allow_patterns=["*.json", "model.safetensors", "*.txt"],
    token=os.environ.get("HF_TOKEN"),
    cache_dir=os.environ.get("HF_HOME", "/content/hf") + "/hub",
)
print("sam at", path)
PY
  fi
fi

# WorldMirror weights. The probe path needs only this folder, not the full
# 78 GB set the five stages wanted. Downloaded here because nothing else does it
# and the run fails at load time without it.
if [[ -n "${SKIP_WEIGHTS:-}" ]]; then
  echo "SKIP_WEIGHTS set; not fetching WorldMirror"
else
  WM_DIR="${HF_HOME}/hub/models--tencent--HY-World-2.0"
  if [[ ! -d "${WM_DIR}" ]]; then
    echo "downloading tencent/HY-World-2.0 HY-WorldMirror-2.0 (~5 GB)"
    uv pip install --python "${PY}" "huggingface_hub[cli]" >/dev/null 2>&1 || true
    "${PY}" - << 'PY' || echo "weight download failed; rerun to resume"
import os
from huggingface_hub import snapshot_download
path = snapshot_download(
    "tencent/HY-World-2.0",
    allow_patterns=["HY-WorldMirror-2.0/*"],
    cache_dir=os.environ.get("HF_HOME", "/content/hf") + "/hub",
)
print("worldmirror at", path)
PY
  else
    echo "worldmirror weights already cached"
  fi
fi

echo "CUDA_HOME=${CUDA_HOME} ARCH=${ARCH} TORCH=${TORCH_INDEX}"
"${CUDA_HOME}/bin/nvcc" --version | tail -2
"${PY}" - "${ARCH}" "${TORCH_INDEX}" << 'PY'
import importlib
import sys

import torch

arch, index = sys.argv[1], sys.argv[2]
tag = f"cu{torch.version.cuda.replace('.', '')}"
print("torch", torch.__version__, "cuda", torch.version.cuda)
if tag != index:
    raise SystemExit(f"torch is {tag}, this GPU needs {index}")
if not torch.cuda.is_available():
    raise SystemExit("torch cannot see the GPU")

name = torch.cuda.get_device_name(0)
cap = ".".join(str(n) for n in torch.cuda.get_device_capability(0))
print("gpu", name, "capability", cap, "target", arch)
if not cap.startswith(arch.split(".")[0]):
    print(f"WARNING: machine is sm_{cap.replace('.', '')}, target is {arch}; "
          "rerun with HYWORLD_ARCH set to the capability above")

missing = []
for module in ["gsplat", "pytorch3d", "recast", "utils3d", "moge", "rtree",
               "nerfview", "fused_ssim", "spz", "viser", "worldrecon"]:
    try:
        importlib.import_module(module)
    except Exception as exc:
        missing.append(f"{module}: {type(exc).__name__} {exc}")
    else:
        print("ok", module)
if missing:
    raise SystemExit("imports failed\n  " + "\n  ".join(missing))

import utils3d

assert hasattr(utils3d.numpy, "icosahedron")

# A kernel compiled only for the other architecture fails on this line with
# "no kernel image is available", which is the failure this script exists to
# catch before a stage starts.
print("kernel", torch.zeros(8, device="cuda").add_(1).sum().item())
print("SETUP_OK")
PY
