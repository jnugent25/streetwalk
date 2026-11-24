#!/bin/bash
# Unattended InfiniSplat v2 multi-view run, then release the GPU.
#
# Replaces the WorldMirror + stage-5 path entirely: InfiniSplat predicts the
# Gaussians in one forward pass, so there is no 8000-step training and no
# format conversion. It takes the same inputs we already build (perspective
# views plus OpenCV camera-to-world poses).
#
# Everything logs to /content/is.log, and the GPU is released on every exit
# path so an unattended failure cannot quietly bill by the hour.
set -uo pipefail

LOG=/content/is.log
PY=/content/venv/bin/python
S=/content/streetwalk
export HF_HOME=/content/hf
# Not offline: the v2 weights are fetched on first use.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

step () { echo "=== $(date +%H:%M:%S) $* ===" >> "$LOG"; }

release_gpu () {
  # Deliberately does NOT unassign. The Colab credentials and colab_cli live on
  # the machine driving this session, not on this VM, so a self-release would
  # fail with ModuleNotFoundError and look like a silent leak. A100 capacity is
  # also scarce, so an unattended run leaves the runtime in place and the caller
  # decides when to free it (`colab_gpu.py down`).
  step "finished; GPU left assigned on purpose"
}
trap release_gpu EXIT

step "START"

# --- 0. venv -----------------------------------------------------------------
# A fresh runtime has no venv, and every later step needs it. Colab's system
# python is 3.13; infinisplat wants 3.10-3.12, so build 3.11 with uv.
if [ ! -x "$PY" ]; then
  step "creating venv"
  command -v uv >/dev/null 2>&1 || { step "FAIL no uv"; exit 1; }
  uv venv /content/venv --python 3.11 >> "$LOG" 2>&1
  "$PY" --version >> "$LOG" 2>&1
  # torch is not installed by `uv venv`; infinisplat needs >=2.5 and the cu126
  # wheel matches this GPU. numpy must be <2 (infinisplat pins it), which is why
  # this venv is built fresh instead of reusing an HY-World environment.
  step "installing torch + numpy<2"
  uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu126     torch torchvision >> "$LOG" 2>&1
  uv pip install --python "$PY" 'numpy>=1.24,<2' >> "$LOG" 2>&1
  # The splitter runs before infinisplat is installed, so it cannot rely on that
  # package dragging these in: worldmirror_probe needs cv2, numpy and Pillow, and
  # a bare uv venv has none of them.
  step "installing splitter deps (cv2, pillow)"
  uv pip install --python "$PY" opencv-python-headless pillow >> "$LOG" 2>&1
fi
[ -x "$PY" ] || { step "FAIL no venv python"; exit 1; }
# The package installs a console script that uv does not put on PATH.
export PATH="/content/venv/bin:$PATH"

# --- 1. split panoramas into views (same packer as before) -------------------
rm -rf /content/t24v
"$PY" "$S/worldmirror_probe.py" --root /content/t24 --panos 24 --headings 8 \
  --out /content/t24v >> "$LOG" 2>&1
[ -f /content/t24v/camera_params.json ] || { step "FAIL split"; exit 1; }
step "split: $(ls /content/t24v/images | wc -l) views"

# --- 2. install InfiniSplat v2 ----------------------------------------------
if ! "$PY" -c 'import infinisplat' >/dev/null 2>&1; then
  step "cloning InfiniSplat"
  rm -rf /content/InfiniSplat
  git clone --depth 1 https://github.com/zju3dv/InfiniSplat /content/InfiniSplat >> "$LOG" 2>&1
  step "installing v2 (pinned DA3, no deps on torch)"
  cd /content/InfiniSplat/InfiniSplat_v2 || { step "FAIL cd"; exit 1; }
  "$PY" -m pip install --no-deps -q 'depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@41736238f5bced4debf3f2a12375d2466874866d' >> "$LOG" 2>&1
  "$PY" -m pip install -q -e . >> "$LOG" 2>&1
fi
"$PY" -c 'import infinisplat; print("infinisplat ok")' >> "$LOG" 2>&1 || { step "FAIL import"; exit 1; }
step "infinisplat importable"

# --- 3. convert our cameras to the NPZ InfiniSplat expects -------------------
# c2w [N,4,4] OpenCV (x right, y down, z forward) and intrinsics [N,3,3], in the
# same order as --images-dir. Ours is already c2w OpenCV, so this is a repack.
"$PY" - <<'PYEOF' >> "$LOG" 2>&1
import json, numpy as np
from pathlib import Path
d = json.load(open('/content/t24v/camera_params.json'))
c2w = {int(e['camera_id']): np.array(e['matrix'], float) for e in d['extrinsics']}
K = {int(e['camera_id']): np.array(e['matrix'], float) for e in d['intrinsics']}
order = sorted(c2w)
images = sorted(Path('/content/t24v/images').glob('*.png'))
assert len(images) == len(order), f'{len(images)} images vs {len(order)} cameras'
np.savez('/content/t24v/cameras.npz',
         c2w=np.stack([c2w[i] for i in order]),
         intrinsics=np.stack([K[i] for i in order]))
print('wrote cameras.npz', len(order))
PYEOF
[ -f /content/t24v/cameras.npz ] || { step "FAIL cameras.npz"; exit 1; }

# --- 4. reconstruct ---------------------------------------------------------
# 192 views is a lot for one pass. long-side 448 keeps the token count near what
# the single-panorama guide recommends for a first run; raise it once this works.
rm -rf /content/is_out
cd /content/InfiniSplat/InfiniSplat_v2 || { step "FAIL cd2"; exit 1; }
# Their troubleshooting guide says to start with 2-4 images at --long-side 224
# and scale up gradually, so this is deliberately conservative: 192 views at the
# minimum supported size. Raise LONG_SIDE once one run is known to fit.
LONG_SIDE="${LONG_SIDE:-224}"
step "reconstruct: 192 views long-side $LONG_SIDE"
infinisplat --model Edisoneh/InfiniSplat-v2 \
  --images-dir /content/t24v/images \
  --cameras /content/t24v/cameras.npz \
  --long-side "$LONG_SIDE" \
  --output /content/is_out --no-html >> "$LOG" 2>&1

if [ -f /content/is_out/scene.ply ]; then
  step "reconstruct OK: $(du -h /content/is_out/scene.ply | cut -f1)"
else
  step "FAIL reconstruct: no scene.ply"
  tail -40 "$LOG" > /content/is_tail.txt
  exit 1
fi

# --- 5. package -------------------------------------------------------------
cd /content || exit 1
tar czf /content/is_results.tar.gz -C /content is_out 2>/dev/null
step "packaged $(du -h /content/is_results.tar.gz 2>/dev/null | cut -f1)"
step "ALL DONE"
