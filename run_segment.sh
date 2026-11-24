#!/bin/bash
# Run InfiniSplat v2 on an already-split segment, then report.
#
# Separate from run_infinisplat.sh because that one splits panoramas itself.
# Here the views and camera_params.json are prepared locally (prep_scenes.py) and
# uploaded, so a scarce GPU only runs the model.
#
#   SEG=/content/seg LONG_SIDE=768 bash run_segment.sh
set -uo pipefail

LOG=/content/seg.log
PY=/content/venv/bin/python
SEG="${SEG:-/content/seg}"
LONG_SIDE="${LONG_SIDE:-768}"
MODEL="${MODEL:-Edisoneh/InfiniSplat-v2}"

export HF_HOME=/content/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export PATH="/content/venv/bin:$PATH"

step () { echo "=== $(date +%H:%M:%S) $* ===" >> "$LOG"; }
step "START seg=$SEG long_side=$LONG_SIDE"

# --- venv: torch, then the splitter deps the camera repack needs -------------
if [ ! -x "$PY" ]; then
  step "creating venv"
  uv venv /content/venv --python 3.11 >> "$LOG" 2>&1 || { step "FAIL venv"; exit 1; }
  uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu126 \
    torch torchvision >> "$LOG" 2>&1
  # infinisplat pins numpy<2, so this venv is independent of the HY-World one.
  uv pip install --python "$PY" 'numpy>=1.24,<2' pillow >> "$LOG" 2>&1
fi
[ -x "$PY" ] || { step "FAIL no python"; exit 1; }
"$PY" -c 'import torch; print("torch", torch.__version__)' >> "$LOG" 2>&1

# --- infinisplat -------------------------------------------------------------
if ! "$PY" -c 'import infinisplat' >/dev/null 2>&1; then
  step "cloning + installing infinisplat"
  rm -rf /content/InfiniSplat
  git clone --depth 1 https://github.com/zju3dv/InfiniSplat /content/InfiniSplat >> "$LOG" 2>&1 \
    || { step "FAIL clone"; exit 1; }
  cd /content/InfiniSplat/InfiniSplat_v2 || { step "FAIL cd"; exit 1; }
  # uv venvs ship without pip, so `python -m pip` fails outright. Use `uv pip`,
  # which works against --python and builds editable installs fine.
  uv pip install --python "$PY" --no-deps \
    'depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@41736238f5bced4debf3f2a12375d2466874866d' >> "$LOG" 2>&1
  uv pip install --python "$PY" -e . >> "$LOG" 2>&1 || { step "FAIL install"; exit 1; }
fi
"$PY" -c 'import infinisplat' >> "$LOG" 2>&1 || { step "FAIL import"; exit 1; }
step "infinisplat ready"

# --- cameras: repack our JSON into the NPZ the CLI reads ---------------------
"$PY" - "$SEG" <<'PYEOF' >> "$LOG" 2>&1
import json, sys, numpy as np
from pathlib import Path
seg = Path(sys.argv[1])
d = json.load(open(seg / 'camera_params.json'))
c2w = {int(e['camera_id']): np.array(e['matrix'], float) for e in d['extrinsics']}
K = {int(e['camera_id']): np.array(e['matrix'], float) for e in d['intrinsics']}
order = sorted(c2w)
images = sorted((seg / 'images').glob('*.png'))
assert len(images) == len(order), f'{len(images)} images vs {len(order)} cameras'
np.savez(seg / 'cameras.npz',
         c2w=np.stack([c2w[i] for i in order]),
         intrinsics=np.stack([K[i] for i in order]))
print('cameras.npz', len(order))
PYEOF
[ -f "$SEG/cameras.npz" ] || { step "FAIL cameras.npz"; exit 1; }

# --- reconstruct -------------------------------------------------------------
# --output must not exist; the CLI errors if it does.
rm -rf /content/seg_out
cd /content/InfiniSplat/InfiniSplat_v2 || { step "FAIL cd2"; exit 1; }
step "running model"
infinisplat --model "$MODEL" \
  --images-dir "$SEG/images" \
  --cameras "$SEG/cameras.npz" \
  --long-side "$LONG_SIDE" \
  --output /content/seg_out --no-html >> "$LOG" 2>&1

if [ -f /content/seg_out/scene.ply ]; then
  step "OK ply $(du -h /content/seg_out/scene.ply | cut -f1)"
  tar czf /content/seg_results.tar.gz -C /content seg_out 2>/dev/null
  step "packaged $(du -h /content/seg_results.tar.gz 2>/dev/null | cut -f1)"
  step "ALL DONE"
else
  step "FAIL no scene.ply"
  exit 1
fi
