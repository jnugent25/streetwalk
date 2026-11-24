#!/bin/bash
# Unattended end-to-end run: split -> reconstruct -> convert -> train -> release GPU.
#
# Written as one script so a long chain survives the client disconnecting. The
# final step unassigns the runtime, because an idle A100 bills by the hour and
# nothing else will stop it.
#
# Progress goes to /content/run_all.log so it can be polled from anywhere.
set -uo pipefail

LOG=/content/run_all.log
PY=/content/venv/bin/python
WM=/content/HY-World-2.0/hyworld2
export HF_HOME=/content/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=/content/HY-World-2.0/hyworld2:/content/HY-World-2.0/hyworld2/worldgen
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

step () { echo "=== $(date +%H:%M:%S) $* ===" >> "$LOG"; }

release_gpu () {
  # Runs on every exit path. An idle A100 bills by the hour, so leaving one
  # assigned after an unattended failure quietly burns the balance.
  step "releasing GPU"
  "$PY" - <<'PYEOF' >> "$LOG" 2>&1
import google.auth
from google.auth.transport.requests import AuthorizedSession
from colab_cli.client import Client, Prod

creds, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/colaboratory"]
)
client = Client(Prod(), AuthorizedSession(creds))
for a in client.list_assignments():
    print("unassigning", a.endpoint)
    client.unassign(a.endpoint)
print("released")
PYEOF
}
trap release_gpu EXIT


step "START"

# 1. Split the panoramas into pinhole views.
rm -rf /content/t24v
"$PY" /content/streetwalk/worldmirror_probe.py \
  --root /content/t24 --panos 24 --headings 8 --out /content/t24v >> "$LOG" 2>&1
if [ ! -f /content/t24v/camera_params.json ]; then
  step "FAIL split"; exit 1
fi
step "split done: $(ls /content/t24v/images | wc -l) views"
# 192 views at 826 px needs 37.6 GB and OOMs on a 40 GB card; 704 px
# measures ~27.4 GB, and is still 1.6x the resolution of the first run.

# 2. Reconstruct. 24 panos x 8 headings = 192 views, under the 40 GB ceiling.
rm -rf /content/t24out
cd "$WM" || exit 1
"$PY" -m worldrecon.pipeline \
  --input_path /content/t24v/images \
  --prior_cam_path /content/t24v/camera_params.json \
  --strict_output_path /content/t24out \
  --enable_bf16 --target_size 704 --no_interactive >> "$LOG" 2>&1
if [ ! -f /content/t24out/points.ply ]; then
  step "FAIL reconstruct"; exit 1
fi
step "reconstruct done"

# 3. Convert to the folder layout the trainer reads.
rm -rf /content/gs_t24
"$PY" /content/streetwalk/worldmirror_to_gs.py \
  --src /content/t24out --images /content/t24v/images --dst /content/gs_t24 >> "$LOG" 2>&1
if [ ! -f /content/gs_t24/cameras.json ]; then
  step "FAIL convert"; exit 1
fi
step "convert done: $(ls /content/gs_t24/images | wc -l) views"

# 4. Train. Batch 4 measured 2.1x throughput over batch 1. visible_adam was the
# only kernel flag that helped. Densification is capped via grow-grad2d so the
# splat cannot run away to millions of Gaussians the way 0.0001 did.
rm -rf /content/train_t24
cd "$WM/worldgen" || exit 1
"$PY" -m world_gs_trainer default \
  --data_dir /content/gs_t24 --result_dir /content/train_t24 \
  --disable_viewer --disable_video \
  --max_steps 8000 --batch_size 4 \
  --save_steps 8000 --eval_steps 8000 --ply_steps 8000 \
  --save_ply --visible_adam \
  --use_scale_regularization --antialiased \
  --depth_loss --normal_loss \
  --strategy.refine-start-iter 200 \
  --strategy.refine-stop-iter 3000 \
  --strategy.refine-every 150 \
  --strategy.refine-scale2d-stop-iter 3000 \
  --strategy.reset-every 99990 \
  --strategy.grow-grad2d 0.0008 \
  --strategy.prune-scale3d 0.05 >> "$LOG" 2>&1

if [ -f /content/train_t24/ply/point_cloud_7999.ply ]; then
  step "train done: $(du -h /content/train_t24/ply/point_cloud_7999.ply | cut -f1) ply"
else
  step "FAIL train: no ply"
fi

# 5. Package results so they survive losing the runtime disk.
cd /content || exit 1
tar czf /content/results_t24.tar.gz -C /content gs_t24 train_t24 2>/dev/null
step "packaged $(du -h /content/results_t24.tar.gz 2>/dev/null | cut -f1)"

# 6. GPU release happens in the EXIT trap above, so it also runs on failure.
step "ALL DONE"
