"""Run HY-World from a Street View panorama. HY-Pano is skipped.

Stages, from their worldgen README:
  traj_generate.py  WorldNav
  traj_render.py    point-cloud renders along those paths
  video_gen.py      WorldStereo 2.0 fills the views the panorama never saw
  gen_gs_data.py    depth, normals, cameras
  world_gs_trainer  the splat
"""

import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def gpu_steps(nproc: int) -> int:
    if nproc >= 8:
        return 1500
    if nproc >= 4:
        return 2000
    if nproc >= 2:
        return 4000
    return 8000


def write_run_script(scene_dir: Path, result_dir: Path, nproc: int = 1) -> Path:
    steps = gpu_steps(nproc)
    fsdp = " --fsdp" if nproc > 1 else ""
    devices = ",".join(str(i) for i in range(nproc))
    captioner = ROOT / "caption_clips.py"
    script = scene_dir / "run.sh"
    script.write_text(
        f"""#!/bin/bash
set -euo pipefail
HYWORLD_ROOT="${{HYWORLD_ROOT:-{os.environ.get("HYWORLD_ROOT", "")}}}"
LLM_ADDR="${{LLM_ADDR:-127.0.0.1}}"
LLM_PORT="${{LLM_PORT:-8000}}"
LLM_NAME="${{LLM_NAME:-Qwen/Qwen3-VL-8B-Instruct}}"
SKIP_CAPTIONS="${{SKIP_CAPTIONS:-0}}"
# On Colab the venv python is not on PATH; the system python has none of the
# packages. Default to the venv when it exists.
PY="${{PY:-}}"
if [[ -z "$PY" ]]; then
  if [[ -x /content/venv/bin/python ]]; then PY=/content/venv/bin/python; else PY=python; fi
fi
TARGET={shlex.quote(str(scene_dir))}
RESULT={shlex.quote(str(result_dir))}
NPROC={nproc}
if [[ -z "$HYWORLD_ROOT" || ! -d "$HYWORLD_ROOT/hyworld2/worldgen" ]]; then
  echo "Set HYWORLD_ROOT to a checkout of Tencent-Hunyuan/HY-World-2.0" >&2
  exit 1
fi
cd "$HYWORLD_ROOT/hyworld2/worldgen"

"$PY" traj_generate.py --target_path "$TARGET" \\
  --llm_addr "$LLM_ADDR" --llm_port "$LLM_PORT" --llm_name "$LLM_NAME" \\
  --apply_nav_traj --apply_up_route --apply_recon_iteration --force_vlm

CUDA_VISIBLE_DEVICES={devices} "$PY" -m torch.distributed.run --nproc_per_node "$NPROC" traj_render.py \\
  --target_path "$TARGET" \\
  --llm_addr "$LLM_ADDR" --llm_port "$LLM_PORT" --llm_name "$LLM_NAME"

# Stage 3 reads traj_caption.json next to every render.mp4 and raises
# FileNotFoundError without it. Render does not write captions, so run the
# captioner between the two. Qwen must be listening on $LLM_PORT.
if [ "$SKIP_CAPTIONS" != "1" ]; then
  CAPTIONER="{captioner}"
  # The script is generated on one machine and may run on another.
  if [ ! -f "$CAPTIONER" ]; then
    for candidate in /content/streetwalk/caption_clips.py \\
                     "$HYWORLD_ROOT/../streetwalk/caption_clips.py"; do
      if [ -f "$candidate" ]; then CAPTIONER="$candidate"; break; fi
    done
  fi
  if [ -f "$CAPTIONER" ]; then
    "$PY" "$CAPTIONER" --target "$TARGET"
  else
    echo "caption_clips.py not found; set SKIP_CAPTIONS=1 or fix the path" >&2
    exit 1
  fi
fi

CUDA_VISIBLE_DEVICES={devices} "$PY" -m torch.distributed.run --nproc_per_node "$NPROC" video_gen.py \\
  --target_path "$TARGET"{fsdp}

CUDA_VISIBLE_DEVICES={devices} "$PY" -m torch.distributed.run --nproc_per_node "$NPROC" gen_gs_data.py \\
  --root_path "$TARGET" --save_normal --split_sky --split_align

# --disable_viewer matters: without it the trainer opens a viser server and
# sleeps forever at the end, and the stage never returns.
CUDA_VISIBLE_DEVICES={devices} "$PY" -m world_gs_trainer default \\
  --data_dir "$TARGET/gs_data" --result_dir "$RESULT" --disable_viewer \\
  --max_steps {steps} --save_steps {steps} --eval_steps {steps} --ply_steps {steps} \\
  --save_ply --convert_to_spz --disable_video \\
  --use_scale_regularization --antialiased \\
  --depth_loss --normal_loss --sky_depth_from_pcd \\
  --use_mask_gaussian --mask_export_stochastic \\
  --no-mask-export-anchor-protection --use_anchor_protection --export_mesh \\
  --strategy.refine-start-iter 150 --strategy.refine-stop-iter $(( {steps} / 2 )) \\
  --strategy.refine-every 100 --strategy.refine-scale2d-stop-iter $(( {steps} / 2 )) \\
  --strategy.reset-every 99990 --strategy.grow-grad2d 0.0001 --strategy.prune-scale3d 0.1

echo "splat: $RESULT"
"""
    )
    script.chmod(0o755)
    return script


def find_spz(result_dir: Path) -> Path | None:
    matches = sorted(result_dir.rglob("*.spz"))
    return matches[-1] if matches else None


def run(scene_dir: Path, result_dir: Path, nproc: int = 1) -> Path:
    script = write_run_script(scene_dir, result_dir, nproc)
    subprocess.run(["bash", str(script)], check=True)
    spz = find_spz(result_dir)
    if not spz:
        raise RuntimeError(f"training finished but no .spz under {result_dir}")
    return spz
