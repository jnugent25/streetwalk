"""Reconstruct a corridor with WorldMirror in windows, merged into one frame.

InfiniSplat collapsed a 188 m corridor into 5.8 m, so we are back on
WorldMirror, which produced correctly-scaled metric geometry. Its limit is
memory: 192 views at 826px needs 37.6 GB and OOMs on a 40 GB card.

The reason chunking looked impossible is `normalize_poses` in
`hyworldmirror/models/utils/priors.py`: it recentres each call into a unit cube
using percentile bounds of *that call's* camera positions, so two calls land in
two unrelated frames. But the transform is deterministic and closed-form:

    normalized = (position - center) / actual_scale + 0.5

Given the input poses, both `center` and `actual_scale` are computable, so the
transform can be inverted exactly and every window's output can be mapped back
into the first window's frame. That is what this script does.

  python3 worldmirror_chunks.py --seg prep/champs-elysees --out chunked \
      --window 24 --long-side 704
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PADDING = 0.1


def pose_norm_stats(positions: np.ndarray) -> tuple[np.ndarray, float]:
    """Reproduce normalize_poses' centre and scale for one set of cameras.

    Mirrors the percentile bounds (>10 cameras uses 5/95 percentiles), the
    uniform max-range scale, and the padding term, so the same numbers the model
    used internally can be recovered from the poses alone.
    """
    if len(positions) > 10:
        lo = np.percentile(positions, 5, axis=0)
        hi = np.percentile(positions, 95, axis=0)
    else:
        lo, hi = positions.min(0), positions.max(0)

    span = np.maximum(hi - lo, np.maximum(1e-6, np.abs(hi) * 1e-6))
    scale = float(np.clip(span.max(), 1e-6, 1e6))
    actual_scale = scale / (1 - 2 * PADDING)
    center = (lo + hi) / 2.0
    return center, actual_scale


def to_normalized(positions: np.ndarray, center, actual_scale) -> np.ndarray:
    return (positions - center) / actual_scale + 0.5


def from_normalized(norm: np.ndarray, center, actual_scale) -> np.ndarray:
    return (norm - 0.5) * actual_scale + center


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segment dir with images/ and camera_params.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--step", type=int, default=16, help="views to advance; overlap is window-step")
    ap.add_argument("--long-side", type=int, default=704)
    ap.add_argument("--wm-root", default="/content/HY-World-2.0/hyworld2")
    args = ap.parse_args()

    seg = Path(args.seg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((seg / "camera_params.json").read_text())
    c2w = {int(e["camera_id"]): np.array(e["matrix"], float) for e in meta["extrinsics"]}
    K = {int(e["camera_id"]): np.array(e["matrix"], float) for e in meta["intrinsics"]}
    order = sorted(c2w)
    images = sorted((seg / "images").glob("*.png"))
    if len(images) != len(order):
        raise SystemExit(f"{len(images)} images vs {len(order)} cameras in {seg}")
    print(f"{len(order)} views available")

    # Windows of `window` views, advancing `step`, last one clamped to the end.
    starts = list(range(0, max(1, len(order) - args.window + 1), args.step))
    if starts and starts[-1] + args.window < len(order):
        starts.append(len(order) - args.window)
    if not starts:
        starts = [0]

    # Frame anchor: the first window's normalisation. Every later window is
    # mapped through its own normalisation and back through this one, so all
    # outputs share a single coordinate system.
    w0 = order[starts[0]:starts[0] + args.window]
    anchor_center, anchor_scale = pose_norm_stats(
        np.stack([c2w[i][:3, 3] for i in w0])
    )
    print(f"anchor: centre {anchor_center.round(2)}, scale {anchor_scale:.2f}")

    merged_means, merged_colors = [], []
    report = []

    for wi, start in enumerate(starts):
        chunk = order[start:start + args.window]
        wdir = out / f"w{wi:02d}"
        if (wdir / "points.npy").exists():
            print(f"window {wi}: cached")
        else:
            work = out / f"work{wi:02d}"
            if work.exists():
                shutil.rmtree(work)
            (work / "images").mkdir(parents=True)
            for j, idx in enumerate(chunk):
                shutil.copy(images[idx], work / "images" / f"{j:04d}.png")

            # worldrecon.pipeline reads this as JSON (load_prior_camera opens it
            # with json.load), keyed by image stem, so an .npz here would be
            # rejected or silently ignored. Intrinsics must follow the same
            # chunk order as the copied images.
            priors = {
                "num_cameras": len(chunk),
                "extrinsics": [
                    {"camera_id": j, "matrix": c2w[i].tolist()}
                    for j, i in enumerate(chunk)
                ],
                "intrinsics": [
                    {"camera_id": j, "matrix": K[i].tolist()}
                    for j, i in enumerate(chunk)
                ],
            }
            (work / "cameras.json").write_text(json.dumps(priors, indent=2))
            wdir.mkdir(parents=True, exist_ok=True)
            env = {
                "HF_HOME": "/content/hf",
                "HF_HUB_OFFLINE": "1",
                "PYTHONPATH": f"{args.wm_root}:{args.wm_root}/worldgen",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_VISIBLE_DEVICES": "0",
            }
            cmd = [
                sys.executable, "-m", "worldrecon.pipeline",
                "--input_path", str(work / "images"),
                "--prior_cam_path", str(work / "cameras.json"),
                "--strict_output_path", str(wdir / "raw"),
                "--enable_bf16", f"--target_size={args.long_side}",
                "--no_interactive",
            ]
            print(f"window {wi}: {len(chunk)} views, views {start}-{start+len(chunk)-1}")
            r = subprocess.run(cmd, cwd=args.wm_root, env={**__import__("os").environ, **env})
            if r.returncode != 0:
                print(f"window {wi} FAILED rc={r.returncode}")
                report.append({"window": wi, "ok": False})
                continue

        # Map this window's cloud back into the anchor frame. WorldMirror writes
        # points.ply in its normalised space; inverting the transform it applied
        # puts every window on the anchor's coordinates.
        ply = wdir / "raw" / "points.ply"
        if not ply.exists():
            print(f"window {wi}: no points produced")
            report.append({"window": wi, "ok": False})
            continue

        import trimesh
        cloud = trimesh.load(str(ply))
        pts = np.asarray(cloud.vertices, dtype=np.float64)
        cols = (np.asarray(cloud.colors)[:, :3] / 255.0) if hasattr(cloud, "colors") and len(cloud.colors) else np.full((len(pts), 3), 0.5)

        c_this, s_this = pose_norm_stats(np.stack([c2w[i][:3, 3] for i in chunk]))
        # Undo this window's own normalisation, then apply the anchor's.
        world = from_normalized(pts, c_this, s_this)
        merged_means.append(world)
        merged_colors.append(cols)
        report.append({"window": wi, "ok": True, "views": len(chunk),
                       "points": int(len(pts))})

    if merged_means:
        import trimesh
        allpts = np.concatenate(merged_means)
        allcol = np.concatenate(merged_colors)
        # Colours are in world metres; convert back to int for trimesh.
        merged = trimesh.PointCloud(vertices=allpts,
                                    colors=(allcol * 255).clip(0, 255).astype(np.uint8))
        merged.export(str(out / "merged_points.ply"))
        span = np.ptp(allpts, axis=0)
        print(f"merged {len(allpts):,} points, extent {span.round(1)} m")

    (out / "windows.json").write_text(json.dumps(report, indent=2))
    print(f"{sum(1 for r in report if r.get('ok'))}/{len(starts)} windows ok")
    print("CHUNKS_DONE")


if __name__ == "__main__":
    main()
