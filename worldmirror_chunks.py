"""Reconstruct a long street with WorldMirror in overlapping windows, in one frame.

WorldMirror can only take about 24 views per call before it runs out of GPU
memory, so the street is cut into overlapping windows and each window is run
on its own. Every window comes back in its own frame (its cameras and depth
are predicted together, but the frame is set per call), so the windows are
placed by similarity transforms found from geometry:

  1. Consecutive windows share views. For a shared view, the same pixel
     unprojected in both windows lands on the same surface. Those pairs, plus
     the two camera centres of that view, give a trimmed Umeyama fit.
  2. The first placed window is anchored to the metric frame of the capture
     priors (camera centres plus camera axes, so rotation is fully determined).
  3. The merged scene is built from each view's own depth, once, from the
     window where that view is furthest from an edge. Moving objects are
     excluded with the clean_panos masks, and flying pixels at depth edges are
     dropped. Overlapping views therefore do not duplicate points.
  4. Drift is measured: the merged camera centres are compared with the priors.

Output `merged/` is in the folder layout worldmirror_to_gs.py reads:

  python3 worldmirror_chunks.py --seg prep/champs-elysees --out chunked
  python3 worldmirror_to_gs.py --src chunked/merged \\
      --images prep/champs-elysees/images --dst gs_data

The run step uses Colab paths (`--wm-root`, HF cache). Upload the segment's
images and camera_params.json to the Colab VM before running.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import (
    MAX_FLOAT16,
    apply_to_c2w,
    compose,
    depth_edge_mask,
    load_rgb,
    pixel_grid,
    resize_nearest,
    robust_similarity,
    spread,
    unproject,
    valid_depth,
    view_points,
    write_points_ply,
)

ROOT = Path(__file__).resolve().parent


# --- one window's output ---------------------------------------------------

def shared_pixels(da: np.ndarray, db: np.ndarray, stride: int = 8) -> np.ndarray:
    """Pixel grid where both depth maps are valid."""
    uv = pixel_grid(da.shape, stride)
    ok = valid_depth(da)[uv[:, 1], uv[:, 0]] & valid_depth(db)[uv[:, 1], uv[:, 0]]
    return uv[ok]


class Window:
    """WorldMirror output for one window, with views mapped to global ids."""

    def __init__(self, chunk: list[int], raw: Path):
        self.chunk = chunk  # global view ids in the order WorldMirror saw them
        self.raw = raw
        meta = json.loads((raw / "camera_params.json").read_text())
        n = len(chunk)
        self.c2w: list[np.ndarray] = [None] * n
        self.K: list[np.ndarray] = [None] * n
        for e in meta["extrinsics"]:
            self.c2w[int(e["camera_id"])] = np.array(e["matrix"], dtype=np.float64)
        for e in meta["intrinsics"]:
            self.K[int(e["camera_id"])] = np.array(e["matrix"], dtype=np.float64)
        if any(m is None for m in self.c2w) or len(self.c2w) != n:
            raise SystemExit(f"{raw}: expected {n} cameras, got {meta.get('num_cameras')}")

    def local(self, g: int) -> int:
        return self.chunk.index(g)

    def depth(self, j: int) -> np.ndarray:
        d = np.load(self.raw / "depth" / f"depth_{j:04d}.npy").astype(np.float64)
        return d[..., 0] if d.ndim == 3 else d


# --- alignment -------------------------------------------------------------

def align_pair(new: Window, ref: Window, shared: list[int], min_points: int):
    """Similarity mapping `new`'s frame onto `ref`'s frame, from shared views."""
    src, dst = [], []
    for g in shared:
        a, b = new.local(g), ref.local(g)
        da, db = new.depth(a), ref.depth(b)
        if da.shape != db.shape:
            raise SystemExit(f"view {g}: depth {da.shape} vs {db.shape}; windows must share a resolution")
        uv = shared_pixels(da, db)
        if len(uv):
            src.append(unproject(da, new.c2w[a], new.K[a], uv))
            dst.append(unproject(db, ref.c2w[b], ref.K[b], uv))
        # The same camera seen by both windows: an exact correspondence.
        src.append(new.c2w[a][None, :3, 3])
        dst.append(ref.c2w[b][None, :3, 3])
    src = np.concatenate(src)
    dst = np.concatenate(dst)
    if len(src) < min_points:
        raise ValueError(f"only {len(src)} correspondences (need {min_points})")
    T, rms, kept = robust_similarity(src, dst)
    return T, rms, kept, len(src)


def anchor_to_priors(win: Window, prior: dict[int, np.ndarray]):
    """Map a window onto the metric prior frame.

    Camera centres alone are collinear on a straight street, which leaves the
    roll about the street undetermined. Each camera's three axes, offset by the
    camera spread, fix the rotation completely. Both frames contribute at their
    own scale, so the fit also recovers scale.
    """
    pred = win.c2w
    prior_m = [prior[g] for g in win.chunk]
    pred_c = np.array([m[:3, 3] for m in pred])
    prior_c = np.array([m[:3, 3] for m in prior_m])
    Lp, Lq = spread(pred_c), spread(prior_c)
    src, dst = [pred_c], [prior_c]
    for axis in range(3):
        src.append(pred_c + Lp * np.array([m[:3, axis] for m in pred]))
        dst.append(prior_c + Lq * np.array([m[:3, axis] for m in prior_m]))
    T, rms, _ = robust_similarity(np.vstack(src), np.vstack(dst))
    return T, rms / Lq


# --- running WorldMirror ---------------------------------------------------

def run_window(wi: int, chunk: list[int], images: list[Path], c2w, K,
               out: Path, args) -> None:
    work = out / f"work{wi:02d}"
    wdir = out / f"w{wi:02d}"
    if work.exists():
        shutil.rmtree(work)
    (work / "images").mkdir(parents=True)
    for j, idx in enumerate(chunk):
        shutil.copy(images[idx], work / "images" / f"{j:04d}.png")

    # worldrecon.pipeline reads this as JSON (load_prior_camera uses json.load),
    # keyed by camera_id in chunk order, matching the copied images.
    priors = {
        "num_cameras": len(chunk),
        "extrinsics": [{"camera_id": j, "matrix": c2w[i].tolist()} for j, i in enumerate(chunk)],
        "intrinsics": [{"camera_id": j, "matrix": K[i].tolist()} for j, i in enumerate(chunk)],
    }
    (work / "cameras.json").write_text(json.dumps(priors, indent=2))
    wdir.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "HF_HOME": args.hf_home,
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
    print(f"window {wi}: {len(chunk)} views, views {chunk[0]}-{chunk[-1]}")
    subprocess.run(cmd, cwd=args.wm_root, env=env)


def window_ready(raw: Path) -> bool:
    return (raw / "camera_params.json").exists() and (raw / "depth").is_dir()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segment dir with images/, camera_params.json, masks/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--step", type=int, default=16, help="views to advance; overlap is window-step")
    ap.add_argument("--long-side", type=int, default=704)
    ap.add_argument("--min-points", type=int, default=2000,
                    help="minimum correspondences needed to place a window")
    ap.add_argument("--stride", type=int, default=2, help="pixel stride when exporting points")
    ap.add_argument("--edge-rel", type=float, default=0.05,
                    help="relative depth jump that marks a flying pixel")
    ap.add_argument("--voxel", type=float, default=0.02,
                    help="merged cloud dedup voxel size in metres")
    ap.add_argument("--only-windows", default=None,
                    help="comma-separated window indices to run and merge, e.g. 0 or 0,1")
    ap.add_argument("--wm-root", default="/content/HY-World-2.0/hyworld2")
    ap.add_argument("--hf-home", default="/content/hf")
    args = ap.parse_args()
    wanted = (None if args.only_windows is None
              else {int(x) for x in args.only_windows.split(",") if x.strip()})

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
    masks_dir = seg / "masks"
    print(f"{len(order)} views available" + (f", masks in {masks_dir}" if masks_dir.is_dir() else ""))

    # Windows of `window` views, advancing `step`, last one clamped to the end.
    starts = list(range(0, max(1, len(order) - args.window + 1), args.step))
    if starts and starts[-1] + args.window < len(order):
        starts.append(len(order) - args.window)
    chunks = [order[s:s + args.window] for s in starts]

    wins: list[Window | None] = []
    report = []
    for wi, chunk in enumerate(chunks):
        if wanted is not None and wi not in wanted:
            wins.append(None)
            report.append({"window": wi, "ok": False, "reason": "not requested"})
            continue
        wdir = out / f"w{wi:02d}"
        raw = wdir / "raw"
        # A window folder is only reused if it was made for this exact chunk.
        # Otherwise a change to --window or --step would silently reuse views
        # that no longer line up with the cameras.
        chunk_file = wdir / "chunk.json"
        same_chunk = chunk_file.exists() and json.loads(chunk_file.read_text()) == chunk
        if window_ready(raw) and same_chunk:
            print(f"window {wi}: cached")
        else:
            if wdir.exists():
                print(f"window {wi}: stale or missing, rerunning")
                shutil.rmtree(wdir)
            wdir.mkdir(parents=True)
            chunk_file.write_text(json.dumps(chunk))
            run_window(wi, chunk, images, c2w, K, out, args)
        if not window_ready(raw):
            print(f"window {wi} FAILED: no output in {raw}")
            wins.append(None)
            report.append({"window": wi, "ok": False, "reason": "worldrecon produced no output"})
            continue
        wins.append(Window(chunk, raw))

    # --- place every window in one frame ---------------------------------
    # placed[wi] maps that window's frame into the world (prior metric) frame.
    placed: dict[int, tuple] = {}
    for wi, win in enumerate(wins):
        if win is None:
            continue
        if not placed:
            T, resid = anchor_to_priors(win, c2w)
            placed[wi] = T
            print(f"window {wi}: anchored to priors, scale {T[0]:.4f}, "
                  f"residual {resid:.3f} of camera spread")
            report.append({"window": wi, "ok": True, "anchor": "priors",
                           "scale": T[0], "residual_frac": resid})
            continue
        ref_idx = None
        shared: list[int] = []
        for pj in sorted(placed, reverse=True):  # most recent neighbour first
            shared = sorted(set(win.chunk) & set(wins[pj].chunk))
            if shared:
                ref_idx = pj
                break
        if ref_idx is None:
            print(f"window {wi}: no placed window shares views; skipped")
            report.append({"window": wi, "ok": False, "reason": "no overlap with placed windows"})
            continue
        try:
            T_rel, rms, kept, total = align_pair(win, wins[ref_idx], shared, args.min_points)
        except ValueError as e:
            print(f"window {wi}: alignment failed: {e}")
            report.append({"window": wi, "ok": False, "reason": str(e)})
            continue
        placed[wi] = compose(placed[ref_idx], T_rel)
        print(f"window {wi}: aligned to window {ref_idx} over {len(shared)} shared views, "
              f"{kept}/{total} pairs kept, rms {rms:.4f}, scale {T_rel[0]:.4f}")
        report.append({"window": wi, "ok": True, "ref": ref_idx, "shared_views": len(shared),
                       "pairs": total, "inliers": kept, "rms": rms, "scale": T_rel[0]})

    if not placed:
        raise SystemExit("no window could be placed")

    # --- each view comes from the placed window where it is most central -
    assign: dict[int, tuple[int, int]] = {}
    for g in order:
        best = None
        for wi in placed:
            win = wins[wi]
            if g not in win.chunk:
                continue
            j = win.local(g)
            centrality = min(j, len(win.chunk) - 1 - j)
            if best is None or centrality > best[0]:
                best = (centrality, wi, j)
        if best is not None:
            assign[g] = (best[1], best[2])
    missing = [g for g in order if g not in assign]

    # --- merged outputs -----------------------------------------------------
    merged = out / "merged"
    if merged.exists():
        shutil.rmtree(merged)
    (merged / "depth").mkdir(parents=True)
    (merged / "normal").mkdir(parents=True)

    pts_all, col_all = [], []
    extrinsics, intrinsics = [], []
    for g in order:
        if g not in assign:
            continue
        wi, j = assign[g]
        win, T = wins[wi], placed[wi]
        s = T[0]
        depth = win.depth(j)
        ok = depth_edge_mask(depth, rel=args.edge_rel)  # scale-free, so edit before scaling
        mask_path = masks_dir / images[g].name
        if mask_path.exists():
            keep = np.array(Image.open(mask_path).convert("L")) > 127
            ok &= resize_nearest(keep, depth.shape)
        scaled = depth * s
        # Scaling can push a valid depth past what stage 5's 16-bit PNG holds.
        ok &= scaled < MAX_FLOAT16
        world_c2w = apply_to_c2w(T, win.c2w[j])
        K_j = win.K[j]
        rgb = load_rgb(images[g], depth.shape)
        pts, cols = view_points(scaled, world_c2w, K_j, rgb=rgb, valid=ok, stride=args.stride)
        pts_all.append(pts)
        col_all.append(cols)

        extrinsics.append({"camera_id": g, "matrix": world_c2w.tolist()})
        intrinsics.append({"camera_id": g, "matrix": K_j.tolist()})
        # Depth stored for stage 5 has the same validity as the points.
        np.save(merged / "depth" / f"depth_{g:04d}.npy",
                np.where(ok, scaled, 0.0).astype(np.float32))
        normal_src = win.raw / "normal" / f"normal_{j:04d}.png"
        if normal_src.exists():
            shutil.copy(normal_src, merged / "normal" / f"normal_{g:04d}.png")

    pts = np.concatenate(pts_all)
    cols = np.concatenate(col_all)
    keys = np.floor(pts / args.voxel).astype(np.int64)
    _, keep_idx = np.unique(keys, axis=0, return_index=True)
    pts, cols = pts[keep_idx], cols[keep_idx]
    write_points_ply(merged / "points.ply", pts, cols)
    print(f"merged {len(pts):,} points from {len(assign)} views, "
          f"extent {np.ptp(pts, axis=0).round(1)} m")

    (merged / "camera_params.json").write_text(json.dumps({
        "num_cameras": len(extrinsics), "extrinsics": extrinsics, "intrinsics": intrinsics,
    }, indent=2))

    # --- drift: merged camera centres against the capture priors -----------
    # The priors are the Street View positions, in metres. Any gap is error
    # from chaining the windows, plus whatever the priors themselves carry.
    errs = {e["camera_id"]: float(np.linalg.norm(np.array(e["matrix"])[:3, 3] - c2w[e["camera_id"]][:3, 3]))
            for e in extrinsics}
    drift = {"mean_m": float(np.mean(list(errs.values()))),
             "max_m": float(max(errs.values())),
             "worst_view": int(max(errs, key=errs.get)),
             "last_view_m": float(errs[max(errs)]) if errs else None}
    prior_spread = spread(np.array([c2w[g][:3, 3] for g in order]))
    merged_spread = spread(np.array([e["matrix"] for e in extrinsics])[:, :3, 3])
    print(f"drift vs priors: mean {drift['mean_m']:.2f} m, max {drift['max_m']:.2f} m "
          f"(view {drift['worst_view']}), last view {drift['last_view_m']:.2f} m")
    print(f"camera spread (RMS radius): priors {prior_spread:.1f} m, merged {merged_spread:.1f} m")
    if missing:
        print(f"WARNING: {len(missing)} views not covered by any placed window: {missing[:10]}")

    (out / "windows.json").write_text(json.dumps(
        {"windows": report, "missing_views": missing, "drift": drift,
         "prior_spread_m": prior_spread, "merged_spread_m": merged_spread}, indent=2))
    print(f"{len(placed)}/{len(chunks)} windows placed")
    print("CHUNKS_DONE")


if __name__ == "__main__":
    main()
