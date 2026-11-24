"""Reconstruct a panorama corridor with DA3 and write stage-5 training data.

This replaces the WorldMirror path. DA3 (`panoramic-da3`) is panoramic-native:
it slices each panorama into overlapping perspective views itself, runs
Depth Anything 3 jointly over the whole batch, and returns world-space point
clouds plus a consensus pose per panorama. That removes two things we had to
hand-write before — the equirectangular split and the camera-to-world maths —
and its depth-only head has no dense output layer, which is what OOM'd on
192 views.

  python3 da3_reconstruct.py --panos /tmp/t24 --out /tmp/da3 --step 30

Writes:
  <out>/points.ply        merged world-space cloud
  <out>/cameras.json      one entry per view, in stage 5's layout
  <out>/images/           the perspective slices
  <out>/report.json       kept/dropped views and pose spread per panorama

The camera poses are the part that must be exact: stage 5 inverts a
world-to-camera itself, so a transposed convention produces a mirrored scene
that still trains and still renders. `verify_poses` checks the geometry against
DA3's own backprojection instead of trusting it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_panoramas(root: Path, limit: int | None) -> dict:
    """{filename stem: BGR array}, as panoramic_da3's Loader expects."""
    files = sorted(root.glob("*.jpg")) or sorted(root.glob("*.png"))
    if not files:
        raise SystemExit(f"no panoramas under {root}")
    if limit:
        files = files[:limit]
    return {p.stem: np.array(Image.open(p).convert("RGB"))[:, :, ::-1].copy() for p in files}


def c2w_from_center_rotation(center: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Compose a pano pose and a view rotation into a 4x4 camera-to-world.

    `pano_poses` gives a centre and a rotation for the panorama; a View's
    `rotation()` maps a camera ray into its panorama's frame. Multiplying them
    puts the view in world space. Both are rotation-only, so the translation is
    the panorama centre.
    """
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = center
    return c2w


def intrinsics_from_view(view) -> np.ndarray:
    """Pinhole K from the view's own focal length and size."""
    f = float(view.focal_px)
    return np.array(
        [[f, 0.0, view.width / 2.0],
         [0.0, f, view.height / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def verify_poses(cloud: np.ndarray, c2w_list: list[np.ndarray], K_list: list[np.ndarray]) -> float:
    """Project the cloud through the cameras and confirm it lands in frame.

    A point cloud built by backprojecting depth should sit in front of the
    cameras that produced it. If world-to-camera is transposed or the rotation
    is inverted, the cloud projects behind the camera or off to one side, which
    is invisible in a render until it looks wrong. Return the share of sampled
    points that land inside the image with positive depth.
    """
    if not len(c2w_list) or cloud.size == 0:
        return 0.0
    sample = cloud[np.random.default_rng(0).choice(len(cloud), min(2000, len(cloud)), replace=False)]
    inside = 0
    total = 0
    for c2w, K in zip(c2w_list, K_list):
        w2c = np.linalg.inv(c2w)
        cam = (w2c[:3, :3] @ sample.T).T + w2c[:3, 3]
        front = cam[:, 2] > 0
        if not front.any():
            continue
        uv = (K @ cam[front].T).T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        inside += int(((u >= 0) & (u < 2 * K[0, 2]) & (v >= 0) & (v < 2 * K[1, 2])).sum())
        total += int(front.sum())
    return inside / total if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panos", required=True, help="directory of panoramas")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--step", type=int, default=30, help="yaw degrees between views")
    parser.add_argument("--hfov", type=float, default=90.0)
    parser.add_argument("--limit", type=int, default=0, help="only the first N panoramas")
    parser.add_argument("--save-slices", action="store_true",
                        help="write the perspective slices as PNGs (needed for training)")
    args = parser.parse_args()

    from panoramic_da3 import Loader, PointCloud, Saver, Settings, panoramic_da3

    root = Path(args.panos)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = load_panoramas(root, args.limit or None)
    print(f"{len(images)} panoramas")

    panoramas = Loader(list(images.values()))
    # keep pano ids aligned with the images we loaded, in the same order
    ids = list(images.keys())
    if len(panoramas) == len(ids):
        panoramas = {ids[i]: p for i, p in enumerate(panoramas.values())}

    settings = Settings(da3_model=args.model, step_degrees=args.step, hfov=args.hfov)
    point_clouds, result = panoramic_da3(panoramas, settings)
    cloud = PointCloud.merge(point_clouds.values())
    print(f"points: {len(cloud.points):,}")

    Saver(cloud.points, str(out / "points.ply"), colors=cloud.colours)

    # --- cameras: one entry per surviving view -------------------------------
    img_dir = out / "images"
    img_dir.mkdir(exist_ok=True)
    cameras = {}
    c2ws, Ks = [], []
    for index, view in enumerate(result.views):
        pose = result.pano_poses.get(view.pano_id)
        if pose is None:
            continue
        center = np.asarray(pose["center"], dtype=np.float64).reshape(3)
        rot = np.asarray(pose["rotation"], dtype=np.float64).reshape(3, 3)
        # View.rotation() maps a camera ray into the panorama frame, so the
        # view's world rotation is pano_rotation @ view_rotation.
        c2w = c2w_from_center_rotation(center, rot @ view.rotation())
        K = intrinsics_from_view(view)
        name = f"{len(cameras):04d}"
        if args.save_slices:
            Image.fromarray(view.image[:, :, ::-1]).save(img_dir / f"{name}.png")
        cameras[name] = {
            "extrinsic": np.linalg.inv(c2w).tolist(),
            "intrinsic": K.tolist(),
            "width": int(view.width),
            "height": int(view.height),
        }
        c2ws.append(c2w)
        Ks.append(K)

    (out / "cameras.json").write_text(json.dumps(cameras, indent=2))
    print(f"cameras: {len(cameras)}")

    share = verify_poses(cloud.points, c2ws, Ks)
    print(f"points landing inside a camera frustum: {share:.1%}")

    report = {
        "panoramas": len(images),
        "points": int(len(cloud.points)),
        "views": len(cameras),
        "frustum_share": round(share, 4),
        "keep_counts": {str(k): list(v) for k, v in (result.pano_keep_counts or {}).items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    # A correctly composed pose set keeps most of the cloud in front of the
    # cameras. This is a coarse gate: it catches a transposed rotation, which
    # would otherwise only show up as a mirrored scene after training.
    if share < 0.5:
        raise SystemExit(
            f"only {share:.1%} of points project inside a camera; the pose "
            "composition is probably wrong"
        )
    print("RECONSTRUCT_OK")


if __name__ == "__main__":
    main()
