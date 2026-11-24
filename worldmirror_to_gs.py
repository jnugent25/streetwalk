"""Convert a WorldMirror run into the folder stage 5 trains on.

Stage 5 (`world_gs_trainer`) reads a directory with:

  images/<name>.png       RGB frames
  depths/<name>.png       16-bit, depth stored as float16 reinterpreted as uint16
  normals/<name>.png      RGB, (n + 1) / 2
  cameras.json            {name: {"extrinsic": 4x4 w2c, "intrinsic": 3x3}}

WorldMirror writes something close but not identical:

  depth/depth_0000.npy    real float depths (the PNG beside it is 8-bit and
                          normalised, so it cannot be used for training)
  normal/normal_0000.png  already (n + 1) / 2, same as stage 5 wants
  camera_params.json      {"num_cameras", "extrinsics": [{"camera_id",
                          "matrix"}], "intrinsics": [...]} in camera-to-world

The two differences that matter: depth encoding, and c2w vs the w2c that stage
5 inverts itself. Getting the second one wrong mirrors the scene, which still
trains and still renders, so it is checked rather than assumed.

  python3 worldmirror_to_gs.py --src /tmp/probe/out --dst /tmp/gs_data
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def load_cameras(src: Path) -> tuple[dict, dict]:
    """Read camera_params.json into {index: c2w} and {index: K}."""
    data = json.loads((src / "camera_params.json").read_text())
    c2w, K = {}, {}
    for entry in data["extrinsics"]:
        c2w[int(entry["camera_id"])] = np.array(entry["matrix"], dtype=np.float64)
    for entry in data["intrinsics"]:
        K[int(entry["camera_id"])] = np.array(entry["matrix"], dtype=np.float64)
    if not c2w:
        raise SystemExit("camera_params.json has no extrinsics")
    return c2w, K


def invert_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Invert a camera-to-world matrix. Rotation is orthonormal, so transpose."""
    w2c = np.eye(4, dtype=np.float64)
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t
    return w2c


def sanity_check(w2c_list: list[np.ndarray]) -> None:
    """Catch a transposed or mirrored convention before it costs a GPU run.

    Two properties hold for any correct w2c set: the rotation is orthonormal
    with determinant +1, and cameras looking at a shared scene keep a
    consistent handedness. A silent transpose usually flips one of these.
    """
    if not w2c_list:
        raise SystemExit("no cameras")
    for i, w2c in enumerate(w2c_list):
        R = w2c[:3, :3]
        det = np.linalg.det(R)
        ortho = np.abs(R @ R.T - np.eye(3)).max()
        if det < 0:
            raise SystemExit(f"camera {i}: determinant {det:.3f} means the rotation mirrors the scene")
        if abs(det - 1) > 1e-3 or ortho > 1e-3:
            raise SystemExit(f"camera {i}: rotation not orthonormal (det={det:.3f}, err={ortho:.2e})")


def save_depth_16bit(depth: np.ndarray, path: Path) -> None:
    """Store float depth the way HY-World's loader expects.

    `load_16bit_png_depth` reads uint16 and reinterprets the bits as float16,
    so the PNG must hold float16 values viewed as uint16. Writing a normalised
    8-bit ramp here would produce plausible-looking but wrong geometry.
    """
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    bits = np.clip(depth, 0, None).astype(np.float16).view(np.uint16)
    Image.fromarray(bits).save(path)


def verify_depth_roundtrip(depth: np.ndarray, path: Path) -> float:
    """Reload what was just written and report the relative error."""
    reloaded = np.frombuffer(np.array(Image.open(path), dtype=np.uint16), dtype=np.float16)
    original = np.clip(np.nan_to_num(depth.astype(np.float32)), 0, None).ravel()
    reloaded = reloaded.astype(np.float32)
    if original.shape != reloaded.shape:
        raise SystemExit("depth roundtrip changed the shape")
    mask = original > 0
    if not mask.any():
        return 0.0
    return float(np.abs(reloaded[mask] - original[mask]).max() / max(original[mask].max(), 1e-6))


def convert(args) -> None:
    src = Path(args.src)
    dst = Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "depths").mkdir(parents=True, exist_ok=True)
    (dst / "normals").mkdir(parents=True, exist_ok=True)

    # WorldMirror writes into a timestamped subdir unless --strict_output_path
    # was used; accept either.
    if not (src / "camera_params.json").exists():
        candidates = sorted(p for p in src.rglob("camera_params.json"))
        if not candidates:
            raise SystemExit(f"no camera_params.json under {src}")
        src = candidates[0].parent
        print(f"using {src}")

    # WorldMirror saves depth, normals, cameras and points but NOT the input
    # images, so they have to come from the directory that was fed to it.
    images_src = Path(args.images) if args.images else src / "images"
    if not images_src.is_dir():
        raise SystemExit(
            f"no images at {images_src}; pass --images pointing at the folder "
            "given to worldrecon.pipeline (e.g. /tmp/probe/images)"
        )
    image_files = sorted(
        p for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp")
        for p in images_src.glob(ext)
    )
    if not image_files:
        raise SystemExit(f"no images found in {images_src}")

    c2w, K = load_cameras(src)
    order = sorted(c2w)
    if len(image_files) != len(order):
        raise SystemExit(
            f"{len(image_files)} images but {len(order)} cameras; "
            "the depth files are indexed by view order, so these must match"
        )

    cameras = {}
    w2cs = []
    worst = 0.0
    for position, index in enumerate(order):
        name = f"{index:04d}"
        depth_npy = src / "depth" / f"depth_{index:04d}.npy"
        normal_png = src / "normal" / f"normal_{index:04d}.png"
        # Depth and normals are written per view index; the images are the
        # input order, which is the same thing because prepare_input sorts.
        image_src = image_files[position]

        # Depth and normals are written at the model's target_size (448 wide,
        # centre-cropped), while the input images are at capture resolution.
        # They must be pixel-aligned or training dies with a width mismatch, and
        # the intrinsics are already expressed in the depth resolution, so the
        # image is the thing to resize.
        image = Image.open(image_src).convert("RGB")
        if depth_npy.exists():
            target_h, target_w = np.load(depth_npy).shape[:2]
            if image.size != (target_w, target_h):
                image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
        image.save(dst / "images" / f"{name}.png")

        if depth_npy.exists():
            depth = np.load(depth_npy)
            if depth.ndim == 3:
                depth = depth[..., 0]
            save_depth_16bit(depth, dst / "depths" / f"{name}.png")
            worst = max(worst, verify_depth_roundtrip(depth, dst / "depths" / f"{name}.png"))
        else:
            print(f"warning: no depth for view {index}")

        if normal_png.exists():
            shutil.copy(normal_png, dst / "normals" / f"{name}.png")

        w2c = invert_to_w2c(c2w[index])
        w2cs.append(w2c)
        cameras[name] = {
            "extrinsic": w2c.tolist(),
            "intrinsic": K[index].tolist(),
            "width": int(Image.open(dst / "images" / f"{name}.png").size[0]),
            "height": int(Image.open(dst / "images" / f"{name}.png").size[1]),
        }

    sanity_check(w2cs)
    (dst / "cameras.json").write_text(json.dumps(cameras, indent=2))

    # Stage 5 initializes the Gaussians from points.ply in the data dir; without
    # it the parser finds no points and training cannot start. WorldMirror writes
    # it beside its other outputs, not inside the images folder.
    points_src = src / "points.ply"
    if points_src.exists():
        shutil.copy(points_src, dst / "points.ply")
        print(f"points.ply copied ({points_src.stat().st_size / 1e6:.1f} MB)")
    else:
        # A worldrecon run with --no_save_points leaves nothing to seed from.
        raise SystemExit(
            f"no points.ply at {points_src}; rerun worldrecon without --no_save_points"
        )

    print(f"views: {len(cameras)}")
    print(f"worst depth roundtrip relative error: {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("depth encoding lossy beyond float16 precision; check the writer")
    print("CONVERT_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="WorldMirror output directory")
    parser.add_argument("--dst", required=True, help="gs_data directory to write")
    parser.add_argument("--images", default=None,
                        help="the images fed to worldrecon.pipeline; WorldMirror "
                             "does not copy them into its own output")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
