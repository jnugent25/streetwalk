"""Convert a WorldMirror run into the folder stage 5 trains on.

Stage 5 (`world_gs_trainer`) reads a directory with:

  images/<name>.png       RGB frames
  depths/<name>.png       16-bit, depth stored as float16 reinterpreted as uint16
  normals/<name>.png      RGB, (n + 1) / 2
  cameras.json            {name: {"extrinsic": 4x4 w2c, "intrinsic": 3x3}}
  points.ply              seed points for the Gaussians

and the refine / render tools read cameras.npz (camera-to-world poses).

WorldMirror writes depth/depth_XXXX.npy (real float depths), normal/ and
camera_params.json (camera-to-world). It does not write the input images.

Three things are applied on the way through:

  * moving-object masks (clean_panos output, 0 = removed): depth is zeroed
    there, so no geometry is built from an inpainted patch;
  * WorldMirror sky masks (255 = sky): sky depth is excluded from seed geometry;
  * depth-edge filtering: flying pixels at object boundaries are dropped;
  * depths above what a float16 PNG can hold are treated as invalid, not inf.

Points are rebuilt from the masked depth rather than copied from WorldMirror's
points.ply, so the seed cloud and the depth maps agree.

  python3 worldmirror_to_gs.py --src /tmp/probe/out --images /tmp/probe/images --dst /tmp/gs_data
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import (
    MAX_FLOAT16,
    depth_edge_mask,
    load_rgb,
    resize_nearest,
    valid_depth,
    view_points,
    write_points_ply,
)

IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp")


def load_cameras(src: Path) -> tuple[dict, dict]:
    """Read camera_params.json into {index: c2w} and {index: K}."""
    path = src if src.is_file() else src / "camera_params.json"
    data = json.loads(path.read_text())
    c2w, K = {}, {}
    for entry in data["extrinsics"]:
        c2w[int(entry["camera_id"])] = np.array(entry["matrix"], dtype=np.float64)
    for entry in data["intrinsics"]:
        K[int(entry["camera_id"])] = np.array(entry["matrix"], dtype=np.float64)
    if not c2w:
        raise SystemExit("camera_params.json has no extrinsics")
    if c2w.keys() != K.keys():
        raise SystemExit("camera extrinsics and intrinsics do not have matching IDs")
    for index in c2w:
        pose, intr = c2w[index], K[index]
        if (pose.shape != (4, 4) or intr.shape != (3, 3)
                or not np.isfinite(pose).all() or not np.isfinite(intr).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
                or intr[0, 0] <= 0 or intr[1, 1] <= 0):
            raise SystemExit(f"camera {index}: invalid pose or intrinsics")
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
    """Catch a transposed or mirrored convention before it costs a GPU run."""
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
    so the PNG must hold float16 values viewed as uint16. Values float16 cannot
    represent are zeroed beforehand, so they read back as invalid rather than inf.
    """
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    depth = np.where((depth > 0) & (depth < MAX_FLOAT16), depth, 0.0)
    bits = depth.astype(np.float16).view(np.uint16)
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


def find_images(images_src: Path) -> list[Path]:
    """Images in one extension group only, so a mixed folder cannot shuffle order."""
    for pattern in IMAGE_EXTS:
        found = sorted(images_src.glob(pattern))
        if found:
            return found
    return []


def convert(args) -> None:
    src = Path(args.src)
    dst = Path(args.dst)
    for sub in ("images", "depths", "normals", "rgb_masks"):
        (dst / sub).mkdir(parents=True, exist_ok=True)

    # WorldMirror writes into a timestamped subdir unless --strict_output_path
    # was used; accept either.
    if not (src / "camera_params.json").exists():
        candidates = sorted(src.rglob("camera_params.json"))
        if not candidates:
            raise SystemExit(f"no camera_params.json under {src}")
        src = candidates[0].parent
        print(f"using {src}")

    images_src = Path(args.images) if args.images else src / "images"
    if not images_src.is_dir():
        raise SystemExit(
            f"no images at {images_src}; pass --images pointing at the folder "
            "given to worldrecon.pipeline (e.g. /tmp/probe/images)"
        )
    image_files = find_images(images_src)
    if not image_files:
        raise SystemExit(f"no images found in {images_src}")

    masks_dir = Path(args.masks) if args.masks else images_src.parent / "masks"
    use_masks = masks_dir.is_dir()
    print(f"masks: {masks_dir if use_masks else 'none'}")
    sky_masks_dir = src / "sky_mask"
    use_sky_masks = sky_masks_dir.is_dir()
    print(f"sky masks: {sky_masks_dir if use_sky_masks else 'none'}")

    c2w, K = load_cameras(src)
    override = getattr(args, "camera_override", None)
    if override:
        if getattr(args, "prior_cameras", None):
            raise SystemExit("camera override already contains intrinsics; do not combine with prior cameras")
        override_c2w, override_k = load_cameras(Path(override))
        if set(override_c2w) != set(c2w):
            raise SystemExit("camera override IDs do not match reconstructed cameras")
        c2w, K = override_c2w, override_k
        print(f"using experimental camera override: {override}")
    order = sorted(c2w)
    if order != list(range(len(order))):
        raise SystemExit("reconstructed camera IDs must be consecutive from zero; depth files use view order")
    if len(image_files) != len(order):
        raise SystemExit(
            f"{len(image_files)} images but {len(order)} cameras; "
            "the depth files are indexed by view order, so these must match"
        )
    # The splitter's names encode view indices. A stale or missing view can
    # otherwise silently attach an image to a different camera/depth map.
    if any(path.stem.startswith("pano_") for path in image_files):
        expected = [f"pano_{i:04d}" for i in order]
        if [path.stem for path in image_files] != expected:
            raise SystemExit("panorama image filenames do not match camera/depth order")
    prior_K = None
    if getattr(args, "prior_cameras", None):
        _, prior_K = load_cameras(Path(args.prior_cameras))
        if set(prior_K) != set(order):
            raise SystemExit("prior camera IDs do not match reconstructed cameras")

    cameras = {}
    w2cs, c2ws, Ks, sizes = [], [], [], []
    worst = 0.0
    points_pts, points_cols = [], []
    dropped = {"mask": 0, "sky": 0, "edge": 0, "range": 0}
    wedge_headings = getattr(args, "seed_wedge_headings", 0)
    if wedge_headings < 0 or (wedge_headings and len(order) % wedge_headings):
        raise SystemExit("seed-wedge-headings must be zero or divide the number of views")

    for position, index in enumerate(order):
        name = f"{index:04d}"
        depth_npy = src / "depth" / f"depth_{index:04d}.npy"
        normal_png = src / "normal" / f"normal_{index:04d}.png"
        if not depth_npy.exists():
            raise SystemExit(f"view {index}: no depth at {depth_npy}")

        depth = np.load(depth_npy)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.ndim != 2 or not depth.size:
            raise SystemExit(f"view {index}: invalid depth shape {depth.shape}")
        depth = depth.astype(np.float64)
        rgb_keep = np.ones(depth.shape, dtype=bool)

        if prior_K is not None:
            # WorldMirror preprocesses these views by resizing to the output
            # depth dimensions. Its camera head predicts a different focal
            # length, but the perspective split's input intrinsics are known.
            with Image.open(image_files[position]) as original:
                width, height = original.size
            K[index] = prior_K[index].copy()
            K[index][0, :] *= depth.shape[1] / width
            K[index][1, :] *= depth.shape[0] / height

        # Validity: finite and in range, minus flying pixels, minus moving objects.
        ok = valid_depth(depth)
        dropped["range"] += int((~ok).sum())
        edge_ok = depth_edge_mask(depth, rel=args.edge_rel)
        dropped["edge"] += int((ok & ~edge_ok).sum())
        ok &= edge_ok
        if use_masks:
            mask_path = masks_dir / image_files[position].name
            if not mask_path.is_file():
                raise SystemExit(f"view {index}: missing keep mask {mask_path}")
            keep = np.array(Image.open(mask_path).convert("L")) > 127
            keep = resize_nearest(keep, depth.shape)
            rgb_keep &= keep
            dropped["mask"] += int((ok & ~keep).sum())
            ok &= keep
        if use_sky_masks:
            sky_path = sky_masks_dir / f"sky_mask_{index:04d}.png"
            if not sky_path.is_file():
                raise SystemExit(f"view {index}: missing sky mask {sky_path}")
            sky = np.array(Image.open(sky_path).convert("L")) > 127
            sky = resize_nearest(sky, depth.shape)
            dropped["sky"] += int((ok & sky).sum())
            ok &= ~sky
        depth_out = np.where(ok, depth, 0.0)

        # Depth is written at the model's resolution, so the image is the thing
        # to resize: they must be pixel-aligned or training dies on width.
        image = load_rgb(image_files[position], depth.shape)
        Image.fromarray(image).save(dst / "images" / f"{name}.png")
        # Unlike depth validity, this mask excludes only artificial pixels;
        # sky remains valid RGB supervision even though it has no depth.
        Image.fromarray((rgb_keep * 255).astype(np.uint8)).save(dst / "rgb_masks" / f"{name}.png")
        save_depth_16bit(depth_out, dst / "depths" / f"{name}.png")
        worst = max(worst, verify_depth_roundtrip(depth_out, dst / "depths" / f"{name}.png"))

        if not normal_png.exists():
            raise SystemExit(f"view {index}: no normal map at {normal_png}")
        with Image.open(normal_png) as normal:
            if normal.size != (depth.shape[1], depth.shape[0]):
                raise SystemExit(f"view {index}: normal dimensions do not match depth")
            normal_rgb = np.array(normal.convert("RGB"))
        # The trainer's normal-loss mask is derived from normal magnitude,
        # not from the saved depth validity. Neutral RGB decodes near zero and
        # excludes sky, removed objects and rejected depth edges from that loss.
        normal_rgb[~ok] = 128
        Image.fromarray(normal_rgb).save(dst / "normals" / f"{name}.png")

        w2c = invert_to_w2c(c2w[index])
        w2cs.append(w2c)
        c2ws.append(c2w[index])
        Ks.append(K[index])
        sizes.append((depth.shape[1], depth.shape[0]))
        cameras[name] = {
            "extrinsic": w2c.tolist(),
            "intrinsic": K[index].tolist(),
            "width": int(depth.shape[1]),
            "height": int(depth.shape[0]),
        }

        if not args.keep_worldmirror_points:
            seed_valid = ok
            if wedge_headings:
                # Experimental: select the closest heading's horizontal wedge
                # only for seeding. Keep all RGB, depth and normal supervision.
                yaw = np.arctan((np.arange(depth.shape[1]) - K[index][0, 2]) / K[index][0, 0])
                seed_valid = ok & (np.abs(yaw)[None, :] < np.pi / wedge_headings)
            pts, cols = view_points(depth_out, c2w[index], K[index], rgb=image,
                                    valid=seed_valid, stride=args.stride)
            points_pts.append(pts)
            points_cols.append(cols)

    sanity_check(w2cs)
    (dst / "cameras.json").write_text(json.dumps(cameras, indent=2))
    # The refine and render tools read camera-to-world poses from an npz.
    np.savez(dst / "cameras.npz",
             c2w=np.stack(c2ws), intrinsics=np.stack(Ks),
             width=np.array([s[0] for s in sizes]), height=np.array([s[1] for s in sizes]))

    if args.keep_worldmirror_points:
        points_src = src / "points.ply"
        if not points_src.exists():
            raise SystemExit(f"no points.ply at {points_src}; rerun without --keep-worldmirror-points")
        shutil.copy(points_src, dst / "points.ply")
        print(f"points.ply copied from WorldMirror ({points_src.stat().st_size / 1e6:.1f} MB), unmasked")
    else:
        pts = np.concatenate(points_pts)
        cols = np.concatenate(points_cols)
        write_points_ply(dst / "points.ply", pts, cols)
        print(f"points.ply rebuilt from masked depth: {len(pts):,} points")

    print(f"views: {len(cameras)}")
    print(f"dropped pixels: invalid (zero, non-finite or too far) {dropped['range']:,}, flying {dropped['edge']:,}, "
          f"moving-object mask {dropped['mask']:,}, sky {dropped['sky']:,}")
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
    parser.add_argument("--masks", default=None,
                        help="moving-object masks (0 = removed); defaults to <images>/../masks")
    parser.add_argument("--prior-cameras", default=None,
                        help="camera_params.json from the perspective splitter; use its known intrinsics")
    parser.add_argument("--camera-override", default=None,
                        help="experimental camera_params.json with model-frame poses and depth-resolution intrinsics")
    parser.add_argument("--edge-rel", type=float, default=0.05,
                        help="relative depth jump that marks a flying pixel")
    parser.add_argument("--stride", type=int, default=2, help="pixel stride for seed points")
    parser.add_argument("--seed-wedge-headings", type=int, default=0,
                        help="experimental: seed only each view's central 360/headings-degree wedge; 0 disables")
    parser.add_argument("--keep-worldmirror-points", action="store_true",
                        help="copy WorldMirror's points.ply instead of rebuilding it (no masks applied)")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
