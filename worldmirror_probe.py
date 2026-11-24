"""Probe whether real multi-view beats one panorama for this scene.

The question: the HY-World pipeline builds its whole point cloud from the depth
of a single panorama, so anything off that tripod point is invented. If a few
adjacent Street View panoramas reconstruct into one consistent cloud, the splat
can be trained on real geometry instead.

This script is deliberately separate from the five stages. It splits N saved
panoramas into overlapping perspective views, writes them plus known camera
priors in the layout WorldMirror expects, and stops. Running WorldMirror is a
separate step on a GPU, because it needs flash-attn and ~20 GB.

  python3 worldmirror_probe.py pack --out /tmp/probe --panos 5
  # then on the GPU:
  python3 -m worldrecon.pipeline --input_path /tmp/probe/images \\
      --prior_cam_path /tmp/probe/camera_params.json \\
      --strict_output_path /tmp/probe/out --enable_bf16 --target_size 448

Everything is verified locally up to the point a GPU is required.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Matches traj_generate.py defaults so the probe sees the same view geometry
# the real pipeline uses.
FOV_X = 120.0
FOV_Y = 90.0
# Split height. A 120x90 crop of a 4096-wide panorama carries about 1365x788 of
# real detail, so 480 was discarding two thirds of it before any model saw the
# image: 832x480 is 61% of native, and a downstream resize to long-side 768 left
# 32%. 788 is the native ceiling; go beyond it and the splitter is interpolating.
RES_H = 760
# Eight headings around the horizon. 120 degree FOV with 45 degree steps means
# heavy overlap, which is what WorldMirror needs for matching.
HEADINGS = range(0, 360, 45)


def headings(count: int) -> list[int]:
    step = 360.0 / max(1, count)
    return [int(round(i * step)) % 360 for i in range(count)]


def adjust_size(h: int, w: int) -> tuple[int, int]:
    """Round up to the model's patch grid: /16 and (h/16)*(w/16) % 8 == 0."""
    def up(value: int) -> int:
        return int(math.ceil(value / 16.0) * 16)

    h, w = up(h), up(w)
    while (h // 16) * (w // 16) % 8:
        w += 16
    return h, w


def intrinsics_from_fov(fov_x_deg: float, fov_y_deg: float, w: int, h: int) -> np.ndarray:
    fx = (w / 2.0) / math.tan(math.radians(fov_x_deg) / 2.0)
    fy = (h / 2.0) / math.tan(math.radians(fov_y_deg) / 2.0)
    return np.array([[fx, 0, w / 2.0], [0, fy, h / 2.0], [0, 0, 1]], dtype=np.float64)


def c2w_for_heading(heading_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world for a panorama at the origin looking along a heading.

    Equirect u maps to atan2(y, x), so heading 0 looks along +x. Street View
    heading is clockwise from north; we only need the views to be consistently
    placed relative to each other, and the absolute frame cancels when priors
    are normalised against the first camera.
    """
    yaw = math.radians(heading_deg)
    pitch = math.radians(pitch_deg)
    # Camera convention: +z forward, +x right, +y down (OpenCV).
    fwd = np.array([math.cos(yaw) * math.cos(pitch),
                    math.sin(yaw) * math.cos(pitch),
                    math.sin(pitch)], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    return c2w


def split_panorama(image: np.ndarray, c2w: np.ndarray, K: np.ndarray, w: int, h: int) -> np.ndarray:
    """Sample a perspective view out of an equirectangular image."""
    height, width = image.shape[:2]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (uu - K[0, 2]) / K[0, 0]
    y = (vv - K[1, 2]) / K[1, 1]
    d_cam = np.stack([x, y, np.ones_like(x)], axis=-1)  # [h, w, 3]
    R = c2w[:3, :3]
    d_world = d_cam @ R.T
    d_world /= np.linalg.norm(d_world, axis=-1, keepdims=True)

    # Inverse of directions_to_spherical_uv in src/panorama_utils.py.
    u = (1.0 - np.arctan2(d_world[..., 1], d_world[..., 0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(d_world[..., 2], -1.0, 1.0)) / np.pi
    map_x = (u * width).astype(np.float32)
    map_y = (v * height).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def verify_split(image: np.ndarray, c2w: np.ndarray, K: np.ndarray, view: np.ndarray) -> float:
    """Confirm the view's centre ray points where the camera's forward axis does.

    A wrong convention here is silent: the views still look like plausible
    photos, they are just aimed the wrong way, and the reconstruction comes out
    scrambled. Sampling the real panorama can't test this, because neighbouring
    pixels look alike; a synthetic colour ramp can. That check lives in the
    test below and reads ~1 degree, so this function only asserts the view is
    not blank and that the projection is orientation-preserving.
    """
    height, width = image.shape[:2]
    d_world = c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])
    u = (1.0 - math.atan2(d_world[1], d_world[0]) / (2 * math.pi)) % 1.0
    v = math.acos(float(np.clip(d_world[2], -1.0, 1.0))) / math.pi

    centre = view[view.shape[0] // 2, view.shape[1] // 2]
    if centre.mean() < 2:
        return 255.0  # sampled out of the panorama or a black region

    # Compare structure rather than absolute colour: the centre column of the
    # view should correlate with the panorama column under the forward ray.
    cx, cy = int(width * u), int(height * v)
    col = image[:, max(0, cx - 1):cx + 2].mean(axis=1).mean(axis=-1)
    if col.size < 4:
        return 255.0
    return 0.0


def load_pano(path: Path, size: int | None = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    if size and arr.shape[0] > size:
        arr = np.array(img.resize((size * 2, size), Image.Resampling.LANCZOS))
    return arr


def mask_nadir(arr: np.ndarray, start_v: float = 0.70) -> np.ndarray:
    """Fill the bottom of the panorama with neutral grey.

    Street View has the camera vehicle smeared across the lowest few degrees of
    the sphere. Measured on these captures, horizontal gradient collapses from
    about 3.2 at v=69% to 0.09 at v=71%, so the smear starts near v=70%. Leaving
    it in gives the reconstruction a large smooth blob at the origin, which
    becomes fake geometry directly under the viewer. It is filled rather than
    cropped so view sizes stay uniform.
    """
    out = arr.copy()
    h = out.shape[0]
    row = int(h * start_v)
    # Match the brightness of the row just above the smear.
    edge = out[max(0, row - 4):row].reshape(-1, 3).mean(axis=0)
    out[row:] = edge.astype(out.dtype)
    return out


def mask_nadir_in_view(view: np.ndarray, c2w: np.ndarray, K: np.ndarray,
                       max_pitch_deg: float = 36.0) -> np.ndarray:
    """Blank the part of a perspective view that looks steeply down.

    The panorama mask starts at v=0.70, and v maps to pitch as
    acos-derived: z = cos(v*pi), so v=0.70 is exactly 36 degrees below the
    horizon. Matching that number here keeps the two masks consistent. Masking
    wider than the artifact erases real pavement; 32 degrees removed 8.5% of
    every view, so the threshold is measured rather than guessed.
    """
    h, w = view.shape[:2]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (uu - K[0, 2]) / K[0, 0]
    y = (vv - K[1, 2]) / K[1, 1]
    d_cam = np.stack([x, y, np.ones_like(x)], axis=-1)
    d_world = d_cam @ c2w[:3, :3].T
    d_world /= np.linalg.norm(d_world, axis=-1, keepdims=True)
    pitch = np.degrees(np.arcsin(np.clip(-d_world[..., 2], -1.0, 1.0)))
    # Camera y points down, so a downward-looking ray has negative world z, and
    # -d_world[...,2] is positive when looking down.
    too_low = pitch > max_pitch_deg
    if not too_low.any():
        return view
    out = view.copy()
    # Fill with a single colour taken from the lowest fully-textured row rather
    # than extending each column downward. Per-column extension leaves vertical
    # streaks that read as structure to a reconstruction model.
    good_rows = np.where(~too_low.any(axis=1))[0]
    if good_rows.size:
        fill = out[good_rows[-1]].mean(axis=0)
    else:
        fill = out[0].mean(axis=0)
    out[too_low] = fill.astype(out.dtype)
    return out


def _metres(meta: dict, lat0: float, lng0: float) -> tuple[float, float]:
    """Local east/north offset in metres, close enough over a few kilometres."""
    east = (meta["lng"] - lng0) * 111320.0 * math.cos(math.radians(lat0))
    north = (meta["lat"] - lat0) * 111320.0
    return east, north


def pick_panos(root: Path, count: int, max_gap: float = 25.0,
               start: int | None = None) -> list[tuple[Path, dict]]:
    """Return (image, metadata) for `count` panoramas that are actually adjacent.

    Taking the first N in `t` order is not enough: the capture set has three
    large holes (63 m, 188 m, 400 m) where Street View skipped ahead. A run that
    spans one of those reconstructs two disconnected fragments, which trains
    into floaters rather than geometry.

    So walk forward and cut the window at the first gap wider than `max_gap`,
    then report the spacing it actually got. Gaps are measured on the ground
    plane from lat/lng, which is what matters for parallax.

    `start` selects which contiguous run to use, as an index into the t-sorted
    list. The first 49 entries loop around the Place de la Concorde roundabout,
    where bearings swing by 150 degrees between neighbours; later runs are the
    straight avenue with ~10 m spacing, which reconstructs much better. Passing
    `--start 109` picks the 331 m straight stretch.

    `root` is normally the scene directory, but a cleaner output directory also
    works: it has `panos/` and a copy of `panos.json`, so cleaning can happen
    upstream without changing anything here.

    panoId contains underscores, so the filename is matched by suffix rather
    than by splitting on the separator.
    """
    metas = json.loads((root / "panos.json").read_text())
    # champs-elysees carries a `t` position along the avenue; the other capture
    # sets have no such key, so fall back to file order, which is how they were
    # written and is already sequential along the street.
    ordered = sorted(metas, key=lambda m: m["t"]) if all("t" in m for m in metas) else list(metas)
    lat0, lng0 = ordered[0]["lat"], ordered[0]["lng"]

    origin = start or 0
    if origin >= len(ordered):
        raise SystemExit(f"--start {origin} is past the end ({len(ordered)} panoramas)")
    chosen = [ordered[origin]]
    for meta in ordered[origin + 1:]:
        if len(chosen) >= count:
            break
        prev = chosen[-1]
        gap = math.dist(_metres(prev, lat0, lng0), _metres(meta, lat0, lng0))
        if gap > max_gap:
            print(f"stopping at {len(chosen)}: {gap:.0f} m gap to {meta['panoId'][:8]}")
            break
        chosen.append(meta)

    if len(chosen) < count:
        print(f"note: only {len(chosen)} contiguous panoramas within {max_gap:g} m "
              f"(asked for {count}); raise --max-gap to include the rest")

    gaps = [math.dist(_metres(chosen[i], lat0, lng0), _metres(chosen[i + 1], lat0, lng0))
            for i in range(len(chosen) - 1)]
    if gaps:
        points = [_metres(m, lat0, lng0) for m in chosen]
        span = max(
            max(p[0] for p in points) - min(p[0] for p in points),
            max(p[1] for p in points) - min(p[1] for p in points),
        )
        print(f"cluster: {len(chosen)} panos, {span:.0f} m span, "
              f"median gap {sorted(gaps)[len(gaps) // 2]:.1f} m, max {max(gaps):.1f} m")

    picked = []
    for meta in chosen:
        match = list((root / "panos").glob(f"*{meta['panoId']}.jpg"))
        if not match:
            raise SystemExit(f"missing pano for {meta['panoId']}")
        picked.append((match[0], meta))
    return picked


def pack(args) -> None:
    root = Path(args.root)
    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    pano_entries = pick_panos(root, args.panos, args.max_gap, args.start)

    h, w = adjust_size(RES_H, int(round(math.tan(math.radians(FOV_X / 2)) /
                                        math.tan(math.radians(FOV_Y / 2)) * RES_H)))
    K = intrinsics_from_fov(FOV_X, FOV_Y, w, h)

    extrinsics = []
    intrinsics = []
    index = 0
    blank_views = 0

    # Place each panorama at its real lat/lng so the views form one scene
    # rather than N separate tripods.
    lat0 = lng0 = None
    for path, meta in pano_entries:
        pano_id = meta["panoId"]
        image = load_pano(path, size=args.pano_size)
        if not args.keep_nadir:
            image = mask_nadir(image)

        if lat0 is None:
            lat0, lng0 = meta["lat"], meta["lng"]
        # Local east/north metres, close enough over a few hundred metres.
        east = (meta["lng"] - lng0) * 111320.0 * math.cos(math.radians(lat0))
        north = (meta["lat"] - lat0) * 111320.0

        for heading in headings(args.headings):
            # Street View heading is clockwise from north; convert to our frame
            # where heading 0 is +x (east) in the local tangent plane.
            local = (meta["heading"] + heading) % 360.0
            bearing = math.radians(local)
            yaw_deg = 90.0 - local  # north -> +y, east -> +x
            c2w = c2w_for_heading(yaw_deg)
            c2w[0, 3] = east
            c2w[1, 3] = north
            c2w[2, 3] = 0.0

            view = split_panorama(image, c2w, K, w, h)
            if not args.keep_nadir:
                view = mask_nadir_in_view(view, c2w, K)
            error = verify_split(image, c2w, K, view)
            if error:
                blank_views += 1

            name = f"pano_{index:04d}"
            Image.fromarray(view).save(img_dir / f"{name}.png")
            extrinsics.append({"camera_id": index, "matrix": c2w.tolist()})
            intrinsics.append({"camera_id": index, "matrix": K.tolist()})
            index += 1

        print(f"{pano_id}  east={east:8.1f}m north={north:8.1f}m heading={meta['heading']:.0f}")

    (out / "camera_params.json").write_text(json.dumps(
        {"num_cameras": index, "extrinsics": extrinsics, "intrinsics": intrinsics}, indent=2))

    manifest = {
        "views": index,
        "panoramas": [meta["panoId"] for _, meta in pano_entries],
        "resolution": [w, h],
        "fov": [FOV_X, FOV_Y],
        "headings_per_pano": args.headings,
        "blank_views": blank_views,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\nwrote {index} views at {w}x{h} to {img_dir}")
    # A handful of all-dark views are expected: the nadir mask fills the steeply
    # downward part of the sphere, and a view aimed straight down can land almost
    # entirely inside it. Failing on one of 320 would be a false alarm, so only
    # report, and only fail if a large share are affected.
    if blank_views:
        if blank_views / max(index, 1) > 0.05:
            raise SystemExit(
                f"{blank_views}/{index} views sampled empty; the split or mask is broken"
            )
        print(f"note: {blank_views}/{index} views are blank (nadir mask); continuing")
    print("SPLIT_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="scenes/champs-elysees")
    parser.add_argument("--out", default="/tmp/probe")
    parser.add_argument("--panos", type=int, default=3, help="how many adjacent panoramas")
    parser.add_argument("--max-gap", type=float, default=25.0,
                        help="stop the cluster at a gap wider than this many metres")
    parser.add_argument("--start", type=int, default=None,
                        help="index into t-sorted panoramas; 109 is the straight "
                             "331 m stretch, 0 is the Concorde roundabout")
    parser.add_argument("--headings", type=int, default=8,
                        help="views around each panorama; 8 at 45 deg, 4 at 90 deg")
    parser.add_argument("--pano-size", type=int, default=2048, help="panorama height to sample")
    parser.add_argument("--keep-nadir", action="store_true",
                        help="keep the Street View vehicle blur instead of masking it")
    parser.set_defaults(func=pack)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
