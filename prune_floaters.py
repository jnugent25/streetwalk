"""Remove floaters from a splat by how isolated each Gaussian is.

A floater is a Gaussian with no real surface around it: a speck hovering in the
sky, or a stretched blob in front of the camera. Photometric refinement does not
remove them, because the photo behind them is often flat sky and the loss barely
notices. Isolation does notice: a real surface point has many close neighbours,
a floater has none.

Three filters, applied in order, each parameterised so it can be checked:

  density  drop Gaussians whose k-th nearest neighbour is further than --knn-dist
           (measured in units of the median nearest-neighbour distance)
  scale    drop Gaussians larger than --max-scale-percentile (floaters are
           usually stretched; real detail is small)
  opacity  drop Gaussians below --min-opacity

  python3 prune_floaters.py --ply scene.ply --out pruned [--dry-run]
"""

import argparse
from pathlib import Path

import numpy as np


def load_ply(path: Path):
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.read(1)
        # Consume the newline that ends the header. Without this every float in
        # the file is read one byte early and the result is garbage.
        if f.read(1) != b"\n":
            raise SystemExit(f"{path}: end_header not followed by newline")
        lines = header.decode("ascii", errors="replace").splitlines()
        count = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        names = [l.split()[-1] for l in lines if l.startswith("property float")]
        rec = np.dtype([(n, "f4") for n in names])
        return np.fromfile(f, dtype=rec, count=count)


def save_ply(path: Path, rows: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(rows)}\n"
        + "".join(f"property float {n}\n" for n in rows.dtype.names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rows.tofile(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--knn-k", type=int, default=8)
    ap.add_argument("--knn-dist", type=float, default=4.0,
                    help="drop a Gaussian whose k-th neighbour is this many times "
                         "the median nearest-neighbour distance away")
    ap.add_argument("--max-scale-percentile", type=float, default=99.0,
                    help="drop Gaussians above this size percentile; 100 disables")
    ap.add_argument("--min-opacity", type=float, default=0.005,
                    help="drop Gaussians whose sigmoid(opacity) is below this")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be dropped, write nothing")
    ap.add_argument("--sample", type=int, default=0,
                    help="cap the kNN query to this many points for a fast estimate")
    args = ap.parse_args()

    from scipy.spatial import cKDTree

    raw = load_ply(Path(args.ply))
    n = len(raw)
    print(f"{n:,} gaussians in")

    pts = np.stack([raw["x"], raw["y"], raw["z"]], 1).astype(np.float64)
    keep = np.ones(n, dtype=bool)

    # --- density: isolated points are floaters ------------------------------
    # Query on a sample if asked, but classify every point against that tree.
    budget = args.sample or n
    idx = (np.random.default_rng(0).choice(n, min(budget, n), replace=False)
           if budget < n else np.arange(n))
    tree = cKDTree(pts[idx])
    k = min(args.knn_k, len(idx))
    dist, _ = tree.query(pts, k=k, workers=-1)
    med = float(np.median(dist[:, 1]))
    isolated = dist[:, -1] > args.knn_dist * med
    print(f"  knn: median 1st-neighbour {med:.5f}, k={k}, "
          f"threshold {args.knn_dist * med:.5f}")
    print(f"  isolated: {isolated.sum():,} ({isolated.mean():.1%})")
    keep &= ~isolated

    # --- scale: floaters are usually stretched ------------------------------
    if args.max_scale_percentile < 100:
        scale = np.exp(np.stack([raw[f"scale_{i}"] for i in range(3)], 1)).max(1)
        cut = np.percentile(scale, args.max_scale_percentile)
        too_big = scale > cut
        print(f"  scale > p{args.max_scale_percentile:g} ({cut:.4f}): "
              f"{too_big.sum():,} ({too_big.mean():.1%})")
        keep &= ~too_big

    # --- opacity: near-invisible Gaussians contribute little ---------------
    if args.min_opacity > 0:
        o = 1.0 / (1.0 + np.exp(-raw["opacity"].astype(np.float64)))
        faint = o < args.min_opacity
        print(f"  opacity < {args.min_opacity}: {faint.sum():,} ({faint.mean():.1%})")
        keep &= ~faint

    print(f"keeping {keep.sum():,} of {n:,} ({keep.mean():.1%})")

    if args.dry_run:
        print("DRY_RUN")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_ply(out / "scene.ply", raw[keep])
    print(f"wrote {out / 'scene.ply'}")
    print("PRUNE_OK")


if __name__ == "__main__":
    main()
