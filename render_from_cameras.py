"""Render a splat PLY from its own capture cameras.

Free-flying a viewer shows the splat from angles nobody photographed, which is
where interpolation artifacts live and is not what the headset will show. This
renders from the exact poses that produced the reconstruction, so you see the
view the pipeline was actually fitted to.

  python3 render_from_cameras.py --ply scene.ply --cameras cameras.npz --out renders/
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def load_ply(path: Path) -> dict:
    """Read a 3DGS PLY into the tensors gsplat expects."""
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.read(1)
        header += f.read(1)
        lines = header.decode("ascii", errors="replace").splitlines()
        count = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        names = [l.split()[-1] for l in lines if l.startswith("property float")]

        rec = np.dtype([(n, "f4") for n in names])
        raw = np.frombuffer(f.read(rec.itemsize * count), dtype=rec, count=count)

    def col(*candidates):
        for c in candidates:
            if c in raw.dtype.names:
                return raw[c]
        raise KeyError(candidates)

    means = np.stack([raw["x"], raw["y"], raw["z"]], 1)
    scales = np.stack([col(f"scale_{i}") for i in range(3)], 1)
    quats = np.stack([col(f"rot_{i}") for i in range(4)], 1)
    opacities = col("opacity")
    # SH degree 0 only: f_dc_*
    sh0 = np.stack([col(f"f_dc_{i}") for i in range(3)], 1)

    return {
        "means": torch.from_numpy(means).float(),
        "scales": torch.from_numpy(scales).float(),
        "quats": torch.from_numpy(quats).float(),
        "opacities": torch.from_numpy(opacities).float(),
        "sh0": torch.from_numpy(sh0).float(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", default="renders")
    ap.add_argument("--limit", type=int, default=8, help="how many cameras to render")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply camera translation; >1 pulls back for an overview")
    ap.add_argument("--width", type=int, default=None, help="override render width")
    ap.add_argument("--height", type=int, default=None, help="override render height")
    args = ap.parse_args()

    from gsplat import rasterization
    from PIL import Image

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    g = load_ply(Path(args.ply))
    cams = np.load(args.cameras)
    c2w_all, K_all = cams["c2w"], cams["intrinsics"]

    # Splats store activations pre-applied; gsplat expects the raw values.
    means = g["means"].cuda()
    scales = torch.exp(g["scales"].cuda())
    quats = torch.nn.functional.normalize(g["quats"].cuda(), dim=-1)
    opacities = torch.sigmoid(g["opacities"].cuda())
    C0 = 0.28209479177387814
    colors = torch.clamp(0.5 + C0 * g["sh0"].cuda(), 0, 1)

    n = min(args.limit, len(c2w_all))
    step = max(1, len(c2w_all) // n)
    picks = list(range(0, len(c2w_all), step))[:n]

    for idx in picks:
        c2w = torch.from_numpy(c2w_all[idx]).float().cuda()
        if args.scale != 1.0:
            # Scale the translation away from the origin for a wider view.
            c2w[:3, 3] *= args.scale
        w2c = torch.linalg.inv(c2w)[None]
        K = torch.from_numpy(K_all[idx]).float().cuda()[None]
        # The intrinsics belong to a specific resolution. Render at that size,
        # not at a fixed one, or the field of view is wrong. Take it from the
        # camera file when it records it, otherwise from the principal point.
        if args.width and args.height:
            w, h = args.width, args.height
        elif "width" in cams and "height" in cams:
            w, h = int(cams["width"][idx]), int(cams["height"][idx])
        else:
            w = int(round(2 * K_all[idx][0, 2]))
            h = int(round(2 * K_all[idx][1, 2]))

        with torch.no_grad():
            rgb, alpha, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities,
                colors=colors, viewmats=w2c, Ks=K, width=w, height=h,
            )
        img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(out / f"cam_{idx:04d}.png")
        cov = float((alpha[0] > 0.5).float().mean())
        print(f"cam {idx:>4}: coverage {cov:.1%}")

    print(f"wrote {len(picks)} renders to {out}")


if __name__ == "__main__":
    main()
