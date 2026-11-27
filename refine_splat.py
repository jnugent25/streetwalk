"""Refine an existing splat against its source photos with gsplat.

InfiniSplat predicts Gaussians in one forward pass, so nothing ever checks them
against the images. The visible result is floaters: semi-transparent blobs in
front of the camera where no photograph has any surface. Photometric gradient
descent removes them, because a Gaussian that darkens a pixel it should not
cover produces a large loss and gets pushed toward zero opacity or moved away.

This is the stage-5 idea from HY-World, but seeded from InfiniSplat's output
instead of a point cloud, so it starts converged and needs far fewer steps.

  python3 refine_splat.py --ply scene.ply --images dir --cameras cameras.npz \
      --out refined --steps 1000

Only the existing parameters are tuned. There is no densification: extra splits
are themselves a source of floaters, so the Gaussian count never grows.

cameras.npz must hold "c2w" (N, 4, 4) and "intrinsics" (N, 3, 3), in the same
sorted order as the images. worldmirror_to_gs.py writes this file.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_ply(path: Path) -> np.ndarray:
    """Read a 3DGS PLY as a structured array, keeping its property order."""
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.read(1)
        # The loop stops as soon as "end_header" is complete, leaving its
        # newline in the stream. Reading data from there shifts every float by
        # one byte, which silently turns the whole file into NaN.
        if f.read(1) != b"\n":
            raise SystemExit(f"{path}: end_header not followed by a newline")
        lines = header.decode("ascii", errors="replace").splitlines()
        count = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        names = [l.split()[-1] for l in lines if l.startswith("property float")]
        rec = np.dtype([(n, "f4") for n in names])
        return np.fromfile(f, dtype=rec, count=count)


def save_ply(path: Path, template: np.ndarray, data: dict) -> None:
    out = template.copy()
    for i, key in enumerate("xyz"):
        out[key] = data["means"][:, i].cpu().numpy()
    out["opacity"] = data["opacity"].cpu().numpy()
    for i in range(3):
        out[f"scale_{i}"] = data["scale"][:, i].cpu().numpy()
    for i in range(4):
        out[f"rot_{i}"] = data["rot"][:, i].cpu().numpy()
    for i in range(3):
        out[f"f_dc_{i}"] = data["sh0"][:, i].cpu().numpy()

    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(out)}\n"
        + "".join(f"property float {n}\n" for n in out.dtype.names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        out.tofile(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--max-side", type=int, default=768,
                    help="train at this resolution; full size costs memory for no gain")
    ap.add_argument("--opacity-lr", type=float, default=5e-3,
                    help="pushed hardest, because pruning floaters is the goal")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
    args = ap.parse_args()

    from gsplat import rasterization

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_ply(Path(args.ply))
    print(f"{len(raw):,} gaussians")

    def tensor(*names):
        return torch.from_numpy(np.stack([raw[n] for n in names], 1)).float().cuda()

    means = torch.nn.Parameter(tensor("x", "y", "z"))
    scales = torch.nn.Parameter(tensor("scale_0", "scale_1", "scale_2"))
    quats = torch.nn.Parameter(tensor("rot_0", "rot_1", "rot_2", "rot_3"))
    opacities = torch.nn.Parameter(torch.from_numpy(raw["opacity"].copy()).float().cuda())
    sh0 = torch.nn.Parameter(tensor("f_dc_0", "f_dc_1", "f_dc_2"))

    opt = torch.optim.Adam(
        [
            {"params": [means], "lr": 1e-4},
            {"params": [scales], "lr": 1e-2},
            {"params": [quats], "lr": 1e-2},
            {"params": [opacities], "lr": args.opacity_lr},
            {"params": [sh0], "lr": 2.5e-3},
        ],
        # eps=1e-15, which the 3DGS reference uses, lets Adam's second moment
        # collapse on a mostly-converged splat: updates then explode to float
        # range and opacity goes NaN. A normal eps keeps the step bounded.
        eps=1e-8,
    )

    cams = np.load(args.cameras)
    c2w_all, K_all = cams["c2w"], cams["intrinsics"]
    paths = sorted(Path(args.images).glob("*.png")) or sorted(Path(args.images).glob("*.jpg"))
    if len(paths) != len(c2w_all):
        raise SystemExit(f"{len(paths)} images vs {len(c2w_all)} cameras")

    targets = []
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        K = K_all[i].astype(np.float64).copy()
        if max(img.size) > args.max_side:
            s = args.max_side / max(img.size)
            img = img.resize(
                (round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS
            )
            K[0] *= s
            K[1] *= s
        arr = torch.from_numpy(np.array(img)).float().cuda() / 255.0
        targets.append((arr, K))
    h, w = targets[0][0].shape[:2]
    print(f"training at {w}x{h} over {len(targets)} views")

    C0 = 0.28209479177387814
    for step in range(args.steps):
        i = step % len(targets)
        target, K = targets[i]
        w2c = torch.linalg.inv(torch.from_numpy(c2w_all[i]).float().cuda())[None]

        colors = torch.clamp(0.5 + C0 * sh0, 0, 1)
        rendered, alpha, _ = rasterization(
            means=means,
            quats=F.normalize(quats, dim=-1),
            scales=torch.exp(scales),
            opacities=torch.sigmoid(opacities),
            colors=colors,
            viewmats=w2c,
            Ks=torch.from_numpy(K).float().cuda()[None],
            width=w,
            height=h,
        )

        l1 = F.l1_loss(rendered[0], target)
        # Photometric loss alone lets tiny near-transparent blobs hide inside
        # background pixels. Nudging opacity toward the extremes removes them.
        o = torch.sigmoid(opacities)
        floater = (o * (1.0 - o)).mean()
        loss = l1 + 1e-3 * floater

        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Clipping is what stops a single bad view from blowing up opacity.
        torch.nn.utils.clip_grad_norm_(
            [means, scales, quats, opacities, sh0], args.clip
        )
        opt.step()

        # Guard: a non-finite parameter means the run is lost. Exit before any
        # write, so no NaN splat is left on disk looking like a result.
        if not torch.isfinite(opacities).all() or not torch.isfinite(means).all():
            raise SystemExit(
                f"diverged at step {step}: non-finite parameters, no PLY written. "
                "Lower --opacity-lr or --clip and rerun."
            )

        if step % 100 == 0 or step == args.steps - 1:
            print(
                f"step {step:>5} l1 {l1.item():.5f} opacity_mean {o.mean().item():.4f}",
                flush=True,
            )

    # Report how many Gaussians became effectively invisible, which is the
    # floaters this pass was meant to remove.
    with torch.no_grad():
        final_o = torch.sigmoid(opacities)
        pruned = int((final_o < 0.01).sum())
    print(f"gaussians below 1% opacity: {pruned:,} of {len(raw):,}")

    save_ply(
        out / "scene.ply",
        raw,
        {
            "means": means.detach(),
            "scale": scales.detach(),
            "rot": quats.detach(),
            "opacity": opacities.detach(),
            "sh0": sh0.detach(),
        },
    )
    print(f"wrote {out / 'scene.ply'}")
    print("REFINE_OK")


if __name__ == "__main__":
    main()
