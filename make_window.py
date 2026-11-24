"""Build one InfiniSplat window: N views plus their cameras.npz.

Kept as a file rather than an inline heredoc because the camera repack needs
real quoting, and inline versions of this have broken twice on shell escaping.

  python3 make_window.py --seg /content/champs_hq --out /content/hq1 --count 32 --start 0
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segment dir with images/ and camera_params.json")
    ap.add_argument("--out", required=True, help="window dir to create")
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    seg, out = Path(args.seg), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    meta = json.loads((seg / "camera_params.json").read_text())
    c2w = {int(e["camera_id"]): np.array(e["matrix"], float) for e in meta["extrinsics"]}
    K = {int(e["camera_id"]): np.array(e["matrix"], float) for e in meta["intrinsics"]}
    order = sorted(c2w)[args.start:args.start + args.count]

    images = sorted((seg / "images").glob("*.png"))
    picked = images[args.start:args.start + args.count]
    if len(picked) != len(order):
        raise SystemExit(f"{len(picked)} images vs {len(order)} cameras in this window")

    for i, src in enumerate(picked):
        shutil.copy(src, out / "images" / f"{i:04d}.png")

    np.savez(
        out / "cameras.npz",
        c2w=np.stack([c2w[i] for i in order]),
        intrinsics=np.stack([K[i] for i in order]),
    )
    print(f"window {out}: {len(order)} views, {len(picked)} images")


if __name__ == "__main__":
    main()
