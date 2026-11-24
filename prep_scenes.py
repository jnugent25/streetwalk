"""Pre-split every scene into view sets, locally, so the GPU does no prep work.

Splitting is pure CPU (PIL + cv2) and takes seconds per scene. Doing it here
means a scarce A100 only ever runs the model, instead of burning rented minutes
on image resampling.

  python3 prep_scenes.py                  # all scenes, default gap tolerance
  python3 prep_scenes.py --gap 50         # looser: more panoramas per cluster
  python3 prep_scenes.py --only shibuya

Writes, per scene:
  prep/<scene>/images/            perspective views, 832x480
  prep/<scene>/camera_params.json
  prep/<scene>/manifest.json      how it was cut

And `prep/index.json` summarising every scene, so the GPU side can pick a scene
without rescanning.

Two things this handles that the single-scene packer did not:

- panos.json comes in two shapes: a flat list (champs-elysees) or a nested
  {"frames": [...]} (everything else). Reading only one silently skipped scenes.
- Gap tolerance is per scene. A tight walkable corridor wants ~25 m, but a
  drive-by capture set has wider spacing and a strict threshold leaves almost
  nothing usable, so `--gap` is adjustable and the report says what it got.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def frames_of(path: Path) -> list[dict]:
    """Panorama metadata, whichever shape panos.json uses."""
    raw = json.loads(path.read_text())
    if isinstance(raw, list):
        return raw
    return raw.get("frames") or []


def runs_of(metas: list[dict], gap: float, min_panos: int = 4) -> list[tuple[int, int]]:
    """Every index range whose consecutive gaps are all within `gap` metres.

    A long capture set can hold several separate walkable stretches, and taking
    only the longest throws the rest away. Each range is returned longest-first.
    """
    if not metas:
        return []
    lat0, lng0 = metas[0]["lat"], metas[0]["lng"]

    def xy(m):
        return ((m["lng"] - lng0) * 111320 * math.cos(math.radians(lat0)),
                (m["lat"] - lat0) * 111320)

    pts = [xy(m) for m in metas]
    out, start = [], 0
    for i in range(len(pts) - 1):
        if math.dist(pts[i], pts[i + 1]) > gap:
            out.append((start, i))
            start = i + 1
    out.append((start, len(pts) - 1))
    out = [r for r in out if r[1] - r[0] + 1 >= min_panos]
    return sorted(out, key=lambda r: r[0] - r[1])


def best_run(metas: list[dict], gap: float) -> tuple[int, int]:
    """Longest index range whose consecutive gaps are all within `gap` metres."""
    if not metas:
        return 0, -1
    lat0, lng0 = metas[0]["lat"], metas[0]["lng"]

    def xy(m):
        return ((m["lng"] - lng0) * 111320 * math.cos(math.radians(lat0)),
                (m["lat"] - lat0) * 111320)

    pts = [xy(m) for m in metas]
    best, start = (0, -1), 0
    for i in range(len(pts) - 1):
        if math.dist(pts[i], pts[i + 1]) > gap:
            if i - start + 1 > best[1] - best[0] + 1:
                best = (start, i)
            start = i + 1
    if len(pts) - start > best[1] - best[0] + 1:
        best = (start, len(pts) - 1)
    return best


def digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(str(p.stat().st_size).encode())
    return h.hexdigest()[:12]



def _prepare_segment(scene, pdir, seg, run_index, args, out_root, index) -> None:
    """Copy one contiguous cluster and split it into views, appending to `index`."""
    name = scene.name if run_index == 0 else f"{scene.name}_{run_index}"
    cluster = out_root / name
    cdir = cluster / "panos"
    cdir.mkdir(parents=True, exist_ok=True)
    (cluster / "panos.json").write_text(json.dumps(seg, indent=2))

    chosen = []
    for meta in seg:
        hit = list(pdir.glob(f"*{meta['panoId']}.jpg"))
        if not hit:
            continue
        dest = cdir / hit[0].name
        if not dest.exists():
            dest.write_bytes(hit[0].read_bytes())
        chosen.append(dest)

    # Clear any previous split. The packer writes into images/ without clearing
    # it, so a re-run with a different heading count leaves the old PNGs in place
    # and the view count silently stays at the old number.
    img_dir = cluster / "images"
    if img_dir.is_dir():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    # Pass the same tolerance used to build the cluster. The packer re-walks the
    # spacing itself, so a default 25 here would stop at the first wider gap and
    # split only the first panorama.
    cmd = [sys.executable, str(ROOT / "worldmirror_probe.py"),
           "--root", str(cluster), "--panos", str(len(chosen)),
           "--headings", str(args.headings), "--max-gap", str(args.gap),
           "--out", str(cluster)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    views = len(list(img_dir.glob("*.png"))) if img_dir.is_dir() else 0
    if views == 0:
        err = (result.stderr or "").strip().splitlines()
        print(f"{name:22} FAIL split: {err[-1] if err else 'no output'}")
        return

    index.append({
        "scene": name,
        "panoramas": len(chosen),
        "views": views,
        "headings": args.headings,
        "gap_metres": args.gap,
        "digest": digest(chosen),
        "images": str(img_dir.relative_to(ROOT)),
        "cameras": str((cluster / "camera_params.json").relative_to(ROOT)),
    })
    print(f"{name:22} {len(chosen):>3} panos -> {views:>3} views")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", default="scenes")
    parser.add_argument("--out", default="prep")
    parser.add_argument("--gap", type=float, default=25.0,
                        help="metres; raise for drive-by capture sets")
    parser.add_argument("--max-panos", type=int, default=40,
                        help="cap per cluster to bound GPU memory")
    parser.add_argument("--headings", type=int, default=8)
    parser.add_argument("--min-panos", type=int, default=4,
                        help="smallest contiguous run worth preparing")
    parser.add_argument("--only", default=None, help="one scene name")
    args = parser.parse_args()

    scenes_dir = ROOT / args.scenes
    out_root = ROOT / args.out
    out_root.mkdir(exist_ok=True)

    index = []
    for scene in sorted(scenes_dir.iterdir()):
        if args.only and scene.name != args.only:
            continue
        pj, pdir = scene / "panos.json", scene / "panos"
        if not pj.exists() or not pdir.is_dir():
            continue
        metas = frames_of(pj)
        if len(metas) < 3:
            print(f"{scene.name:22} skip: only {len(metas)} panoramas")
            continue

        all_runs = runs_of(metas, args.gap, min_panos=args.min_panos)
        if not all_runs:
            print(f"{scene.name:22} skip: no contiguous run >= {args.min_panos} panos")
            continue
        for run_index, (a, b) in enumerate(all_runs):
            seg = metas[a:b + 1][: args.max_panos]
            if len(seg) < args.min_panos:
                continue
            _prepare_segment(scene, pdir, seg, run_index, args, out_root, index)

    (out_root / "index.json").write_text(json.dumps(index, indent=2))
    total = sum(e["views"] for e in index)
    print(f"\n{len(index)} scenes, {total} views total")
    print("PREP_OK")


if __name__ == "__main__":
    main()
