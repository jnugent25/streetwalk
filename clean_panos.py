"""Run the distractor remover over every panorama in a scene.

`remove_distractors.clean` already handles one image. This drives it across the
whole capture set, which is what multi-view reconstruction needs: cars and
pedestrians differ between panoramas taken minutes apart, and any of them left
in becomes a ghost in the splat.

  # dry run: confirm SAM loads and report what would be cleaned
  python3 clean_panos.py --scene scenes/champs-elysees --out /tmp/clean

  # actually run it (needs SAM 3)
  python3 clean_panos.py --scene scenes/champs-elysees --out /tmp/clean --run

Outputs, mirroring the input layout:

  <out>/panos/<name>.jpg     inpainted panorama
  <out>/masks/<name>.png     0 where removed, 255 elsewhere
  <out>/cleaned.json         how much was masked per panorama

The panorama set this writes is what `worldmirror_probe.py --root` should then
split, so the cleaner runs before the splitter in the pipeline.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# .env is gitignored and holds HF_TOKEN for the gated SAM download.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


def covered_fraction(mask: Image.Image) -> float:
    """Share of the frame that was masked out."""
    return float((np.array(mask) < 128).mean())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", default="scenes/champs-elysees")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N panoramas")
    parser.add_argument(
        "--run", action="store_true",
        help="actually inpaint; without this only a report is produced",
    )
    parser.add_argument(
        "--keep-existing", action="store_true",
        help="skip panoramas already in the output directory",
    )
    args = parser.parse_args()

    scene = Path(args.scene)
    out = Path(args.out)
    pano_dir = out / "panos"
    mask_dir = out / "masks"
    pano_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    sources = sorted((scene / "panos").glob("*.jpg"))
    if not sources:
        raise SystemExit(f"no panoramas under {scene / 'panos'}")
    if args.limit:
        sources = sources[: args.limit]

    print(f"{len(sources)} panoramas")

    if not args.run:
        # Confirm SAM is actually reachable before promising anything.
        try:
            from remove_distractors import _sam

            _sam()
            print("SAM 3 loads; rerun with --run to inpaint")
        except Exception as exc:
            print(f"SAM 3 not available: {type(exc).__name__}: {exc}")
            print("install with: pip install -r requirements-sam.txt")
            raise SystemExit(1) from exc
        return

    from remove_distractors import clean

    # worldmirror_probe.py resolves panoramas from panos.json, so carry it over
    # and the cleaner's output is directly usable as --root.
    shutil.copy(scene / "panos.json", out / "panos.json")

    report = []
    for index, path in enumerate(sources, 1):
        target = pano_dir / path.name
        if args.keep_existing and target.exists():
            print(f"skip {index}/{len(sources)} {path.name}")
            continue

        image = Image.open(path).convert("RGB")
        filled, mask = clean(image)
        filled.save(target, quality=95)
        mask.save(mask_dir / f"{path.stem}.png")

        fraction = covered_fraction(mask)
        report.append({"pano": path.name, "masked_fraction": round(fraction, 4)})
        print(f"clean {index}/{len(sources)} {path.name}  masked {fraction:.1%}")

    if not report:
        print("nothing to do")
        return

    (out / "cleaned.json").write_text(json.dumps(report, indent=2))
    fractions = [r["masked_fraction"] for r in report]
    print(f"\nmean masked {sum(fractions) / len(fractions):.1%}, worst {max(fractions):.1%}")

    # A panorama that is almost entirely masked usually means the segmenter
    # keyed on the wrong thing, which would inpaint real buildings away.
    broken = [r["pano"] for r in report if r["masked_fraction"] > 0.5]
    if broken:
        print(f"warning: {len(broken)} panoramas masked over 50%: {broken[:3]}")
        print("check those masks before using them")
    print("CLEAN_OK")


if __name__ == "__main__":
    main()
