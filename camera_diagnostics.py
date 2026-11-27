"""Compare reconstructed camera poses with the panorama camera priors."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry import apply_similarity, umeyama


def diagnose(priors, reconstructed, headings):
    def read(path):
        data = json.loads(Path(path).read_text())
        return {int(e["camera_id"]): np.asarray(e["matrix"], dtype=float)
                for e in data["extrinsics"]}

    original, predicted = read(priors), read(reconstructed)
    if headings < 1 or not original or original.keys() != predicted.keys():
        raise ValueError("camera IDs must match and headings must be positive")
    ids = sorted(original)
    a = np.stack([original[i][:3, 3] for i in ids])
    b = np.stack([predicted[i][:3, 3] for i in ids])
    orientation_errors = []
    for start in range(0, len(ids), headings):
        group_ids = ids[start:start + headings]
        if len(group_ids) != headings:
            raise ValueError("camera count is not divisible by headings")
        if not np.allclose(a[start:start + headings], a[start], atol=1e-4):
            raise ValueError("camera ordering does not match panorama heading groups")
        ref = group_ids[0]
        for index in group_ids[1:]:
            actual = predicted[ref][:3, :3].T @ predicted[index][:3, :3]
            expected = original[ref][:3, :3].T @ original[index][:3, :3]
            cos_angle = np.clip((np.trace(expected.T @ actual) - 1) / 2, -1, 1)
            orientation_errors.append(float(np.degrees(np.arccos(cos_angle))))
    rotations = {
        "same_panorama_relative_rotation_median_deg": (
            float(np.median(orientation_errors)) if orientation_errors else None),
        "same_panorama_relative_rotation_max_deg": (
            float(np.max(orientation_errors)) if orientation_errors else None),
    }
    if np.linalg.norm(np.ptp(a, axis=0)) < 1e-8:
        return {"cameras": len(ids), "status": "insufficient prior baseline to estimate scale", **rotations}
    if len(ids) < 2 or np.linalg.norm(np.ptp(b, axis=0)) < 1e-8:
        raise ValueError("reconstructed camera positions have no measurable spread")
    transform = umeyama(b, a)
    aligned = apply_similarity(transform, b)
    error = np.linalg.norm(aligned - a, axis=1)
    # The splitter emits headings consecutive for each panorama. All of those
    # cameras share a physical centre, even if the model predicts otherwise.
    spreads = []
    for start in range(0, len(ids), headings):
        group = aligned[start:start + headings]
        spreads.append(float(np.max(np.linalg.norm(group - group.mean(axis=0), axis=1))))
    return {
        "cameras": len(ids), "panoramas": len(spreads),
        "alignment_scale": float(transform[0]),
        "camera_error_rms_m": float(np.sqrt(np.mean(error ** 2))),
        "camera_error_median_m": float(np.median(error)),
        "camera_error_max_m": float(np.max(error)),
        "same_panorama_spread_median_m": float(np.median(spreads)),
        "same_panorama_spread_max_m": float(np.max(spreads)),
        **rotations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priors", required=True)
    parser.add_argument("--reconstructed", required=True)
    parser.add_argument("--headings", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-median-spread-m", type=float, default=0,
                        help="fail above this same-panorama spread; 0 disables the quality gate")
    parser.add_argument("--max-median-rotation-deg", type=float, default=0,
                        help="fail above this relative rotation error; 0 disables this gate")
    args = parser.parse_args()
    report = diagnose(args.priors, args.reconstructed, args.headings)
    text = json.dumps(report, indent=2)
    Path(args.out).write_text(text + "\n")
    print(text)
    if args.max_median_spread_m < 0:
        raise SystemExit("max-median-spread-m must be nonnegative")
    if args.max_median_rotation_deg < 0:
        raise SystemExit("max-median-rotation-deg must be nonnegative")
    if args.max_median_spread_m:
        spread = report.get("same_panorama_spread_median_m")
        if spread is None:
            raise SystemExit("cannot check reconstruction quality without a multi-panorama baseline")
        if not np.isfinite(spread) or spread > args.max_median_spread_m:
            raise SystemExit(
                f"camera quality check failed: median same-panorama spread {spread:.2f} m "
                f"exceeds {args.max_median_spread_m:.2f} m; inspect reconstruction before training"
            )
    if args.max_median_rotation_deg:
        angle = report.get("same_panorama_relative_rotation_median_deg")
        if angle is None:
            raise SystemExit("cannot check relative rotations without multiple headings per panorama")
        if not np.isfinite(angle) or angle > args.max_median_rotation_deg:
            raise SystemExit(
                f"camera quality check failed: median same-panorama relative rotation error "
                f"{angle:.2f} degrees exceeds {args.max_median_rotation_deg:.2f} degrees"
            )


if __name__ == "__main__":
    main()
