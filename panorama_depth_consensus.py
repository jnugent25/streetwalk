"""Experimental depth consensus for overlapping crops of a single panorama.

Inputs must already use rigid same-center camera poses and calibrated intrinsics.
This resamples predicted depths along the same rays; it does not correct depth
bias shared by all views, or align separate panoramas. Output is experimental.
"""
import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image

from camera_constraint_probe import matrices


def fuse_group(depths, valid_masks, poses, intrinsics, min_views=3):
    n = len(depths)
    if not n or not 1 <= min_views <= n or not (len(valid_masks) == len(poses) == len(intrinsics) == n):
        raise ValueError('Invalid group or minimum number of views')
    h, w = depths[0].shape
    if any(d.shape != (h, w) or m.shape != (h, w) for d, m in zip(depths, valid_masks)):
        raise ValueError('All depths and masks must have identical dimensions')
    center = poses[0][:3, 3]
    if any(not np.allclose(p[:3, 3], center, atol=1e-6) for p in poses):
        raise ValueError('Cameras must share a center')
    yy, xx = np.indices((h, w), dtype=np.float64)
    pixels = np.stack([xx.ravel(), yy.ravel(), np.ones(h*w)])
    outputs, counts = [], []
    for i in range(n):
        rays = np.linalg.solve(intrinsics[i], pixels)
        world_rays = poses[i][:3, :3] @ rays
        estimates = []
        for j in range(n):
            local = poses[j][:3, :3].T @ world_rays
            projected = intrinsics[j] @ local
            z = local[2]
            with np.errstate(divide='ignore', invalid='ignore'):
                mx = (projected[0] / projected[2]).reshape(h, w).astype(np.float32)
                my = (projected[1] / projected[2]).reshape(h, w).astype(np.float32)
            inside = (z.reshape(h, w) > 1e-7) & (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
            source = np.where(valid_masks[j] & np.isfinite(depths[j]) & (depths[j] > 0), depths[j], 0).astype(np.float32)
            sampled = cv2.remap(source, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            z = z.reshape(h, w)
            with np.errstate(divide='ignore', invalid='ignore'):
                estimate = sampled / z
            estimates.append(np.where(inside & (sampled > 0) & np.isfinite(estimate), estimate, np.nan))
        stack = np.stack(estimates)
        count = np.isfinite(stack).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(stack, axis=0)
        eligible = valid_masks[i] & np.isfinite(depths[i]) & (depths[i] > 0) & (count >= min_views) & np.isfinite(median)
        outputs.append(np.where(eligible, median, depths[i]).astype(np.float32))
        counts.append(int(eligible.sum()))
    return outputs, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras', required=True, help='experimental constrained cameras at depth resolution')
    p.add_argument('--depth-dir', required=True)
    p.add_argument('--sky-dir', required=True, help='WorldMirror masks, 255 is sky')
    p.add_argument('--out', required=True, help='new empty output directory')
    p.add_argument('--headings', type=int, default=8)
    p.add_argument('--min-views', type=int, default=3)
    args = p.parse_args()
    data = json.loads(Path(args.cameras).read_text())
    pose, k = matrices(data, 'extrinsics'), matrices(data, 'intrinsics')
    ids = sorted(pose)
    if args.headings < 1 or ids != list(range(len(ids))) or set(k) != set(ids) or len(ids) % args.headings:
        raise ValueError('Expected complete consecutive panorama groups and matching intrinsics')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty')
    summary = []
    for start in range(0, len(ids), args.headings):
        group = ids[start:start+args.headings]
        depths = [np.load(Path(args.depth_dir) / f'depth_{i:04d}.npy').squeeze() for i in group]
        masks = [np.array(Image.open(Path(args.sky_dir) / f'sky_mask_{i:04d}.png').convert('L')) <= 127 for i in group]
        result, counts = fuse_group(depths, masks, [pose[i] for i in group], [k[i] for i in group], args.min_views)
        for i, d in zip(group, result):
            np.save(out / f'depth_{i:04d}.npy', d)
        summary.append({'panorama': start // args.headings, 'adjusted_pixels': counts})
        print(f'panorama {start // args.headings}: adjusted {sum(counts):,} valid pixels', flush=True)
    (out / 'consensus_report.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
