"""Combine same-centre crop depth predictions into spherical radial depth maps.

The cameras and depth must come from the *same* normalization. Per-panorama
agreement is not independent stereo evidence and does not establish accuracy.
"""
import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np


def spherical_consensus(depth, poses, intrinsics, masks, height=512, width=1024, rows=64):
    depth = np.asarray(depth)
    poses = np.asarray(poses)
    intrinsics = np.asarray(intrinsics)
    masks = np.asarray(masks, dtype=bool)
    n, h, w = depth.shape
    if masks.shape != depth.shape or poses.shape != (n, 4, 4) or intrinsics.shape != (n, 3, 3):
        raise ValueError('Expected matching depth, mask, c2w pose and intrinsic arrays')
    if not np.allclose(poses[:, :3, 3], poses[0, :3, 3], atol=1e-5):
        raise ValueError('Crops of a panorama must share the same camera center')
    if height < 1 or width < 2 or rows < 1:
        raise ValueError('Invalid output size')
    result = np.zeros((height, width), np.float32)
    best = np.zeros_like(result)
    spread = np.zeros_like(result)
    support = np.zeros((height, width), np.uint8)
    longitude = ((np.arange(width) + .5) / width * 2 - 1) * np.pi
    for y0 in range(0, height, rows):
        y1 = min(y0 + rows, height)
        latitude = ((np.arange(y0, y1) + .5) / height - .5) * np.pi
        lon, lat = np.meshgrid(longitude, latitude)
        # Camera coordinates are x right, y down, z forward.
        rays = np.stack((np.sin(lon)*np.cos(lat), np.sin(lat), np.cos(lon)*np.cos(lat)), axis=-1)
        rays = rays @ poses[0, :3, :3].T
        estimates, scores = [], []
        for i in range(n):
            local = rays @ poses[i, :3, :3]
            z = local[..., 2]
            q = local @ intrinsics[i].T
            with np.errstate(divide='ignore', invalid='ignore'):
                u = (q[..., 0] / q[..., 2]).astype(np.float32)
                v = (q[..., 1] / q[..., 2]).astype(np.float32)
            inside = (z > 1e-6) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
            sampled = cv2.remap(depth[i].astype(np.float32), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            valid = cv2.remap(masks[i].astype(np.uint8), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
            valid &= inside & np.isfinite(sampled) & (sampled > 0)
            radial = np.divide(sampled, z, out=np.zeros_like(sampled), where=valid)
            estimates.append(np.where(valid, radial, np.nan))
            scores.append(np.where(valid, z, -np.inf))
        stack = np.stack(estimates)
        score = np.stack(scores)
        count = np.isfinite(stack).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(stack, axis=0)
            mad = np.nanmedian(np.abs(stack - median[None]), axis=0)
        chosen = np.take_along_axis(stack, np.argmax(score, axis=0)[None], axis=0)[0]
        result[y0:y1] = np.nan_to_num(median)
        best[y0:y1] = np.nan_to_num(chosen)
        spread[y0:y1] = np.nan_to_num(mad)
        support[y0:y1] = count.clip(0, 255).astype(np.uint8)
    return result, best, spread, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--groups', type=int, default=4)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=1024)
    args = parser.parse_args()
    src, out = Path(args.input), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    depth = np.load(src/'depth.npy', mmap_mode='r')
    poses = np.load(src/'poses.npy', mmap_mode='r')
    intr = np.load(src/'intrinsics.npy', mmap_mode='r')
    mask = np.load(src/'valid_mask.npy', mmap_mode='r')
    if depth.ndim != 4 or depth.shape[0] != 1 or depth.shape[1] % args.groups:
        raise ValueError('Expected one batch and complete panorama groups')
    count = depth.shape[1] // args.groups
    reports = []
    for group in range(args.groups):
        sl = slice(group*count, (group+1)*count)
        median, central, spread, support = spherical_consensus(depth[0, sl], poses[0, sl], intr[0, sl], mask[0, sl], args.height, args.width)
        np.savez_compressed(out/f'pano_{group:02d}.npz', median=median, central=central, mad=spread, support=support, pose=poses[0, group*count])
        observed = support > 0
        multi = support >= 2
        reports.append({'panorama': group, 'observed_fraction': float(observed.mean()), 'multiple_crop_fraction': float(multi.mean()), 'median_relative_mad': float(np.median(spread[multi]/np.maximum(median[multi], 1e-8))) if multi.any() else None})
        print(json.dumps(reports[-1]), flush=True)
    (out/'report.json').write_text(json.dumps({'notes': 'Same-center crop agreement is not independent depth validation.', 'panoramas': reports}, indent=2)+'\n')


if __name__ == '__main__':
    main()
