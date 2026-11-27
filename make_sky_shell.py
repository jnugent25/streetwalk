"""Create an experimental distant sky point cloud from one panorama's crops.

The radius is synthetic: this does not estimate real sky depth. Use one panorama
and non-overlapping angular wedges to avoid competing copies of the same sky.
The HY-World trainer recognizes sky_points.ply, but this output has not been
validated in a trained scene and should not replace a real environment map.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from camera_constraint_probe import matrices
from geometry import load_rgb, write_points_ply


def sky_points(depth_shape, mask, rgb, pose, k, center, radius, stride, headings):
    h, w = depth_shape
    if mask.shape != (h, w) or rgb.shape != (h, w, 3):
        raise ValueError('Sky mask, RGB and depth dimensions must agree')
    if radius <= 0 or stride < 1 or headings < 1:
        raise ValueError('Radius, stride and headings must be positive')
    offset = pose[:3, 3] - center
    if np.linalg.norm(offset) >= radius:
        raise ValueError('Camera must be inside the sky sphere')
    y, x = np.mgrid[0:h:stride, 0:w:stride]
    local = np.linalg.solve(k, np.stack([x.ravel(), y.ravel(), np.ones(x.size)]))
    keep = mask[y.ravel(), x.ravel()] & (np.abs(np.arctan2(local[0], local[2])) < np.pi / headings)
    local = local[:, keep]
    colors = rgb[y.ravel()[keep], x.ravel()[keep]]
    directions = (pose[:3, :3] @ local).T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    b = directions @ offset
    distance = -b + np.sqrt(b*b + radius*radius - np.dot(offset, offset))
    return pose[:3, 3] + directions * distance[:, None], colors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras', required=True)
    p.add_argument('--image-dir', required=True)
    p.add_argument('--sky-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--radius', type=float, required=True, help='synthetic sphere radius in model units')
    p.add_argument('--headings', type=int, default=8)
    p.add_argument('--pano', type=int, default=0)
    p.add_argument('--stride', type=int, default=4)
    args = p.parse_args()
    if args.pano < 0:
        raise ValueError('pano cannot be negative')
    data = json.loads(Path(args.cameras).read_text())
    poses, ks = matrices(data, 'extrinsics'), matrices(data, 'intrinsics')
    if poses.keys() != ks.keys() or not poses:
        raise ValueError('Camera IDs do not match')
    center = np.mean([pose[:3, 3] for pose in poses.values()], axis=0)
    pts, cols = [], []
    for i in range(args.pano * args.headings, (args.pano + 1) * args.headings):
        mask = np.array(Image.open(Path(args.sky_dir) / f'sky_mask_{i:04d}.png').convert('L')) > 127
        rgb = load_rgb(Path(args.image_dir) / f'pano_{i:04d}.png', mask.shape)
        xyz, color = sky_points(mask.shape, mask, rgb, poses[i], ks[i], center, args.radius, args.stride, args.headings)
        pts.append(xyz)
        cols.append(color)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    if not len(pts):
        raise ValueError('No sky points; check masks and cameras')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    write_points_ply(out, pts, cols)
    print(f'Wrote {len(pts):,} experimental sky points at radius {args.radius:g}')


if __name__ == '__main__':
    main()
