"""Experimental colored surfels from spherical depth, with conservative voxel fusion.

This is a diagnostic initializer, not a TSDF and not a trained PanoGS model.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from plyfile import PlyData, PlyElement


def cloud_for_pano(data, paths, poses, intr, masks, mode, max_distance):
    depth = data[mode]
    h, w = depth.shape
    yy, xx = np.indices((h, w))
    lon = ((xx+.5)/w*2-1)*np.pi
    lat = ((yy+.5)/h-.5)*np.pi
    local = np.stack((np.sin(lon)*np.cos(lat), np.sin(lat), np.cos(lon)*np.cos(lat)), axis=-1)
    rays = local @ poses[0, :3, :3].T
    best = np.full((h, w), -np.inf, np.float32)
    colors = np.zeros((h, w, 3), np.uint8)
    dh, dw = masks.shape[1:]
    for i, path in enumerate(paths):
        ray = rays @ poses[i, :3, :3]
        q = ray @ intr[i].T
        with np.errstate(divide='ignore', invalid='ignore'):
            u = (q[..., 0]/q[..., 2]).astype(np.float32)
            v = (q[..., 1]/q[..., 2]).astype(np.float32)
        valid = (ray[..., 2] > 1e-6) & (u >= 0) & (u <= dw-1) & (v >= 0) & (v <= dh-1)
        valid &= cv2.remap(masks[i].astype(np.uint8), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
        choose = valid & (ray[..., 2] > best)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot read {path}')
        image = cv2.cvtColor(cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        sampled = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        colors[choose] = sampled[choose]
        best[choose] = ray[..., 2][choose]
    keep = (depth > 0) & (depth < max_distance) & np.isfinite(depth) & np.isfinite(best)
    xyz = rays * depth[..., None] + poses[0, :3, 3]
    return xyz[keep].astype(np.float32), colors[keep], rays[keep].astype(np.float32), depth[keep].astype(np.float32)


def merge_voxels(points, colors, normals, radii, voxel):
    cells = np.floor(points / voxel).astype(np.int32)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    def average(values):
        if values.ndim == 1:
            return np.bincount(inverse, weights=values) / counts
        return np.stack([np.bincount(inverse, weights=values[:, i])/counts for i in range(values.shape[1])], axis=1)
    return average(points).astype(np.float32), average(colors).astype(np.uint8), average(normals).astype(np.float32), average(radii).astype(np.float32)


def save_splats(path, points, colors, normals, radii):
    n = len(points)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    # Quaternion taking the local z axis to the viewing ray.
    scalar = np.sqrt(np.maximum((1 + normals[:, 2]) / 2, 0))
    q = np.empty((n, 4), np.float32)
    q[:, 0] = scalar
    q[:, 1] = -normals[:, 1] / np.maximum(2*scalar, 1e-8)
    q[:, 2] = normals[:, 0] / np.maximum(2*scalar, 1e-8)
    q[:, 3] = 0
    q[scalar < 1e-5] = [0, 1, 0, 0]
    radius = np.maximum(radii, 1e-5)
    fields = ['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    vertices = np.empty(n, dtype=[(x, 'f4') for x in fields])
    for i, key in enumerate(('x','y','z')): vertices[key] = points[:, i]
    for key in ('nx','ny','nz'): vertices[key] = 0
    for i in range(3): vertices[f'f_dc_{i}'] = (colors[:, i]/255. - .5) / .28209479177387814
    vertices['opacity'] = np.log(.9/.1)
    vertices['scale_0'] = np.log(radius)
    vertices['scale_1'] = np.log(radius)
    vertices['scale_2'] = np.log(radius*.2)
    for i in range(4): vertices[f'rot_{i}'] = q[:, i]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(str(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depth', required=True)
    p.add_argument('--spheres', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--scale', type=float, required=True, help='meters per normalized unit')
    p.add_argument('--voxel-m', type=float, default=.10)
    p.add_argument('--max-distance-m', type=float, default=60)
    p.add_argument('--mode', choices=['median','central'], default='median')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    src = Path(a.depth)
    poses = np.load(src/'poses.npy', mmap_mode='r')[0]
    intr = np.load(src/'intrinsics.npy', mmap_mode='r')[0]
    masks = np.load(src/'valid_mask.npy', mmap_mode='r')[0]
    images = sorted(Path(a.images).glob('*.png'))
    spheres = sorted(Path(a.spheres).glob('pano_*.npz'))
    if not spheres or len(images) != len(poses) or len(images) % len(spheres): raise ValueError('Input views do not match panorama groups')
    group_size = len(images)//len(spheres)
    chunks = []
    for i, path in enumerate(spheres):
        data = np.load(path); sl = slice(i*group_size, (i+1)*group_size)
        xyz, rgb, rays, distance = cloud_for_pano(data, images[sl], poses[sl], intr[sl], masks[sl], a.mode, a.max_distance_m/a.scale)
        radius = distance * (2*np.pi/data[a.mode].shape[1]) * .65
        chunks.append((xyz, rgb, rays, radius))
        print(f'Panorama {i}: {len(xyz)} surfels', flush=True)
    points, colors, normals, radius = [np.concatenate([x[i] for x in chunks]) for i in range(4)]
    n_before = len(points)
    points, colors, normals, radius = merge_voxels(points, colors, normals, radius, a.voxel_m/a.scale)
    save_splats(out/'gaussians.ply', points, colors, normals, radius)
    print(f'Fused {n_before} samples into {len(points)} surfels, voxel={a.voxel_m} m', flush=True)


if __name__ == '__main__':
    main()
