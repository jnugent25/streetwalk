"""Conservatively nudge existing splats toward nearby TSDF surface patches.

This is an A/B experiment, not a source of independent geometric truth. The
TSDF was generated from the same model predictions as the input splats.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def guarded_offsets(points, colors, surface, surface_colors, normals, tree,
                    scale, radius_m=.20, max_move_m=.08, blend=.5,
                    color_threshold=.10, normal_agreement=.85):
    """Return normalized-frame offsets and diagnostic counts for one chunk."""
    distance, indexes = tree.query(points, k=3, distance_upper_bound=radius_m/scale, workers=-1)
    found = np.isfinite(distance).all(axis=1)
    offsets = np.zeros_like(points, dtype=np.float32)
    idx = np.flatnonzero(found)
    if not len(idx):
        return offsets, {'near_patch': 0, 'eligible': 0}
    nearest = indexes[idx, 0]
    ns = normals[indexes[idx]]
    primary = ns[:, 0]
    lengths = np.linalg.norm(ns, axis=2)
    valid_normals = (lengths > .9).all(axis=1) & (np.abs(np.sum(ns[:, 1:] * primary[:, None], axis=2)) >= normal_agreement).all(axis=1)
    color_difference = np.mean(np.abs(colors[idx] - surface_colors[nearest]), axis=1)
    signed = np.sum((surface[nearest] - points[idx]) * primary, axis=1)
    eligible = valid_normals & (color_difference < color_threshold) & (np.abs(signed)*scale >= .02)
    eligible &= np.isfinite(signed)
    move = np.clip(signed*blend, -max_move_m/scale, max_move_m/scale)
    offsets[idx[eligible]] = (primary[eligible] * move[eligible, None]).astype(np.float32)
    return offsets, {'near_patch': int(len(idx)), 'eligible': int(eligible.sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splats', required=True)
    p.add_argument('--surface', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--scale', type=float, required=True)
    p.add_argument('--chunk-size', type=int, default=250000)
    a = p.parse_args()
    if a.scale <= 0 or a.chunk_size <= 0:
        raise ValueError('scale and chunk size must be positive')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    if Path(a.splats).resolve() == (out/'gaussians.ply').resolve():
        raise ValueError('Output must not overwrite input')
    surface_data = PlyData.read(a.surface)['vertex'].data
    surface = (np.column_stack([surface_data[x] for x in ('x','y','z')])/a.scale).astype(np.float32)
    normals = np.column_stack([surface_data[x] for x in ('nx','ny','nz')]).astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    surface_colors = np.column_stack([surface_data[x] for x in ('red','green','blue')]).astype(np.float32)/255
    tree = cKDTree(surface)
    dest = out/'gaussians.ply'
    shutil.copyfile(a.splats, dest)
    with dest.open('r+b') as stream:
        vertices = PlyData.read(stream, mmap='r+')['vertex'].data
    if not isinstance(vertices, np.memmap):
        raise RuntimeError('Expected a memory-mapped binary splat PLY')
    total_near = total_moved = 0
    movements = []
    for begin in range(0, len(vertices), a.chunk_size):
        end = min(begin+a.chunk_size, len(vertices)); block = vertices[begin:end]
        points = np.column_stack([block[x] for x in ('x','y','z')]).astype(np.float32)
        colors = np.clip(.5+.28209479177387814*np.column_stack([block[x] for x in ('f_dc_0','f_dc_1','f_dc_2')]), 0, 1).astype(np.float32)
        delta, stats = guarded_offsets(points, colors, surface, surface_colors, normals, tree, a.scale)
        total_near += stats['near_patch']; total_moved += stats['eligible']
        length = np.linalg.norm(delta, axis=1)*a.scale
        movements.extend(length[length>0].tolist())
        for j, key in enumerate(('x','y','z')):
            block[key] = points[:, j]+delta[:, j]
        print(f'Processed {end:,}/{len(vertices):,}; moved {total_moved:,}', flush=True)
    if hasattr(vertices, 'flush'): vertices.flush()
    report = {'input_splats':len(vertices), 'surface_points':len(surface), 'near_patch':total_near,
              'moved_splats':total_moved, 'median_move_m':float(np.median(movements)) if movements else 0,
              'p95_move_m':float(np.percentile(movements,95)) if movements else 0,
              'max_move_m':float(np.max(movements)) if movements else 0,
              'parameters':{'search_radius_m':.20,'maximum_move_m':.08,'blend':.5,'rgb_l1_threshold':.10,'normal_agreement_abs_dot':.85},
              'note':'Experimental: TSDF and splats share model-derived depth; agreement is not ground truth. Color and local normal gates do not establish visibility.'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
