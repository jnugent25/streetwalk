"""Use one most-central crop depth per same-panorama ray before v3 decoding.

This is an experimental hard replacement. Depth and cameras are in the same
normalized frame. Different panoramas are not forced to share a surface.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = '/opt/InfiniSplat/InfiniSplat_v3'
sys.path.insert(0, ROOT)
from src.models.models.rasterization import GaussianSplatRenderer
import run_pano24_v3


def unify_depth(depth, poses, intrinsics, valid, group_size=36):
    """Select the most central valid crop for each ray in each panorama.

    Reprojects individual crop pixels, avoiding a low-resolution spherical
    lookup. Nearest-neighbor depth sampling avoids interpolation across edges.
    Geometry checks are made in the normalized c2w camera frame.
    """
    if depth.ndim != 3 or valid.shape != depth.shape:
        raise ValueError('Expected depth and validity arrays with shape [views, height, width]')
    n, h, w = depth.shape
    if n % group_size or poses.shape != (n, 4, 4) or intrinsics.shape != (n, 3, 3):
        raise ValueError('Invalid camera layout')
    for start in range(0, n, group_size):
        centers = poses[start:start+group_size, :3, 3]
        if not torch.allclose(centers, centers[:1].expand_as(centers), atol=1e-5, rtol=0):
            raise ValueError('Views within each panorama must share a center')
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                            torch.arange(w, device=depth.device, dtype=depth.dtype), indexing='ij')
    usable = valid & torch.isfinite(depth) & (depth > 0)
    output = depth.clone()
    counts = []
    for i in range(n):
        k = intrinsics[i]
        rays = torch.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], torch.ones_like(xx)), dim=-1)
        ray_length = torch.linalg.vector_norm(rays, dim=-1)
        world = rays @ poses[i, :3, :3].T
        best_score = 1 / ray_length
        best_depth = depth[i].clone()
        best_index = torch.full((h,w), i, device=depth.device, dtype=torch.int32)
        changed = torch.zeros((h,w), device=depth.device, dtype=torch.bool)
        start = i // group_size * group_size
        axis_i = poses[i, :3, 2]
        for j in range(start, start+group_size):
            if j == i:
                continue
            # 60-degree square crops have <40-degree half-diagonal FOV.
            if torch.dot(axis_i, poses[j, :3, 2]).item() < .17:
                continue
            target = world @ poses[j, :3, :3]
            z = target[..., 2]
            safe_z = z.clamp_min(1e-8)
            kj = intrinsics[j]
            u = kj[0,0]*target[...,0]/safe_z + kj[0,2]
            v = kj[1,1]*target[...,1]/safe_z + kj[1,2]
            inside = usable[i] & (z > 0) & torch.isfinite(u) & torch.isfinite(v) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
            ix = torch.nan_to_num(u).round().long().clamp(0,w-1)
            iy = torch.nan_to_num(v).round().long().clamp(0,h-1)
            inside &= usable[j,iy,ix]
            score = z / ray_length
            # A stable tie-break by index avoids alternating selections.
            choose = inside & ((score > best_score + 1e-6) | (((score-best_score).abs() <= 1e-6) & (j < best_index)))
            candidate = depth[j,iy,ix] / safe_z
            choose &= torch.isfinite(candidate) & (candidate > 0)
            best_depth = torch.where(choose, candidate, best_depth)
            best_score = torch.where(choose, score, best_score)
            best_index = torch.where(choose, j, best_index)
            changed |= choose
        output[i] = torch.where(changed, best_depth, depth[i])
        counts.append({'view':i, 'selected_other_crop':int(changed.sum()), 'valid_pixels':int(usable[i].sum())})
        if (i+1) % 12 == 0:
            print(f'[Shared depth] processed {i+1}/{n} views', flush=True)
    return output, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene','cache','out','weights'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args();out=Path(a.out)
    layout=json.loads((Path(a.scene)/'layout.json').read_text())
    group_size=layout['views_per_panorama']
    expected=layout['views']
    if layout['panoramas'] < 2 or expected != layout['panoramas'] * group_size or layout['fov'] != 60:
        raise ValueError('Expected complete 60-degree panorama groups')
    original = GaussianSplatRenderer.normalize_gaussian_spacing
    def shared(self,depth,poses,intrinsics,predicted_poses,valid_mask=None):
        depth,poses=original(self,depth,poses,intrinsics,predicted_poses,valid_mask)
        if depth.shape[0] != 1 or depth.shape[1] != expected or valid_mask is None:
            raise ValueError('Expected one scene with layout-matched views and valid masks')
        updated,stats=unify_depth(depth[0],poses[0],intrinsics[0],valid_mask[0],group_size)
        report={'method':'one most-central same-panorama crop per ray, nearest-neighbor depth','views':stats,
                'selected_other_crop':sum(x['selected_other_crop'] for x in stats),
                'valid_pixels':sum(x['valid_pixels'] for x in stats),
                'limitations':'Same-panorama agreement is not ground truth; separate panoramas are not reconciled; angular sampling and geometry can still differ.'}
        (out/'shared-depth-report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(f"[Shared depth] selected another crop for {report['selected_other_crop']:,} samples",flush=True)
        return updated.unsqueeze(0),poses
    GaussianSplatRenderer.normalize_gaussian_spacing=shared
    sys.argv=['run_pano24_v3.py','--scene',a.scene,'--cache',a.cache,'--out',a.out,'--weights',a.weights]
    run_pano24_v3.main()


if __name__=='__main__':
    main()
