"""Measure model-dependent cross-view overlap and depth agreement.

This projects predicted depth into another view; it is not a ground-truth
measurement of shared visible surface. Occlusions, segmentation, moving objects,
and errors in the model cameras/depth all affect the results.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera_constraint_probe import matrices
from geometry import depth_edge_mask


def measure(depth_a, depth_b, valid_a, valid_b, pose_a, pose_b, ka, kb, stride=4):
    if stride < 1 or depth_a.ndim != 2 or depth_b.ndim != 2 or depth_a.shape != valid_a.shape or depth_b.shape != valid_b.shape:
        raise ValueError('Depths, masks or stride are invalid')
    h,w=depth_a.shape; hb,wb=depth_b.shape
    y,x=np.mgrid[0:h:stride,0:w:stride]
    z=depth_a[y,x].ravel()
    valid=valid_a[y,x].ravel() & np.isfinite(z) & (z>0)
    xy=np.stack([x.ravel(),y.ravel(),np.ones(x.size)])
    rays=np.linalg.solve(ka,xy).T * z[:,None]
    world=rays@pose_a[:3,:3].T+pose_a[:3,3]
    local=(world-pose_b[:3,3])@pose_b[:3,:3]
    uv=local@kb.T
    with np.errstate(divide='ignore',invalid='ignore'):
        u=uv[:,0]/uv[:,2];v=uv[:,1]/uv[:,2]
    # Tolerate round-off at the first/last pixel of an identity projection.
    eps = 1e-6
    in_frame=valid & (local[:,2]>0) & np.isfinite(u) & np.isfinite(v) & (u>=-eps) & (u<=wb-1+eps) & (v>=-eps) & (v<=hb-1+eps)
    iu=np.rint(np.nan_to_num(u,nan=0,posinf=0,neginf=0)).astype(int).clip(0,wb-1)
    iv=np.rint(np.nan_to_num(v,nan=0,posinf=0,neginf=0)).astype(int).clip(0,hb-1)
    target=depth_b[iv,iu]
    comparable=in_frame & valid_b[iv,iu] & np.isfinite(target) & (target>0)
    e=np.abs(local[comparable,2]-target[comparable])/target[comparable]
    result={'valid_source_samples':int(valid.sum()), 'projects_into_view':int(in_frame.sum()),
            'comparable_depth_samples':int(comparable.sum())}
    if valid.any(): result['fraction_valid_source_projecting_into_view']=float(in_frame.sum()/valid.sum())
    if e.size:
        result.update(median_relative_error=float(np.median(e)),p90_relative_error=float(np.percentile(e,90)),
                      fraction_within_10_percent=float(np.mean(e<.1)),fraction_within_20_percent=float(np.mean(e<.2)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras',required=True);p.add_argument('--depths',required=True);p.add_argument('--sky',required=True)
    p.add_argument('--headings',type=int,default=8);p.add_argument('--stride',type=int,default=4);p.add_argument('--out',required=True)
    a=p.parse_args();d=json.loads(Path(a.cameras).read_text());poses=matrices(d,'extrinsics');ks=matrices(d,'intrinsics');ids=sorted(poses)
    if a.headings<1 or ids!=list(range(len(ids))) or set(ids)!=set(ks) or len(ids)%a.headings:
        raise ValueError('Expected complete ordered panorama groups')
    depths=[];valid=[]
    for i in ids:
        depth=np.load(Path(a.depths)/f'depth_{i:04d}.npy').squeeze()
        sky=cv2.imread(str(Path(a.sky)/f'sky_mask_{i:04d}.png'),cv2.IMREAD_GRAYSCALE)
        if sky is None or sky.shape!=depth.shape: raise ValueError(f'Missing or invalid sky mask for {i}')
        depths.append(depth);valid.append((sky<128)&depth_edge_mask(depth))
    results=[]
    for i in range(len(ids)-a.headings):
        j=i+a.headings
        row={'views':[i,j], **measure(depths[i],depths[j],valid[i],valid[j],poses[i],poses[j],ks[i],ks[j],a.stride)}
        results.append(row)
    report={'note':'Model-dependent projected depth agreement, not measured ground-truth panorama overlap.', 'pairs':results}
    Path(a.out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
