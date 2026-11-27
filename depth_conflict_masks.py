"""Experimental conservative depth-supervision masks from cross-pano votes.

Do not treat this as ground truth: similar colors can occur at different depths,
RGB may change across captures, and occlusions remain ambiguous. A vote requires
matching color, valid non-edge depth in both views, and large depth disagreement.
Only independent other panoramas vote; unobserved pixels are retained.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camera_constraint_probe import matrices
from geometry import depth_edge_mask, load_rgb, resize_nearest


def conflict_vote(depth_a, depth_b, rgb_a, rgb_b, valid_a, valid_b, pose_a, pose_b, ka, kb,
                  rel_tolerance=.15, color_tolerance=12.):
    h,w=depth_a.shape;hb,wb=depth_b.shape
    if valid_a.shape!=(h,w) or rgb_a.shape!=(h,w,3) or valid_b.shape!=(hb,wb) or rgb_b.shape!=(hb,wb,3):
        raise ValueError('Input shapes disagree')
    if rel_tolerance<=0 or color_tolerance<0: raise ValueError('Invalid tolerance')
    y,x=np.indices((h,w),dtype=float)
    z=depth_a.ravel()
    rays=np.linalg.solve(ka,np.stack([x.ravel(),y.ravel(),np.ones(h*w)])).T*z[:,None]
    world=rays@pose_a[:3,:3].T+pose_a[:3,3]
    local=(world-pose_b[:3,3])@pose_b[:3,:3]
    uv=local@kb.T
    with np.errstate(divide='ignore',invalid='ignore'):
        u=uv[:,0]/uv[:,2];v=uv[:,1]/uv[:,2]
    inside=(valid_a.ravel() & np.isfinite(z) & (z>0) & (local[:,2]>0) & np.isfinite(u) & np.isfinite(v)
            & (u>=0) & (u<=wb-1) & (v>=0) & (v<=hb-1))
    xx=np.rint(np.nan_to_num(u,nan=0,posinf=0,neginf=0)).astype(int).clip(0,wb-1)
    yy=np.rint(np.nan_to_num(v,nan=0,posinf=0,neginf=0)).astype(int).clip(0,hb-1)
    target=depth_b[yy,xx]
    colors=np.abs(rgb_a.reshape(-1,3).astype(float)-rgb_b[yy,xx].astype(float)).mean(axis=1)
    comparable=inside & valid_b[yy,xx] & np.isfinite(target) & (target>0) & (colors<=color_tolerance)
    # A closer target may occlude the source, so it is never a conflict vote.
    conflict=comparable & (local[:,2] < target*(1-rel_tolerance))
    return comparable.reshape(h,w),conflict.reshape(h,w)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras',required=True);p.add_argument('--images',required=True);p.add_argument('--depths',required=True)
    p.add_argument('--sky',required=True);p.add_argument('--keep-masks',required=True);p.add_argument('--out',required=True)
    p.add_argument('--headings',type=int,default=8);p.add_argument('--min-conflicts',type=int,default=2)
    p.add_argument('--rel-tolerance',type=float,default=.15);p.add_argument('--color-tolerance',type=float,default=12.)
    a=p.parse_args();data=json.loads(Path(a.cameras).read_text());poses=matrices(data,'extrinsics');ks=matrices(data,'intrinsics');ids=sorted(poses)
    if a.headings<1 or ids!=list(range(len(ids))) or set(ids)!=set(ks) or len(ids)%a.headings or a.min_conflicts<1:
        raise ValueError('Expected complete camera groups and positive minimum conflicts')
    groups=len(ids)//a.headings
    if groups <= a.min_conflicts: raise ValueError('Not enough independent panorama groups for requested conflict votes')
    depths=[];rgbs=[];valid=[]
    for i in ids:
        d=np.load(Path(a.depths)/f'depth_{i:04d}.npy').squeeze()
        sky=np.array(Image.open(Path(a.sky)/f'sky_mask_{i:04d}.png').convert('L'))
        keep=np.array(Image.open(Path(a.keep_masks)/f'pano_{i:04d}.png').convert('L'))>127
        if sky.shape!=d.shape: raise ValueError(f'Sky size mismatch for {i}')
        keep=resize_nearest(keep,d.shape)
        ok=(sky<128)&keep&depth_edge_mask(d)
        # Avoid voting on either side of an occlusion/depth discontinuity.
        ok=cv2.erode(ok.astype(np.uint8),np.ones((3,3),np.uint8))>0
        depths.append(d);rgbs.append(load_rgb(Path(a.images)/f'pano_{i:04d}.png',d.shape));valid.append(ok)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    report=[]
    for i in ids:
        votes=np.zeros(depths[i].shape,np.uint8);observed=np.zeros_like(votes)
        for g in range(groups):
            if g==i//a.headings:continue
            j=g*a.headings+i%a.headings
            comparable,conflict=conflict_vote(depths[i],depths[j],rgbs[i],rgbs[j],valid[i],valid[j],poses[i],poses[j],ks[i],ks[j],a.rel_tolerance,a.color_tolerance)
            observed+=comparable;votes+=conflict
        reject=votes>=a.min_conflicts
        Image.fromarray((~reject).astype(np.uint8)*255).save(out/f'depth_keep_{i:04d}.png')
        report.append({'view':i,'eligible':int(valid[i].sum()),'observed':int((observed>0).sum()),'rejected':int(reject.sum())})
        print(f'view {i}: {reject.sum():,} rejected of {valid[i].sum():,} eligible',flush=True)
    (out/'report.json').write_text(json.dumps({'note':__doc__,'views':report},indent=2)+'\n')


if __name__=='__main__':main()
