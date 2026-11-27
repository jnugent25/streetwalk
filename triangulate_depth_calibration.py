"""Calibrate panorama depth scales against cross-panorama triangulation.

Experimental: triangulated depths depend strongly on camera pose and feature
selection. Splits matched features into fit/check sets, but the cameras may have
been fitted using the same photographs. This does not provide independent truth
or correct spatially varying depth errors.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from camera_constraint_probe import matrices
from geometry import depth_edge_mask


def triangulate(pa, pb, ca, cb, ka, kb):
    wa, wb = np.linalg.inv(ca)[:3], np.linalg.inv(cb)[:3]
    xyz = cv2.triangulatePoints(ka @ wa, kb @ wb, pa.T, pb.T)
    with np.errstate(divide='ignore', invalid='ignore'):
        xyz = (xyz[:3] / xyz[3]).T
    la, lb = xyz @ wa[:, :3].T + wa[:, 3], xyz @ wb[:, :3].T + wb[:, 3]
    proj_a, proj_b = la @ ka.T, lb @ kb.T
    with np.errstate(divide='ignore', invalid='ignore'):
        error = np.maximum(np.linalg.norm(proj_a[:, :2] / proj_a[:, 2:3] - pa, axis=1),
                           np.linalg.norm(proj_b[:, :2] / proj_b[:, 2:3] - pb, axis=1))
        ra, rb = xyz-ca[:3, 3], xyz-cb[:3, 3]
        cosine = np.sum(ra*rb, axis=1)/(np.linalg.norm(ra, axis=1)*np.linalg.norm(rb, axis=1))
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return la[:, 2], lb[:, 2], error, angle


def solve(ratios, indices, groups, bound=.5):
    # Equal influence per panorama, independent of feature count.
    def residual(p):
        values = [np.log(ratios[g][indices[g]]) - p[g] for g in range(groups)]
        return np.concatenate(values + [p * .05])
    return least_squares(residual, np.zeros(groups), bounds=(-bound, bound),
                         loss='soft_l1', f_scale=.1)


def stats(ratios, scales, indices):
    result = []
    for group, ratio in enumerate(ratios):
        error = np.abs(scales[group] / ratio[indices[group]] - 1)
        result.append({'count': int(len(error)), 'median_relative_error': float(np.median(error)),
                       'p90_relative_error': float(np.percentile(error, 90))})
    return result


def fit_angular(ratios, directions, indices):
    """Fit a smooth per-direction log-scale; axes are in the panorama frame."""
    def residual(coeff):
        predicted = coeff[0] + directions[indices] @ coeff[1:]
        return np.r_[np.log(ratios[indices]) - predicted, coeff[1:] * .5, coeff[0] * .05]
    return least_squares(residual, np.zeros(4), bounds=(-.5, .5),
                         loss='soft_l1', f_scale=.1)


def angular_stats(ratios, directions, coeff, indices):
    scales = np.exp(coeff[0] + directions[indices] @ coeff[1:])
    error = np.abs(scales / ratios[indices] - 1)
    return {'count': int(len(error)), 'median_relative_error': float(np.median(error)),
            'p90_relative_error': float(np.percentile(error, 90))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras',required=True);p.add_argument('--images',required=True)
    p.add_argument('--depths',required=True);p.add_argument('--sky',required=True);p.add_argument('--out',required=True)
    p.add_argument('--headings',type=int,default=8);p.add_argument('--min-parallax-deg',type=float,default=3.)
    p.add_argument('--angular-model',action='store_true',help='fit a smooth direction-dependent scale per panorama')
    args=p.parse_args();data=json.loads(Path(args.cameras).read_text());poses=matrices(data,'extrinsics');ks=matrices(data,'intrinsics');ids=sorted(poses)
    if args.headings < 1 or ids != list(range(len(ids))) or set(ids)!=set(ks) or len(ids)%args.headings:
        raise ValueError('Expected complete, ordered panorama camera groups')
    groups=len(ids)//args.headings
    if groups<2: raise ValueError('At least two panoramas required')
    sift=cv2.SIFT_create(nfeatures=8000);views=[]
    for i in ids:
        depth=np.load(Path(args.depths)/f'depth_{i:04d}.npy').squeeze()
        image=cv2.imread(str(Path(args.images)/f'pano_{i:04d}.png'),0)
        sky=cv2.imread(str(Path(args.sky)/f'sky_mask_{i:04d}.png'),0)
        if image is None or sky is None or sky.shape!=depth.shape: raise ValueError(f'Invalid inputs for view {i}')
        image=cv2.resize(image,(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_AREA)
        keys,desc=sift.detectAndCompute(image,None)
        views.append((keys,desc,depth,(sky<128)&depth_edge_mask(depth)))
    ratios=[[] for _ in range(groups)]
    directions=[[] for _ in range(groups)]
    for a in range(len(ids)-args.headings):
        b=a+args.headings;ka,da,depa,valid_a=views[a];kb,db,depb,valid_b=views[b]
        if da is None or db is None: continue
        candidates=cv2.BFMatcher().knnMatch(da,db,k=2)
        matches=[m for pair in candidates if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance]
        if not matches:continue
        pa=np.array([ka[m.queryIdx].pt for m in matches]);pb=np.array([kb[m.trainIdx].pt for m in matches])
        za,zb,error,angle=triangulate(pa,pb,poses[a],poses[b],ks[a],ks[b])
        ia=np.rint(pa).astype(int);ib=np.rint(pb).astype(int)
        for xy,depth in ((ia,depa),(ib,depb)):
            xy[:,0]=np.clip(xy[:,0],0,depth.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,depth.shape[0]-1)
        daz=depa[ia[:,1],ia[:,0]];dbz=depb[ib[:,1],ib[:,0]]
        keep=(valid_a[ia[:,1],ia[:,0]] & valid_b[ib[:,1],ib[:,0]] & np.isfinite(za) & np.isfinite(zb)
              & (za>0)&(zb>0)&np.isfinite(daz)&np.isfinite(dbz)&(daz>0)&(dbz>0)
              & np.isfinite(error)&(error<1.5)&np.isfinite(angle)&(angle>=args.min_parallax_deg))
        with np.errstate(divide='ignore', invalid='ignore'):
            ra,rb=za/daz,zb/dbz
        keep &= (ra>.3)&(ra<3)&(rb>.3)&(rb<3)
        ratios[a//args.headings].extend(ra[keep].tolist());ratios[b//args.headings].extend(rb[keep].tolist())
        for i, uv in ((a, pa), (b, pb)):
            g=i//args.headings
            rays=(np.linalg.inv(ks[i]) @ np.column_stack([uv[keep],np.ones(int(keep.sum()))]).T).T
            world=rays @ poses[i][:3,:3].T
            local=world @ poses[g*args.headings][:3,:3]
            local/=np.linalg.norm(local,axis=1,keepdims=True)
            directions[g].extend(local.tolist())
    ratios=[np.asarray(x) for x in ratios]
    directions=[np.asarray(x) for x in directions]
    rng=np.random.default_rng(352);train=[];test=[]
    for g,ratio in enumerate(ratios):
        if len(ratio)<40: raise ValueError(f'Only {len(ratio)} triangulated samples for panorama {g}; at least 40 required')
        order=rng.permutation(len(ratio));split=int(len(order)*.7);train.append(order[:split]);test.append(order[split:])
    fit=solve(ratios,train,groups); scales=np.exp(fit.x)
    before,after=stats(ratios,np.ones(groups),test),stats(ratios,scales,test)
    coeffs=None
    success=bool(fit.success and not np.any(np.abs(fit.x)>.4999))
    if args.angular_model:
        fits=[fit_angular(ratios[g],directions[g],train[g]) for g in range(groups)]
        coeffs=np.stack([f.x for f in fits])
        after=[angular_stats(ratios[g],directions[g],coeffs[g],test[g]) for g in range(groups)]
        success=all(f.success and np.max(np.abs(f.x))<.4999 for f in fits)
    accepted=bool(success and all(
        b['count']>=12 and a['median_relative_error'] < b['median_relative_error']
        and a['p90_relative_error'] <= b['p90_relative_error']*1.05 for b,a in zip(before,after)))
    report={'accepted':accepted,'scales':scales.tolist(),'heldout_before':before,'heldout_after':after,
            'angular_coefficients':coeffs.tolist() if coeffs is not None else None,
            'note':'Triangulation depends on these estimated cameras; same imagery was used to refine poses. Not independent ground truth.'}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if accepted:
        for i in ids:
            depth=np.load(Path(args.depths)/f'depth_{i:04d}.npy')
            g=i//args.headings
            if coeffs is not None:
                h,w=depth.shape[:2];y,x=np.indices((h,w))
                rays=(np.linalg.inv(ks[i]) @ np.stack([x.ravel(),y.ravel(),np.ones(h*w)])).T
                local=(rays @ poses[i][:3,:3].T) @ poses[g*args.headings][:3,:3]
                local/=np.linalg.norm(local,axis=1,keepdims=True)
                scale=np.exp(coeffs[g,0]+local@coeffs[g,1:]).reshape(h,w)
                if depth.ndim==3: scale=scale[...,None]
            else: scale=scales[g]
            np.save(out/f'depth_{i:04d}.npy',(depth*scale).astype(np.float32))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
