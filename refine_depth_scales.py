"""Experimental per-panorama depth scale calibration with held-out checks.

Scale is constant within each panorama, preserving the learned depth shape.
This cannot fix local depth errors, occlusions, or an incorrect camera pose.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from camera_constraint_probe import matrices
from geometry import depth_edge_mask


def compare(params, observations, n, headings):
    groups = len(n['poses']) // headings
    if len(params) not in (groups - 1, groups):
        raise ValueError('Incorrect number of scale parameters')
    scales = np.exp(params if len(params) == groups else np.r_[0., params])
    depths, pixels = [], []
    for a, b, rays, target_xy, target_z in observations:
        depth_a = rays * scales[a // headings]
        world = depth_a @ n['poses'][a][:3, :3].T + n['poses'][a][:3, 3]
        local = (world - n['poses'][b][:3, 3]) @ n['poses'][b][:3, :3]
        target = target_z * scales[b // headings]
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = (local[:, 2] - target) / np.maximum(target, 1e-8)
            projection = local @ n['ks'][b].T
            xy = projection[:, :2] / np.maximum(projection[:, 2:3], 1e-8)
        depths.append(np.clip(rel, -2, 2))
        pixels.append(np.linalg.norm(xy - target_xy, axis=1))
    return np.concatenate(depths), np.concatenate(pixels)


def residuals(params, observations, n, headings):
    errors, _ = compare(params, observations, n, headings)
    return np.r_[errors, params * .5]


def fit(observations, n, headings, bound=0.15, allow_global_scale=False):
    groups = len(n['poses']) // headings
    if groups < 2 or not observations:
        raise ValueError('At least two panoramas and matched observations are required')
    return least_squares(residuals, np.zeros(groups if allow_global_scale else groups-1), bounds=(-bound, bound),
                         args=(observations,n,headings), loss='soft_l1', f_scale=.05)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--depths', required=True)
    p.add_argument('--sky', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--headings', type=int, default=8)
    p.add_argument('--allow-global-scale', action='store_true',
                   help='also fit the first panorama depth scale against the fixed camera baseline')
    p.add_argument('--max-log-scale', type=float, default=.15,
                   help='absolute bound on log depth scale; a solution hitting it is rejected')
    args = p.parse_args()
    d = json.loads(Path(args.cameras).read_text())
    ps, ks = matrices(d,'extrinsics'), matrices(d,'intrinsics')
    ids = sorted(ps)
    if args.headings < 1 or ids != list(range(len(ids))) or set(ids) != set(ks) or len(ids) % args.headings:
        raise ValueError('Expected complete ordered panorama groups')
    n = {'poses':[ps[i] for i in ids], 'ks':[ks[i] for i in ids]}
    sift = cv2.SIFT_create(nfeatures=8000)
    views = []
    for i in ids:
        depth = np.load(Path(args.depths) / f'depth_{i:04d}.npy').squeeze()
        image = cv2.imread(str(Path(args.images) / f'pano_{i:04d}.png'), cv2.IMREAD_GRAYSCALE)
        sky = cv2.imread(str(Path(args.sky) / f'sky_mask_{i:04d}.png'), cv2.IMREAD_GRAYSCALE)
        if image is None or sky is None or sky.shape != depth.shape:
            raise ValueError(f'Missing or invalid input for view {i}')
        image = cv2.resize(image, (depth.shape[1],depth.shape[0]), interpolation=cv2.INTER_AREA)
        key, desc = sift.detectAndCompute(image,None)
        views.append((key, desc, depth, (sky < 128) & depth_edge_mask(depth)))
    rng = np.random.default_rng(91)
    train, heldout = [], []
    for a in range(len(ids)-args.headings):
        b = a + args.headings
        ka, da, dep_a, valid_a = views[a]; kb, db, dep_b, valid_b = views[b]
        if da is None or db is None: continue
        candidates = cv2.BFMatcher().knnMatch(da,db,k=2)
        matches = [m for pair in candidates if len(pair)==2 for m,x in [pair] if m.distance < .7*x.distance]
        if not matches: continue
        pa=np.array([ka[m.queryIdx].pt for m in matches]); pb=np.array([kb[m.trainIdx].pt for m in matches])
        ia=np.rint(pa).astype(int); ib=np.rint(pb).astype(int)
        for xy, depth in ((ia,dep_a),(ib,dep_b)):
            xy[:,0]=np.clip(xy[:,0],0,depth.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,depth.shape[0]-1)
        za=dep_a[ia[:,1],ia[:,0]]; zb=dep_b[ib[:,1],ib[:,0]]
        rays=(np.linalg.inv(n['ks'][a]) @ np.column_stack([pa,np.ones(len(pa))]).T).T * za[:,None]
        obs=[(a,b,rays,pb,zb)]
        rel, px = compare(np.zeros(len(ids)//args.headings-1),obs,n,args.headings)
        good=(valid_a[ia[:,1],ia[:,0]] & valid_b[ib[:,1],ib[:,0]] & np.isfinite(za) & (za>0)
              & np.isfinite(zb) & (zb>0) & np.isfinite(rel) & (np.abs(rel)<.5) & (px<8))
        rays,pb,zb=rays[good],pb[good],zb[good]
        if len(rays)<8: continue
        order=rng.permutation(len(rays)); split=int(len(order)*.7)
        for dest, ix in ((train,order[:split]), (heldout,order[split:])):
            if len(ix): dest.append((a,b,rays[ix],pb[ix],zb[ix]))
    if not train or not heldout: raise ValueError('Insufficient feature matches')
    if args.max_log_scale <= 0:
        raise ValueError('max-log-scale must be positive')
    result=fit(train,n,args.headings,bound=args.max_log_scale,allow_global_scale=args.allow_global_scale); zero=np.zeros_like(result.x)
    def metrics(x,obs):
        rel,px=compare(x,obs,n,args.headings)
        return {'count':len(rel), 'median_relative_depth_error':float(np.median(np.abs(rel))),
                'p90_relative_depth_error':float(np.percentile(np.abs(rel),90)),
                'median_reprojection_px':float(np.median(px))}
    report={'train_before':metrics(zero,train),'train_after':metrics(result.x,train),
            'heldout_before':metrics(zero,heldout),'heldout_after':metrics(result.x,heldout),
            'success':bool(result.success),'scales':np.exp(result.x if args.allow_global_scale else np.r_[0.,result.x]).tolist(),
            'note':'Matches are prefiltered using starting depths and cameras; this is not independent capture validation.'}
    report['neighbors']=[]
    for g in range(len(ids)//args.headings-1):
        subset=[o for o in heldout if o[0]//args.headings==g]
        if not subset: raise ValueError(f'No held-out matches for panorama pair {g}')
        report['neighbors'].append({'panoramas':[g,g+1],'before':metrics(zero,subset),'after':metrics(result.x,subset)})
    before,after=report['heldout_before'],report['heldout_after']
    report['scale_bound_reached'] = bool(np.any(np.abs(result.x) >= args.max_log_scale - 1e-4))
    report['accepted']=bool(result.success and not report['scale_bound_reached'] and after['median_relative_depth_error']<before['median_relative_depth_error']
        and after['p90_relative_depth_error']<=before['p90_relative_depth_error']
        and after['median_reprojection_px']<=before['median_reprojection_px']*1.05
        and all(r['before']['count']>=10 and r['after']['median_relative_depth_error']<=r['before']['median_relative_depth_error']*1.1
                for r in report['neighbors']))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['accepted']:
        for i in ids:
            depth=np.load(Path(args.depths)/f'depth_{i:04d}.npy')
            np.save(out/f'depth_{i:04d}.npy',(depth*report['scales'][i//args.headings]).astype(np.float32))
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
