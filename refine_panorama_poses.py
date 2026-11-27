"""Experimental rigid panorama pose refinement with held-out feature checks.

Fits one small SE(3) update per panorama, preserving all known relative crop
rotations and centers. Uses predicted source depths for pixel reprojection;
depth maps are not independently optimized. Not a complete reconstruction fix.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from camera_constraint_probe import matrices


def project(points, pose, k):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = local @ k.T
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = projected[:, :2] / np.maximum(projected[:, 2, None], 1e-6)
    return xy


def transform_poses(poses, parameters, headings):
    out = []
    for i, pose in enumerate(poses):
        group = i // headings
        delta = parameters[group]
        rot = Rotation.from_rotvec(delta[:3]).as_matrix()
        updated = pose.copy()
        updated[:3, :3] = rot @ pose[:3, :3]
        updated[:3, 3] = pose[:3, 3] + delta[3:]
        out.append(updated)
    return out


def residuals(params, poses, ks, pairs, headings, regularize=True):
    groups = len(poses) // headings
    all_params = np.vstack([np.zeros(6), params.reshape(groups-1, 6)])
    adjusted = transform_poses(poses, all_params, headings)
    errors = []
    for a, b, rays_depth, pixels in pairs:
        world = rays_depth @ adjusted[a][:3, :3].T + adjusted[a][:3, 3]
        error = project(world, adjusted[b], ks[b]) - pixels
        errors.append(np.clip(error, -200, 200).ravel())
    if regularize:
        # Weak pose priors prevent poorly observed directions from drifting.
        errors.append((all_params[1:, :3] / np.deg2rad(2)).ravel())
        errors.append((all_params[1:, 3:] / 0.05).ravel())
    return np.concatenate(errors)


def fit(poses, ks, pairs, headings, max_rotation_deg=3, max_translation=0.1):
    if len(poses) % headings or len(poses) // headings < 2 or not pairs:
        raise ValueError('At least two complete panorama groups and matches are required')
    groups = len(poses) // headings
    bounds_one = [np.deg2rad(max_rotation_deg)]*3 + [max_translation]*3
    bounds = np.tile(bounds_one, groups-1)
    return least_squares(residuals, np.zeros(6*(groups-1)), bounds=(-bounds, bounds),
                         args=(poses, ks, pairs, headings), loss='soft_l1', f_scale=3,
                         max_nfev=40, x_scale='jac')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--depths', required=True)
    p.add_argument('--sky', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--headings', type=int, default=8)
    args = p.parse_args()
    data = json.loads(Path(args.cameras).read_text())
    pd, kd = matrices(data, 'extrinsics'), matrices(data, 'intrinsics')
    ids = sorted(pd)
    if ids != list(range(len(ids))) or set(ids) != set(kd) or len(ids) % args.headings:
        raise ValueError('Expected complete ordered camera groups')
    poses, ks = [pd[i] for i in ids], [kd[i] for i in ids]
    sift = cv2.SIFT_create(nfeatures=8000)
    views = []
    for i in ids:
        depth = np.load(Path(args.depths) / f'depth_{i:04d}.npy').squeeze()
        h, w = depth.shape
        image = cv2.imread(str(Path(args.images) / f'pano_{i:04d}.png'), cv2.IMREAD_GRAYSCALE)
        sky = cv2.imread(str(Path(args.sky) / f'sky_mask_{i:04d}.png'), cv2.IMREAD_GRAYSCALE)
        if image is None or sky is None or sky.shape != depth.shape:
            raise ValueError(f'Missing image or mask for view {i}')
        image = cv2.resize(image, (w,h), interpolation=cv2.INTER_AREA)
        key, desc = sift.detectAndCompute(image, None)
        views.append((key, desc, depth, sky))
    rng = np.random.default_rng(19)
    train, heldout = [], []
    for a in range(len(ids)-args.headings):
        b = a + args.headings
        ka, da, depth, sky = views[a]
        kb, db, _, _ = views[b]
        if da is None or db is None:
            continue
        matches = cv2.BFMatcher().knnMatch(da, db, k=2)
        matches = [m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance]
        if not matches:
            continue
        pa = np.array([ka[m.queryIdx].pt for m in matches]); pb = np.array([kb[m.trainIdx].pt for m in matches])
        xy = np.rint(pa).astype(int); xy[:,0] = np.clip(xy[:,0],0,depth.shape[1]-1); xy[:,1] = np.clip(xy[:,1],0,depth.shape[0]-1)
        z = depth[xy[:,1],xy[:,0]]
        rays = (np.linalg.inv(ks[a]) @ np.column_stack([pa,np.ones(len(pa))]).T).T * z[:,None]
        initial_world = rays @ poses[a][:3,:3].T + poses[a][:3,3]
        initial_error = np.linalg.norm(project(initial_world, poses[b], ks[b])-pb, axis=1)
        good = np.isfinite(z) & (z > 0) & (sky[xy[:,1],xy[:,0]] < 128) & np.isfinite(initial_error) & (initial_error < 30)
        rays, pb = rays[good], pb[good]
        if len(rays) < 8:
            continue
        order = rng.permutation(len(rays)); split = max(1, int(len(order)*.75))
        for dest, selection in ((train,order[:split]), (heldout,order[split:])):
            if len(selection): dest.append((a,b,rays[selection],pb[selection]))
    if not train or not heldout:
        raise ValueError('Insufficient train/held-out correspondences')
    fit_result = fit(poses, ks, train, args.headings)
    zero = np.zeros_like(fit_result.x)
    def metrics(params, observations):
        e = residuals(params, poses, ks, observations, args.headings, regularize=False).reshape(-1,2)
        mag = np.linalg.norm(e,axis=1)
        return {'median_px':float(np.median(mag)), 'p90_px':float(np.percentile(mag,90)), 'count':len(mag)}
    report = {'train_before': metrics(zero,train), 'train_after':metrics(fit_result.x,train),
              'heldout_before':metrics(zero,heldout), 'heldout_after':metrics(fit_result.x,heldout),
              'success':bool(fit_result.success), 'message':fit_result.message,
              'note':'Feature matches were prefiltered against the starting model; held-out matches are not independent of that selection.'}
    report['heldout_by_neighbor'] = []
    for group in range(len(ids) // args.headings - 1):
        subset = [pair for pair in heldout if pair[0] // args.headings == group]
        if not subset:
            raise ValueError(f'No held-out matches for panorama pair {group}, {group + 1}')
        before, after = metrics(zero, subset), metrics(fit_result.x, subset)
        report['heldout_by_neighbor'].append({'panoramas': [group, group+1], 'before': before, 'after': after})
    report['accepted'] = bool(
        fit_result.success
        and report['heldout_after']['median_px'] < report['heldout_before']['median_px']
        and report['heldout_after']['p90_px'] <= report['heldout_before']['p90_px']
        and all(row['before']['count'] >= 15 and row['after']['median_px'] <= 1.1 * row['before']['median_px']
                for row in report['heldout_by_neighbor'])
    )
    params = np.vstack([np.zeros(6),fit_result.x.reshape(-1,6)])
    adjusted = transform_poses(poses, params, args.headings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['accepted']:
        data['extrinsics'] = [{'camera_id':i, 'matrix':adjusted[i].tolist()} for i in ids]
        (out/'camera_params.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
