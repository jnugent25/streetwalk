"""Prototype rigid panorama camera constraints and measure matched-feature errors.

Depths are camera-axis depths. The candidate interprets each predicted depth
on its corrected camera ray; it does not claim to optimize the learned depth.
This is a diagnostic experiment, not a training input generator.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def matrices(data, key):
    return {int(x['camera_id']): np.asarray(x['matrix'], dtype=np.float64)
            for x in data[key]}


def constrained(prior, predicted, headings):
    p = matrices(prior, 'extrinsics')
    q = matrices(predicted, 'extrinsics')
    ids = sorted(p)
    if ids != sorted(q) or len(ids) % headings:
        raise ValueError('Camera IDs must match and form complete panorama groups')
    result = {}
    for start in range(0, len(ids), headings):
        group = ids[start:start + headings]
        if not all(np.allclose(p[i][:3, 3], p[group[0]][:3, 3], atol=1e-4) for i in group):
            raise ValueError('Prior positions do not match panorama grouping')
        # Each predicted rotation estimates the same prior-to-model frame.
        transforms = np.stack([q[i][:3, :3] @ p[i][:3, :3].T for i in group])
        frame = Rotation.from_matrix(transforms).mean().as_matrix()
        center = np.mean([q[i][:3, 3] for i in group], axis=0)
        for i in group:
            pose = np.eye(4)
            pose[:3, :3] = frame @ p[i][:3, :3]
            pose[:3, 3] = center
            result[i] = pose
    return result


def scaled_k(k, source_size, target_size):
    result = k.copy()
    result[0, :] *= target_size[0] / source_size[0]
    result[1, :] *= target_size[1] / source_size[1]
    return result


def measure(points_a, points_b, pose_a, pose_b, ka, kb, depth_a=None, depth_b=None):
    # Treat same-centre pairs as a pure rotation. General pairs use measured
    # depth to transfer each feature into the second image.
    rays = (np.linalg.inv(ka) @ np.column_stack([points_a, np.ones(len(points_a))]).T).T
    valid = np.ones(len(rays), dtype=bool)
    if depth_a is not None:
        xy = np.rint(points_a).astype(int)
        valid &= (xy[:, 0] >= 0) & (xy[:, 0] < depth_a.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < depth_a.shape[0])
        xy[:, 0] = np.clip(xy[:, 0], 0, depth_a.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, depth_a.shape[0] - 1)
        z = depth_a[xy[:, 1], xy[:, 0]]
        valid &= np.isfinite(z) & (z > 0)
        rays *= z[:, None]
    world = rays @ pose_a[:3, :3].T
    if depth_a is not None:
        world += pose_a[:3, 3]
        world -= pose_b[:3, 3]
    local = world @ pose_b[:3, :3]
    projected = local @ kb.T
    valid &= local[:, 2] > 1e-8
    with np.errstate(divide='ignore', invalid='ignore'):
        xy_projected = projected[:, :2] / projected[:, 2, None]
    errors = np.linalg.norm(xy_projected - points_b, axis=1)
    valid &= np.isfinite(errors)
    result = {'count': int(valid.sum())}
    if valid.any():
        result.update(median_px=float(np.median(errors[valid])), p90_px=float(np.percentile(errors[valid], 90)))
    if depth_b is not None and depth_a is not None:
        xy = np.rint(points_b).astype(int)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < depth_b.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < depth_b.shape[0])
        xy[:, 0] = np.clip(xy[:, 0], 0, depth_b.shape[1]-1)
        xy[:, 1] = np.clip(xy[:, 1], 0, depth_b.shape[0]-1)
        target_z = depth_b[xy[:, 1], xy[:, 0]]
        good = valid & inside & np.isfinite(target_z) & (target_z > 0)
        if good.any():
            rel = np.abs(local[good, 2] - target_z[good]) / np.maximum(target_z[good], 1e-8)
            result['depth_relative_error_median'] = float(np.median(rel))
            result['depth_count'] = int(good.sum())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--priors', required=True)
    ap.add_argument('--predicted', required=True)
    ap.add_argument('--image-template', required=True, help='e.g. /tmp/view-{i}.png')
    ap.add_argument('--depth-template', required=True, help='e.g. /tmp/depth-{i}.npy; missing files allowed')
    ap.add_argument('--pairs', required=True, help='comma-separated camera pairs, e.g. 0:1,0:8')
    ap.add_argument('--headings', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--out-cameras', help='write experimental model-frame cameras; do not use as validated training input')
    args = ap.parse_args()
    if args.headings < 1:
        raise ValueError('headings must be positive')
    prior = json.loads(Path(args.priors).read_text())
    pred = json.loads(Path(args.predicted).read_text())
    original, fixed = matrices(pred, 'extrinsics'), constrained(prior, pred, args.headings)
    kp, kq = matrices(prior, 'intrinsics'), matrices(pred, 'intrinsics')
    report = {'note': 'Feature transfer is a diagnostic, not evidence that depth or rendered quality is correct.', 'pairs': []}
    sift = cv2.SIFT_create(nfeatures=8000)
    resolution = None
    for pair in args.pairs.split(','):
        a, b = map(int, pair.split(':'))
        raw_a = cv2.imread(args.image_template.format(i=a))
        raw_b = cv2.imread(args.image_template.format(i=b))
        if raw_a is None or raw_b is None:
            raise ValueError(f'Missing image for pair {pair}')
        da_path, db_path = (Path(args.depth_template.format(i=i)) for i in (a, b))
        da = np.load(da_path).squeeze() if da_path.exists() else None
        db = np.load(db_path).squeeze() if db_path.exists() else None
        # Predicted intrinsics are expressed in the model depth resolution.
        size = (da.shape[1], da.shape[0]) if da is not None else (db.shape[1], db.shape[0]) if db is not None else None
        if size is None:
            raise ValueError(f'At least one depth file is needed to establish model resolution for {pair}')
        dimensions = ((raw_a.shape[1], raw_a.shape[0]), (raw_b.shape[1], raw_b.shape[0]), size)
        if dimensions[0] != dimensions[1] or (resolution is not None and resolution != (dimensions[0], size)):
            raise ValueError('All images and model depths must use consistent dimensions')
        resolution = (dimensions[0], size)
        if da is not None and (da.shape[1], da.shape[0]) != size or db is not None and (db.shape[1], db.shape[0]) != size:
            raise ValueError('Depth sizes must match')
        imgs = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in (raw_a, raw_b)]
        features = [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in imgs]
        if any(x[1] is None for x in features):
            raise ValueError(f'No features for pair {pair}')
        candidates = cv2.BFMatcher().knnMatch(features[0][1], features[1][1], k=2)
        matches = [m for pair_matches in candidates if len(pair_matches) == 2 for m, n in [pair_matches] if m.distance < 0.7*n.distance]
        if not matches:
            raise ValueError(f'No feature matches for pair {pair}')
        pa = np.array([features[0][0][m.queryIdx].pt for m in matches])
        pb = np.array([features[1][0][m.trainIdx].pt for m in matches])
        exact = [scaled_k(kp[i], (im.shape[1], im.shape[0]), size) for i, im in ((a, raw_a), (b, raw_b))]
        same = a // args.headings == b // args.headings
        transfer_depth = None if same else da
        if not same and da is None:
            raise ValueError(f'Source depth required for pair {pair}')
        row = {'views': [a, b], 'same_panorama': same, 'matches': len(matches),
               'original': measure(pa, pb, original[a], original[b], kq[a], kq[b], transfer_depth, db),
               'constrained': measure(pa, pb, fixed[a], fixed[b], *exact, transfer_depth, db)}
        if same and da is not None and db is not None:
            row['original_depth_transfer'] = measure(pa, pb, original[a], original[b], kq[a], kq[b], da, db)
            row['constrained_depth_transfer'] = measure(pa, pb, fixed[a], fixed[b], *exact, da, db)
        report['pairs'].append(row)
    Path(args.out).write_text(json.dumps(report, indent=2) + '\n')
    if args.out_cameras:
        output = dict(pred)
        output['extrinsics'] = [{'camera_id': i, 'matrix': fixed[i].tolist()} for i in sorted(fixed)]
        output['intrinsics'] = [{'camera_id': i, 'matrix': scaled_k(kp[i], *resolution).tolist()} for i in sorted(fixed)]
        Path(args.out_cameras).write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
