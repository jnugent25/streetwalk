"""Compare panoramic depth maps between different camera positions.

Agreement is a model-consistency signal, not ground truth. A nearer target depth
is marked potentially occluded rather than automatically counted as an error.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(a, b, pa, pb, metric_scale, tolerance_m=.5, relative_tolerance=.05):
    h, w = a.shape
    if b.shape != a.shape or metric_scale <= 0:
        raise ValueError('Depth sizes must match and metric scale must be positive')
    yy, xx = np.indices((h, w))
    lon = ((xx+.5)/w*2-1)*np.pi
    lat = ((yy+.5)/h-.5)*np.pi
    local = np.stack((np.sin(lon)*np.cos(lat), np.sin(lat), np.cos(lon)*np.cos(lat)), axis=-1)
    world = (local*a[..., None]) @ pa[:3, :3].T + pa[:3, 3]
    target = (world-pb[:3, 3]) @ pb[:3, :3]
    distance = np.linalg.norm(target, axis=-1)
    tlon = np.arctan2(target[..., 0], target[..., 2])
    tlat = np.arctan2(target[..., 1], np.hypot(target[..., 0], target[..., 2]))
    ix = np.floor((tlon/(2*np.pi)+.5)*w).astype(int) % w
    iy = np.floor((tlat/np.pi+.5)*h).astype(int).clip(0, h-1)
    observed = b[iy, ix]
    valid = np.isfinite(a) & (a > 0) & np.isfinite(observed) & (observed > 0) & np.isfinite(distance)
    delta_m = (distance-observed)*metric_scale
    threshold = np.maximum(tolerance_m, relative_tolerance*distance*metric_scale)
    agreement = valid & (np.abs(delta_m) <= threshold)
    occluded = valid & (delta_m > threshold)
    front = valid & (delta_m < -threshold)
    return {'source_pixels': int((a > 0).sum()), 'comparable': int(valid.sum()),
            'agreement': int(agreement.sum()), 'possibly_occluded': int(occluded.sum()),
            'in_front_of_target_depth': int(front.sum()),
            'median_abs_difference_m': float(np.median(np.abs(delta_m[valid]))) if valid.any() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--metric-scale', type=float, required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    paths = sorted(Path(args.input).glob('pano_*.npz'))
    data = [np.load(path) for path in paths]
    records = []
    for i in range(len(data)-1):
        for a, b in ((i, i+1), (i+1, i)):
            for mode in ('median', 'central'):
                result = compare(data[a][mode], data[b][mode], data[a]['pose'], data[b]['pose'], args.metric_scale)
                records.append({'from': a, 'to': b, 'mode': mode, **result})
                print(json.dumps(records[-1]), flush=True)
    Path(args.out).write_text(json.dumps({'note': 'Predicted-depth consistency only; visibility and thin structures remain uncertain.', 'pairs': records}, indent=2)+'\n')


if __name__ == '__main__':
    main()
