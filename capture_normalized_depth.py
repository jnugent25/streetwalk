"""Capture v3 depth and cameras immediately after their shared normalization."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/opt/InfiniSplat/InfiniSplat_v3')
from src.models.models.rasterization import GaussianSplatRenderer
import run_pano24_v3


def main():
    parser = argparse.ArgumentParser()
    for name in ('scene', 'cache', 'out', 'weights'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    destination = Path(args.out) / 'normalized_depth'
    destination.mkdir(parents=True, exist_ok=False)
    original = GaussianSplatRenderer.normalize_gaussian_spacing
    calls = []

    def capture(self, depth, poses, intrinsics, predicted_poses, valid_mask=None):
        normalized, aligned_poses = original(self, depth, poses, intrinsics, predicted_poses, valid_mask)
        if calls:
            raise RuntimeError('Unexpected repeated normalization; refusing to mix depth frames')
        calls.append(True)
        arrays = {'depth': normalized, 'poses': aligned_poses, 'intrinsics': intrinsics}
        if valid_mask is not None:
            arrays['valid_mask'] = valid_mask
        for name, value in arrays.items():
            array = value.detach().cpu().numpy()
            np.save(destination / (name + '.npy'), array)
            print(f'[Depth capture] {name}: shape={array.shape}, dtype={array.dtype}', flush=True)
        (destination / 'metadata.json').write_text(json.dumps({
            'coordinate_frame': 'v3 normalized camera frame',
            'depth_convention': 'camera-space z',
            'scene': Path(args.scene).name,
            'mask_present': valid_mask is not None,
        }, indent=2) + '\n')
        return normalized, aligned_poses

    GaussianSplatRenderer.normalize_gaussian_spacing = capture
    sys.argv = ['run_pano24_v3.py', '--scene', args.scene, '--cache', args.cache,
                '--out', args.out, '--weights', args.weights]
    run_pano24_v3.main()
    if not calls:
        raise RuntimeError('Normalization was never called')


if __name__ == '__main__':
    main()
