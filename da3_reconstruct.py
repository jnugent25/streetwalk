"""Experimental panoramic-DA3 adapter for the Gaussian-splat trainer.

Runs panoramic-da3 on a small panorama set and exports its consensus cameras,
processed RGB images, depth maps and wedge-filtered point cloud. It does not
supply normals, sky geometry, or dynamic-object masks; train with depth loss
only. Output is unvalidated until an actual DA3 inference and training run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import write_points_ply
from worldmirror_to_gs import save_depth_16bit, sanity_check


def panorama_paths(root: Path, limit: int = 0) -> list[str]:
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
    if not paths:
        raise ValueError(f'no panoramas under {root}')
    return [str(p) for p in (paths[:limit] if limit else paths)]


def as_w2c(matrix):
    pose = np.asarray(matrix, dtype=np.float64)
    if pose.shape == (3, 4):
        pose = np.vstack([pose, [0, 0, 0, 1]])
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0,0,0,1], atol=1e-5):
        raise ValueError('invalid world-to-camera pose')
    return pose


def confidence_keep(confidence, percentile=40., floor=1.05):
    """Match panoramic-da3's confidence rule; do not treat it as calibrated."""
    confidence = np.asarray(confidence)
    if not 0 <= percentile <= 100 or not np.isfinite(confidence).all():
        raise ValueError('invalid confidence values or percentile')
    lower, upper = np.percentile(confidence, [percentile, 90])
    return confidence >= min(max(floor, lower), upper)


def export_training_data(result, clouds, out: Path, min_keep_ratio=.6):
    """Write matched prediction tensors and validate snapped camera conventions."""
    views = result.views
    pred = result.prediction
    if pred is None or not views:
        raise ValueError('DA3 retained no views')
    n = len(views)
    arrays = [pred.depth, pred.extrinsics, pred.intrinsics, pred.processed_images]
    if any(a is None or len(a) != n for a in arrays):
        raise ValueError('DA3 prediction arrays must match retained view order')
    conf = getattr(pred, 'conf', None)
    if conf is not None and len(conf) != n:
        raise ValueError('DA3 confidence count must match retained views')
    if not 0 <= min_keep_ratio <= 1:
        raise ValueError('min_keep_ratio must be between 0 and 1')
    counts = result.pano_keep_counts or {}
    if not counts:
        raise ValueError('DA3 did not report panorama keep counts')
    for pano, (kept, total) in counts.items():
        if total <= 0 or kept / total < min_keep_ratio:
            raise ValueError(f'panorama {pano}: retained {kept}/{total} views; inspect pose consensus')
    if not clouds:
        raise ValueError('DA3 produced no point clouds')

    poses, intrinsics, dimensions, depth_maps, images = [], [], [], [], []
    for i, view in enumerate(views):
        depth = np.asarray(pred.depth[i], dtype=np.float32)
        rgb = np.asarray(pred.processed_images[i])
        pose = as_w2c(pred.extrinsics[i])
        k = np.asarray(pred.intrinsics[i], dtype=np.float64)
        if depth.ndim != 2 or not depth.size or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError(f'view {i}: processed RGB and depth dimensions/types do not match')
        if k.shape != (3,3) or not np.isfinite(k).all() or k[0,0] <= 0 or k[1,1] <= 0:
            raise ValueError(f'view {i}: invalid intrinsics')
        pano = result.pano_poses.get(view.pano_id)
        if pano is None:
            raise ValueError(f'view {i}: missing panorama consensus pose')
        # Upstream gives a WORLD-TO-PANORAMA rotation. Its snapped w2c is
        # view.rotation().T @ pano_rotation, not pano_rotation @ view.rotation().
        expected_r = np.asarray(view.rotation()).T @ np.asarray(pano['rotation'])
        expected_t = -expected_r @ np.asarray(pano['center']).reshape(3)
        if not np.allclose(pose[:3,:3], expected_r, atol=1e-4) or not np.allclose(pose[:3,3], expected_t, atol=1e-4):
            raise ValueError(f'view {i}: prediction camera does not match panorama consensus')
        good = np.isfinite(depth) & (depth > 0) & (depth < 65000)
        if conf is not None:
            if np.asarray(conf[i]).shape != depth.shape:
                raise ValueError(f'view {i}: confidence dimensions do not match depth')
            good &= confidence_keep(conf[i])
        if not good.any():
            raise ValueError(f'view {i}: no valid confident depth pixels')
        poses.append(pose); intrinsics.append(k); dimensions.append((depth.shape[1],depth.shape[0]))
        depth_maps.append(np.where(good,depth,0)); images.append(rgb)
    sanity_check(poses)
    pts = np.concatenate([np.asarray(c.points) for c in clouds.values()])
    cols = np.concatenate([np.asarray(c.colours) for c in clouds.values()])
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != cols.shape or not len(pts) or not np.isfinite(pts).all() or not np.isfinite(cols).all() or (cols < 0).any() or (cols > 1).any():
        raise ValueError('point clouds must have finite XYZ and RGB colors in [0,1]')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'output directory must be empty: {out}')
    (out/'images').mkdir(parents=True,exist_ok=True)
    (out/'depths').mkdir(exist_ok=True)
    (out/'rgb_masks').mkdir(exist_ok=True)
    cameras = {}
    for i, (pose,k,size,depth,rgb) in enumerate(zip(poses,intrinsics,dimensions,depth_maps,images)):
        name=f'{i:04d}'
        Image.fromarray(rgb).save(out/'images'/f'{name}.png')
        Image.fromarray(np.full(depth.shape,255,dtype=np.uint8)).save(out/'rgb_masks'/f'{name}.png')
        save_depth_16bit(depth,out/'depths'/f'{name}.png')
        cameras[name]={'extrinsic':pose.tolist(),'intrinsic':k.tolist(),'width':size[0],'height':size[1]}
    (out/'cameras.json').write_text(json.dumps(cameras,indent=2)+'\n')
    np.savez(out/'cameras.npz', c2w=np.stack([np.linalg.inv(p) for p in poses]),intrinsics=np.stack(intrinsics),
             width=np.array([x[0] for x in dimensions]),height=np.array([x[1] for x in dimensions]))
    write_points_ply(out/'points.ply',pts,np.clip(np.rint(cols*255),0,255).astype(np.uint8))
    report={'panoramas':len(counts),'views':n,'points':len(pts),'keep_counts':{str(k):list(v) for k,v in counts.items()},
            'limitations':['No sky or moving-object masks', 'No predicted normals', 'No real-inference or training validation']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panos',required=True,help='directory containing panorama images')
    parser.add_argument('--out',required=True,help='new empty output directory')
    parser.add_argument('--model',default='depth-anything/DA3NESTED-GIANT-LARGE-1.1')
    parser.add_argument('--step',type=int,default=30)
    parser.add_argument('--hfov',type=float,default=90.)
    parser.add_argument('--limit',type=int,default=2,help='first N panoramas; 0 uses all')
    parser.add_argument('--min-keep-ratio',type=float,default=.6)
    args=parser.parse_args()
    if args.step < 1 or args.step > 360 or not 0 < args.hfov < 180:
        raise ValueError('step and field of view out of range')
    from panoramic_da3 import Loader, Settings, panoramic_da3
    paths=panorama_paths(Path(args.panos),args.limit)
    print(f'Running panoramic DA3 on {len(paths)} panoramas',flush=True)
    panoramas=Loader(paths)
    settings=Settings(da3_model=args.model,step_degrees=args.step,hfov=args.hfov)
    clouds,result=panoramic_da3(panoramas,settings)
    report=export_training_data(result,clouds,Path(args.out),args.min_keep_ratio)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
