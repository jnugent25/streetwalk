"""Reconstruct fixed panorama rigs from overlapping crops using CPU pycolmap.

Produces an unscaled COLMAP model and a report, not training-ready depth maps.
Input cameras must be c2w in original image pixel coordinates. No model is
accepted until all panorama frames register; review reprojection and geometry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from camera_constraint_probe import matrices


def prepare(cameras, image_dir, out, headings, sky_dir=None, valid_dir=None, neighbor_radius=1, frame_window=2):
    if neighbor_radius < 0 or frame_window < 1: raise ValueError('Invalid pairing window')
    poses = matrices(cameras, 'extrinsics')
    intrinsics = matrices(cameras, 'intrinsics')
    ids = sorted(poses)
    if not ids or ids != list(range(len(ids))) or set(ids) != set(intrinsics) or len(ids) % headings:
        raise ValueError('Expected contiguous complete panorama groups')
    n = len(ids) // headings
    base = poses[0][:3, :3]
    relative = [poses[h][:3, :3].T @ base for h in range(headings)]
    for g in range(n):
        ref = poses[g * headings]
        for h in range(headings):
            pose = poses[g * headings + h]
            if not np.allclose(pose[:3, 3], ref[:3, 3], atol=1e-6):
                raise ValueError('Crops in one panorama do not share a center')
            if not np.allclose(pose[:3, :3].T @ ref[:3, :3], relative[h], atol=1e-6):
                raise ValueError('Crop rotations differ across panorama rigs')
    rig = []
    for h in range(headings):
        first = image_dir / f'pano_{h:04d}.png'
        with Image.open(first) as im:
            size = im.size
        k = intrinsics[h]
        if not np.allclose(k, [[k[0,0],0,k[0,2]],[0,k[1,1],k[1,2]],[0,0,1]]):
            raise ValueError('Only PINHOLE calibration is supported')
        entry = {'image_prefix': f'cam{h:02d}/', 'camera_model_name':'PINHOLE',
                 'camera_params': [float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])]}
        if h == 0:
            entry['ref_sensor'] = True
        else:
            q = Rotation.from_matrix(relative[h]).as_quat()
            entry.update(cam_from_rig_rotation=[float(q[3]), *map(float,q[:3])], cam_from_rig_translation=[0,0,0])
        rig.append(entry)
        folder = out/'images'/f'cam{h:02d}'
        folder.mkdir(parents=True)
        for g in range(n):
            i = g*headings+h
            source = (image_dir/f'pano_{i:04d}.png').resolve(strict=True)
            with Image.open(source) as im:
                if im.size != size or not np.allclose(intrinsics[i],k):
                    raise ValueError('Camera intrinsics and dimensions must be the same per crop')
            (folder/f'frame{g:04d}.png').symlink_to(source)
            if sky_dir is not None or valid_dir is not None:
                valid = np.full((size[1],size[0]),255,dtype=np.uint8)
                if sky_dir is not None:
                    with Image.open(sky_dir/f'sky_mask_{i:04d}.png') as mask:
                        sky = np.asarray(mask.convert('L').resize(size,Image.Resampling.NEAREST))
                    valid[sky >= 128] = 0
                if valid_dir is not None:
                    with Image.open(valid_dir/f'pano_{i:04d}.png') as mask:
                        if mask.size != size: raise ValueError(f'Invalid mask dimensions for {i}')
                        validity = np.asarray(mask.convert('L'))
                    valid[validity < 128] = 0
                target = out/'masks'/f'cam{h:02d}'
                target.mkdir(parents=True,exist_ok=True)
                Image.fromarray(valid).save(target/f'frame{g:04d}.png.png')
    (out/'rig.json').write_text(json.dumps([{'cameras':rig}],indent=2)+'\n')
    # Only different panoramas: co-located crops carry no stereo baseline.
    pairs = []
    for g in range(n):
        for other in range(g+1,min(n,g+frame_window+1)):
            for h in range(headings):
                for delta in range(-neighbor_radius,neighbor_radius+1):
                    b = (h+delta)%headings
                    pairs.append(f'cam{h:02d}/frame{g:04d}.png cam{b:02d}/frame{other:04d}.png')
    (out/'pairs.txt').write_text('\n'.join(pairs)+'\n')
    return n


def run(out, n):
    import pycolmap as pc
    db, images = out/'database.db', out/'images'
    ro = pc.ImageReaderOptions(camera_model='PINHOLE')
    if (out/'masks').exists(): ro.mask_path = str(out/'masks')
    eo = pc.FeatureExtractionOptions(num_threads=4, use_gpu=False)
    pc.extract_features(db,images,camera_mode=pc.CameraMode.PER_FOLDER,reader_options=ro, extraction_options=eo,device=pc.Device.cpu)
    with pc.Database.open(db) as database:
        pc.apply_rig_config(pc.read_rig_config(out/'rig.json'),database)
    mo = pc.FeatureMatchingOptions(num_threads=4,use_gpu=False,skip_image_pairs_in_same_frame=True)
    po = pc.ImportedPairingOptions(match_list_path=str(out/'pairs.txt'))
    pc.match_image_pairs(db,matching_options=mo,pairing_options=po,device=pc.Device.cpu)
    sparse = out/'sparse'; sparse.mkdir()
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = 4
    opts.ba_refine_sensor_from_rig = False
    opts.ba_refine_focal_length = False
    opts.ba_refine_extra_params = False
    opts.mapper.abs_pose_refine_focal_length = False
    opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.init_min_tri_angle = 3.0
    opts.min_model_size = 2
    opts.multiple_models = False
    opts.random_seed = 42
    models = pc.incremental_mapping(db,images,sparse,options=opts)
    report = {'models': [], 'expected_frames': n, 'accepted': False,
              'note':'Sparse photogrammetry only. Coordinate scale is arbitrary; no dense depth or rendering has been validated.'}
    for index, model in models.items():
        row = {'index':int(index),'registered_images':model.num_reg_images(),
               'registered_frames':model.num_reg_frames(),'points3D':model.num_points3D(),
               'mean_reprojection_error_px':model.compute_mean_reprojection_error()}
        report['models'].append(row)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras',required=True);p.add_argument('--images',required=True);p.add_argument('--out',required=True);p.add_argument('--headings',type=int,default=8)
    p.add_argument('--sky');p.add_argument('--valid-masks');p.add_argument('--neighbor-radius',type=int,default=1);p.add_argument('--frame-window',type=int,default=2)
    a=p.parse_args(); out=Path(a.out)
    if out.exists() and any(out.iterdir()): raise ValueError('Output directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    n=prepare(json.loads(Path(a.cameras).read_text()),Path(a.images),out,a.headings,Path(a.sky) if a.sky else None,Path(a.valid_masks) if a.valid_masks else None,a.neighbor_radius,a.frame_window)
    run(out,n)

if __name__=='__main__': main()
