"""Prepare Streetwalk pinhole views for SplatAnything v3 pose mode.

Copies exact input images and rekeys the splitter's calibrated c2w cameras by
filename. GPS-derived inter-panorama poses are approximate; validation does not
prove the poses are accurate. This does not run or install SplatAnything.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from worldmirror_to_gs import find_images, load_cameras, sanity_check


def prepare(images: Path, cameras: Path, out: Path):
    paths=find_images(images)
    poses,ks=load_cameras(cameras)
    ids=sorted(poses)
    if ids!=list(range(len(ids))) or len(paths)!=len(ids):
        raise ValueError('Expected one image per consecutive camera starting at zero')
    if [path.stem for path in paths] != [f'pano_{i:04d}' for i in ids]:
        raise ValueError('Expected pano_0000, pano_0001, ... in camera order')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty')
    sanity_check([np.linalg.inv(poses[i]) for i in ids])
    for i,path in zip(ids,paths):
        with Image.open(path) as image:
            width,height=image.size
        k=ks[i]
        if not (0<=k[0,2]<width and 0<=k[1,2]<height) or abs(k[0,1])>1e-8 or not np.allclose(k[2],[0,0,1]):
            raise ValueError(f'view {i}: invalid pixel intrinsics')
    (out/'images').mkdir(parents=True,exist_ok=True)
    data={'num_cameras':len(ids),'extrinsics':[],'intrinsics':[]}
    for i,path in zip(ids,paths):
        shutil.copy2(path,out/'images'/path.name)
        data['extrinsics'].append({'camera_id':path.stem,'matrix':poses[i].tolist()})
        data['intrinsics'].append({'camera_id':path.stem,'matrix':ks[i].tolist()})
    (out/'prior_camera.json').write_text(json.dumps(data,indent=2)+'\n')
    return len(ids)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',required=True);p.add_argument('--cameras',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    print(f'Prepared {prepare(Path(a.images),Path(a.cameras),Path(a.out))} views')


if __name__=='__main__':main()
