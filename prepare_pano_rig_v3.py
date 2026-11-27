"""Prepare Street View panoramas as calibrated 24-view rigs for SplatAnything.

Uses the v3 panorama layout (8 yaws at pitch 0, -45, +45), with one corrected
pose per panorama taken from an existing fixed-rig SfM result. Sampling uses
Street View's panorama heading; the SfM transform is applied to cameras only.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from worldmirror_probe import c2w_for_heading,load_pano,mask_nadir,mask_nadir_in_view,nadir_too_low,pick_panos,split_panorama
from camera_constraint_probe import matrices


def camera_for_crop(prior_ref, solved_ref, prior_crop):
    """Apply the same panorama-level rotation update to the crop's rays."""
    result=np.eye(4);result[:3,:3]=solved_ref[:3,:3]@prior_ref[:3,:3].T@prior_crop[:3,:3];result[:3,3]=solved_ref[:3,3]
    return result


def prepare(root,out,solved,count,start,size,fov,yaw_count=8,masks_dir=None,solved_headings=8):
    if count<2 or size<2 or not 0<fov<180 or yaw_count<4 or solved_headings<4:raise ValueError('Invalid panorama count, size, FOV or yaw count')
    if out.exists() and any(out.iterdir()):raise ValueError('Output directory must be empty')
    out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir();(out/'valid_masks').mkdir()
    selected=pick_panos(root,count,start=start);poses=matrices(json.loads(solved.read_text()),'extrinsics')
    if len(selected)!=count or sorted(poses)!=list(range(len(poses))) or len(poses)<count*solved_headings:raise ValueError('Missing selected panoramas or solved cameras')
    focal=size/(2*math.tan(math.radians(fov)/2));k=np.array([[focal,0,(size-1)/2],[0,focal,(size-1)/2],[0,0,1.]])
    ext=[];intr=[];metadata=[];i=0
    for group,(path,meta) in enumerate(selected):
        image=mask_nadir(load_pano(path));yaw_ref=90.-meta['heading'];reference=c2w_for_heading(yaw_ref);solved_ref=poses[group*solved_headings]
        pano_valid=None
        if masks_dir is not None:
            mp=Path(masks_dir)/(path.stem+'.png')
            if not mp.is_file():raise FileNotFoundError(f'Missing panorama mask: {mp}')
            pano_valid=np.asarray(Image.open(mp).convert('L'))
            if pano_valid.shape!=image.shape[:2]:raise ValueError(f'Panorama mask size mismatch: {mp}')
        # The supplied rig must correspond to these exact panoramas and splitter order.
        for heading in range(solved_headings):
            expected=c2w_for_heading(yaw_ref-heading*360/solved_headings)
            relative=poses[group*solved_headings][:3,:3].T@poses[group*solved_headings+heading][:3,:3]
            if not np.allclose(relative,reference[:3,:3].T@expected[:3,:3],atol=1e-5):raise ValueError('Camera ordering does not match Street View crop layout')
        for pitch in (0,-45,45):
            for heading in range(yaw_count):
                prior=c2w_for_heading(yaw_ref-heading*360/yaw_count,pitch);actual=camera_for_crop(reference,solved_ref,prior)
                image_view=split_panorama(image,prior,k,size,size,pano_heading=meta['heading'])
                image_view=mask_nadir_in_view(image_view,prior,k)
                valid=~nadir_too_low(prior,k,size,size)
                if pano_valid is not None:
                    dynamic_valid=split_panorama(pano_valid,prior,k,size,size,interp=cv2.INTER_NEAREST,pano_heading=meta['heading'])>127
                    valid &= dynamic_valid
                stem=f'pano_{i:04d}';Image.fromarray(image_view).save(out/'images'/f'{stem}.png');Image.fromarray((valid*255).astype(np.uint8)).save(out/'valid_masks'/f'{stem}.png')
                ext.append({'camera_id':stem,'matrix':actual.tolist()});intr.append({'camera_id':stem,'matrix':k.tolist()});metadata.append({'id':stem,'pano_id':meta['panoId'],'yaw_offset':heading*360/yaw_count,'pitch':pitch,'valid_fraction':float(valid.mean())});i+=1
        print(f'Prepared panorama {group+1}/{count}: {meta["panoId"]}',flush=True)
    (out/'prior_camera.json').write_text(json.dumps({'num_cameras':i,'extrinsics':ext,'intrinsics':intr},indent=2)+'\n')
    (out/'layout.json').write_text(json.dumps({'panoramas':count,'views':i,'fov':fov,'size':size,'yaw_count':yaw_count,'views_per_panorama':yaw_count*3,'dynamic_masks':masks_dir is not None,'views_meta':metadata,'note':'Validity masks must be applied at inference; original RGB retains masked objects.'},indent=2)+'\n')
    return i


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--solved',required=True);p.add_argument('--out',required=True);p.add_argument('--panos',type=int,default=4);p.add_argument('--start',type=int,default=110);p.add_argument('--size',type=int,default=1022);p.add_argument('--fov',type=float,default=60);p.add_argument('--yaw-count',type=int,default=8);p.add_argument('--masks-dir');p.add_argument('--solved-headings',type=int,default=8);a=p.parse_args()
    print(f'Prepared {prepare(Path(a.root),Path(a.out),Path(a.solved),a.panos,a.start,a.size,a.fov,a.yaw_count,Path(a.masks_dir) if a.masks_dir else None,a.solved_headings)} views')
if __name__=='__main__':main()
