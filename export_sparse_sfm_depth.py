"""Export triangulated cross-panorama observations as sparse metric z-depth.

Zeros mean unknown, not background. Sparse depths cannot replace dense depth
maps or be combined with an unscaled learned depth map without calibration.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
import pycolmap as pc


def export(model, out, scale, headings, min_angle_deg=1.5, max_error_px=2.0):
    if not np.isfinite(scale) or scale<=0: raise ValueError('scale must be positive')
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    maps={}; info={}
    pattern=re.compile(r'^cam(\d+)/frame(\d+)\.png$')
    for im in model.images.values():
        if not im.has_pose: continue
        m=pattern.match(im.name)
        if not m: raise ValueError(f'Unexpected image name: {im.name}')
        h,g=map(int,m.groups());i=g*headings+h
        cam=model.cameras[im.camera_id]
        maps[im.image_id]=np.zeros((cam.height,cam.width),dtype=np.float32)
        info[im.image_id]=(im,i,g)
    if not maps: raise ValueError('No registered images')
    for p in model.points3D.values():
        if p.error>max_error_px: continue
        obs=[e for e in p.track.elements if e.image_id in info]
        if len({info[e.image_id][2] for e in obs})<2: continue
        # Ignore extremely low parallax points, whose depths are unstable.
        rays=[]
        for e in obs:
            v=p.xyz-info[e.image_id][0].projection_center();norm=np.linalg.norm(v)
            if norm>1e-9: rays.append(v/norm)
        if len(rays)<2:continue
        cos=np.clip(np.array(rays)@np.array(rays).T,-1,1)
        if np.rad2deg(np.arccos(np.min(cos)))<min_angle_deg:continue
        for e in obs:
            im,i,g=info[e.image_id];xy=im.points2D[e.point2D_idx].xy
            x,y=np.rint(xy).astype(int);depth=maps[e.image_id]
            if not (0<=y<depth.shape[0] and 0<=x<depth.shape[1]):continue
            z=float((im.cam_from_world().matrix()@np.r_[p.xyz,1])[2])*scale
            if z>0 and np.isfinite(z) and (depth[y,x]==0 or z<depth[y,x]):depth[y,x]=z
    counts={}
    for image_id,depth in maps.items():
        i=info[image_id][1]; np.save(out/f'depth_{i:04d}.npy',depth);counts[str(i)]=int(np.count_nonzero(depth))
    report={'metric_scale':scale,'min_parallax_deg':min_angle_deg,'max_reprojection_error_px':max_error_px,'points_per_view':counts,'note':'Sparse z-depth at matched features only; zeros are unknown. Scale is approximate GPS scale.'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--scale',type=float,required=True);p.add_argument('--headings',type=int,default=8);a=p.parse_args()
    print(json.dumps(export(pc.Reconstruction(a.model),Path(a.out),a.scale,a.headings),indent=2))
if __name__=='__main__':main()
