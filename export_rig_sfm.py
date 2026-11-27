"""Export a complete COLMAP rig model as experimental metric c2w camera priors.

Only the coordinate frame and approximate scale are fitted to GPS metadata.
The resulting sparse geometry and cameras have not passed a render-quality gate.
Never pair these cameras with old depth maps without reprojecting/calibrating them.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pycolmap as pc
from camera_constraint_probe import matrices


def basis(direction, up):
    up=np.array(up,dtype=float,copy=True); norm=np.linalg.norm(up)
    if norm < 1e-8: raise ValueError('Invalid vertical direction')
    up/=norm
    forward=np.array(direction,dtype=float,copy=True); forward-=up*np.dot(forward,up)
    length=np.linalg.norm(forward)
    if length < 1e-8: raise ValueError('Trajectory has no horizontal baseline')
    forward/=length; side=np.cross(up,forward)
    return np.column_stack((forward,side,up))


def export(model,prior,headings):
    pp=matrices(prior,'extrinsics');kk=matrices(prior,'intrinsics')
    ids=sorted(pp)
    if ids!=list(range(len(ids))) or ids!=sorted(kk) or len(ids)%headings: raise ValueError('Invalid prior camera IDs')
    groups=len(ids)//headings
    if groups<2: raise ValueError('At least two panoramas are required')
    im_by_name={im.name:im for im in model.images.values() if im.has_pose}
    result=[]
    for g in range(groups):
        row=[]
        for h in range(headings):
            name=f'cam{h:02d}/frame{g:04d}.png'
            if name not in im_by_name: raise ValueError(f'Unregistered image: {name}')
            im=im_by_name[name]; w=im.cam_from_world().matrix()
            c=np.eye(4); c[:3,:3]=w[:3,:3].T;c[:3,3]=-w[:3,:3].T@w[:3,3]
            row.append(c)
        result.append(row)
    centers=np.array([row[0][:3,3] for row in result]); target=np.array([pp[g*headings][:3,3] for g in range(groups)])
    up=-np.mean([row[0][:3,1] for row in result],axis=0)
    target_up=-np.mean([pp[g*headings][:3,1] for g in range(groups)],axis=0)
    rotation=basis(target[-1]-target[0],target_up)@basis(centers[-1]-centers[0],up).T
    src=(centers-centers.mean(axis=0))@rotation.T; dst=target-target.mean(axis=0)
    den=np.sum(src*src)
    if den < 1e-12: raise ValueError('SfM positions have zero baseline')
    scale=float(np.sum(src*dst)/den)
    if not np.isfinite(scale) or scale <= 0: raise ValueError('Unable to fit positive metric scale')
    translation=target.mean(axis=0)-scale*(rotation@centers.mean(axis=0))
    poses=[]
    for row in result:
        for c in row:
            out=np.eye(4);out[:3,:3]=rotation@c[:3,:3];out[:3,3]=scale*(rotation@c[:3,3])+translation
            poses.append(out)
    errors=np.linalg.norm(scale*src-dst,axis=1)
    data={'num_cameras':len(ids),'extrinsics':[{'camera_id':i,'matrix':poses[i].tolist()} for i in ids], 'intrinsics':[{'camera_id':i,'matrix':kk[i].tolist()} for i in ids]}
    report={'scale_m_per_sfm_unit':scale,'gps_center_alignment_errors_m':errors.tolist(), 'note':'GPS is approximate; alignment fixes global frame and scale only. Poses and dense geometry require independent validation.'}
    return data,report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--priors',required=True);p.add_argument('--out',required=True);p.add_argument('--headings',type=int,default=8);p.add_argument('--allow-unvalidated',action='store_true',help='explicitly export experimental poses')
    a=p.parse_args()
    if not a.allow_unvalidated: p.error('Pass --allow-unvalidated to export experimental, not quality-approved, poses')
    path=Path(a.out)
    if path.exists(): raise ValueError('Output already exists')
    data,report=export(pc.Reconstruction(a.model),json.loads(Path(a.priors).read_text()),a.headings)
    path.write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
