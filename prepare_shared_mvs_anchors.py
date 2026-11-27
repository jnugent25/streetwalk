"""Align fused COLMAP points with SplatAnything and project conservative RGB-checked anchors."""
import argparse,json
from pathlib import Path
import numpy as np
import pycolmap as pc
from plyfile import PlyData
from PIL import Image

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--cloud',required=True);p.add_argument('--scene',required=True);p.add_argument('--images',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 model=pc.Reconstruction(a.model);ims={v.name:v for v in model.images.values() if v.has_pose};data=json.loads((Path(a.scene)/'cameras.json').read_text());poses={v['camera_id']:np.array(v['matrix']) for v in data['extrinsics']};ks={v['camera_id']:np.array(v['matrix']) for v in data['intrinsics']};A=[];B=[]
 for g in range(4):
  w=ims[f'cam00/frame{g:04d}.png'].cam_from_world().matrix();R=w[:3,:3].T;A.append(-R@w[:3,3]);B.append(poses[f'pano_{g*24:04d}'][:3,3])
  if g==0:rot=poses['pano_0000'][:3,:3]@R.T
 A=np.array(A);B=np.array(B);aa=(A-A.mean(0))@rot.T;bb=B-B.mean(0);scale=float((aa*bb).sum()/(aa*aa).sum());translation=B.mean(0)-scale*(rot@A.mean(0));res=np.linalg.norm(scale*aa-bb,axis=1)
 if max(res)>1e-5:raise ValueError('COLMAP and splat camera frames disagree')
 v=PlyData.read(a.cloud)['vertex'].data;points=np.column_stack([v[x] for x in 'xyz']);rgb=np.column_stack([v[x] for x in ['red','green','blue']]).astype(float)/255;xyz=scale*points@rot.T+translation
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);stats={}
 for g in range(4):
  for h in (0,2,3,4,6):
   stem=f'pano_{g*24+h:04d}';w=np.linalg.inv(poses[stem]);q=xyz@w[:3,:3].T+w[:3,3];u=ks[stem][0,0]*q[:,0]/np.maximum(q[:,2],1e-8)+ks[stem][0,2];v=ks[stem][1,1]*q[:,1]/np.maximum(q[:,2],1e-8)+ks[stem][1,2]
   # Output on 512 grid, with the exact intrinsics scaling used for rendering.
   x=np.rint(u*512/756).astype(int);y=np.rint(v*512/756).astype(int);valid=(q[:,2]>0)&(x>=0)&(x<512)&(y>=0)&(y<512);idx=np.flatnonzero(valid)
   im=np.array(Image.open(Path(a.images)/(stem+'.png')).convert('RGB').resize((512,512),Image.Resampling.LANCZOS),dtype=float)/255
   idx=idx[np.mean(np.abs(im[y[idx],x[idx]]-rgb[idx]),axis=1)<0.12]
   # Nearest projected point per pixel, retaining depth not splat-frame distance.
   flat=y[idx]*512+x[idx];order=np.lexsort((q[idx,2],flat));idx=idx[order];flat=flat[order];first=np.r_[True,flat[1:]!=flat[:-1]] if len(flat) else np.zeros(0,dtype=bool);idx=idx[first]
   np.savez_compressed(out/(stem+'.npz'),x=x[idx],y=y[idx],z=q[idx,2].astype('float32'));stats[stem]=len(idx)
 (out/'report.json').write_text(json.dumps({'scale':scale,'rotation':rot.tolist(),'translation':translation.tolist(),'camera_alignment_residual':res.tolist(),'anchors_per_view':stats,'warning':'Fused stereo points are not ground truth; color agreement and z-buffering are not complete visibility tests.'},indent=2))
 print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
