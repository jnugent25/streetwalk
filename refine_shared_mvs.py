"""Guarded experiment using fused stereo points to supervise existing 3DGS depth."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from gsplat import rasterization
from refine_splat import load_ply,save_ply
root=Path('/vol/splatanything-v3/runs/98bc69afa2be');scene=root/'pano24-four';src=Path('/vol/splatanything-v3/inputs/pano24-four');masks=root/'source_training_masks';anchors=Path('/vol/shared-mvs/eight-pano-lamp-v2/anchors');out=root/'shared-mvs-refine-v2';out.mkdir(exist_ok=True)
if any(out.iterdir()):raise ValueError('Output directory must be empty')
c=json.loads((scene/'cameras.json').read_text());poses={v['camera_id']:np.array(v['matrix']) for v in c['extrinsics']}
c=json.loads((src/'prior_camera.json').read_text());ks={v['camera_id']:np.array(v['matrix']) for v in c['intrinsics']}
views=[]
for g in range(4):
 for h in (0,2,3,4,6):
  stem=f'pano_{g*24+h:04d}';p=np.load(anchors/(stem+'.npz'));im=Image.open(src/'images'/(stem+'.png')).convert('RGB').resize((512,512),Image.Resampling.LANCZOS);mask=Image.open(masks/(stem+'.png')).convert('L').resize((512,512),Image.Resampling.NEAREST);k=ks[stem].copy();k[:2]*=512/1022
  target=torch.tensor(np.asarray(im),device='cuda',dtype=torch.float32)/255;valid=torch.tensor(np.asarray(mask)>127,device='cuda');x=torch.tensor(p['x'],device='cuda',dtype=torch.long);y=torch.tensor(p['y'],device='cuda',dtype=torch.long);z=torch.tensor(p['z'],device='cuda',dtype=torch.float32);take=valid[y,x];x=x[take];y=y[take];z=z[take]
  views.append({'stem':stem,'group':g,'target':target,'mask':valid,'x':x,'y':y,'z':z,'k':torch.tensor(k,device='cuda',dtype=torch.float32)[None],'w2c':torch.linalg.inv(torch.tensor(poses[stem],device='cuda',dtype=torch.float32))[None]})
raw=load_ply(scene/'gaussians.ply')
def t(*keys):return torch.nn.Parameter(torch.from_numpy(np.stack([raw[k] for k in keys],1)).to('cuda',dtype=torch.float32))
xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.nn.Parameter(torch.from_numpy(raw['opacity'].copy()).cuda());params=[xyz,q,sc,sh,op]
opt=torch.optim.Adam([{'params':[xyz],'lr':2e-6},{'params':[q,sc],'lr':5e-5},{'params':[sh,op],'lr':1e-4}])
train=[v for v in views if v['group']!=2];val=[v for v in views if v['group']==2]
def render(v):
 result,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=v['w2c'],Ks=v['k'],width=512,height=512,render_mode='RGB+ED')
 return result[0],alpha[0,...,0]
def losses(v):
 result,alpha=render(v);m=v['mask'];rgb=((result[:,:,:3]-v['target']).abs()*m[...,None]).sum()/(3*m.sum());x,y,z=v['x'],v['y'],v['z']
 if len(z):
  # Robust loss at independent stereo point samples, in metres; no gradient
  # through an opacity-based mask, which could otherwise be gamed.
  difference=(result[y,x,3]-z)*10.4656779146
  depth=torch.nn.functional.smooth_l1_loss(difference,torch.zeros_like(difference),beta=.25)
 else:depth=rgb*0
 return rgb,depth
@torch.no_grad()
def evaluate(vs):
 vals=[(v['stem'],*[float(z) for z in losses(v)],len(v['z'])) for v in vs]
 weighted=[x[2] for x in vals if x[3]>=20]
 return {'photo_l1':float(np.mean([x[1] for x in vals])),'stereo_loss_m':float(np.mean(weighted)) if weighted else None,'views':[{'id':x[0],'photo_l1':x[1],'stereo_loss_m':x[2],'stereo_points':x[3]} for x in vals]}
# Use a frozen baseline visibility gate: reject stereo points that are
# behind an opaque splat surface or far from the current depth. This is a
# conservative model-dependent filter, not independent geometric truth.
with torch.no_grad():
 for v in views:
  image,alpha=render(v);x,y,z=v['x'],v['y'],v['z']
  ok=(alpha[y,x]>.9)&((image[y,x,3]-z).abs()*10.4656779146<2.0)
  v['x']=x[ok];v['y']=y[ok];v['z']=z[ok]
  print('Visible stereo anchors',v['stem'],len(z),'->',int(ok.sum()),flush=True)
base=evaluate(val);print('baseline',base,flush=True);report={'baseline':base,'selected':None,'holdout_panorama':2,'steps':200,'visibility_gate':'baseline alpha > 0.9 and |depth disagreement| < 2 m','note':'Photographs and COLMAP points were used in original inference and camera solve; holdout is only from this refinement, and sparse stereo is not ground truth.'}
rng=np.random.default_rng(12)
for step in range(1,201):
 v=train[int(rng.integers(len(train)))];rgb,depth=losses(v);loss=rgb+.05*depth
 if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
 opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
 if step%50==0:
  score=evaluate(val);print('step',step,score,flush=True)
  if score['stereo_loss_m'] is not None and score['stereo_loss_m']<base['stereo_loss_m'] and score['photo_l1']<=base['photo_l1'] and (report['selected'] is None or score['stereo_loss_m']<report['selected']['stereo_loss_m']):
   report['selected']={'step':step,**score};save_ply(out/'gaussians.ply',raw,{'means':xyz.detach(),'scale':sc.detach(),'rot':q.detach(),'opacity':op.detach(),'sh0':sh.detach()})
  (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print('selected',report['selected'],flush=True)
