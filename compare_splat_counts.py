"""Compare two reconstructions at the same source and interpolated cameras."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply
p=argparse.ArgumentParser();p.add_argument('--old',required=True);p.add_argument('--new',required=True);p.add_argument('--source',required=True);p.add_argument('--masks',required=True);p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
src=Path(a.source);prior=json.loads((src/'prior_camera.json').read_text());intr={v['camera_id']:np.array(v['matrix']) for v in prior['intrinsics']}
report={}
for label,folder in [('four',Path(a.old)),('six',Path(a.new))]:
    data=json.loads((folder/'cameras.json').read_text());poses={v['camera_id']:np.array(v['matrix']) for v in data['extrinsics']}
    raw=load_ply(folder/'gaussians.ply')
    def t(*keys):return torch.from_numpy(np.stack([raw[k] for k in keys],1)).to('cuda',dtype=torch.float32)
    xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.from_numpy(raw['opacity'].copy()).cuda();del raw
    scores=[]
    with torch.inference_mode():
      for group in range(4):
       for heading in (0,2,4,6):
        stem=f'pano_{group*24+heading:04d}';im=Image.open(src/'images'/f'{stem}.png').convert('RGB');orig=im.size;im=im.resize((512,512),Image.Resampling.LANCZOS)
        mask=Image.open(Path(a.masks)/f'{stem}.png').convert('L').resize((512,512),Image.Resampling.NEAREST)
        k=intr[stem].copy();k[0]*=512/orig[0];k[1]*=512/orig[1]
        w2c=torch.linalg.inv(torch.tensor(poses[stem],device='cuda',dtype=torch.float32))[None]
        imout,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=w2c,Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=512,height=512)
        rgb=imout[0].clamp(0,1);m=torch.tensor(np.array(mask)>127,device='cuda');target=torch.tensor(np.array(im),device='cuda',dtype=torch.float32)/255
        scores.append({'id':stem,'l1':float(((rgb-target).abs()*m[...,None]).sum()/(3*m.sum())),'coverage':float(((alpha[0,:,:,0]>.9)&m).sum()/m.sum())})
        if group in (0,2) and heading==0:Image.fromarray((rgb.cpu().numpy()*255).astype('uint8')).save(out/f'{label}_{stem}.png')
      for group,heading in [(0,0),(1,2),(2,0)]:
        stem=f'pano_{group*24+heading:04d}';nxt=f'pano_{(group+1)*24+heading:04d}';pose=poses[stem].copy();pose[:3,3]=(pose[:3,3]+poses[nxt][:3,3])/2
        k=intr[stem].copy();k[0]*=512/1022;k[1]*=512/1022
        rgb,_,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=512,height=512)
        Image.fromarray((rgb[0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/f'{label}_{stem}_midpoint.png')
    report[label]={'l1':float(np.mean([v['l1'] for v in scores])),'coverage':float(np.mean([v['coverage'] for v in scores])),'views':scores};print(label,report[label]['l1'],report[label]['coverage'],flush=True)
    del xyz,q,sc,sh,op;torch.cuda.empty_cache()
report['note']='Same 16 source crops and masks, not independent held-out photographs. Each scene renders using its own normalized output camera poses.'
(out/'report.json').write_text(json.dumps(report,indent=2))
