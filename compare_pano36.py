"""Compare masked 12-heading and original 8-heading scenes on common rays."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply
p=argparse.ArgumentParser();p.add_argument('--new-run',required=True);a=p.parse_args()
root=Path('/vol/splatanything-v3');base=root/'runs/98bc69afa2be/pano24-four';new=root/'runs'/a.new_run/'pano36-four-sam';out=root/'runs'/a.new_run/'comparison-original';out.mkdir(exist_ok=True)
src=root/'inputs/pano36-four-sam';old_masks=root/'runs/98bc69afa2be/source_training_masks';pri=json.loads((src/'prior_camera.json').read_text());intr={v['camera_id']:np.array(v['matrix']) for v in pri['intrinsics']};report={}
for label,folder in [('original',base),('masked12',new)]:
    data=json.loads((folder/'cameras.json').read_text());poses={v['camera_id']:np.array(v['matrix']) for v in data['extrinsics']};raw=load_ply(folder/'gaussians.ply')
    def t(*keys):return torch.from_numpy(np.stack([raw[k] for k in keys],1)).to('cuda',dtype=torch.float32)
    xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.from_numpy(raw['opacity'].copy()).cuda();del raw
    scores=[]
    with torch.inference_mode():
      for group in range(4):
       for h in range(4):
        ni=f'pano_{group*36+h*3:04d}';oi=f'pano_{group*24+h*2:04d}';stem=oi if label=='original' else ni
        target=Image.open(src/'images'/f'{ni}.png').convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
        mv=np.asarray(Image.open(src/'valid_masks'/f'{ni}.png').convert('L').resize((512,512),Image.Resampling.NEAREST))>127
        om=np.asarray(Image.open(old_masks/f'{oi}.png').convert('L').resize((512,512),Image.Resampling.NEAREST))>127
        mask=torch.tensor(mv&om,device='cuda');k=intr[ni].copy();k[:2]*=512/1022
        rgb,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(poses[stem],device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=512,height=512)
        tar=torch.tensor(np.array(target),device='cuda',dtype=torch.float32)/255;rgb=rgb[0].clamp(0,1);scores.append({'id':ni,'l1':float(((rgb-tar).abs()*mask[...,None]).sum()/(3*mask.sum())),'coverage':float(((alpha[0,:,:,0]>.9)&mask).sum()/mask.sum())})
      for group,h,label2 in [(1,1,'lamp'),(0,0,'street')]:
        aold=f'pano_{group*24+h*2:04d}';bold=f'pano_{(group+1)*24+h*2:04d}';anew=f'pano_{group*36+h*3:04d}';bnew=f'pano_{(group+1)*36+h*3:04d}';ida,idb=(aold,bold) if label=='original' else (anew,bnew)
        pose=poses[ida].copy();pose[:3,3]=(pose[:3,3]+poses[idb][:3,3])/2;k=intr[anew].copy();k[:2]*=768/1022
        rgb,_,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=768,height=768)
        Image.fromarray((rgb[0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/f'{label}_{label2}.png')
    report[label]={'l1':float(np.mean([v['l1'] for v in scores])),'coverage':float(np.mean([v['coverage'] for v in scores])),'views':scores};print(label,report[label]['l1'],report[label]['coverage'],flush=True)
    del xyz,q,sc,sh,op;torch.cuda.empty_cache()
report['note']='16 matched input-photo views; intersection of SAM/nadir and old sky/nadir masks. Both models saw these photos, and camera rig/masks/layout differ.'
(out/'report.json').write_text(json.dumps(report,indent=2))
