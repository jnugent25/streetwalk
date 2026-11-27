"""Render actual and interpolated camera views for the Difix experiment."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply

scene=Path('/vol/splatanything-v3/runs/98bc69afa2be/pano24-four')
source=Path('/vol/splatanything-v3/inputs/pano24-four')
out=Path('/vol/splatanything-v3/runs/98bc69afa2be/difix-experiment');out.mkdir(exist_ok=True)
c=json.loads((scene/'cameras.json').read_text()); poses={e['camera_id']:np.array(e['matrix']) for e in c['extrinsics']}
c=json.loads((source/'prior_camera.json').read_text()); intr={e['camera_id']:np.array(e['matrix']) for e in c['intrinsics']}
raw=load_ply(scene/'gaussians.ply')
def t(*keys): return torch.from_numpy(np.stack([raw[k] for k in keys],1)).to('cuda',dtype=torch.float32)
xyz=t('x','y','z'); q=t('rot_0','rot_1','rot_2','rot_3'); sc=t('scale_0','scale_1','scale_2'); sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.from_numpy(raw['opacity'].copy()).cuda();del raw
records=[]
for group,heading in [(0,0),(1,0),(1,2),(2,4)]:
    stem=f'pano_{group*24+heading:04d}'; nxt=f'pano_{(group+1)*24+heading:04d}' if group<3 else None
    for kind in ['source','midpoint']:
        if kind=='midpoint' and nxt not in poses: continue
        pose=poses[stem].copy()
        if kind=='midpoint':pose[:3,3]=(pose[:3,3]+poses[nxt][:3,3])/2
        photo=Image.open(source/'images'/f'{stem}.png').convert('RGB'); old=photo.size; photo=photo.resize((768,768),Image.Resampling.LANCZOS)
        k=intr[stem].copy(); k[0]*=768/old[0];k[1]*=768/old[1]
        with torch.inference_mode():
            im,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=torch.clamp(.5+.28209479177387814*sh,0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=768,height=768)
        name=f'{stem}_{kind}'; Image.fromarray((im[0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/(name+'_render.png'));photo.save(out/(name+'_reference.png'))
        Image.fromarray((alpha[0,:,:,0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/(name+'_alpha.png'))
        records.append({'name':name,'kind':kind,'reference_camera':stem,'next_camera':nxt,'pose':pose.tolist(),'intrinsics':k.tolist()});print(name,flush=True)
(out/'views.json').write_text(json.dumps(records,indent=2))
