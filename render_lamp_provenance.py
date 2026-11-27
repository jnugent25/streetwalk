"""Render isolated panorama splats at a shared lamp post viewpoint."""
import json
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from gsplat import rasterization
from PIL import Image
from refine_splat import load_ply
root=Path('/vol/splatanything-v3/runs/98bc69afa2be');probe=root/'lamp-provenance';scene=root/'pano24-four'
c=json.loads((scene/'cameras.json').read_text());poses={e['camera_id']:np.array(e['matrix']) for e in c['extrinsics']}
c=json.loads(Path('/vol/splatanything-v3/inputs/pano24-four/prior_camera.json').read_text());ks={e['camera_id']:np.array(e['matrix']) for e in c['intrinsics']}
a='pano_0026';b='pano_0050';pose=poses[a].copy();pose[:3,3]=(pose[:3,3]+poses[b][:3,3])/2
k=ks[a].copy();k[:2]*=768/1022
for label,ply in [('all',scene/'gaussians.ply')]+[(f'pano{i:02d}',probe/f'pano{i:02d}'/'gaussians.ply') for i in range(4)]:
    raw=load_ply(ply)
    def t(*keys):return torch.from_numpy(np.stack([raw[x] for x in keys],1)).to('cuda',dtype=torch.float32)
    xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.from_numpy(raw['opacity'].copy()).cuda();del raw
    with torch.inference_mode():
        rgb,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=768,height=768)
        Image.fromarray((rgb[0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(probe/(label+'_midpoint.png'))
        Image.fromarray((alpha[0,:,:,0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(probe/(label+'_alpha.png'))
    print('Rendered',label,flush=True)
    del xyz,q,sc,sh,op;torch.cuda.empty_cache()
