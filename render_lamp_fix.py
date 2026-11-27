"""Compare the original and experimental lamp correction at identical poses."""
import json
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from gsplat import rasterization
from PIL import Image
from refine_splat import load_ply
root=Path('/vol/splatanything-v3/runs/98bc69afa2be');out=root/'lamp-consensus';scene=root/'pano24-four'
c=json.loads((scene/'cameras.json').read_text());poses={e['camera_id']:np.array(e['matrix']) for e in c['extrinsics']}
c=json.loads(Path('/vol/splatanything-v3/inputs/pano24-four/prior_camera.json').read_text());ks={e['camera_id']:np.array(e['matrix']) for e in c['intrinsics']}
a='pano_0026';b='pano_0050';mid=poses[a].copy();mid[:3,3]=(mid[:3,3]+poses[b][:3,3])/2
for label,ply in [('baseline',scene/'gaussians.ply'),('candidate',out/'pano24-four'/'gaussians.ply')]:
    raw=load_ply(ply)
    def t(*keys):return torch.from_numpy(np.stack([raw[x] for x in keys],1)).to('cuda',dtype=torch.float32)
    xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.from_numpy(raw['opacity'].copy()).cuda();del raw
    quarter=poses[a].copy();quarter[:3,3]=poses[a][:3,3]*.75+poses[b][:3,3]*.25
    threequarter=poses[a].copy();threequarter[:3,3]=poses[a][:3,3]*.25+poses[b][:3,3]*.75
    for name,pose,stem in [('midpoint',mid,a),('quarter',quarter,a),('threequarter',threequarter,a),('source',poses[b],b),('edge_source',poses['pano_0051'],'pano_0051')]:
        k=ks[stem].copy();k[:2]*=768/1022
        with torch.inference_mode():
            rgb,_,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(k,device='cuda',dtype=torch.float32)[None],width=768,height=768)
            Image.fromarray((rgb[0].clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/(label+'_'+name+'.png'))
    del xyz,q,sc,sh,op;torch.cuda.empty_cache();print('Rendered',label,flush=True)
