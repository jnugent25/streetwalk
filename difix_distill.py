"""Small guarded experiment distilling Difix pseudo-views into existing splats."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply,save_ply
root=Path('/vol/splatanything-v3/runs/98bc69afa2be');scene=root/'pano24-four';d=root/'difix-experiment';out=d/'distill';out.mkdir(exist_ok=True)
views=json.loads((d/'views.json').read_text()); raw=load_ply(scene/'gaussians.ply')
def t(*keys):return torch.nn.Parameter(torch.from_numpy(np.stack([raw[k] for k in keys],1)).to('cuda',dtype=torch.float32))
xyz=t('x','y','z');q=t('rot_0','rot_1','rot_2','rot_3');sc=t('scale_0','scale_1','scale_2');sh=t('f_dc_0','f_dc_1','f_dc_2');op=torch.nn.Parameter(torch.from_numpy(raw['opacity'].copy()).cuda());params=[xyz,q,sc,sh,op]
opt=torch.optim.Adam([{'params':[xyz],'lr':2e-6},{'params':[q,sc],'lr':5e-5},{'params':[sh,op],'lr':1e-4}])
def load(r,kind):
    n=r['name']; img=Image.open(d/(n+('_difix_ref.png' if kind=='pseudo' else '_reference.png'))).convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
    mask=Image.open(d/(n+'_alpha.png')).convert('L').resize((512,512),Image.Resampling.NEAREST)
    k=np.array(r['intrinsics']);k[:2]*=512/768
    return {'name':n,'target':torch.tensor(np.array(img),device='cuda',dtype=torch.float32)/255,'mask':torch.tensor(np.array(mask)>230,device='cuda'),'k':torch.tensor(k,device='cuda',dtype=torch.float32)[None],'w2c':torch.linalg.inv(torch.tensor(r['pose'],device='cuda',dtype=torch.float32))[None]}
train=[load(r,'pseudo') for r in views if r['kind']=='midpoint' and r['name']!='pano_0052_midpoint']
val=[load(r,'pseudo') for r in views if r['name']=='pano_0052_midpoint']
anchors=[load(r,'source') for r in views if r['kind']=='source']
def render(v):
    im,_,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=v['w2c'],Ks=v['k'],width=512,height=512)
    return im[0]
def loss(v):
    im=render(v);m=v['mask'];return ((im-v['target']).abs()*m[...,None]).sum()/(3*m.sum())
@torch.no_grad()
def evaluate():return {'pseudo_train':float(np.mean([loss(v).item() for v in train])), 'pseudo_heldout':float(np.mean([loss(v).item() for v in val])), 'source':float(np.mean([loss(v).item() for v in anchors]))}
baseline=evaluate();print('baseline',baseline,flush=True);report={'baseline':baseline,'best':None,'note':'A tiny proof-of-concept: 3 pseudo views, 1 pseudo-view holdout, 4 photo anchors. Images were used during feed-forward reconstruction. Pixel scores do not establish temporal consistency.'};rng=np.random.default_rng(23)
for step in range(1,201):
    v=(train if step%2 else anchors); l=loss(v[int(rng.integers(len(v)))]);opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
    if step%50==0:
        scores=evaluate();print('step',step,scores,flush=True)
        if scores['pseudo_heldout']<baseline['pseudo_heldout'] and scores['source']<=baseline['source'] and (report['best'] is None or scores['pseudo_heldout']<report['best']['pseudo_heldout']):
            report['best']={'step':step,**scores};save_ply(out/'scene.ply',raw,{'means':xyz.detach(),'scale':sc.detach(),'rot':q.detach(),'opacity':op.detach(),'sh0':sh.detach()})
            with torch.no_grad():
                for v in val:Image.fromarray((render(v).clamp(0,1).cpu().numpy()*255).astype('uint8')).save(out/(v['name']+'_trained.png'))
        (out/'report.json').write_text(json.dumps(report,indent=2))
print('Selected',report['best'],flush=True)
