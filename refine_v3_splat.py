"""Experimental masked photometric refinement of a v3 splat.

Holds out whole panoramas from optimization and retains only a checkpoint that
improves their masked L1. V3 itself has already seen those images, so this is
not an independent model generalization test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from refine_splat import load_ply, save_ply


def main():
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',required=True);p.add_argument('--masks',required=True);p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=300);p.add_argument('--max-side',type=int,default=640);p.add_argument('--headings',type=int,default=8);p.add_argument('--source',help='Original calibrated input scene')
    p.add_argument('--holdout',default='2,6');p.add_argument('--eval-every',type=int,default=50);p.add_argument('--color-only',action='store_true');p.add_argument('--allow-empty-views',action='store_true')
    p.add_argument('--splats',help='Alternative splat PLY; cameras and RGB remain from the scene')
    p.add_argument('--edge-weight',type=float,default=0.,help='Weight of masked image-gradient matching')
    p.add_argument('--save-final',action='store_true',help='Save the final checkpoint even if it does not pass validation')
    a=p.parse_args();scene=Path(a.scene);out=Path(a.out)
    if a.steps<=0 or a.eval_every<=0 or a.edge_weight<0: raise ValueError('steps and eval interval must be positive; edge weight must be nonnegative')
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    data=json.loads((scene/'cameras.json').read_text());extr={x['camera_id']:x['matrix'] for x in data['extrinsics']};intr={x['camera_id']:x['matrix'] for x in data['intrinsics']}
    source=Path(a.source) if a.source else None
    if source is not None:
        original=json.loads((source/'prior_camera.json').read_text())
        intr={x['camera_id']:x['matrix'] for x in original['intrinsics']}
    paths=sorted(((source/'images') if source else (scene/'rgb')).glob('*.png'));holdout={int(x) for x in a.holdout.split(',')}
    if not paths or set(extr)!=set(intr) or {x.stem for x in paths}!=set(extr):raise ValueError('Image and exported camera IDs do not match')
    train=[];val=[]
    for i,path in enumerate(paths):
        image=Image.open(path).convert('RGB'); mask=Image.open(Path(a.masks)/path.name).convert('L')
        if mask.size!=image.size:raise ValueError(f'Mask dimensions differ for {path.name}')
        k=np.array(intr[path.stem],dtype=np.float64)
        if max(image.size)>a.max_side:
            old=image.size;size=tuple(round(v*a.max_side/max(old)) for v in old)
            image=image.resize(size,Image.Resampling.LANCZOS);mask=mask.resize(size,Image.Resampling.NEAREST)
            k[0]*=size[0]/old[0];k[1]*=size[1]/old[1]
        t=torch.from_numpy(np.array(image)).to('cuda',dtype=torch.float32)/255
        m=torch.from_numpy(np.array(mask)>127).to('cuda')
        if m.sum()<100:
            if a.allow_empty_views:
                print(f'Skipping fully masked view {path.name}',flush=True);continue
            raise ValueError(f'Not enough valid RGB pixels: {path.name}')
        w2c=torch.linalg.inv(torch.tensor(extr[path.stem],device='cuda',dtype=torch.float32))[None]
        record=(t,m,torch.tensor(k,device='cuda',dtype=torch.float32)[None],w2c,path.stem)
        (val if i//a.headings in holdout else train).append(record)
    if not train or not val: raise ValueError('Need both training and held-out panorama views')
    # Sample half the headings for quicker validation, keeping both panoramas.
    val=[r for r in val if int(r[-1].split('_')[-1])%2==0]
    raw=load_ply(Path(a.splats) if a.splats else scene/'gaussians.ply'); print(f'{len(raw):,} splats; {len(train)} training views; {len(val)} validation views',flush=True)
    def tensor(*keys):return torch.nn.Parameter(torch.from_numpy(np.stack([raw[k] for k in keys],axis=1)).to('cuda',dtype=torch.float32))
    means=tensor('x','y','z'); scales=tensor('scale_0','scale_1','scale_2'); quats=tensor('rot_0','rot_1','rot_2','rot_3'); opacity=torch.nn.Parameter(torch.from_numpy(raw['opacity'].copy()).to('cuda'));sh=tensor('f_dc_0','f_dc_1','f_dc_2')
    params=[means,scales,quats,opacity,sh]
    if a.color_only:
        for value in (means,scales,quats,opacity): value.requires_grad_(False)
        params=[sh]
        opt=torch.optim.Adam([{'params':[sh],'lr':2e-4}],eps=1e-8)
    else:
        opt=torch.optim.Adam([{'params':[means],'lr':2e-6},{'params':[scales],'lr':1e-4},{'params':[quats],'lr':1e-4},{'params':[opacity],'lr':2e-4},{'params':[sh],'lr':3e-4}],eps=1e-8)
    def loss_view(v):
        target,mask,k,w2c,_=v;h,w=target.shape[:2]
        colors=torch.clamp(.5+.28209479177387814*sh,0,1)
        rendered,_,_=rasterization(means=means,quats=F.normalize(quats,dim=-1),scales=torch.exp(scales),opacities=torch.sigmoid(opacity),colors=colors,viewmats=w2c,Ks=k,width=w,height=h)
        rendered=rendered[0]
        photo=(torch.abs(rendered-target)*mask[...,None]).sum()/(mask.sum()*3)
        if not a.edge_weight:return photo,photo*0
        mx=mask[:,1:] & mask[:,:-1];my=mask[1:,:] & mask[:-1,:]
        dx=(rendered[:,1:]-rendered[:,:-1])-(target[:,1:]-target[:,:-1])
        dy=(rendered[1:,:]-rendered[:-1,:])-(target[1:,:]-target[:-1,:])
        edges=((dx.abs()*mx[...,None]).sum()+(dy.abs()*my[...,None]).sum())/(3*(mx.sum()+my.sum()).clamp_min(1))
        return photo,edges
    @torch.no_grad()
    def evaluate():
        vals=[tuple(x.item() for x in loss_view(v)) for v in val]
        return tuple(map(float,np.mean(vals,axis=0)))
    baseline,base_edge=evaluate();best=baseline;best_edge=base_edge;print(f'validation baseline masked L1 {baseline:.6f}, gradient L1 {base_edge:.6f}',flush=True)
    report={'baseline_masked_l1':baseline,'baseline_gradient_l1':base_edge,'best_masked_l1':baseline,'best_gradient_l1':base_edge,'best_step':0,'edge_weight':a.edge_weight,'heldout_panoramas':sorted(holdout),'target_max_side':a.max_side,'source_images':bool(source),'geometry_optimized':not a.color_only,'note':'All images were seen by feed-forward inference; holdout only evaluates training refinement. Gradient loss does not prove perceptual sharpness.'}
    rng=np.random.default_rng(19)
    for step in range(1,a.steps+1):
        view=train[int(rng.integers(len(train)))];photo,edge=loss_view(view);loss=photo+a.edge_weight*edge
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss; refusing output')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
        if step%a.eval_every==0 or step==a.steps:
            if not all(torch.isfinite(x).all().item() for x in params):raise RuntimeError('Non-finite splat parameters; refusing output')
            score,edge_score=evaluate();print(f'step {step} train objective {loss.item():.6f} validation masked L1 {score:.6f}, gradient L1 {edge_score:.6f}',flush=True)
            if score<best and (not a.edge_weight or edge_score<best_edge):
                best=score;best_edge=edge_score;report.update(best_masked_l1=score,best_gradient_l1=edge_score,best_step=step)
                save_ply(out/'scene.ply',raw,{'means':means.detach(),'scale':scales.detach(),'rot':quats.detach(),'opacity':opacity.detach(),'sh0':sh.detach()})
            (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if a.save_final:
        save_ply(out/'final.ply',raw,{'means':means.detach(),'scale':scales.detach(),'rot':quats.detach(),'opacity':opacity.detach(),'sh0':sh.detach()})
        report['final_saved']=True
        report['final_masked_l1']=score
        report['final_gradient_l1']=edge_score
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Saved final checkpoint for visual comparison; it is not automatically selected.',flush=True)
    if report['best_step']==0:print('No held-out improvement; original splat remains the selected result.',flush=True)
    else:print(f'Selected step {report["best_step"]}: validation {best:.6f}',flush=True)

if __name__=='__main__':main()
