"""Compare splats against the same masked source views, without optimization."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--source',required=True);p.add_argument('--masks',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    scene=Path(a.scene);source=Path(a.source);cams=json.loads((scene/'cameras.json').read_text());orig=json.loads((source/'prior_camera.json').read_text());extr={x['camera_id']:x['matrix'] for x in cams['extrinsics']};intr={x['camera_id']:x['matrix'] for x in orig['intrinsics']}
    views=[]
    for index in [g*8+h for g in range(8) for h in (0,2)]:
        stem=f'pano_{index:04d}';path=source/'images'/f'{stem}.png';im=Image.open(path).convert('RGB');mask=Image.open(Path(a.masks)/f'{stem}.png').convert('L');old=im.size;size=tuple(round(v*768/max(old)) for v in old);im=im.resize(size,Image.Resampling.LANCZOS);mask=mask.resize(size,Image.Resampling.NEAREST)
        k=np.array(intr[stem]);k[0]*=size[0]/old[0];k[1]*=size[1]/old[1]
        views.append((stem,torch.from_numpy(np.array(im)).to('cuda',dtype=torch.float32)/255,torch.from_numpy(np.array(mask)>127).to('cuda'),torch.tensor(k,device='cuda',dtype=torch.float32)[None],torch.linalg.inv(torch.tensor(extr[stem],device='cuda',dtype=torch.float32))[None]))
    results={}
    for name,path in [('original',scene/'gaussians.ply'),('selective',Path(a.candidate))]:
        raw=load_ply(path)
        def x(*names):return torch.from_numpy(np.stack([raw[n] for n in names],1)).to('cuda',dtype=torch.float32)
        xyz=x('x','y','z');q=x('rot_0','rot_1','rot_2','rot_3');s=x('scale_0','scale_1','scale_2');op=torch.from_numpy(raw['opacity'].copy()).to('cuda');sh=x('f_dc_0','f_dc_1','f_dc_2');del raw
        per=[]
        with torch.inference_mode():
            for stem,target,mask,k,w2c in views:
                h,w=target.shape[:2];rendered,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=s.exp(),opacities=op.sigmoid(),colors=torch.clamp(.5+.28209479177387814*sh,0,1),viewmats=w2c,Ks=k,width=w,height=h)
                error=(torch.abs(rendered[0]-target)*mask[...,None]).sum()/(mask.sum()*3)
                coverage=((alpha[0,...,0]>.9)&mask).sum()/mask.sum()
                per.append({'view':stem,'masked_l1':float(error),'alpha_coverage_over_0_9':float(coverage)})
        results[name]={'mean_masked_l1':float(np.mean([v['masked_l1'] for v in per])),'mean_alpha_coverage_over_0_9':float(np.mean([v['alpha_coverage_over_0_9'] for v in per])),'per_view':per}
        print(name,json.dumps({k:v for k,v in results[name].items() if k!='per_view'}),flush=True)
        del xyz,q,s,op,sh;torch.cuda.empty_cache()
    results['note']='Image metrics on selected source views, including views previously used by v3; masked sky and nadir. Not independent ground truth, nor a complete measure of visual quality.'
    Path(a.out).write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
