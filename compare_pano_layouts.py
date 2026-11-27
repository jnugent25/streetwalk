"""Render two four-panorama reconstructions against the same 16 wide views."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from refine_splat import load_ply


def main():
    p=argparse.ArgumentParser();p.add_argument('--old',required=True);p.add_argument('--new',required=True);p.add_argument('--source',required=True);p.add_argument('--masks',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    old,new,src=Path(a.old),Path(a.new),Path(a.source)
    def readposes(path):return {e['camera_id']:np.array(e['matrix']) for e in json.loads(path.read_text())['extrinsics']}
    cameras={'wide':readposes(old/'cameras.json'),'narrow':readposes(new/'cameras.json')};intr={e['camera_id']:np.array(e['matrix']) for e in json.loads((src/'prior_camera.json').read_text())['intrinsics']}
    views=[]
    for g in range(4):
      for h in (0,2,4,6):
        i=g*8+h;stem=f'pano_{i:04d}';im=Image.open(src/'images'/f'{stem}.png').convert('RGB');mask=Image.open(Path(a.masks)/f'{stem}.png').convert('L');oldsize=im.size;size=tuple(round(v*768/max(oldsize)) for v in oldsize)
        if mask.size!=oldsize:raise ValueError(f'Bad mask dimensions: {stem}')
        im=im.resize(size,Image.Resampling.LANCZOS);mask=mask.resize(size,Image.Resampling.NEAREST);k=intr[stem].copy();k[0]*=size[0]/oldsize[0];k[1]*=size[1]/oldsize[1]
        target=torch.from_numpy(np.array(im)).to('cuda',dtype=torch.float32)/255;valid=torch.from_numpy(np.array(mask)>127).to('cuda');kk=torch.tensor(k,device='cuda',dtype=torch.float32)[None];views.append((g,h,target,valid,kk))
    result={}
    for label,scene in [('wide',old),('narrow',new)]:
        raw=load_ply(scene/'gaussians.ply')
        def x(*names):return torch.from_numpy(np.stack([raw[n] for n in names],1)).to('cuda',dtype=torch.float32)
        xyz=x('x','y','z');q=x('rot_0','rot_1','rot_2','rot_3');sc=x('scale_0','scale_1','scale_2');op=torch.from_numpy(raw['opacity'].copy()).to('cuda');sh=x('f_dc_0','f_dc_1','f_dc_2');del raw
        per=[]
        with torch.inference_mode():
          for group,heading,target,mask,k in views:
            index=group*(8 if label=='wide' else 24)+heading;stem=f'pano_{index:04d}';w2c=torch.linalg.inv(torch.tensor(cameras[label][stem],device='cuda',dtype=torch.float32))[None];height,width=target.shape[:2]
            render,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=sc.exp(),opacities=op.sigmoid(),colors=torch.clamp(.5+.28209479177387814*sh,0,1),viewmats=w2c,Ks=k,width=width,height=height)
            err=(torch.abs(render[0]-target)*mask[...,None]).sum()/(mask.sum()*3);cover=((alpha[0,...,0]>.9)&mask).sum()/mask.sum()
            per.append({'panorama':group,'heading':heading,'masked_l1':float(err),'strong_alpha_coverage':float(cover)})
        result[label]={'mean_masked_l1':float(np.mean([x['masked_l1'] for x in per])),'mean_strong_alpha_coverage':float(np.mean([x['strong_alpha_coverage'] for x in per])),'per_view':per};print(label,{k:v for k,v in result[label].items() if k!='per_view'},flush=True)
        del xyz,q,sc,op,sh;torch.cuda.empty_cache()
    result['note']='16 source views from four panoramas; sky and nadir masked, not independent held-out views. The new run uses different masks and a slightly different SfM solution as well as a different crop layout.'
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
