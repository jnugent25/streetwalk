"""Conservatively move conflicting same-panorama depths toward a central crop.

Uses the original fixed camera rig and sky masks, preserving all splats.
Experimental inference-only proposal, evaluated against source photos later.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT='/opt/InfiniSplat/InfiniSplat_v3';sys.path.insert(0,ROOT)
import inference
from src.models.models.rasterization import GaussianSplatRenderer


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);p.add_argument('--valid-masks',required=True);p.add_argument('--metric-scale',type=float,required=True);p.add_argument('--strength',type=float,default=.5);a=p.parse_args()
    if not 0<a.strength<=1:raise ValueError('Strength must be in (0, 1]')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);masks=sorted(Path(a.valid_masks).glob('*.png'))
    if len(masks)!=64:raise ValueError('Expected 64 aligned masks')
    masks_np=np.stack([np.asarray(Image.open(path).convert('L'))>127 for path in masks]);original=GaussianSplatRenderer.normalize_gaussian_spacing
    def normalized_consensus(self,depth,poses,intrinsics,predicted_poses,valid_mask=None):
        norm,poses=original(self,depth,poses,intrinsics,predicted_poses,valid_mask)
        if norm.shape[0]!=1:raise ValueError('Expected one scene')
        src=norm[0];count,h,w=src.shape;intr=intrinsics[0];cam=poses[0]
        if count!=64 or masks_np.shape!=(count,h,w):raise ValueError('Unexpected input dimensions')
        valid=torch.from_numpy(masks_np).to(src.device)&torch.isfinite(src)&(src>0)
        if valid_mask is not None:valid &= valid_mask[0]
        yy,xx=torch.meshgrid(torch.arange(h,device=src.device,dtype=src.dtype),torch.arange(w,device=src.device,dtype=src.dtype),indexing='ij');out_depth=src.clone();stats=[]
        for i in range(count):
            k=intr[i];xn=(xx-k[0,2])/k[0,0];yn=(yy-k[1,2])/k[1,1];rays=torch.stack((xn,yn,torch.ones_like(xn)),dim=-1)
            source_angle=torch.atan(xn).abs();best_angle=source_angle.clone();best=src[i].clone();changed=torch.zeros((h,w),device=src.device,dtype=torch.bool)
            for j in ((i//8)*8+(i+1)%8,(i//8)*8+(i-1)%8):
                trans=rays@cam[i,:3,:3].T@cam[j,:3,:3];tz=trans[...,2];kj=intr[j];u=kj[0,0]*trans[...,0]/tz.clamp_min(1e-8)+kj[0,2];v=kj[1,1]*trans[...,1]/tz.clamp_min(1e-8)+kj[1,2]
                good=valid[i]&(tz>0)&torch.isfinite(u)&torch.isfinite(v)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
                ix=torch.nan_to_num(u).round().long().clamp(0,w-1);iy=torch.nan_to_num(v).round().long().clamp(0,h-1);other=src[j,iy,ix];good &= valid[j,iy,ix]
                depth_other_ray=other/tz.clamp_min(1e-8);difference=(depth_other_ray-src[i]).abs();angle=torch.atan2(trans[...,0],tz).abs()
                choose=good&(difference*a.metric_scale>.20)&(difference>0.015*src[i])&(angle+np.deg2rad(2)<best_angle)
                best=torch.where(choose,depth_other_ray,best);best_angle=torch.where(choose,angle,best_angle);changed |= choose
            out_depth[i]=torch.where(changed,torch.lerp(src[i],best,a.strength),src[i])
            stats.append({'view':i,'changed':int(changed.sum()),'valid':int(valid[i].sum())})
        report={'description':'Preserve splat contributions; blend conflicting depth toward a more central same-panorama crop. Thresholds: >20 cm and >1.5% depth difference.','strength':a.strength,'metres_per_normalized_unit':a.metric_scale,'per_view':stats,'total_changed':sum(x['changed'] for x in stats),'total_valid':sum(x['valid'] for x in stats),'warning':'Predicted depth is not ground truth; this changes geometry and may introduce seams or shape distortions.'}
        (out/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n');print(f"[Consensus] corrected {report['total_changed']} / {report['total_valid']} valid pixels",flush=True)
        return out_depth.unsqueeze(0),poses
    GaussianSplatRenderer.normalize_gaussian_spacing=normalized_consensus
    w=Path(a.weights)
    inference.main(['--input_path',a.scene,'--output_path',str(out),'--mode','pose','--resolution','756','434','--sky_seg','--sky_onnx_path',str(w/'skyseg.onnx'),'--ckpt_path',str(w/'SplatAnything.ckpt'),'--geometry_ckpt_path',str(w/'worldmirror2.safetensors'),'--no_depth_rgb'])
if __name__=='__main__':main()
