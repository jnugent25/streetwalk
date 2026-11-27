"""Targeted proof-of-concept: reconcile the duplicated lamp within one pano.

The correction is explicitly limited to its crop-51 image region. It is not a
production object detector or a general geometry fix.
"""
import argparse,sys
from pathlib import Path
import torch
ROOT='/opt/InfiniSplat/InfiniSplat_v3';sys.path.insert(0,ROOT)
from src.models.models.rasterization import GaussianSplatRenderer
import run_pano24_v3
p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);a=p.parse_args()
original=GaussianSplatRenderer.normalize_gaussian_spacing
def correct(self,depth,poses,intrinsics,predicted_poses,valid_mask=None):
    norm,poses=original(self,depth,poses,intrinsics,predicted_poses,valid_mask)
    if norm.shape[:2]!=(1,96):raise ValueError('Expected four panorama reconstruction')
    src=norm[0];_,h,w=src.shape;i,j=51,50;k=intrinsics[0,i];kj=intrinsics[0,j];cam=poses[0]
    yy,xx=torch.meshgrid(torch.arange(h,device=src.device,dtype=src.dtype),torch.arange(w,device=src.device,dtype=src.dtype),indexing='ij')
    xn=(xx-k[0,2])/k[0,0];yn=(yy-k[1,2])/k[1,1];rays=torch.stack((xn,yn,torch.ones_like(xn)),dim=-1)
    trans=rays@cam[i,:3,:3].T@cam[j,:3,:3];tz=trans[...,2];u=kj[0,0]*trans[...,0]/tz.clamp_min(1e-8)+kj[0,2];v=kj[1,1]*trans[...,1]/tz.clamp_min(1e-8)+kj[1,2]
    ix=torch.nan_to_num(u).round().long().clamp(0,w-1);iy=torch.nan_to_num(v).round().long().clamp(0,h-1);other=src[j,iy,ix]/tz.clamp_min(1e-8)
    angle_i=torch.atan(xn).abs();angle_j=torch.atan2(trans[...,0],tz).abs()
    # Region selected in the original 1022 px image around the lamp; outside
    # it, predictions remain untouched. Require valid finite overlapping rays.
    region=(xx<75*w/756)&(yy>120*h/756)&(yy<555*h/756)
    good=region&(tz>0)&torch.isfinite(other)&(other>0)&torch.isfinite(src[i])&(src[i]>0)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)&(angle_j+0.03<angle_i)
    if valid_mask is not None:good &= valid_mask[0,i]&valid_mask[0,j,iy,ix]
    good &= (other-src[i]).abs() > (.10/10.4656779146)
    corrected=norm.clone();corrected[0,i]=torch.where(good,other,src[i]);print(f'[Lamp consensus] corrected {int(good.sum())} crop-51 depth samples',flush=True)
    return corrected,poses
GaussianSplatRenderer.normalize_gaussian_spacing=correct
sys.argv=['run_pano24_v3.py','--scene',a.scene,'--cache',a.cache,'--out',a.out,'--weights',a.weights]
run_pano24_v3.main()
