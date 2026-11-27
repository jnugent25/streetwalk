"""Compare same-panorama crop depths and suppress only conflicting outer estimates.

Experimental inference-only selection. Geometry is compared in the existing
normalized scene frame; no object movement or occlusion decisions are inferred
between panoramas. The original baseline remains available separately.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT='/opt/InfiniSplat/InfiniSplat_v3';sys.path.insert(0,ROOT)
import inference
from src.models.models.rasterization import GaussianSplatRenderer
from src.utils.scene_io import export_gaussians


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);p.add_argument('--valid-masks',required=True);p.add_argument('--metric-scale',type=float,required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    masks=sorted(Path(a.valid_masks).glob('*.png'))
    if len(masks)!=64:raise ValueError('Expected 64 aligned masks')
    masks_np=np.stack([np.asarray(Image.open(path).convert('L'))>127 for path in masks])
    original_normalize=GaussianSplatRenderer.normalize_gaussian_spacing;original_merge=GaussianSplatRenderer.merge_voxels
    def save_normalization(self,depth,poses,intrinsics,predicted_poses,valid_mask=None):
        depth,poses=original_normalize(self,depth,poses,intrinsics,predicted_poses,valid_mask)
        self.probe_depth=depth;self.probe_poses=poses;self.probe_intr=intrinsics
        return depth,poses
    def selective_merge(self,splats,keep):
        depth=self.probe_depth[0];poses=self.probe_poses[0];intr=self.probe_intr[0]
        count,h,w=depth.shape
        if count!=64 or keep.shape!=(1,count*h*w) or masks_np.shape!=(count,h,w):raise ValueError('Unexpected input dimensions')
        valid=keep.reshape(count,h,w);mask=torch.from_numpy(masks_np).to(keep.device);compare_valid=valid&mask
        yy,xx=torch.meshgrid(torch.arange(h,device=keep.device,dtype=depth.dtype),torch.arange(w,device=keep.device,dtype=depth.dtype),indexing='ij')
        reject=torch.zeros_like(valid);stats=[]
        for i in range(count):
            k=intr[i];xxn=(xx-k[0,2])/k[0,0];yyn=(yy-k[1,2])/k[1,1]
            rays=torch.stack((xxn,yyn,torch.ones_like(xxn)),dim=-1);source_angle=torch.atan(xxn).abs();source_depth=depth[i]
            for j in ((i//8)*8+(i+1)%8,(i//8)*8+(i-1)%8):
                transformed=rays@poses[i,:3,:3].T@poses[j,:3,:3];t_z=transformed[...,2];kj=intr[j]
                u=kj[0,0]*transformed[...,0]/t_z.clamp_min(1e-8)+kj[0,2];v=kj[1,1]*transformed[...,1]/t_z.clamp_min(1e-8)+kj[1,2]
                good=compare_valid[i]&(source_depth>0)&torch.isfinite(source_depth)&torch.isfinite(u)&torch.isfinite(v)&(t_z>0)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
                ix=torch.nan_to_num(u).round().long().clamp(0,w-1);iy=torch.nan_to_num(v).round().long().clamp(0,h-1)
                other=depth[j,iy,ix];good &= compare_valid[j,iy,ix]&torch.isfinite(other)&(other>0)
                predicted=source_depth*t_z;disagreement=(predicted-other).abs()
                target_angle=torch.atan2(transformed[...,0],t_z).abs()
                # At the same center and same ray, prefer the more central crop
                # only if the predicted depths differ meaningfully. Relative and
                # absolute thresholds avoid removing tiny far-range disagreements.
                conflict=(disagreement*a.metric_scale>.20)&(disagreement>0.015*other)&(target_angle+np.deg2rad(2)<source_angle)
                reject[i] |= good&conflict
            stats.append({'view':i,'available':int(valid[i].sum()),'rejected':int(reject[i].sum())})
        selected=valid&~reject
        candidate=original_merge(self,splats,selected.reshape(1,-1));folder=out/'selective';folder.mkdir()
        export_gaussians({'splats':candidate},folder,.05,None)
        report={'description':'Within each panorama, retain central crop estimates when other overlapping crop depths disagree by >20 cm and >1.5%; estimates without a valid comparison are retained. No cross-panorama suppression.', 'total_source_pixels':int(valid.sum()),'rejected_source_pixels':int(reject.sum()),'per_view':stats,'metres_per_normalized_unit':a.metric_scale,'warning':'Model-dependent depth agreement, not ground truth. Not validated for image quality or occlusion.'}
        (out/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
        print(f'[Selective] rejected {int(reject.sum())} / {int(valid.sum())} source pixels',flush=True)
        del candidate
        return original_merge(self,splats,keep)
    GaussianSplatRenderer.normalize_gaussian_spacing=save_normalization;GaussianSplatRenderer.merge_voxels=selective_merge
    w=Path(a.weights)
    inference.main(['--input_path',a.scene,'--output_path',str(out/'baseline'),'--mode','pose','--resolution','756','434','--sky_seg','--sky_onnx_path',str(w/'skyseg.onnx'),'--ckpt_path',str(w/'SplatAnything.ckpt'),'--geometry_ckpt_path',str(w/'worldmirror2.safetensors'),'--no_depth_rgb'])
if __name__=='__main__':main()
