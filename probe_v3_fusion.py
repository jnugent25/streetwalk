"""Instrument pinned v3 to compare per-panorama and central-wedge splats.

Runs the same model and cameras as the original, retaining source provenance
before its built-in voxel merge. No learned parameters are modified.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np

ROOT='/opt/InfiniSplat/InfiniSplat_v3'
sys.path.insert(0,ROOT)
import torch
import inference
from src.models.models.rasterization import GaussianSplatRenderer
from src.utils.scene_io import export_gaussians


def depth_comparison(a,b,ka,kb,pa,pb,valid_a,valid_b,metric_scale,stride=5):
    """Project sampled source depths to target. No visibility truth is assumed."""
    h,w=a.shape;y,x=np.mgrid[0:h:stride,0:w:stride];x=x.ravel();y=y.ravel()
    z=a[y,x];good=valid_a[y,x]&np.isfinite(z)&(z>0)
    rays=np.stack(((x-ka[0,2])/ka[0,0],(y-ka[1,2])/ka[1,1],np.ones_like(x)),axis=-1)
    local=rays*z[:,None];world=local@pa[:3,:3].T+pa[:3,3];target=(world-pb[:3,3])@pb[:3,:3]
    tz=target[:,2];u=kb[0,0]*target[:,0]/np.maximum(tz,1e-8)+kb[0,2];v=kb[1,1]*target[:,1]/np.maximum(tz,1e-8)+kb[1,2]
    good &= (tz>0)&np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
    ix=np.rint(np.nan_to_num(u)).astype(int).clip(0,w-1);iy=np.rint(np.nan_to_num(v)).astype(int).clip(0,h-1)
    observed=b[iy,ix];good &= valid_b[iy,ix]&np.isfinite(observed)&(observed>0)
    dif=(tz[good]-observed[good])*metric_scale
    if not len(dif):return {'count':0}
    return {'count':int(len(dif)),'signed_median_m':float(np.median(dif)), 'absolute_median_m':float(np.median(np.abs(dif))), 'absolute_p90_m':float(np.percentile(np.abs(dif),90)), 'fraction_within_10cm':float(np.mean(np.abs(dif)<.1))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);p.add_argument('--valid-masks',required=True);p.add_argument('--metric-scale',type=float,required=True);a=p.parse_args()
    from PIL import Image
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    masks=sorted(Path(a.valid_masks).glob('*.png'))
    if len(masks)!=64:raise ValueError('Expected 64 masks aligned with input views')
    masks_np=np.stack([np.asarray(Image.open(path).convert('L'))>127 for path in masks])
    original_normalize=GaussianSplatRenderer.normalize_gaussian_spacing
    original_merge=GaussianSplatRenderer.merge_voxels
    def save_normalization(self,depth,poses,intrinsics,predicted_poses,valid_mask=None):
        depth,poses=original_normalize(self,depth,poses,intrinsics,predicted_poses,valid_mask)
        self.probe_depth=depth;self.probe_poses=poses;self.probe_intr=intrinsics
        return depth,poses
    def monitored_merge(self,splats,keep):
        depth=self.probe_depth;poses=self.probe_poses;intr=self.probe_intr
        batch,count,h,w=depth.shape
        if batch!=1 or count!=64 or keep.shape!=(1,count*h*w) or masks_np.shape!=(count,h,w):raise ValueError('Unexpected source-view or mask shape')
        valid=keep.reshape(count,h,w)
        mask=torch.from_numpy(masks_np).to(device=keep.device)
        xs=torch.arange(w,device=keep.device,dtype=intr.dtype)[None,:]
        angle=torch.atan((xs-intr[0,:,0,2,None])/intr[0,:,0,0,None])
        wedge=(angle.abs()<np.pi/8)[:,None,:]
        selections={'wedge':valid&wedge,'wedge-valid':valid&wedge&mask}
        for name,sel in selections.items():
            merged=original_merge(self,splats,sel.reshape(1,-1));folder=out/name;folder.mkdir()
            export_gaussians({'splats':merged},folder,.05,None)
            print(f'[Fusion] {name}: {int(sel.sum())} source pixels',flush=True)
            del merged
        source_dir=out/'panorama-splats';source_dir.mkdir()
        for group in range(8):
            sel=torch.zeros_like(valid);sel[group*8:(group+1)*8]=valid[group*8:(group+1)*8]
            merged=original_merge(self,splats,sel.reshape(1,-1));folder=source_dir/f'pano{group:02d}';folder.mkdir()
            export_gaussians({'splats':merged},folder,.05,None)
            del merged,sel
        dn=depth[0].detach().float().cpu().numpy();pn=poses[0].detach().float().cpu().numpy();kn=intr[0].detach().float().cpu().numpy();vn=(valid&mask).cpu().numpy()
        pairs=[]
        for g in range(8):
            for heading in range(8):
                i=g*8+heading
                for typ,j in [('same_panorama_adjacent_crop',g*8+(heading+1)%8),('adjacent_panorama_same_crop',(g+1)*8+heading)]:
                    if j>=64:continue
                    pairs.append({'type':typ,'views':[i,j],**depth_comparison(dn[i],dn[j],kn[i],kn[j],pn[i],pn[j],vn[i],vn[j],a.metric_scale)})
        report={'note':'Model-predicted depth comparisons; occlusions, moving objects and calibration errors contribute. Not ground truth or a measured percentage of panorama overlap.', 'metres_per_normalized_unit':a.metric_scale,'pairs':pairs,'source_counts_per_panorama':[int(valid[g*8:(g+1)*8].sum()) for g in range(8)],'wedge_source_count':int(selections['wedge'].sum()),'wedge_valid_source_count':int(selections['wedge-valid'].sum())}
        (out/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
        print('[Fusion] Source-separated splats and depth report saved',flush=True)
        return original_merge(self,splats,keep)
    GaussianSplatRenderer.normalize_gaussian_spacing=save_normalization
    GaussianSplatRenderer.merge_voxels=monitored_merge
    weights=Path(a.weights)
    inference.main(['--input_path',a.scene,'--output_path',str(out/'reproduced'),'--mode','pose','--resolution','756','434','--sky_seg','--sky_onnx_path',str(weights/'skyseg.onnx'),'--ckpt_path',str(weights/'SplatAnything.ckpt'),'--geometry_ckpt_path',str(weights/'worldmirror2.safetensors'),'--no_depth_rgb'])

if __name__=='__main__':main()
