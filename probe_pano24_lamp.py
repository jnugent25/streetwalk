"""Export each panorama's contributions before v3 merges the 3DGS scene."""
import argparse,sys
from pathlib import Path
import torch
ROOT='/opt/InfiniSplat/InfiniSplat_v3';sys.path.insert(0,ROOT)
from src.models.models.rasterization import GaussianSplatRenderer
from src.utils.scene_io import export_gaussians
import run_pano24_v3
p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
original=GaussianSplatRenderer.merge_voxels
count=len(list((Path(a.scene)/'images').glob('*.png')))
if count!=96:raise ValueError('Expected four panoramas of 24 views')
def probe(self,splats,keep):
    if keep.shape[0]!=1 or keep.shape[1]%count:raise ValueError('Unexpected source count')
    n=keep.shape[1]//count;valid=keep.reshape(count,n)
    for group in range(4):
        sel=torch.zeros_like(valid);sel[group*24:(group+1)*24]=valid[group*24:(group+1)*24]
        merged=original(self,splats,sel.reshape(1,-1));folder=out/f'pano{group:02d}';folder.mkdir()
        export_gaussians({'splats':merged},folder,.05,None);del merged
        print(f'[Provenance] exported panorama {group}',flush=True)
    return original(self,splats,keep)
GaussianSplatRenderer.merge_voxels=probe
sys.argv=['run_pano24_v3.py','--scene',a.scene,'--cache',a.cache,'--out',str(out/'baseline'),'--weights',a.weights]
run_pano24_v3.main()
