"""Run v3 with precomputed sky and source-validity masks at model resolution."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT='/opt/InfiniSplat/InfiniSplat_v3';sys.path.insert(0,ROOT)
import inference
import src.utils.scene_io as scene_io
from src.utils.sky_segmentation import SkySegmenter


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--weights',required=True);a=p.parse_args()
    scene=Path(a.scene);cache=Path(a.cache);paths=sorted((scene/'images').glob('*.png'))
    layout=json.loads((scene/'layout.json').read_text());count=layout['panoramas']
    if count<2 or len(paths)!=layout['views'] or len(paths)%count:raise ValueError('Expected complete panorama groups matching layout')
    for path in paths:
        for kind in ('sky','valid'):
            if not (cache/kind/path.name).is_file():raise FileNotFoundError(cache/kind/path.name)
    state={'index':0}
    def cached_sky(self,rgb):
        i=state['index'];state['index']+=1
        if i>=len(paths):raise RuntimeError('Sky cache consumed out of order')
        sky=np.asarray(Image.open(cache/'sky'/paths[i].name).convert('L'))>127
        if sky.shape!=rgb.shape[:2]:raise ValueError('Sky cache resolution mismatch')
        return sky
    SkySegmenter.sky_mask=cached_sky
    original=scene_io.build_views
    def build_with_validity(*args,**kwargs):
        views,name,img_paths=original(*args,**kwargs)
        if [Path(p).name for p in img_paths]!=[p.name for p in paths] or state['index']!=len(paths):raise ValueError('Image or sky mask ordering mismatch')
        valid=np.stack([np.asarray(Image.open(cache/'valid'/Path(p).name).convert('L'))>127 for p in img_paths]);mask=torch.from_numpy(valid).to(views['img'].device)
        if 'depthmap' not in views:raise RuntimeError('Sky mode did not create a mask')
        sky=np.stack([np.asarray(Image.open(cache/'sky'/Path(p).name).convert('L'))>127 for p in img_paths]);sky=torch.from_numpy(sky).to(views['img'].device)
        # A high sky fraction is expected for the upward panorama ring. The
        # upstream 95% false-positive guard clears those masks, so restore the
        # cached raw sky mask after build_views and apply nadir separately.
        views['depthmap']=views['depthmap'].masked_fill((~mask|sky)[None],-1.)
        print(f'[Validity] masked {int((~mask).sum())} invalid source pixels (including nadir/dynamic masks) and {int(sky.sum())} sky pixels',flush=True)
        return views,name,img_paths
    scene_io.build_views=build_with_validity
    w=Path(a.weights)
    inference.main(['--input_path',str(scene),'--output_path',a.out,'--mode','pose','--resolution','756','756','--sky_seg','--sky_onnx_path',str(w/'skyseg.onnx'),'--ckpt_path',str(w/'SplatAnything.ckpt'),'--geometry_ckpt_path',str(w/'worldmirror2.safetensors')])

if __name__=='__main__':main()
