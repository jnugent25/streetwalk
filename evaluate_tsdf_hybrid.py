"""Render the TSDF hybrid and its source scene at identical camera poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from gsplat import rasterization
from refine_splat import load_ply


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene','candidate','cache','out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--hybrid', help='Optional third candidate: existing TSDF-guided hybrid')
    a = p.parse_args()
    scene, cache, out = Path(a.scene), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cameras = json.loads((scene/'cameras.json').read_text())
    poses = {v['camera_id']: np.asarray(v['matrix']) for v in cameras['extrinsics']}
    intrinsics = {v['camera_id']: np.asarray(v['matrix']) for v in cameras['intrinsics']}
    report = {'note': 'Input-photo evaluation, not held out from model inference; lower error does not establish correct geometry.', 'results': {}}
    choices=[('original', scene/'gaussians.ply'), ('candidate', Path(a.candidate))]
    if a.hybrid:choices.append(('hybrid',Path(a.hybrid)))
    for label, path in choices:
        raw = load_ply(path)
        def tensor(*names):
            return torch.from_numpy(np.stack([raw[n] for n in names], axis=1)).to('cuda',dtype=torch.float32)
        xyz = tensor('x','y','z'); q = tensor('rot_0','rot_1','rot_2','rot_3')
        scale = tensor('scale_0','scale_1','scale_2'); sh = tensor('f_dc_0','f_dc_1','f_dc_2')
        opacity = torch.from_numpy(raw['opacity'].copy()).cuda(); del raw
        def render(pose,k,size):
            ks=k.copy();ks[:2]*=size/756
            rgb,alpha,_=rasterization(means=xyz,quats=F.normalize(q,dim=-1),scales=scale.exp(),opacities=opacity.sigmoid(),colors=(.5+.28209479177387814*sh).clamp(0,1),viewmats=torch.linalg.inv(torch.tensor(pose,device='cuda',dtype=torch.float32))[None],Ks=torch.tensor(ks,device='cuda',dtype=torch.float32)[None],width=size,height=size)
            return rgb[0].clamp(0,1),alpha[0,:,:,0]
        scores=[]
        with torch.inference_mode():
            for group in range(4):
                for heading in (0,3,6,9):
                    stem=f'pano_{group*36+heading:04d}'
                    image=np.asarray(Image.open(scene/'rgb'/(stem+'.png')).convert('RGB').resize((512,512),Image.Resampling.LANCZOS))
                    valid=np.asarray(Image.open(cache/'valid'/(stem+'.png')).convert('L').resize((512,512),Image.Resampling.NEAREST))>127
                    sky=np.asarray(Image.open(cache/'sky'/(stem+'.png')).convert('L').resize((512,512),Image.Resampling.NEAREST))>127
                    mask=torch.from_numpy(valid & ~sky).cuda()
                    if not mask.any():continue
                    rgb,alpha=render(poses[stem],intrinsics[stem],512)
                    target=torch.tensor(image,device='cuda',dtype=torch.float32)/255
                    scores.append({'id':stem,'l1':float(((rgb-target).abs()*mask[...,None]).sum()/(3*mask.sum())),'coverage':float(((alpha>.9)&mask).sum()/mask.sum())})
            for name,i,j in [('lamp',39,75),('street',0,36)]:
                stem=f'pano_{i:04d}';other=f'pano_{j:04d}';pose=poses[stem].copy();pose[:3,3]=(pose[:3,3]+poses[other][:3,3])/2
                rgb,_=render(pose,intrinsics[stem],768)
                Image.fromarray((rgb.cpu().numpy()*255).astype(np.uint8)).save(out/(label+'_'+name+'.png'))
        report['results'][label]={'mean_l1':float(np.mean([x['l1'] for x in scores])),'mean_coverage':float(np.mean([x['coverage'] for x in scores])),'views':scores}
        print(label, json.dumps(report['results'][label]),flush=True)
        del xyz,q,scale,sh,opacity; torch.cuda.empty_cache()
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
