"""Make viewer metadata from metric input cameras and normalized splat cameras."""
import argparse,json
from pathlib import Path
import numpy as np

def make_metadata(scene,prior,stride):
    def read(path):return {v['camera_id']:np.asarray(v['matrix'],dtype=float) for v in json.loads(Path(path).read_text())['extrinsics']}
    poses=read(scene);metric=read(prior);ids=sorted(poses)[::stride]
    if len(ids)<2 or not set(ids)<=set(metric):raise ValueError('Need at least two cameras with matching IDs')
    a=np.stack([poses[i][:3,3] for i in ids]);b=np.stack([metric[i][:3,3] for i in ids]);dist_a=np.linalg.norm(a[1:]-a[:-1],axis=1);dist_b=np.linalg.norm(b[1:]-b[:-1],axis=1)
    if np.any(dist_a<1e-8) or np.any(dist_b<1e-8):raise ValueError('Camera positions must be distinct')
    ratios=dist_b/dist_a;scale=float(np.median(ratios)); transform=np.array([1.,-1.,-1.]);cams=[]
    for i in ids:
        m=poses[i];cams.append({'position':(m[:3,3]*transform*scale).tolist(),'forward':(m[:3,2]*transform).tolist()})
    return {'scale':scale,'cameras':cams,'scale_ratio_min':float(ratios.min()),'scale_ratio_max':float(ratios.max())}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cameras',required=True);p.add_argument('--prior',required=True);p.add_argument('--out',required=True);p.add_argument('--stride',type=int,default=24);a=p.parse_args()
    if a.stride<1:raise ValueError('stride must be positive')
    Path(a.out).write_text(json.dumps(make_metadata(a.cameras,a.prior,a.stride),indent=2)+'\n')
