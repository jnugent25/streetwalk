"""Copy calibrated level crops and masks into a COLMAP fixed-rig input."""
import argparse,json,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();src=Path(a.source);out=Path(a.out);layout=json.loads((src/'layout.json').read_text());priors=json.loads((src/'prior_camera.json').read_text());meta=layout['views_meta'];yaw=layout['yaw_count'];panos=layout['panoramas']
    if out.exists() and any(out.iterdir()):raise ValueError('Output must be empty')
    (out/'images').mkdir(parents=True,exist_ok=True);(out/'masks').mkdir()
    cam={'num_cameras':panos*yaw,'intrinsics':[],'extrinsics':[]}
    ix={name:{r['camera_id']:r['matrix'] for r in priors[name]} for name in ['intrinsics','extrinsics']}
    for g in range(panos):
        group=[r for r in meta if r['pano_id']==meta[g*layout['views_per_panorama']]['pano_id'] and r['pitch']==0]
        if len(group)!=yaw:raise ValueError('Unexpected horizon count')
        for h,row in enumerate(group):
            old=row['id'];new=f'pano_{g*yaw+h:04d}'
            for folder,target in [('images','images'),('valid_masks','masks')]:shutil.copy2(src/folder/(old+'.png'),out/target/(new+'.png'))
            for name in ('intrinsics','extrinsics'):cam[name].append({'camera_id':g*yaw+h,'matrix':ix[name][old]})
    (out/'camera_params.json').write_text(json.dumps(cam,indent=2)+'\n');print(f'Prepared {panos*yaw} horizon views')
if __name__=='__main__':main()
