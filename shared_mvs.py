"""Dense stereo with strictly cross-panorama source selection for fixed rigs."""
import argparse,collections,json,re
from pathlib import Path
import pycolmap as pc


def cross_panorama_sources(model, names, max_sources=6, min_sources=2):
    names=set(names); by_id={i:im.name for i,im in model.images.items() if im.has_pose}; scores=collections.Counter()
    def frame(name):
        m=re.search(r'/frame(\d+)\.png$',name)
        if not m:raise ValueError(f'Unexpected rig image name: {name}')
        return int(m.group(1))
    for point in model.points3D.values():
        obs={by_id[e.image_id] for e in point.track.elements if e.image_id in by_id and by_id[e.image_id] in names}
        for a in obs:
            for b in obs:
                if a<b and frame(a)!=frame(b):scores[(a,b)]+=1
    selected={}
    for a in sorted(names):
        candidates=[(n,b if aa==a else aa) for (aa,b),n in scores.items() if aa==a or b==a]
        candidates.sort(key=lambda x:(-x[0],x[1])); chosen=[];seen=set()
        for count,b in candidates:
            if count<2 or frame(b) in seen:continue
            seen.add(frame(b));chosen.append((b,count))
            if len(chosen)>=max_sources:break
        if len(chosen)>=min_sources:selected[a]=chosen
    # Each source must itself be processed for COLMAP geometric consistency.
    while True:
        eligible=set(selected);new={a:[(b,n) for b,n in bs if b in eligible] for a,bs in selected.items()}
        new={a:bs for a,bs in new.items() if len({frame(b) for b,_ in bs})>=min_sources}
        if set(new)==set(selected):return new
        selected=new


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--headings',default='03,04');p.add_argument('--max-size',type=int,default=1328);p.add_argument('--min-sources',type=int,default=2);p.add_argument('--mask-path');a=p.parse_args()
    src=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory is not empty')
    model=pc.Reconstruction(src/'sparse');heads=set(a.headings.split(','));names=sorted(im.name for im in model.images.values() if im.has_pose and im.name.split('/')[0][3:] in heads)
    if a.min_sources not in (1,2):raise ValueError('min-sources must be 1 or 2')
    sources=cross_panorama_sources(model,names,min_sources=a.min_sources)
    if len(sources)<4:raise ValueError('Insufficient mutually supported images')
    und=pc.UndistortCameraOptions();und.max_image_size=a.max_size
    pc.undistort_images(out,src/'sparse',src/'images',image_names=sorted(sources),undistort_options=und,num_threads=8)
    path=out/'stereo'/'patch-match.cfg';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(name+'\n'+','.join(b for b,_ in pairs)+'\n' for name,pairs in sorted(sources.items())))
    (out/'source-selection.json').write_text(json.dumps({'sources':sources,'note':'Sources share sparse tracks and are from different panoramas. Shared tracks do not guarantee every pixel sees the same surface.'},indent=2))
    print('Configured reference images:',len(sources),'source views:',sum(map(len,sources.values())),flush=True)
    opts=pc.PatchMatchOptions();opts.max_image_size=a.max_size;opts.gpu_index='0';opts.geom_consistency=True;opts.num_threads=8;opts.filter_min_num_consistent=a.min_sources
    print('Running PatchMatch',flush=True);pc.patch_match_stereo(out,options=opts)
    f=pc.StereoFusionOptions();f.num_threads=8;f.min_num_pixels=a.min_sources+1
    if a.mask_path:f.mask_path=a.mask_path
    print('Running geometric fusion',flush=True);pc.stereo_fusion(out/'fused.ply',out,input_type='geometric',options=f,output_type='ply')
    print('Finished',out,flush=True)
if __name__=='__main__':main()
