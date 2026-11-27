"""Check fixed-rig SfM on unseen frame pairs and compare sparse depth predictions."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
import pycolmap as pc
from camera_constraint_probe import matrices


def epipolar(pa,pb,ca,cb,k):
    # Relative transformation from camera A to camera B.
    r=cb[:3,:3].T@ca[:3,:3]
    t=cb[:3,:3].T@(ca[:3,3]-cb[:3,3])
    tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
    f=np.linalg.inv(k).T@tx@r@np.linalg.inv(k)
    a=np.column_stack((pa,np.ones(len(pa))));b=np.column_stack((pb,np.ones(len(pb))))
    l=a@f.T; m=b@f
    num=np.abs(np.sum(b*l,axis=1))
    return num*np.sqrt(2/np.maximum(l[:,0]**2+l[:,1]**2+m[:,0]**2+m[:,1]**2,1e-20))


def summary(x):
    return {'count':len(x),'median':float(np.median(x)),'p90':float(np.percentile(x,90))} if len(x) else None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--images',required=True);p.add_argument('--priors',required=True);p.add_argument('--depths',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    model=pc.Reconstruction(a.model); ims={im.name:im for im in model.images.values() if im.has_pose}
    prior=json.loads(Path(a.priors).read_text());poses=matrices(prior,'extrinsics');ks=matrices(prior,'intrinsics')
    sift=cv2.SIFT_create(nfeatures=6000);matcher=cv2.BFMatcher()
    rows=[]
    cache={}
    for g in range(4):
        for h in range(8):
            im=cv2.imread(str(Path(a.images)/f'pano_{g*8+h:04d}.png'),0)
            im=cv2.resize(im,(700,405));cache[g,h]=sift.detectAndCompute(im,None)
    # Adjacent panoramas with a two-heading offset were excluded from mapping.
    # Some crop content overlaps training images, so this is not fully independent.
    for g in range(3):
      for h in range(8):
        hb=(h+2)%8
        (ka,da),(kb,db)=cache[g,h],cache[g+1,hb]
        if da is None or db is None: continue
        matches=[m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
        if len(matches)<12: continue
        pa=np.array([ka[m.queryIdx].pt for m in matches]);pb=np.array([kb[m.trainIdx].pt for m in matches])
        _,mask=cv2.findFundamentalMat(pa,pb,cv2.FM_RANSAC,1.5,.999)
        if mask is None: continue
        pa,pb=pa[mask.ravel()!=0],pb[mask.ravel()!=0]
        if len(pa)<8: continue
        ca=ims[f'cam{h:02d}/frame{g:04d}.png'];cb=ims[f'cam{hb:02d}/frame{g+1:04d}.png']
        def c2w(im):
            w=im.cam_from_world().matrix();out=np.eye(4);out[:3,:3]=w[:3,:3].T;out[:3,3]=-w[:3,:3].T@w[:3,3];return out
        k=ks[h].copy();k[0,:]*=700/1328;k[1,:]*=405/768
        rows.append({'panoramas':[g,g+1], 'headings':[h,hb], 'sfm_px':summary(epipolar(pa,pb,c2w(ca),c2w(cb),k)), 'metadata_px':summary(epipolar(pa,pb,poses[g*8+h],poses[(g+1)*8+hb],k))})
    ratios=[[] for _ in range(4)]
    for point in model.points3D.values():
        for el in point.track.elements:
            im=model.images[el.image_id]; h=int(im.name[3:5]);g=int(im.name[-8:-4]);index=g*8+h
            xy=im.points2D[el.point2D_idx].xy
            depth=np.load(Path(a.depths)/f'depth_{index:04d}.npy',mmap_mode='r').squeeze()
            x=int(round(xy[0]*depth.shape[1]/1328));y=int(round(xy[1]*depth.shape[0]/768))
            if x<0 or y<0 or x>=depth.shape[1] or y>=depth.shape[0]:continue
            z=float((im.cam_from_world().matrix()@np.r_[point.xyz,1])[2]);d=float(depth[y,x])
            if z>0 and d>0 and np.isfinite(d):ratios[g].append(d/z)
    report={'held_out_pairs':'adjacent panoramas, two-heading offset', 'held_out_note':'SIFT matches filtered by a fundamental matrix fitted only to each held-out image pair; overlapping crops share some image content with training. This checks epipolar consistency, not reconstructed dense depth.', 'held_out':rows,'depth_to_sfm_scale_ratios':[summary(x) for x in ratios], 'depth_note':'Sparse depth ratios are in arbitrary model units; dispersion within each group reveals disagreement, but occlusions and incorrect matches can also contribute.'}
    Path(a.out).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
