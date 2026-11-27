import unittest
import json,tempfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from scipy.spatial.transform import Rotation
from prepare_pano_rig_v3 import camera_for_crop, prepare
from worldmirror_probe import c2w_for_heading

class PanoRigTests(unittest.TestCase):
    def test_corrections_preserve_relative_rotation_and_center(self):
        prior=c2w_for_heading(14);crop=c2w_for_heading(-76,-45);fixed=prior.copy();r=Rotation.from_euler('xyz',[1,-2,3],degrees=True).as_matrix();fixed[:3,:3]=r@prior[:3,:3];fixed[:3,3]=[9,5,1]
        out=camera_for_crop(prior,fixed,crop)
        np.testing.assert_allclose(out[:3,:3],r@crop[:3,:3],atol=1e-12)
        np.testing.assert_allclose(out[:3,3],fixed[:3,3])
        self.assertAlmostEqual(np.linalg.det(out[:3,:3]),1.)
    def test_reference_is_preserved(self):
        prior=c2w_for_heading(72);fixed=c2w_for_heading(70);fixed[:3,3]=[1,2,3]
        np.testing.assert_allclose(camera_for_crop(prior,fixed,prior),fixed,atol=1e-12)
    def test_12_heading_layout_propagates_panorama_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);mask_dir=root/'pano_masks';mask_dir.mkdir();solved=root/'solved.json';pairs=[];extr=[]
            for g in range(2):
                path=root/f'frame{g}.jpg';Image.fromarray(np.zeros((10,20,3),np.uint8)).save(path)
                valid=np.full((10,20),255,np.uint8);valid[:,0]=0;Image.fromarray(valid).save(mask_dir/f'frame{g}.png')
                pairs.append((path,{'heading':0.,'panoId':str(g)}))
                for h in range(8):
                    pose=c2w_for_heading(90-h*45);pose[:3,3]=[g,0,0];extr.append({'camera_id':g*8+h,'matrix':pose.tolist()})
            solved.write_text(json.dumps({'extrinsics':extr}))
            def split(image,prior,k,w,h,**kwargs):
                if image.ndim==2:
                    out=np.full((h,w),255,np.uint8);out[0,0]=0;return out
                return np.zeros((h,w,3),np.uint8)
            with patch('prepare_pano_rig_v3.pick_panos',return_value=pairs), patch('prepare_pano_rig_v3.split_panorama',side_effect=split):
                count=prepare(root,root/'out',solved,2,0,16,60,12,mask_dir)
            self.assertEqual(count,72)
            layout=json.loads((root/'out/layout.json').read_text())
            self.assertEqual(layout['views_per_panorama'],36)
            self.assertTrue(layout['dynamic_masks'])
            self.assertEqual(layout['views_meta'][1]['yaw_offset'],30)
            self.assertEqual(np.asarray(Image.open(root/'out/valid_masks/pano_0000.png'))[0,0],0)

if __name__=='__main__':unittest.main()
