import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from rig_sfm import prepare
from export_rig_sfm import basis


class RigPreparationTests(unittest.TestCase):
    def test_fixed_rotations_pairs_and_masks(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);images=root/'images';images.mkdir();sky=root/'sky';sky.mkdir();valid=root/'valid';valid.mkdir()
            headings=4;poses=[];ks=[]
            for g in range(2):
                for h in range(headings):
                    i=g*headings+h;r=Rotation.from_euler('z',h*90,degrees=True).as_matrix();c=np.eye(4);c[:3,:3]=r;c[:3,3]=[g*10,0,0]
                    poses.append({'camera_id':i,'matrix':c.tolist()})
                    ks.append({'camera_id':i,'matrix':[[8,0,5],[0,8,4],[0,0,1]]})
                    Image.new('RGB',(10,8)).save(images/f'pano_{i:04d}.png')
                    mask=np.zeros((8,10),np.uint8);mask[0,:]=255;Image.fromarray(mask).save(sky/f'sky_mask_{i:04d}.png')
                    Image.new('L',(10,8),255).save(valid/f'pano_{i:04d}.png')
            out=root/'out';out.mkdir();data={'extrinsics':poses,'intrinsics':ks}
            self.assertEqual(prepare(data,images,out,headings,sky,valid),2)
            config=json.loads((out/'rig.json').read_text())[0]['cameras']
            q=config[1]['cam_from_rig_rotation'];r=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
            np.testing.assert_allclose(r,Rotation.from_euler('z',-90,degrees=True).as_matrix(),atol=1e-7)
            self.assertTrue(all('frame0000' in pair.split()[0] and 'frame0001' in pair.split()[1] for pair in (out/'pairs.txt').read_text().splitlines()))
            mask=np.array(Image.open(out/'masks/cam00/frame0000.png.png'));self.assertTrue(np.all(mask[0]==0));self.assertTrue(np.all(mask[1:]==255))
    def test_basis_is_right_handed(self):
        b=basis(np.array([2.,1.,0.]),np.array([0.,0.,1.]));np.testing.assert_allclose(b.T@b,np.eye(3),atol=1e-12);self.assertAlmostEqual(np.linalg.det(b),1.)

if __name__=='__main__': unittest.main()
