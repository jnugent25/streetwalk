import json
import sys
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_splatanything import prepare


class PrepareTest(unittest.TestCase):
    def test_rekeys_and_validates_without_changing_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);images=root/'views';images.mkdir()
            pose=np.eye(4);pose[0,3]=2
            k=np.array([[5.,0,3],[0,5.,2],[0,0,1.]])
            for i in range(2):Image.fromarray(np.zeros((4,6,3),np.uint8)).save(images/f'pano_{i:04d}.png')
            cameras={'extrinsics':[{'camera_id':i,'matrix':pose.tolist()} for i in range(2)],
                     'intrinsics':[{'camera_id':i,'matrix':k.tolist()} for i in range(2)]}
            path=root/'camera.json';path.write_text(json.dumps(cameras))
            self.assertEqual(prepare(images,path,root/'out'),2)
            actual=json.loads((root/'out/prior_camera.json').read_text())
            self.assertEqual(actual['extrinsics'][1]['camera_id'],'pano_0001')
            np.testing.assert_allclose(actual['extrinsics'][1]['matrix'],pose)
            with self.assertRaises(ValueError):prepare(images,path,root/'out')


if __name__=='__main__':unittest.main()
