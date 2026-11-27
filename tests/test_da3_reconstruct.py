import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from da3_reconstruct import export_training_data, panorama_paths, main


class DA3AdapterTest(unittest.TestCase):
    def test_export_uses_filtered_prediction_camera_and_processed_rgb(self):
        pano_r=Rotation.from_euler('xyz',[12,23,31],degrees=True).as_matrix()
        view_r=Rotation.from_euler('y',45,degrees=True).as_matrix()
        center=np.array([1.,2.,3.]); w2c=np.eye(4);w2c[:3,:3]=view_r.T@pano_r;w2c[:3,3]=-w2c[:3,:3]@center
        view=SimpleNamespace(pano_id='a.jpg',rotation=lambda:view_r)
        rgb=np.full((4,6,3),[14,21,193],dtype=np.uint8)
        pred=SimpleNamespace(depth=np.full((1,4,6),3.,np.float32),extrinsics=np.array([w2c[:3]]),
             intrinsics=np.array([[[8.,0,3],[0,8.,2],[0,0,1]]]),processed_images=np.array([rgb]),conf=np.full((1,4,6),2.))
        result=SimpleNamespace(views=[view],prediction=pred,pano_poses={'a.jpg':{'center':center,'rotation':pano_r}},pano_keep_counts={'a.jpg':(1,1)})
        clouds={'a.jpg':SimpleNamespace(points=np.array([[1.,2.,4.]]),colours=np.array([[.1,.2,.3]]))}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'gs';report=export_training_data(result,clouds,out)
            c=json.loads((out/'cameras.json').read_text())['0000']
            np.testing.assert_allclose(c['extrinsic'],w2c)
            np.testing.assert_array_equal(np.asarray(Image.open(out/'images/0000.png')),rgb)
            self.assertEqual(report['views'],1)
            self.assertTrue((np.asarray(Image.open(out/'depths/0000.png'),dtype=np.uint16).view(np.float16)==3).all())
            pred.extrinsics[0,:3,:3]=pano_r@view_r
            with self.assertRaisesRegex(ValueError,'consensus'):
                export_training_data(result,clouds,Path(tmp)/'invalid')

    def test_image_paths_and_keep_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['b.jpg','a.png','x.txt']:(root/name).touch()
            self.assertEqual([Path(x).name for x in panorama_paths(root,1)],['a.png'])
            with self.assertRaises(ValueError):panorama_paths(root,-1)

    def test_main_passes_paths_to_upstream_loader(self):
        view=SimpleNamespace(pano_id='a.jpg',rotation=lambda:np.eye(3))
        pred=SimpleNamespace(depth=np.ones((1,4,4),np.float32),extrinsics=np.array([np.eye(4)]),
             intrinsics=np.array([[[4.,0,2],[0,4.,2],[0,0,1.]]]),
             processed_images=np.zeros((1,4,4,3),np.uint8),conf=np.full((1,4,4),2.))
        result=SimpleNamespace(views=[view],prediction=pred,pano_poses={'a.jpg':{'center':np.zeros(3),'rotation':np.eye(3)}},pano_keep_counts={'a.jpg':(1,1)})
        clouds={'a.jpg':SimpleNamespace(points=np.array([[0.,0.,1.]]),colours=np.array([[.1,.2,.3]]))}
        seen=[]
        def loader(paths):
            self.assertTrue(all(isinstance(path,str) for path in paths))
            seen.extend(paths)
            return {'a.jpg':np.zeros((4,8,3),np.uint8)}
        fake=SimpleNamespace(Loader=loader,Settings=lambda **kw:kw,panoramic_da3=lambda p,s:(clouds,result))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'panos').mkdir();(root/'panos/a.jpg').touch()
            with patch.dict(sys.modules,{'panoramic_da3':fake}), patch.object(sys,'argv',['da3_reconstruct.py','--panos',str(root/'panos'),'--out',str(root/'gs')]):
                main()
            self.assertEqual(seen,[str(root/'panos/a.jpg')])
            self.assertTrue((root/'gs/points.ply').is_file())


if __name__=='__main__':unittest.main()
