"""Check projection math without needing the GPU model installation."""
import ast
from pathlib import Path
import unittest
import numpy as np

module=ast.parse((Path(__file__).resolve().parents[1]/'probe_v3_fusion.py').read_text())
fn=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='depth_comparison')
namespace={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<depth_comparison>','exec'),namespace)
measure=namespace['depth_comparison']

class FusionProbeGeometryTests(unittest.TestCase):
    def test_equal_depths_match_and_known_offset_is_measured(self):
        shape=(30,40);a=np.full(shape,4.);b=np.full(shape,4.);mask=np.ones(shape,dtype=bool)
        pose=np.eye(4);k=np.array([[30.,0,20.],[0,30.,15.],[0,0,1.]])
        row=measure(a,b,k,k,pose,pose,mask,mask,2.,stride=3)
        self.assertGreater(row['count'],0);self.assertAlmostEqual(row['absolute_median_m'],0.)
        row=measure(a,b+.25,k,k,pose,pose,mask,mask,2.,stride=3)
        self.assertAlmostEqual(row['absolute_median_m'],.5)
    def test_no_valid_source_gives_no_comparisons(self):
        x=np.ones((10,10));mask=np.zeros_like(x,dtype=bool)
        self.assertEqual(measure(x,x,np.eye(3),np.eye(3),np.eye(4),np.eye(4),mask,mask,1.)['count'],0)
if __name__=='__main__':unittest.main()
