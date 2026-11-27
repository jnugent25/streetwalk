import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine_depth_scales import compare, fit


class DepthScaleTest(unittest.TestCase):
    def test_corrects_uniform_depth_bias(self):
        k=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
        pose=np.eye(4)
        scene={'poses':[pose,pose], 'ks':[k,k]}
        rng=np.random.default_rng(3)
        rays=np.column_stack([rng.uniform(-1,1,100),rng.uniform(-1,1,100),rng.uniform(3,8,100)])
        target=(rays@k.T);xy=target[:,:2]/target[:,2:]
        observations=[(0,1,rays,xy,rays[:,2]*1.1)]
        result=fit(observations,scene,1)
        self.assertTrue(result.success)
        self.assertAlmostEqual(np.exp(result.x[0]),1/1.1,delta=.005)
        before,_=compare(np.zeros(1),observations,scene,1)
        after,_=compare(result.x,observations,scene,1)
        self.assertLess(np.median(abs(after)), np.median(abs(before))*.1)


if __name__ == '__main__': unittest.main()
