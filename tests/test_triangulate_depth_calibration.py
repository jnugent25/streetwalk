import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from triangulate_depth_calibration import triangulate, solve, fit_angular


class CalibrationTest(unittest.TestCase):
    def test_triangulation_and_scale_fit(self):
        k=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
        a=np.eye(4); b=np.eye(4);b[0,3]=1
        points=np.array([[0.,0.,5.],[.2,.3,7.],[-.5,.1,4.]])
        def project(c):
            local=points-c[:3,3];pix=local@k.T;return pix[:,:2]/pix[:,2:]
        za,zb,error,angle=triangulate(project(a),project(b),a,b,k,k)
        np.testing.assert_allclose(za,points[:,2],atol=1e-9)
        np.testing.assert_allclose(zb,points[:,2],atol=1e-9)
        self.assertLess(error.max(),1e-9)
        self.assertTrue((angle>2).all())
        ratios=[np.full(100,1.2),np.full(100,.85)]
        fit=solve(ratios,[np.arange(100)]*2,2)
        np.testing.assert_allclose(np.exp(fit.x),[1.2,.85],atol=.002)

    def test_angular_fit_on_heldout_directions(self):
        rng=np.random.default_rng(42);dirs=rng.normal(size=(200,3));dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
        truth=np.array([.12,.10,-.08,.04]);ratios=np.exp(truth[0]+dirs@truth[1:])
        fitted=fit_angular(ratios,dirs,np.arange(140))
        pred=fitted.x[0]+dirs[140:]@fitted.x[1:]
        self.assertLess(np.median(abs(pred-np.log(ratios[140:]))),.01)


if __name__=='__main__':unittest.main()
