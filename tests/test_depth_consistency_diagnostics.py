import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_consistency_diagnostics import measure


class DiagnosticsTest(unittest.TestCase):
    def test_identity_and_known_depth_error(self):
        depth=np.full((12,12),10.,np.float32)
        valid=np.ones_like(depth,dtype=bool); pose=np.eye(4)
        k=np.array([[10.,0.,6.],[0.,10.,6.],[0.,0.,1.]])
        result=measure(depth,depth,valid,valid,pose,pose,k,k,1)
        self.assertEqual(result['comparable_depth_samples'],144)
        self.assertAlmostEqual(result['fraction_valid_source_projecting_into_view'],1)
        self.assertAlmostEqual(result['median_relative_error'],0)
        result=measure(depth,depth*2,valid,valid,pose,pose,k,k,1)
        self.assertAlmostEqual(result['median_relative_error'],.5)
        self.assertEqual(result['fraction_within_10_percent'],0)


if __name__=='__main__':unittest.main()
