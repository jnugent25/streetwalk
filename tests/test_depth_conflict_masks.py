import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from depth_conflict_masks import conflict_vote


class ConflictTest(unittest.TestCase):
    def test_consistent_conflicting_occluded_and_different_colors(self):
        d=np.full((12,12),10.,np.float32);v=np.ones((12,12),bool);rgb=np.full((12,12,3),100,np.uint8)
        p=np.eye(4);k=np.array([[10.,0,6],[0,10.,6],[0,0,1]])
        comparable,conflict=conflict_vote(d,d,rgb,rgb,v,v,p,p,k,k)
        self.assertGreater(comparable.sum(),100);self.assertEqual(conflict.sum(),0)
        _,conflict=conflict_vote(d,d*1.3,rgb,rgb,v,v,p,p,k,k)
        self.assertGreater(conflict.sum(),100)
        _,conflict=conflict_vote(d,d*.7,rgb,rgb,v,v,p,p,k,k)
        self.assertEqual(conflict.sum(),0)
        _,conflict=conflict_vote(d,d*1.3,rgb,rgb+40,v,v,p,p,k,k)
        self.assertEqual(conflict.sum(),0)


if __name__=='__main__':unittest.main()
