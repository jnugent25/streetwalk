import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panorama_depth_consensus import fuse_group


class DepthConsensusTest(unittest.TestCase):
    def test_three_coplanar_views_reject_one_biased_depth(self):
        h, w = 25, 31
        k = np.array([[35., 0., 15.], [0., 35., 12.], [0., 0., 1.]])
        y, x = np.indices((h, w))
        rays = np.linalg.solve(k, np.stack([x.ravel(), y.ravel(), np.ones(h*w)]))
        poses, depth = [], []
        for angle in [-5, 0, 5]:
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()
            poses.append(pose)
            depth.append((10 / (pose[:3, :3] @ rays)[2]).reshape(h, w).astype('float32'))
        truth = depth[1].copy()
        depth[0] *= 1.2
        out, counts = fuse_group(depth, [np.ones((h,w), bool)]*3, poses, [k]*3, 3)
        self.assertGreater(counts[1], 100)
        self.assertLess(abs(out[1][12, 15] - truth[12, 15]), .05)
        self.assertLess(abs(out[0][12, 15] - 10 / np.cos(np.deg2rad(5))), .05)

    def test_requires_shared_center_and_preserves_invalid(self):
        poses = [np.eye(4) for _ in range(3)]
        ds = [np.ones((5,5), np.float32) for _ in poses]
        masks = [np.ones((5,5), bool) for _ in poses]
        masks[0][2,2] = False
        ds[0][2,2] = 9
        result, _ = fuse_group(ds, masks, poses, [np.eye(3)]*3, 2)
        self.assertEqual(result[0][2,2], 9)
        poses[1][0,3] = 1
        with self.assertRaises(ValueError):
            fuse_group(ds, masks, poses, [np.eye(3)]*3, 2)


if __name__ == '__main__':
    unittest.main()
