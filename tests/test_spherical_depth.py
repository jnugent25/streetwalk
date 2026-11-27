import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from spherical_depth import spherical_consensus
from spherical_depth_compare import compare
from tsdf_panorama_fusion import project_sphere


class SphericalDepthTest(unittest.TestCase):
    def test_constant_radial_surface_and_mask(self):
        h = w = 101
        k = np.array([[50., 0, 50], [0, 50., 50], [0, 0, 1.]])
        yy, xx = np.indices((h, w))
        z = 10 / np.sqrt(((xx-50)/50)**2 + ((yy-50)/50)**2 + 1)
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, :3] = Rotation.from_euler('y', 25, degrees=True).as_matrix()
        depths = np.stack([z, z]).astype(np.float32)
        median, central, mad, support = spherical_consensus(depths, poses, np.stack([k, k]), np.ones_like(depths, bool), 64, 128)
        valid = support > 0
        self.assertGreater(valid.sum(), 100)
        self.assertLess(np.median(abs(median[valid] - 10)), .08)
        self.assertLess(np.median(abs(central[valid] - 10)), .08)
        self.assertTrue(np.all(median[~valid] == 0))
        self.assertLess(np.median(mad[support > 1]), .08)

    def test_rejects_distinct_centers(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, 0, 3] = 1
        with self.assertRaises(ValueError):
            spherical_consensus(np.ones((2, 3, 3)), poses, np.repeat(np.eye(3)[None], 2, axis=0), np.ones((2, 3, 3), bool))

    def test_cross_view_agreement_and_occlusion_are_distinct(self):
        depth = np.full((16, 32), 10., np.float32)
        pose = np.eye(4)
        same = compare(depth, depth, pose, pose, 1)
        self.assertEqual(same['agreement'], depth.size)
        hidden = compare(depth, depth / 2, pose, pose, 1)
        self.assertEqual(hidden['possibly_occluded'], depth.size)
        front = compare(depth / 2, depth, pose, pose, 1)
        self.assertEqual(front['in_front_of_target_depth'], depth.size)

    def test_spherical_radial_depth_converts_to_camera_depth(self):
        k = np.array([[20., 0, 10], [0, 20., 10], [0, 0, 1.]])
        depth = project_sphere(np.full((64, 128), 10, np.float32), np.eye(4), np.eye(4), k, 21)
        self.assertAlmostEqual(depth[10, 10], 10., places=5)
        self.assertAlmostEqual(depth[0, 0], 10. / np.sqrt(1.5), places=5)


if __name__ == '__main__':
    unittest.main()
