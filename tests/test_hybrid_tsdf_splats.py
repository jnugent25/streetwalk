import unittest
import numpy as np
from scipy.spatial import cKDTree
from hybrid_tsdf_splats import guarded_offsets


class HybridSurfaceTest(unittest.TestCase):
    def test_near_matching_patch_moves_toward_plane_with_cap(self):
        surface = np.array([[0, 0, 0], [.04, 0, 0], [0, .04, 0]], dtype=np.float32)
        normal = np.tile(np.array([[0, 0, 1]], dtype=np.float32), (3, 1))
        rgb = np.full((3, 3), .5, dtype=np.float32)
        points = np.array([[.01, .01, .1], [0, 0, 1]], dtype=np.float32)
        color = np.full((2, 3), .5, dtype=np.float32)
        move, stats = guarded_offsets(points, color, surface, rgb, normal, cKDTree(surface), 1.)
        self.assertAlmostEqual(float(move[0, 2]), -.05, places=5)
        self.assertTrue(np.all(move[1] == 0))
        self.assertEqual(stats['eligible'], 1)

    def test_color_or_normal_disagreement_protects_splats(self):
        surface = np.array([[0, 0, 0], [.04, 0, 0], [0, .04, 0]], dtype=np.float32)
        normal = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
        rgb = np.full((3, 3), .5, dtype=np.float32)
        points = np.array([[.01, .01, .1]], dtype=np.float32)
        move, _ = guarded_offsets(points, np.full((1, 3), .5), surface, rgb, normal, cKDTree(surface), 1.)
        self.assertTrue(np.all(move == 0))
        normal[:] = [0, 0, 1]
        move, _ = guarded_offsets(points, np.zeros((1, 3)), surface, rgb, normal, cKDTree(surface), 1.)
        self.assertTrue(np.all(move == 0))


if __name__ == '__main__':
    unittest.main()
