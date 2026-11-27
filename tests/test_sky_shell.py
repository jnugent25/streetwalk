import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_sky_shell import sky_points


class SkyShellTest(unittest.TestCase):
    def test_points_on_sphere_and_masks_respected(self):
        pose = np.eye(4)
        pose[0, 3] = 1
        k = np.array([[3., 0, 2], [0, 3, 2], [0, 0, 1]])
        mask = np.ones((5, 5), bool)
        mask[2, 2] = False
        rgb = np.full((5, 5, 3), [12, 42, 90], np.uint8)
        xyz, colors = sky_points((5, 5), mask, rgb, pose, k, np.zeros(3), 10, 1, 1)
        self.assertEqual(len(xyz), 24)
        np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 10)
        self.assertTrue(np.all(colors == [12, 42, 90]))
        with self.assertRaises(ValueError):
            sky_points((5, 5), mask, rgb, pose, k, np.zeros(3), .5, 1, 1)


if __name__ == '__main__':
    unittest.main()
