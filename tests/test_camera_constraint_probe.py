"""Geometric checks for the experimental rigid panorama camera constraint."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_constraint_probe as probe


class ConstraintTest(unittest.TestCase):
    def test_shared_center_and_relative_rotations_in_model_frame(self):
        directions = Rotation.from_euler('y', [[0], [45], [90]], degrees=True).as_matrix()
        frame = Rotation.from_euler('xyz', [12, -17, 8], degrees=True).as_matrix()
        prior, predicted = [], []
        for i, direction in enumerate(directions):
            p, q = np.eye(4), np.eye(4)
            p[:3, :3], p[:3, 3] = direction, [10, 3, 0]
            q[:3, :3] = frame @ Rotation.from_euler('x', i - 1, degrees=True).as_matrix() @ direction
            q[:3, 3] = [i * .01, 2, 3]
            prior.append({'camera_id': i, 'matrix': p.tolist()})
            predicted.append({'camera_id': i, 'matrix': q.tolist()})
        result = probe.constrained({'extrinsics': prior}, {'extrinsics': predicted}, 3)
        for i in range(3):
            np.testing.assert_allclose(result[i][:3, 3], [.01, 2, 3])
            np.testing.assert_allclose(result[0][:3, :3].T @ result[i][:3, :3], directions[0].T @ directions[i], atol=1e-7)
        np.testing.assert_allclose(result[0][:3, :3], frame, atol=1e-7)

    def test_depth_transfer_uses_camera_translation(self):
        a, b = np.eye(4), np.eye(4)
        b[0, 3] = 1
        k = np.array([[10., 0, 5], [0, 10, 5], [0, 0, 1]])
        depth = np.full((11, 11), 5.)
        result = probe.measure(np.array([[5., 5.]]), np.array([[3., 5.]]), a, b, k, k, depth, depth)
        self.assertAlmostEqual(result['median_px'], 0)
        self.assertAlmostEqual(result['depth_relative_error_median'], 0)


if __name__ == '__main__':
    unittest.main()
