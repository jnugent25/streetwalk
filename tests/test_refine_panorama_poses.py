import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine_panorama_poses import fit, residuals, transform_poses, project


class PoseRefinementTest(unittest.TestCase):
    def test_recovers_translation_and_preserves_rig(self):
        k = np.array([[100., 0, 50], [0, 100., 50], [0, 0, 1]])
        poses = [np.eye(4) for _ in range(4)]
        for p in poses[2:]: p[0, 3] = .24
        truth = np.eye(4); truth[0, 3] = .20
        rng = np.random.default_rng(4)
        rays = np.column_stack([rng.uniform(-1, 1, 60), rng.uniform(-1, 1, 60), rng.uniform(3, 8, 60)])
        target = project(rays, truth, k)
        pairs = [(0, 2, rays, target)]
        result = fit(poses, [k]*4, pairs, 2)
        self.assertTrue(result.success)
        self.assertLess(np.median(np.abs(residuals(result.x, poses, [k]*4, pairs, 2, False))), .05)
        adjusted = transform_poses(poses, np.vstack([np.zeros(6), result.x.reshape(1,6)]), 2)
        np.testing.assert_allclose(adjusted[2], adjusted[3])
        self.assertAlmostEqual(adjusted[2][0,3], .20, delta=.01)


if __name__ == '__main__': unittest.main()
