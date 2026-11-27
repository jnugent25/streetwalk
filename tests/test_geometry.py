"""Checks for the WorldMirror path. Run with:

    .venv/bin/python tests/test_geometry.py

No GPU, no network. Each check states what it proves, and what it does not.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geometry as g  # noqa: E402
import worldmirror_chunks as chunks  # noqa: E402
import worldmirror_probe as probe  # noqa: E402
import worldmirror_to_gs as conv  # noqa: E402
import camera_diagnostics  # noqa: E402

rng = np.random.default_rng(0)


def random_similarity():
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return float(rng.uniform(0.3, 3.0)), q, rng.normal(size=3) * 20


def check_umeyama_recovers_similarity():
    T = random_similarity()
    src = rng.normal(size=(200, 3)) * 5
    dst = g.apply_similarity(T, src)
    fit = g.umeyama(src, dst)
    err = np.abs(g.apply_similarity(fit, src) - dst).max()
    assert err < 1e-9, err
    print("umeyama recovers an exact similarity:", f"{err:.1e}")


def check_robust_rejects_outliers():
    T = random_similarity()
    src = rng.normal(size=(400, 3)) * 5
    dst = g.apply_similarity(T, src)
    bad = rng.choice(len(src), size=60, replace=False)
    dst[bad] += rng.normal(size=(60, 3)) * 30
    fit, _, _ = g.robust_similarity(src, dst)
    plain = g.umeyama(src, dst)
    pts = rng.normal(size=(300, 3))
    err_r = np.abs(g.apply_similarity(fit, pts) - g.apply_similarity(T, pts)).max()
    err_p = np.abs(g.apply_similarity(plain, pts) - g.apply_similarity(T, pts)).max()
    assert err_r < 1e-9 and err_p > 10 * err_r, (err_r, err_p)
    print(f"trimmed fit with 15% outliers: {err_r:.1e} (plain least squares {err_p:.1e})")


def check_depth_edge_mask():
    d = np.full((20, 30), 10.0)
    d[:, 15:] = 40.0  # a hard depth step, like a building edge
    d[5, 5] = 0.0     # an invalid pixel
    keep = g.depth_edge_mask(d, rel=0.05)
    assert not keep[:, 14:16].any(), "pixels on either side of the step must be dropped"
    left = keep[:, :13].copy()
    left[5, 5] = True  # the deliberately invalid pixel is the one exception
    assert left.all() and keep[:, 17:].all(), "flat interior must be kept"
    assert not keep[5, 5], "invalid pixel must stay invalid"
    flat = np.full((20, 30), 10.0)
    assert g.depth_edge_mask(flat).all(), "a flat plane has no edges"
    print("depth edge mask: step removed, flat plane kept")


def check_depth_float16_range():
    d = np.array([[1.0, 300.0], [70000.0, 1e6]], dtype=np.float32)
    path = ROOT / "tests" / "_depth_range.png"
    conv.save_depth_16bit(d, path)
    from PIL import Image
    back = np.array(Image.open(path), dtype=np.uint16).view(np.float16).astype(np.float32)
    path.unlink()
    assert back[1, 0] == 0 and back[1, 1] == 0, "out-of-range depth must read back invalid, not inf"
    assert np.isfinite(back).all()
    assert abs(back[0, 1] - 300.0) < 0.5
    print("float16 depth range: out-of-range values become invalid, not inf")


def check_points_ply_roundtrip():
    pts = rng.normal(size=(50, 3)).astype(np.float32)
    cols = rng.integers(0, 255, size=(50, 3), dtype=np.uint8)
    path = ROOT / "tests" / "_points.ply"
    g.write_points_ply(path, pts, cols)
    raw = path.read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    assert b"element vertex 50" in header
    rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    back = np.frombuffer(body, dtype=rec)
    path.unlink()
    assert np.array_equal(np.stack([back["x"], back["y"], back["z"]], 1), pts)
    assert np.array_equal(np.stack([back["red"], back["green"], back["blue"]], 1), cols)
    print("points.ply roundtrip: positions and colours exact")


def check_split_centre_is_forward_ray():
    """The view centre should sample the panorama along the camera's forward axis.

    This is self-consistency between the split and its own equirect mapping.
    It does not prove the mapping matches Street View's heading convention; that
    needs a known landmark in a real panorama.
    """
    H, W = 256, 512
    pano = np.zeros((H, W, 3), np.uint8)
    yaw = np.radians(40.0)
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    u = (1.0 - np.arctan2(fwd[1], fwd[0]) / (2 * np.pi)) % 1.0
    v = np.arccos(np.clip(fwd[2], -1, 1)) / np.pi
    cx, cy = int(u * W), int(v * H)
    pano[max(0, cy - 6):cy + 6, max(0, cx - 6):cx + 6] = (255, 0, 0)

    c2w = probe.c2w_for_heading(40.0)
    K = probe.intrinsics_from_fov(120.0, 90.0, 128, 96)
    view = probe.split_panorama(pano, c2w, K, 128, 96)
    centre = view[48, 64]
    assert centre[0] > 200 and centre[1] < 50, centre
    print("split centre samples the forward ray:", centre.tolist())


def check_mask_split_is_binary():
    H, W = 128, 256
    m = np.zeros((H, W), np.uint8)
    m[40:90, 100:160] = 255
    c2w = probe.c2w_for_heading(90.0)
    K = probe.intrinsics_from_fov(120.0, 90.0, 96, 72)
    out = probe.split_panorama(m, c2w, K, 96, 72, interp=probe.cv2.INTER_NEAREST)
    assert set(np.unique(out).tolist()) <= {0, 255}, np.unique(out)
    print("nearest-neighbour mask split stays binary")


def check_sky_masks_remove_depth():
    """The WorldMirror sky mask must remove depth before seeding Gaussians."""
    import json
    import tempfile
    from types import SimpleNamespace
    from PIL import Image

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        src, images, dst = root / "recon", root / "views", root / "gs"
        for folder in (src / "depth", src / "normal", src / "sky_mask", images):
            folder.mkdir(parents=True)
        matrix = np.eye(4).tolist()
        intrinsics = np.array([[14, 0, 4], [0, 14, 4], [0, 0, 1]]).tolist()
        (src / "camera_params.json").write_text(json.dumps({
            "extrinsics": [{"camera_id": 0, "matrix": matrix}],
            "intrinsics": [{"camera_id": 0, "matrix": intrinsics}],
        }))
        prior_path = root / "known_camera.json"
        known_intrinsics = np.array([[20, 0, 8], [0, 20, 8], [0, 0, 1]]).tolist()
        prior_path.write_text(json.dumps({
            "extrinsics": [{"camera_id": 0, "matrix": matrix}],
            "intrinsics": [{"camera_id": 0, "matrix": known_intrinsics}],
        }))
        np.save(src / "depth/depth_0000.npy", np.full((8, 8), 10, np.float32))
        normal = np.full((8, 8, 3), [20, 200, 250], np.uint8)
        Image.fromarray(normal).save(src / "normal/normal_0000.png")
        Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(images / "pano_0000.png")
        sky = np.zeros((8, 8), np.uint8)
        sky[:4] = 255
        Image.fromarray(sky).save(src / "sky_mask/sky_mask_0000.png")
        conv.convert(SimpleNamespace(src=str(src), dst=str(dst), images=str(images),
                                    masks=None, edge_rel=0.05, stride=1,
                                    keep_worldmirror_points=False, prior_cameras=str(prior_path)))
        depth = np.array(Image.open(dst / "depths/0000.png"), dtype=np.uint16).view(np.float16)
        assert (depth[:4] == 0).all() and (depth[4:] == 10).all()
        output_normal = np.array(Image.open(dst / "normals/0000.png"))
        assert (output_normal[:4] == 128).all() and np.array_equal(output_normal[4:], normal[4:])
        assert b"element vertex 32\n" in (dst / "points.ply").read_bytes()[:200]
        actual = json.loads((dst / "cameras.json").read_text())["0000"]["intrinsic"]
        assert np.allclose(actual, [[10, 0, 4], [0, 10, 4], [0, 0, 1]])
        # Sky remains an RGB target even though its depth is invalid.
        assert (np.array(Image.open(dst / "rgb_masks/0000.png")) == 255).all()
        masks = root / "masks"
        masks.mkdir()
        try:
            conv.convert(SimpleNamespace(src=str(src), dst=str(root / "bad_gs"), images=str(images),
                                        masks=str(masks), edge_rel=0.05, stride=1,
                                        keep_worldmirror_points=False, prior_cameras=str(prior_path)))
        except SystemExit as exc:
            assert "missing keep mask" in str(exc)
        else:
            raise AssertionError("missing per-view mask must not silently train invalid geometry")
        keep = np.full((16, 16), 255, np.uint8)
        keep[:, :8] = 0
        Image.fromarray(keep).save(masks / "pano_0000.png")
        conv.convert(SimpleNamespace(src=str(src), dst=str(root / "masked_gs"), images=str(images),
                                    masks=str(masks), edge_rel=0.05, stride=1,
                                    keep_worldmirror_points=False, prior_cameras=str(prior_path)))
        rgb_keep = np.array(Image.open(root / "masked_gs/rgb_masks/0000.png"))
        assert (rgb_keep[:, :4] == 0).all() and (rgb_keep[:, 4:] == 255).all()
        override_path = root / "override.json"
        new_pose = np.eye(4); new_pose[0, 3] = 2
        override_path.write_text(json.dumps({
            "extrinsics": [{"camera_id": 0, "matrix": new_pose.tolist()}],
            "intrinsics": [{"camera_id": 0, "matrix": intrinsics}],
        }))
        conv.convert(SimpleNamespace(src=str(src), dst=str(root / "override_gs"), images=str(images),
                                    masks=str(masks), edge_rel=0.05, stride=1,
                                    keep_worldmirror_points=False, prior_cameras=None,
                                    camera_override=str(override_path)))
        output_camera = json.loads((root / "override_gs/cameras.json").read_text())["0000"]
        assert np.allclose(output_camera["extrinsic"], np.linalg.inv(new_pose))
        assert np.allclose(output_camera["intrinsic"], intrinsics)
    print("sky masks remove depth and seed points")


def check_streetview_heading():
    """A compass-aligned landmark stays in the same view as pano heading changes."""
    H, W = 256, 720
    K = probe.intrinsics_from_fov(120, 90, 128, 96)
    # Looking due east: the panorama centre is north for one image, south for
    # the other. The same eastward landmark therefore appears at 3/4 and 1/4.
    for heading, column in [(0, 3 * W // 4), (180, W // 4)]:
        pano = np.zeros((H, W), np.uint8)
        pano[H // 2 - 5:H // 2 + 5, column - 5:column + 5] = 255
        view = probe.split_panorama(pano, probe.c2w_for_heading(0), K, 128, 96,
                                    interp=probe.cv2.INTER_NEAREST, pano_heading=heading)
        assert view[48, 64] == 255, (heading, view[48, 64])
    print("Street View heading aligns the same landmark across panoramas")


def check_camera_diagnostics():
    """A distorted reconstruction must report disagreement at shared tripods."""
    import json
    import tempfile

    prior, good, bad, tilted = [], [], [], []
    for position in (0.0, 50.0, 100.0):
        for delta in (-20.0, 20.0):
            i = len(prior)
            p = np.eye(4)
            p[0, 3] = position
            q = p.copy()
            q[1, 3] = delta
            rot = p.copy()
            if delta > 0:
                angle = np.radians(8)
                rot[:3, :3] = [[np.cos(angle), -np.sin(angle), 0],
                               [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
            prior.append({"camera_id": i, "matrix": p.tolist()})
            good.append({"camera_id": i, "matrix": p.tolist()})
            bad.append({"camera_id": i, "matrix": q.tolist()})
            tilted.append({"camera_id": i, "matrix": rot.tolist()})
    with tempfile.TemporaryDirectory() as temp:
        paths = [Path(temp) / f"{n}.json" for n in ("prior", "good", "bad", "tilted")]
        for path, extr in zip(paths, (prior, good, bad, tilted)):
            path.write_text(json.dumps({"extrinsics": extr}))
        assert camera_diagnostics.diagnose(paths[0], paths[1], 2)["same_panorama_spread_median_m"] < 1e-6
        assert camera_diagnostics.diagnose(paths[0], paths[2], 2)["same_panorama_spread_median_m"] > 5
        assert camera_diagnostics.diagnose(paths[0], paths[3], 2)["same_panorama_relative_rotation_median_deg"] > 7.9
    print("camera diagnostic catches inconsistent shared panorama centres")


def check_pair_alignment_on_corridor():
    """Two windows of a straight street, each under its own random similarity.

    Alignment must recover the transform from shared views alone.
    """
    H, W = 40, 60
    K = np.array([[50.0, 0, 30], [0, 50.0, 20], [0, 0, 1]])
    R_CAM = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])

    def truth_c2w(y):
        m = np.eye(4)
        m[:3, :3] = R_CAM
        m[:3, 3] = [0.0, y, 1.5]
        return m

    def truth_depth(c2w):
        vs, us = np.mgrid[0:H, 0:W].astype(float)
        rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1],
                         np.ones_like(us)], -1) @ c2w[:3, :3].T
        o = c2w[:3, 3]
        best = np.full((H, W), np.inf)
        for n, c in [((0, 0, 1.0), 0.0), ((1.0, 0, 0), 10.0), ((1.0, 0, 0), -10.0)]:
            n = np.array(n)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (c - o @ n) / (rays @ n)
            best = np.minimum(best, np.where(np.isfinite(s) & (s > 0), s, np.inf))
        return np.where(np.isfinite(best), best, 0.0)

    ys = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    chunk1, chunk2 = [0, 1, 2, 3], [2, 3, 4, 5]
    G1, G2 = random_similarity(), random_similarity()

    def window(chunk, G):
        s, R, t = G
        c2w, depth = {}, {}
        for j, gid in enumerate(chunk):
            tc = truth_c2w(ys[gid])
            m = np.eye(4)
            m[:3, :3] = R @ tc[:3, :3]
            m[:3, 3] = s * R @ tc[:3, 3] + t
            c2w[j] = m
            depth[j] = truth_depth(tc) * s
        return c2w, depth

    class FakeWindow(chunks.Window):
        def __init__(self, chunk, c2w, depth):
            self.chunk = chunk
            self.raw = None
            self.c2w = [c2w[j] for j in range(len(chunk))]
            self.K = [K.copy() for _ in chunk]
            self._d = depth

        def depth(self, j):
            return self._d[j]

    c1, d1 = window(chunk1, G1)
    c2, d2 = window(chunk2, G2)
    w1, w2 = FakeWindow(chunk1, c1, d1), FakeWindow(chunk2, c2, d2)
    shared = sorted(set(chunk1) & set(chunk2))
    T_rel, rms, kept, total = chunks.align_pair(w2, w1, shared, min_points=50)
    s2, R2, t2 = G2
    inv2 = (1 / s2, R2.T, -(1 / s2) * R2.T @ t2)
    expected = g.compose(G1, inv2)
    pts = rng.normal(size=(300, 3)) * 5
    err = np.abs(g.apply_similarity(T_rel, pts) - g.apply_similarity(expected, pts)).max()
    assert err < 1e-6, err
    print(f"corridor pair alignment recovers the transform: {err:.1e}")


def main() -> None:
    check_umeyama_recovers_similarity()
    check_robust_rejects_outliers()
    check_depth_edge_mask()
    check_depth_float16_range()
    check_points_ply_roundtrip()
    check_split_centre_is_forward_ray()
    check_mask_split_is_binary()
    check_sky_masks_remove_depth()
    check_streetview_heading()
    check_camera_diagnostics()
    check_pair_alignment_on_corridor()
    print("ALL PASS")


if __name__ == "__main__":
    main()
