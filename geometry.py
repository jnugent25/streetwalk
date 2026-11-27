"""Shared geometry for the WorldMirror path.

Used by worldmirror_probe.py (masks), worldmirror_to_gs.py (depth -> points)
and worldmirror_chunks.py (window alignment and merge). Keeping it in one place
means the alignment and the point export cannot disagree about conventions.

Conventions
-----------
* Camera-to-world poses (4x4), OpenCV axes: +x right, +y down, +z forward.
* Intrinsics K in pixels at the depth map's resolution.
* A similarity is a tuple (s, R, t) acting as x -> s * R @ x + t.
* Depth is the camera-space z distance, so it scales with s when a window is
  mapped into a shared frame.
"""

import numpy as np
from PIL import Image

# float16 tops out at 65504. Depths above this cannot be stored in the 16-bit
# PNG that stage 5 reads, so they are treated as invalid rather than as inf.
MAX_FLOAT16 = 65000.0


# --- similarity transforms -------------------------------------------------

def umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity with dst ~= s * R @ src + t (Umeyama 1991)."""
    n = len(src)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = float((xs ** 2).sum() / n)
    if var_s < 1e-18:
        raise ValueError("source points are coincident; cannot fit a similarity")
    U, D, Vt = np.linalg.svd(xd.T @ xs / n)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0  # proper rotation, not a reflection
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_similarity(T, X: np.ndarray) -> np.ndarray:
    s, R, t = T
    return s * X @ R.T + t


def compose(a, b):
    """Similarity that applies `b` first, then `a`."""
    sa, Ra, ta = a
    sb, Rb, tb = b
    return sa * sb, Ra @ Rb, sa * Ra @ tb + ta


def apply_to_c2w(T, c2w: np.ndarray) -> np.ndarray:
    """Move a camera-to-world pose: rotate its axes, map its centre."""
    s, R, t = T
    out = np.eye(4)
    out[:3, :3] = R @ c2w[:3, :3]
    out[:3, 3] = s * R @ c2w[:3, 3] + t
    return out


def robust_similarity(src: np.ndarray, dst: np.ndarray, keep: float = 0.7, rounds: int = 4):
    """Trimmed Umeyama: refit on the best `keep` fraction of pairs.

    Returns (T, rms of inliers, number of inliers).
    """
    T = umeyama(src, dst)
    k = max(3, int(round(keep * len(src))))
    for _ in range(rounds):
        resid = np.linalg.norm(dst - apply_similarity(T, src), axis=1)
        inliers = np.argsort(resid)[:k]
        T = umeyama(src[inliers], dst[inliers])
    resid = np.linalg.norm(dst - apply_similarity(T, src), axis=1)
    inliers = np.argsort(resid)[:k]
    rms = float(np.sqrt(np.mean(resid[inliers] ** 2)))
    return T, rms, k


def spread(points: np.ndarray) -> float:
    """RMS distance from the centroid. Rotation-invariant."""
    r = float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))
    return r if r > 0 else 1.0


# --- depth and unprojection ------------------------------------------------

def valid_depth(d: np.ndarray) -> np.ndarray:
    return np.isfinite(d) & (d > 0) & (d < MAX_FLOAT16)


def depth_edge_mask(depth: np.ndarray, rel: float = 0.05) -> np.ndarray:
    """Valid depth with flying pixels removed.

    A pixel is dropped if a 4-neighbour differs from it by more than `rel` of
    the larger depth. Those pixels sit on object boundaries, where the depth
    interpolates between foreground and background and becomes a smear of
    points floating between them. Both sides of a jump are dropped.
    """
    ok = valid_depth(depth)
    d = np.where(ok, depth, 0.0)
    edge = np.zeros(depth.shape, dtype=bool)
    horiz = (np.s_[:, :-1], np.s_[:, 1:])
    vert = (np.s_[:-1, :], np.s_[1:, :])
    for p, q in (horiz, vert):
        a, b = d[p], d[q]
        both = ok[p] & ok[q]
        jump = np.abs(a - b) / np.maximum(np.maximum(a, b), 1e-9)
        big = both & (jump > rel)
        edge[p] |= big
        edge[q] |= big
    return ok & ~edge


def resize_nearest(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize, so masks stay boolean and labels stay exact."""
    if arr.shape[:2] == shape:
        return arr
    img = Image.fromarray(arr.astype(np.uint8) if arr.dtype == bool else arr)
    out = np.array(img.resize((shape[1], shape[0]), Image.Resampling.NEAREST))
    return out.astype(bool) if arr.dtype == bool else out


def load_rgb(path, shape: tuple[int, int]) -> np.ndarray:
    """RGB image resized to a depth map's resolution (aspect is already matched)."""
    img = Image.open(path).convert("RGB")
    if img.size != (shape[1], shape[0]):
        img = img.resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
    return np.array(img)


def unproject(depth: np.ndarray, c2w: np.ndarray, K: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """World points for integer pixel coords `uv` (N, 2) as (u, v)."""
    d = depth[uv[:, 1], uv[:, 0]]
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * d
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * d
    cam = np.stack([x, y, d], axis=1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def pixel_grid(shape: tuple[int, int], stride: int) -> np.ndarray:
    vs, us = np.mgrid[0:shape[0]:stride, 0:shape[1]:stride]
    return np.stack([us.ravel(), vs.ravel()], axis=1)


def view_points(depth: np.ndarray, c2w: np.ndarray, K: np.ndarray, rgb=None,
                valid=None, stride: int = 2):
    """World points and colours for one view, after masking.

    `depth` should already be scaled into the target frame (multiply by the
    window's scale before calling). `valid` is an optional boolean mask at the
    depth resolution (for example the moving-object mask).
    """
    uv = pixel_grid(depth.shape, stride)
    ok = valid_depth(depth)[uv[:, 1], uv[:, 0]]
    if valid is not None:
        ok &= valid[uv[:, 1], uv[:, 0]]
    uv = uv[ok]
    pts = unproject(depth, c2w, K, uv)
    if rgb is not None:
        cols = rgb[uv[:, 1], uv[:, 0]]
    else:
        cols = np.full((len(uv), 3), 128, dtype=np.uint8)
    return pts, cols


def write_points_ply(path, pts: np.ndarray, cols: np.ndarray) -> None:
    """Binary PLY with float xyz and uchar rgb, the layout stage 5 reads."""
    pts = np.asarray(pts, dtype="<f4")
    cols = np.asarray(cols, dtype=np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)
