"""Pixel-center resampling shared by the training loader (train/data.py) and the store builders (train/prepare_*.py)."""
import numpy as np


def nearest_index(n_src, n_dst):
    """source index under each of n_dst pixel centers"""
    return np.minimum(n_src - 1, np.floor((np.arange(n_dst) + 0.5) * n_src / n_dst).astype(np.int64))


def resample_depth(d, nh, nw, tau=0.05):
    """(H,W) z-depth (0 invalid) -> (nh,nw) at the exact target pixel centers: bilinear on inverse depth where the 4
    neighbors are valid and agree within tau, else nearest"""
    H, W = d.shape
    if (H, W) == (nh, nw):
        return d.astype(np.float32, copy=True)
    ys = (np.arange(nh) + 0.5) * H / nh - 0.5
    xs = (np.arange(nw) + 0.5) * W / nw - 0.5
    y0 = np.clip(np.floor(ys), 0, H - 2).astype(np.int64)
    x0 = np.clip(np.floor(xs), 0, W - 2).astype(np.int64)
    wy = np.clip(ys - y0, 0, 1)[:, None]
    wx = np.clip(xs - x0, 0, 1)[None, :]
    st = np.stack([d[y0[:, None], x0[None]], d[y0[:, None], x0[None] + 1], d[y0[:, None] + 1, x0[None]],
                   d[y0[:, None] + 1, x0[None] + 1]]).astype(np.float64)
    ok = (st > 0).all(0) & (st.max(0) < st.min(0) * (1 + tau))
    inv = 1.0 / np.where(st > 0, st, 1.0)
    iv = inv[0] * (1 - wy) * (1 - wx) + inv[1] * (1 - wy) * wx + inv[2] * wy * (1 - wx) + inv[3] * wy * wx
    near = d[nearest_index(H, nh)][:, nearest_index(W, nw)]
    return np.where(ok, 1.0 / np.maximum(iv, 1e-12), near).astype(np.float32)


def scale_K(K, sx, sy):
    """intrinsics (index convention) after resizing the image by (sx, sy)"""
    K = K.copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K
