"""Start from a COLMAP reconstruction (`zipp images/ --init sparse/0`; the paper's Table 5(b)).  A standard
COLMAP sparse model (cameras / images / points3D, .txt or .bin) gives the poses, the camera (f, pp, lens
coefficients) and a depth map per image densified from its triangulated keypoints (log depth, Delaunay-linear inside
their hull, nearest outside; z-depth, or the range for 'fisheye').  Only registered images are refined.
COLMAP models: SIMPLE_PINHOLE / PINHOLE -> 'pinhole', SIMPLE_RADIAL / RADIAL / OPENCV -> 'opencv', OPENCV_FISHEYE ->
'fisheye' (with the valid image area of its frames: one camera)."""
import os
import struct
from types import SimpleNamespace

import numpy as np
import torch

from . import frame

# model id: (name, number of params)
MODELS = {0: ('SIMPLE_PINHOLE', 3), 1: ('PINHOLE', 4), 2: ('SIMPLE_RADIAL', 4), 3: ('RADIAL', 5), 4: ('OPENCV', 8),
          5: ('OPENCV_FISHEYE', 8)}
CAMERA = {'SIMPLE_PINHOLE': 'pinhole', 'PINHOLE': 'pinhole', 'SIMPLE_RADIAL': 'opencv', 'RADIAL': 'opencv',
          'OPENCV': 'opencv', 'OPENCV_FISHEYE': 'fisheye'}


def read_model(d):
    """-> cameras {id: (model, w, h, params)}, images {name: (qvec, tvec, camera id, xy (n,2), point3D ids (n,))},
    points {id: xyz}"""
    if os.path.exists(f'{d}/cameras.bin'):
        return _read_bin(d)
    cams, ims, pts = {}, {}, {}
    for ln in open(f'{d}/cameras.txt'):
        p = ln.split()
        if p and not ln.startswith('#'):
            cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array(p[4:], np.float64))
    rows = [ln.strip() for ln in open(f'{d}/images.txt') if not ln.startswith('#')]
    for a, b in zip(rows[0::2], rows[1::2]):
        a = a.split(maxsplit=9)
        xy = np.array(b.split(), np.float64).reshape(-1, 3)
        ims[a[9]] = (np.array(a[1:5], np.float64), np.array(a[5:8], np.float64), int(a[8]), xy[:, :2],
                     xy[:, 2].astype(np.int64))
    for ln in open(f'{d}/points3D.txt'):
        p = ln.split()
        if p and not ln.startswith('#'):
            pts[int(p[0])] = np.array(p[1:4], np.float64)
    return cams, ims, pts


def _read_bin(d):
    def rd(f, fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
    cams, ims, pts = {}, {}, {}
    with open(f'{d}/cameras.bin', 'rb') as f:
        for _ in range(rd(f, 'Q')[0]):
            cid, mid, w, h = rd(f, 'iiQQ')
            if mid not in MODELS:
                raise ValueError(f'COLMAP camera model id {mid}: supported are {", ".join(CAMERA)}')
            name, n = MODELS[mid]
            cams[cid] = (name, w, h, np.array(rd(f, 'd' * n)))
    with open(f'{d}/images.bin', 'rb') as f:
        for _ in range(rd(f, 'Q')[0]):
            v = rd(f, 'idddddddi')
            name = b''.join(iter(lambda: f.read(1), b'\x00')).decode()
            n = rd(f, 'Q')[0]
            xy = np.frombuffer(f.read(24 * n), dtype=[('x', '<f8'), ('y', '<f8'), ('id', '<i8')])
            ims[name] = (np.array(v[1:5]), np.array(v[5:8]), v[8], np.stack([xy['x'], xy['y']], 1), xy['id'].copy())
    with open(f'{d}/points3D.bin', 'rb') as f:
        for _ in range(rd(f, 'Q')[0]):
            v = rd(f, 'QdddBBBdQ')
            f.read(8 * v[8])
            pts[v[0]] = np.array(v[1:4])
    return cams, ims, pts


def qvec2rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def lens(model, p):
    """COLMAP params -> fx, fy, cx, cy (continuous convention), the four lens coefficients (ZIPP's slots)"""
    if model == 'SIMPLE_PINHOLE':
        return p[0], p[0], p[1], p[2], (0, 0, 0, 0)
    if model == 'PINHOLE':
        return p[0], p[1], p[2], p[3], (0, 0, 0, 0)
    if model == 'SIMPLE_RADIAL':
        return p[0], p[0], p[1], p[2], (p[3], 0, 0, 0)
    if model == 'RADIAL':
        return p[0], p[0], p[1], p[2], (p[3], p[4], 0, 0)
    return p[0], p[1], p[2], p[3], tuple(p[4:8])          # OPENCV k1 k2 p1 p2 / OPENCV_FISHEYE k1 k2 k3 k4


def open_model(path, images, camera=None):
    """The COLMAP model in the folder `path` of the images in the folder `images`, checked.  camera: None = the lens
    model of the COLMAP cameras, 'pinhole' = without their distortion, 'opencv'.
    -> namespace(names, paths, cam (camera ids), camera, cams / ims / pts (read_model))"""
    if not isinstance(images, (str, os.PathLike)):
        raise ValueError('a COLMAP init needs the image folder COLMAP was run on, not a list of files')
    if not any(os.path.exists(f'{path}/cameras.{e}') for e in ('bin', 'txt')):
        raise FileNotFoundError(f'init: {path} is not a COLMAP model (no cameras.bin or cameras.txt)')
    cams, ims, pts = read_model(path)
    names = sorted(ims)
    used = {cams[ims[n][2]][0] for n in names}
    if used - set(CAMERA):
        raise ValueError(f'COLMAP camera model {", ".join(sorted(used - set(CAMERA)))}: supported are {", ".join(CAMERA)}')
    kinds = {CAMERA[u] for u in used}
    if 'fisheye' in kinds and (camera or len(kinds) > 1):
        raise ValueError('a COLMAP model with OPENCV_FISHEYE cameras: all its cameras must be fisheye, and `camera` cannot '
                         'be set')
    camera = camera or ('fisheye' if 'fisheye' in kinds else 'opencv' if 'opencv' in kinds else 'pinhole')
    paths = [os.path.join(images, n) for n in names]
    miss = [n for n, p in zip(names, paths) if not os.path.exists(p)]
    if miss:
        raise FileNotFoundError(f'{len(miss)} of the {len(names)} images of {path} are not in {images}, e.g. {miss[0]}: '
                                'give the image folder COLMAP was run on (its --image_path)')
    return SimpleNamespace(names=names, paths=paths, cam=[ims[n][2] for n in names], camera=camera, cams=cams, ims=ims,
                           pts=pts)


def init(model, frm, wh):
    """the initialization from an open_model() for its images of size wh (N,2): dict(T, K, Kinit, depth), as
    ZIPP.feedforward(), in frame px"""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import QhullError
    box, sxy = frm['box'].cpu().numpy(), frm['sxy'].cpu().numpy()
    Hf, Wf = frm['Hf'], frm['Wf']
    grid = np.stack(np.meshgrid(np.arange(Wf, dtype=np.float64), np.arange(Hf, dtype=np.float64)), -1).reshape(-1, 2)
    T, K, dist, depth = [], [], [], []
    for i, n in enumerate(model.names):
        q, t, cid, xy, pid = model.ims[n]
        size = model.cams[cid][1:3]
        if tuple(int(x) for x in wh[i]) != size:
            raise ValueError(f'{n} is {int(wh[i][0])} x {int(wh[i][1])} px, but {size[0]} x {size[1]} in the COLMAP model: '
                             'give the images COLMAP was run on')
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = qvec2rot(q), t
        fx, fy, cx, cy, k = lens(model.cams[cid][0], model.cams[cid][3])
        ok = pid >= 0
        if ok.sum() < 3:
            raise ValueError(f'{n}: fewer than 3 of the 3D points are observed in this image; the depth comes from the '
                             'tracks of the COLMAP model (points3D and the 2D points of images.txt)')
        Y = np.stack([model.pts[j] for j in pid[ok]]) @ w2c[:3, :3].T + w2c[:3, 3]
        d = np.linalg.norm(Y, axis=1) if model.camera == 'fisheye' else Y[:, 2]
        u = xy[ok] * sxy[i] - 0.5 + box[i, :2]               # COLMAP continuous px -> frame index px
        lv = np.log(np.maximum(d, 1e-6))
        try:
            f = LinearNDInterpolator(u, lv)(grid)
        except QhullError:                                   # all points on one line
            f = np.full(len(grid), np.nan)
        bad = ~np.isfinite(f)
        f[bad] = NearestNDInterpolator(u, lv)(grid[bad])
        T.append(w2c)
        K.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        dist.append(k)
        depth.append(np.exp(f).reshape(Hf, Wf))
    T = torch.tensor(np.stack(T), dtype=torch.float64, device='cuda')
    K = frame.k_to_frame(K, frm)
    if model.camera != 'pinhole':
        K[:, 2, 0], K[:, 2, 1], K[:, 0, 1], K[:, 1, 0] = torch.tensor(np.array(dist, np.float64), device='cuda').T
    return dict(T=T, K=K, Kinit=K, depth=torch.tensor(np.stack(depth), dtype=torch.float32, device='cuda'))

