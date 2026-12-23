"""Export the result of zipp3d.refine.

    export.save(out, 'out/')          # result.npz, sparse/0 (COLMAP model) and points.ply
    xyz, idx = export.points(out)     # the refined sparse points (world) and the query of each

Pixel conventions: the result is in original image pixels with the center of the top-left pixel at (0, 0) (OpenCV);
COLMAP puts it at (0.5, 0.5), so the principal point is written as (cx + 0.5, cy + 0.5).  Poses are world-to-camera in
both.  Pinhole / OpenCV cameras."""
import os
import shutil
import struct

import numpy as np


def points(out, initial=False):
    """The refined sparse points: every query pixel (a distorted pixel for 'opencv') unprojected at its refined z-depth
    with its camera.  initial: the same points before refinement (the initial cameras and depths, keys ff_*).
    -> xyz (P,3) fp64 world, query index (P,) of each point (left out: queries without a match, whose depth
    was not refined, and those without a defined point, e.g. outside the invertible domain of the lens model)"""
    import torch
    from . import cameras
    f = 'ff_' if initial else ''
    v = np.asarray(out['query_view'])
    K = lens_K(out, f)
    px = 'query_gs_px' if 'query_gs_px' in out and not initial else 'query_px'       # rolling shutter: the corrected pixel
    px, d = (torch.as_tensor(np.asarray(out[k], np.float64)) for k in (px, f + 'query_depth'))
    Pc = cameras.unproject(px, d, K[v])[0].numpy()
    T = np.asarray(out[f + 'w2c'], np.float64)[v]
    xyz = np.einsum('mji,mj->mi', T[:, :3, :3], Pc - T[:, :3, 3])
    idx = np.nonzero(np.isfinite(xyz).all(1) & (np.asarray(out['query_matches']) > 0))[0]
    return xyz[idx], idx


def lens_K(out, f=''):
    """K (N,3,3) torch fp64 with the distortion coefficients in the slots of cameras.py; f = 'ff_': before refinement"""
    import torch
    K = np.array(out[f + 'K'], np.float64)
    K[:, 2, 0], K[:, 2, 1], K[:, 0, 1], K[:, 1, 0] = np.asarray(out[f + 'dist'], np.float64).T
    return torch.as_tensor(K)


def colors(paths, view, px):
    """RGB (n,3) uint8 of the pixels px (n,2) of the images paths[view] (nearest pixel; images read as stored)"""
    from PIL import Image
    from .frame import to_rgb
    rgb = np.zeros((len(view), 3), np.uint8)
    for i in np.unique(view):
        with Image.open(paths[i]) as im:
            a = np.asarray(to_rgb(im))
        m = view == i
        x, y = np.rint(px[m]).astype(np.int64).T
        rgb[m] = a[y.clip(0, a.shape[0] - 1), x.clip(0, a.shape[1] - 1)]
    return rgb


def write_colmap(folder, out, xyz, idx, rgb):
    """COLMAP model (cameras.bin, images.bin, points3D.bin) of a result, in original image pixels.

    Cameras: one per camera id and image size, PINHOLE (fx fy cx cy) when the result has no lens distortion, else
    OPENCV (fx fy cx cy k1 k2 p1 p2); the principal point in COLMAP's convention (+0.5, see the module docstring).
    Images: ids from 1, in the order of the result.
    Points: xyz / rgb with error 0, each observed once, at its query pixel."""
    from PIL import Image
    from scipy.spatial.transform import Rotation
    os.makedirs(folder, exist_ok=True)
    K, dist, T = (np.asarray(out[k], np.float64) for k in ('K', 'dist', 'w2c'))
    wh = []
    for p in out['paths']:
        with Image.open(p) as im:
            wh.append(im.size)
    par = np.concatenate([wh, K[:, [0, 1], [0, 1]], K[:, :2, 2] + 0.5, dist], 1)
    model, par = (4, par) if dist.any() else (1, par[:, :6])          # COLMAP's ids of OPENCV and PINHOLE
    _, first, cid = np.unique(np.column_stack([out['cam'], wh]), axis=0, return_index=True, return_inverse=True)
    cid = cid.reshape(-1)
    with open(f'{folder}/cameras.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(first)))
        for i, c in enumerate(par[first]):
            f.write(struct.pack(f'<iiQQ{len(c) - 2}d', i + 1, model, int(c[0]), int(c[1]), *c[2:]))
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat(canonical=True)[:, [3, 0, 1, 2]]       # qw first, as COLMAP
    view = np.asarray(out['query_view'])[idx]             # ascending
    p2 = np.zeros(len(idx), [('xy', '<f8', 2), ('id', '<i8')])          # each point is observed at its query pixel
    p2['xy'], p2['id'] = np.asarray(out.get('query_gs_px', out['query_px']))[idx] + 0.5, np.arange(1, len(idx) + 1)
    with open(f'{folder}/images.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(T)))
        for i, name in enumerate(out['names']):
            f.write(struct.pack('<i7di', i + 1, *q[i], *T[i, :3, 3], cid[i] + 1) + str(name).encode() + b'\0')
            f.write(struct.pack('<Q', (view == i).sum()) + p2[view == i].tobytes())
    a = np.zeros(len(xyz), [('id', '<u8'), ('xyz', '<f8', 3), ('rgb', 'u1', 3), ('error', '<f8'), ('length', '<u8'),
                            ('image', '<i4'), ('p2', '<i4')])
    a['id'], a['xyz'], a['rgb'] = p2['id'], xyz, rgb
    a['length'], a['image'], a['p2'] = 1, view + 1, np.arange(len(view)) - np.searchsorted(view, view)
    with open(f'{folder}/points3D.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(a)) + a.tobytes())


def write_ply(path, xyz, rgb):
    """binary little-endian PLY point cloud: x y z (float32), red green blue (uchar)"""
    a = np.empty(len(xyz), [(k, '<f4') for k in 'xyz'] + [(k, 'u1') for k in ('red', 'green', 'blue')])
    a['x'], a['y'], a['z'] = np.asarray(xyz, np.float32).T
    a['red'], a['green'], a['blue'] = np.asarray(rgb, np.uint8).T
    prop = ''.join(f'property float {k}\n' for k in 'xyz') + ''.join(f'property uchar {k}\n' for k in a.dtype.names[3:])
    with open(path, 'wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n{prop}end_header\n'.encode())
        f.write(a.tobytes())


def make_folder(folder):
    """create the output folder; refuse one that holds a reconstruction other than a result of ZIPP"""
    old = f'{folder}/sparse/0'
    ours = {'cameras.bin', 'images.bin', 'points3D.bin', 'points3D.ply'}         # the .ply: added by 3DGS code
    if os.path.exists(old) and not (os.path.exists(f'{folder}/result.npz') and ours.issuperset(os.listdir(old))):
        raise FileExistsError(f'{old} holds another reconstruction: choose a new output folder')
    os.makedirs(folder, exist_ok=True)


def save(out, folder):
    """write the result of zipp3d.refine to a folder, as the zipp command does: result.npz, sparse/0 (COLMAP model)
    and points.ply (a fisheye result: result.npz only)"""
    import json
    from .runtime import log
    fish = out['info']['camera'] == 'fisheye'
    make_folder(folder)
    rgb = colors(out['paths'], out['query_view'], out['query_px'])
    xyz, idx = (None, None) if fish else points(out)
    np.savez(f'{folder}/result.npz', names=np.array(out['names']), query_rgb=rgb,
             paths=np.array([os.path.relpath(os.path.realpath(p), os.path.realpath(folder)) for p in out['paths']]),
             info=json.dumps(out['info'], default=float), **({} if fish else dict(points=xyz)),
             **{k: out[k] for k in ('cam', 'w2c', 'K', 'dist', 'query_view', 'query_px', 'query_depth', 'query_matches',
                                    'ff_w2c', 'ff_K', 'ff_dist', 'ff_query_depth', 'query_gs_px') if k in out})
    shutil.rmtree(f'{folder}/sparse/0', ignore_errors=True)       # an earlier result, see make_folder
    e = out['info']['reproj_px']
    log.info('%d images refined; median reprojection error %.2f px -> %.2f px (image long side scaled to 518 px)',
             len(out['names']), e['initial'], e['refined'])
    if fish:
        if os.path.exists(f'{folder}/points.ply'):
            os.remove(f'{folder}/points.ply')
        log.info('written to %s: result.npz only (COLMAP and PLY export: pinhole and OpenCV cameras)', folder)
    else:
        write_colmap(f'{folder}/sparse/0', out, xyz, idx, rgb[idx])
        write_ply(f'{folder}/points.ply', xyz, rgb[idx])
        log.info('written to %s: result.npz, sparse/0 (COLMAP), points.ply', folder)
        log.info('compare before and after with: zipp-view %s', folder)
