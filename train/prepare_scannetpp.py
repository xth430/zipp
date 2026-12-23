"""Build the ScanNet++ training store read by train/data.py (DSLR images, depth rendered from the laser-scan mesh).

Input
  --raw  the ScanNet++ data root; per scene
         <scene>/dslr/resized_undistorted_images/<name>.JPG     undistorted DSLR images
         <scene>/dslr/nerfstudio/transforms_undistorted.json    their pinhole intrinsics and poses
         <scene>/dslr/colmap/images.txt                         the same poses in the frame of the mesh
         <scene>/scans/mesh_aligned_0.05.ply                    the mesh
Output, for every scene of the split, its frames that are not marked bad (at most 400, evenly spaced by file name)
  <out>/<scene>/images/<name>.jpg  the image at width 640 (area resize, JPEG quality 95)
  <out>/<scene>/depth/<name>.png   z-depth of the mesh, rendered at full size by ray casting and resampled to the
                                   stored pixel centers (float16 in a uint16 PNG, 0 = invalid)
  <out>/<scene>/meta.npz           names (S,), K (S,3,3) at the stored size, w2c (S,4,4) OpenCV world to camera,
                                   overlap (S,S) covisibility from depth
Needs open3d (ray casting).  The trainer reads the full-size images from --raw as well (train.train --spp-orig).
python -m train.prepare_scannetpp --raw RAW --out OUT"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d

from train.resample import nearest_index, resample_depth, scale_K

WIDTH = 640           # stored image width
MAX_VIEWS = 400       # views kept per scene
MAX_DEPTH = 1000.0    # meters
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits', 'scannetpp.json')


def colmap_c2w(path):
    """COLMAP images.txt -> {image name: camera-to-world (4,4)}"""
    out = {}
    lines = [ln for ln in open(path).read().rstrip().splitlines() if not ln.startswith('#')]
    for ln in lines[::2]:                              # every other line lists the 2D points
        p = ln.split()
        w, x, y, z = np.array(p[1:5], dtype=np.float64) / np.linalg.norm(np.array(p[1:5], dtype=np.float64))
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ np.array(p[5:8], dtype=np.float64)
        out[p[9]] = c2w
    return out


class MeshDepth:
    """z-depth of a scene's mesh in its undistorted DSLR cameras.  The mesh lives in the COLMAP frame, which is a
    fixed rigid transform away from the frame of the nerfstudio poses; a frame without a COLMAP pose is placed with
    that transform."""

    def __init__(self, scene_dir, meta):
        self.colmap = colmap_c2w(f'{scene_dir}/dslr/colmap/images.txt')
        ref = next(f for f in meta['frames'] + meta.get('test_frames', []) if f['file_path'] in self.colmap)
        self.to_mesh = self.colmap[ref['file_path']] @ np.linalg.inv(np.array(ref['transform_matrix']) @ GL_TO_CV)
        mesh = o3d.io.read_triangle_mesh(f'{scene_dir}/scans/mesh_aligned_0.05.ply')
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        H, W = int(meta['h']), int(meta['w'])
        v, u = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        d = np.stack([(u.reshape(-1) - meta['cx']) / meta['fl_x'], (v.reshape(-1) - meta['cy']) / meta['fl_y'],
                      np.ones(H * W)], -1)
        self.dirs = d / np.linalg.norm(d, axis=-1, keepdims=True)       # unit rays in the camera frame
        self.shape = H, W

    def __call__(self, frame):
        c2w = self.colmap.get(frame['file_path'])
        if c2w is None:
            c2w = self.to_mesh @ np.array(frame['transform_matrix']) @ GL_TO_CV
        rays = np.concatenate([np.broadcast_to(c2w[:3, 3], self.dirs.shape), self.dirs @ c2w[:3, :3].T], -1)
        dist = self.scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))['t_hit'].numpy()
        dist = np.where(np.isfinite(dist) & (dist > 0), dist, 0).astype(np.float32)
        return (dist.astype(np.float64) * self.dirs[:, 2]).astype(np.float32).reshape(self.shape)


def covisibility(depth, K, w2c, npts=300, tau=0.05, seed=0):
    """depth (S,h,w), K (S,3,3), w2c (S,4,4) -> (S,S) float16: the fraction of npts random valid pixels of view i
    that land in view j at a consistent depth, symmetrized by the minimum"""
    n, h, w = depth.shape
    rng = np.random.default_rng(seed)
    F = np.zeros((n, n), np.float32)
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    for i in range(n):
        vv, uu = np.nonzero(depth[i] > 0)
        if vv.size < 10:
            continue
        sel = rng.choice(vv.size, min(npts, vv.size), replace=False)
        u, v = uu[sel].astype(np.float64), vv[sel].astype(np.float64)
        z = depth[i][vv[sel], uu[sel]].astype(np.float64)
        xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * z, (v - K[i, 1, 2]) / K[i, 1, 1] * z, z], 1)
        X = (xc - t[i]) @ R[i]
        Xc = np.einsum('nij,mj->nmi', R, X) + t[:, None]
        zz = Xc[..., 2]
        ui = np.round(K[:, None, 0, 0] * Xc[..., 0] / np.maximum(zz, 1e-9) + K[:, None, 0, 2]).astype(np.int64)
        vi = np.round(K[:, None, 1, 1] * Xc[..., 1] / np.maximum(zz, 1e-9) + K[:, None, 1, 2]).astype(np.int64)
        inb = (zz > 1e-6) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        dj = depth[np.arange(n)[:, None], np.clip(vi, 0, h - 1), np.clip(ui, 0, w - 1)]
        F[i] = (inb & (dj > 0) & (np.abs(zz - dj) < tau * zz)).mean(1)
    O = np.minimum(F, F.T)
    np.fill_diagonal(O, 1.0)
    return O.astype(np.float16)


def prepare_scene(raw, out, scene):
    src = f'{raw}/{scene}'
    meta = json.load(open(f'{src}/dslr/nerfstudio/transforms_undistorted.json'))
    K_full = np.array([[meta['fl_x'], 0, meta['cx']], [0, meta['fl_y'], meta['cy']], [0, 0, 1]], dtype=np.float64)
    frames = sorted((f for f in meta['frames'] if not f.get('is_bad', False)), key=lambda f: f['file_path'])
    if len(frames) > MAX_VIEWS:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, MAX_VIEWS).round().astype(int)]
    render = MeshDepth(src, meta)
    os.makedirs(f'{out}/{scene}/images', exist_ok=True)
    os.makedirs(f'{out}/{scene}/depth', exist_ok=True)
    H, W = render.shape
    h, w = int(round(H * WIDTH / W)), WIDTH
    names, w2cs, low = [], [], []
    for f in frames:
        img = cv2.imread(f'{src}/dslr/resized_undistorted_images/{f["file_path"]}', cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (H, W):
            continue
        depth = render(f)
        depth = resample_depth(np.where(depth < MAX_DEPTH, depth, 0), h, w)
        name = os.path.splitext(f['file_path'])[0]
        cv2.imwrite(f'{out}/{scene}/images/{name}.jpg', cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f'{out}/{scene}/depth/{name}.png', depth.astype(np.float16).view(np.uint16))
        names.append(name)
        w2cs.append(np.linalg.inv(np.array(f['transform_matrix'], dtype=np.float64) @ GL_TO_CV))
        low.append(depth.astype(np.float16)[nearest_index(h, h // 4)][:, nearest_index(w, w // 4)])
    if not names:
        raise FileNotFoundError(f'{scene}: no usable image under {raw} (docs/training.md)')
    K = scale_K(K_full, w / W, h / H)
    w2c = np.stack(w2cs)
    K_low = scale_K(K, (w // 4) / w, (h // 4) / h)       # covisibility is computed at a quarter of the stored size
    overlap = covisibility(np.stack(low).astype(np.float32), np.stack([K_low] * len(names)), w2c)
    np.savez(f'{out}/{scene}/meta.npz', names=np.array(names), K=np.stack([K] * len(names)), w2c=w2c, overlap=overlap)
    return len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', required=True, help='ScanNet++ data root (one folder per scene)')
    ap.add_argument('--out', required=True, help='store to write')
    ap.add_argument('--split', default=SPLIT, help='scene list')
    args = ap.parse_args()
    for e in json.load(open(args.split)):
        if os.path.exists(f'{args.out}/{e["scene"]}/meta.npz'):         # written last: the scene is complete
            continue
        n = prepare_scene(args.raw, args.out, e['scene'])
        print(f'{e["scene"]}: {n} views' + ('' if n == e['n'] else f' (the split lists {e["n"]})'), flush=True)


if __name__ == '__main__':
    main()
