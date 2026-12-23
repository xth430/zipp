"""Build the MegaDepth training store read by train/data.py.

Inputs
  --raw         the extracted MegaDepth v1 archive, i.e. the folder that holds
                phoenix/S6/zl548/MegaDepth_v1/<scene>/dense*/imgs/<name>.jpg and .../depths/<name>.h5
  --scene-info  D2-Net-style scene files <scene>.npz with image_paths, depth_paths, intrinsics (pinhole, pixel-corner
                convention), poses (world to camera) and overlap_matrix (fraction of shared SfM points)
Output, for every scene of the split and every image that has a depth map
  <out>/<scene>/images/<name>.jpg  the image at width 640 (area resize, JPEG quality 95; smaller images as they are)
  <out>/<scene>/depth/<name>.png   z-depth at the same size (nearest sample; float16 in a uint16 PNG, 0 = invalid)
  <out>/<scene>/meta.npz           names (S,), K (S,3,3) index convention at the stored size, w2c (S,4,4),
                                   overlap (S,S) symmetric with unit diagonal
Images are dropped when the depth map covers less than 5 % of the pixels, when image and depth sizes differ, or when
the principal point is not at the image center (intrinsics of another image size).
python -m train.prepare_megadepth --raw RAW --scene-info SCENE_INFO --out OUT [--workers 16]"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import h5py
import numpy as np

from train.resample import nearest_index

WIDTH = 640          # stored image width
MIN_VALID = 0.05     # minimum fraction of pixels with depth
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits', 'megadepth.json')


def convert(job):
    """one image + depth map -> stored files; returns its K at the stored size, or None when the image is dropped"""
    raw, out, name, depth_path, image_file, K = job
    folder = os.path.dirname(os.path.dirname(depth_path))
    img = cv2.imread(f'{raw}/{folder}/imgs/{image_file}', cv2.IMREAD_COLOR)
    try:
        with h5py.File(f'{raw}/{depth_path}', 'r') as f:
            depth = np.array(f['depth'], dtype=np.float32)
    except OSError:
        return None
    if img is None or img.shape[:2] != depth.shape:
        return None
    H, W = depth.shape
    if abs(2 * K[0, 2] - W) > 0.02 * W or abs(2 * K[1, 2] - H) > 0.02 * H:
        return None
    depth[~np.isfinite(depth) | (depth < 0)] = 0
    if W > WIDTH:
        h, w = int(round(H * WIDTH / W)), WIDTH
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        depth = depth[nearest_index(H, h)][:, nearest_index(W, w)]
    h, w = depth.shape
    if (depth > 0).mean() < MIN_VALID:
        return None
    cv2.imwrite(f'{out}/images/{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f'{out}/depth/{name}.png', depth.astype(np.float16).view(np.uint16))
    K = K.copy()
    K[0] *= w / W
    K[1] *= h / H
    K[:2, 2] -= 0.5                                   # pixel-corner -> index convention
    return K


def prepare_scene(raw, scene_info, out, scene, pool):
    info = np.load(f'{scene_info}/{scene}.npz', allow_pickle=True)      # object arrays (paths)
    ids = [i for i, p in enumerate(info['image_paths']) if p is not None]
    names = [os.path.splitext(os.path.basename(info['image_paths'][i]))[0] for i in ids]
    os.makedirs(f'{out}/{scene}/images', exist_ok=True)
    os.makedirs(f'{out}/{scene}/depth', exist_ok=True)
    jobs = [(raw, f'{out}/{scene}', nm, info['depth_paths'][i], os.path.basename(info['image_paths'][i]),
             np.array(info['intrinsics'][i], dtype=np.float64)) for i, nm in zip(ids, names)]
    Ks = list(pool.map(convert, jobs, chunksize=8))
    keep = [k for k, K in enumerate(Ks) if K is not None]
    if not keep:
        raise FileNotFoundError(f'{scene}: no usable image and depth map under {raw} (docs/training.md)')
    sel = [ids[k] for k in keep]
    O = info['overlap_matrix'][np.ix_(sel, sel)].astype(np.float32)
    O = np.maximum(np.maximum(O, O.T), 0)
    np.fill_diagonal(O, 1)
    np.savez(f'{out}/{scene}/meta.npz', names=np.array([names[k] for k in keep]), K=np.stack([Ks[k] for k in keep]),
             w2c=np.stack([np.array(info['poses'][i], dtype=np.float64) for i in sel]), overlap=O)
    return len(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', required=True, help='folder of the extracted MegaDepth_v1.tar.gz')
    ap.add_argument('--scene-info', required=True, help='folder of the D2-Net-style <scene>.npz files')
    ap.add_argument('--out', required=True, help='store to write')
    ap.add_argument('--split', default=SPLIT, help='scene list')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for e in json.load(open(args.split)):
            if os.path.exists(f'{args.out}/{e["scene"]}/meta.npz'):     # written last: the scene is complete
                continue
            n = prepare_scene(args.raw, args.scene_info, args.out, e['scene'], pool)
            print(f'{e["scene"]}: {n} views' + ('' if n == e['n'] else f' (the split lists {e["n"]})'), flush=True)


if __name__ == '__main__':
    main()
