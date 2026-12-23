"""Build the CO3D v2 training store read by train/data.py.

Input
  --raw  the extracted CO3D v2 dataset: <category>/frame_annotations.jgz and
         <category>/<sequence>/{images, depths, depth_masks, masks}/
Output, for every sequence of the split, 50 frames evenly spaced over the capture
  <out>/<category>/<sequence>/images/<frame>.jpg  the image at width 640 (area resize, JPEG quality 95; smaller
                                                  images as they are); <frame> is the 6-digit frame number
  <out>/<category>/<sequence>/depth/<frame>.png   z-depth = depth map x scale_adjustment where the depth mask is set,
                                                  at the same size (nearest sample; float16 in a uint16 PNG,
                                                  0 = invalid)
  <out>/<category>/<sequence>/mask/<frame>.png    foreground probability x 255 (uint8)
  <out>/<category>/<sequence>/meta.npz            names (S,), K (S,3,3) index convention at the stored size,
                                                  w2c (S,4,4) OpenCV world to camera
python -m train.prepare_co3d --raw RAW --out OUT [--workers 16]"""
import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from train.resample import nearest_index

WIDTH = 640     # stored image width
FRAMES = 50     # frames per sequence
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits', 'co3d.json')


def opencv_camera(viewpoint, H, W):
    """PyTorch3D ndc_isotropic viewpoint -> K (pixel-corner convention, full size) and w2c (OpenCV axes)"""
    if viewpoint.get('intrinsics_format') != 'ndc_isotropic':
        raise ValueError('the annotations are not those of CO3D v2')
    R = np.array(viewpoint['R'], dtype=np.float64)
    T = np.array(viewpoint['T'], dtype=np.float64)
    R[:, :2] *= -1
    T[:2] *= -1
    w2c = np.eye(4)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = T
    s = min(H, W) / 2.0
    fx, fy = np.array(viewpoint['focal_length']) * s
    cx, cy = W / 2.0 - viewpoint['principal_point'][0] * s, H / 2.0 - viewpoint['principal_point'][1] * s
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), w2c


def read(path):
    """a single-channel image file as stored"""
    x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if x is None:
        raise FileNotFoundError(f'{path}: missing or unreadable')
    return x[..., 0] if x.ndim == 3 else x


def prepare_sequence(job):
    raw, out, frames = job
    for sub in ('images', 'depth', 'mask'):
        os.makedirs(f'{out}/{sub}', exist_ok=True)
    names, Ks, w2cs = [], [], []
    for f in frames:
        H, W = f['image']['size']
        K, w2c = opencv_camera(f['viewpoint'], H, W)
        img = cv2.imread(f'{raw}/{f["image"]["path"]}', cv2.IMREAD_COLOR)
        depth = read(f'{raw}/{f["depth"]["path"]}').view(np.float16).astype(np.float32) * f['depth']['scale_adjustment']
        depth_mask = read(f'{raw}/{f["depth"]["mask_path"]}')
        fg = read(f'{raw}/{f["mask"]["path"]}')
        if img is None:
            raise FileNotFoundError(f'{raw}/{f["image"]["path"]}: missing or unreadable')
        assert img.shape[:2] == depth.shape == depth_mask.shape == (H, W), f['image']['path']
        depth = np.where((depth_mask > 0) & np.isfinite(depth) & (depth > 0), depth, 0)
        h, w = (int(round(H * WIDTH / W)), WIDTH) if W > WIDTH else (H, W)
        if (h, w) != (H, W):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_AREA)
            depth = depth[nearest_index(H, h)][:, nearest_index(W, w)]
        K[0] *= w / W
        K[1] *= h / H
        K[:2, 2] -= 0.5                               # pixel-corner -> index convention
        name = f'{f["frame_number"]:06d}'
        cv2.imwrite(f'{out}/images/{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f'{out}/depth/{name}.png', depth.astype(np.float16).view(np.uint16))
        cv2.imwrite(f'{out}/mask/{name}.png', fg.astype(np.uint8))
        names.append(name)
        Ks.append(K)
        w2cs.append(w2c)
    np.savez(f'{out}/meta.npz', names=np.array(names), K=np.stack(Ks), w2c=np.stack(w2cs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw', required=True, help='CO3D v2 root (one folder per category)')
    ap.add_argument('--out', required=True, help='store to write')
    ap.add_argument('--split', default=SPLIT, help='sequence list')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    wanted = {}
    for e in json.load(open(args.split)):
        wanted.setdefault(e['cat'], set()).add(e['seq'])
    with ProcessPoolExecutor(args.workers) as pool:
        for cat, seqs in wanted.items():
            per = {s: [] for s in seqs}
            for f in json.loads(gzip.open(f'{args.raw}/{cat}/frame_annotations.jgz').read()):
                if f['sequence_name'] in per:
                    per[f['sequence_name']].append(f)
            jobs = []
            for s, fl in sorted(per.items()):
                if os.path.exists(f'{args.out}/{cat}/{s}/meta.npz'):     # written last: the sequence is complete
                    continue
                if not fl:
                    raise FileNotFoundError(f'{cat}/{s}: not in frame_annotations.jgz')
                fl.sort(key=lambda f: f['frame_number'])
                ids = np.unique(np.round(np.linspace(0, len(fl) - 1, FRAMES)).astype(int))
                jobs.append((args.raw, f'{args.out}/{cat}/{s}', [fl[i] for i in ids]))
            for done in pool.map(prepare_sequence, jobs):
                print(done, flush=True)


if __name__ == '__main__':
    main()
