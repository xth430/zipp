"""Video benchmark runner (BLASt3R protocol): TUM RGB-D fr1 (9 sequences) and ETH3D-SLAM (8 sequences), every
4th frame, treated as an unordered set with one camera per sequence.
Items: 'tum:<seq>:cal' (frames undistorted with the published fr1 model, GT K fixed), 'tum:<seq>:unc' (raw frames,
OPENCV self-calibration), 'e3s:<seq>:cal' (GT K).  Metric: ATE RMSE (cm), BLASt3R protocol (metrics.ate).

python -m eval.run_video --tum-root TUM_ROOT --e3s-root ETH3D_SLAM_ROOT --work WORK_DIR --out res/video \
    --items tum:desk:cal tum:desk:unc e3s:plant_1:cal ...      (default: all 26 items)
--decode-first: the paper's timing protocol, as in eval.run_unordered (also stores t_load and t_e2e)."""
import argparse
import json
import os

import numpy as np
import torch

from eval import metrics
from eval.run_unordered import run_item
from zipp3d import ZIPP, config, geometry
from zipp3d.runtime import log, setup_logging

TUM_SEQS = ['360', 'desk', 'desk2', 'floor', 'plant', 'room', 'rpy', 'teddy', 'xyz']
E3S_SEQS = ['cables_1', 'camera_shake_1', 'einstein_1', 'plant_1', 'plant_2', 'sofa_1', 'table_3', 'table_7']
ITEMS = [f'tum:{s}:cal' for s in TUM_SEQS] + [f'tum:{s}:unc' for s in TUM_SEQS] + [f'e3s:{s}:cal' for s in E3S_SEQS]
K_FR1 = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.]])       # published fr1 calibration
D_FR1 = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def _rows(f):
    return [ln.split() for ln in open(f) if ln.strip() and not ln.startswith('#')]


def _assoc(ts, gt, tol):
    j = np.searchsorted(gt[:, 0], ts).clip(1, len(gt) - 1)
    j = np.where(np.abs(gt[j - 1, 0] - ts) < np.abs(gt[j, 0] - ts), j - 1, j)
    return j, np.abs(gt[j, 0] - ts) < tol


def load_item(name, tum_root, e3s_root, work, stride=4):
    """-> dict(paths of the stride-4 input frames, cam, K (calibrated items: continuous convention, original px),
    t_in / t_gt / c_gt for the ATE, period = the native frame period (median step of all frame timestamps))"""
    ds, seq, cal = name.split(':')
    if ds == 'tum':
        d = f'{tum_root}/rgbd_dataset_freiburg1_{seq}'
        K = K_FR1.copy()
    else:
        d = f'{e3s_root}/{seq}'
        fx, fy, cx, cy = map(float, open(f'{d}/calibration.txt').read().split()[:4])
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    rgb = _rows(f'{d}/rgb.txt')
    gt = np.array([[float(x) for x in r[:8]] for r in _rows(f'{d}/groundtruth.txt')])
    sel = np.arange(0, len(rgb), stride)
    paths = [f'{d}/{rgb[i][1]}' for i in sel]
    if ds == 'tum' and cal == 'cal':
        paths = undistort_tum(paths, f'{work}/tum_undist/{seq}')
    K[0, 2] += 0.5            # index convention -> continuous convention (frame.k_to_frame)
    K[1, 2] += 0.5
    ts_all = np.array([float(r[0]) for r in rgb])
    tsf = np.array([float(os.path.splitext(os.path.basename(r[1]))[0]) for r in rgb])   # file-name timestamps
    j8, ok8 = _assoc(ts_all, gt, 0.08)
    it = dict(paths=paths, cam=[0] * len(paths), t_in=tsf[sel], t_gt=tsf[ok8], c_gt=gt[j8[ok8], 1:4],
              period=float(np.median(np.diff(tsf))))
    if cal == 'cal':
        it['K'] = np.repeat(K[None], len(paths), 0)
    return it


def undistort_tum(paths, od):
    """TUM fr1 frames undistorted with the published model (cv2.undistort, K kept), cached in od"""
    import cv2
    os.makedirs(od, exist_ok=True)
    out = []
    for p in paths:
        q = f'{od}/{os.path.basename(p)}'
        if not os.path.exists(q):
            cv2.imwrite(q, cv2.undistort(cv2.imread(p), K_FR1, D_FR1, None, K_FR1))
        out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', nargs='+', default=ITEMS)
    ap.add_argument('--tum-root', default=None)
    ap.add_argument('--e3s-root', default=None)
    ap.add_argument('--work', required=True, help='cache of the undistorted TUM frames')
    ap.add_argument('--out', required=True)
    config.add_args(ap)
    ap.add_argument('--rolling-shutter', action='store_true',
                    help='fit a rolling-shutter readout per camera (frame timestamps)')
    ap.add_argument('--decode-first', action='store_true',
                    help='timing protocol of the paper: finish all image decoding before the prediction')
    a = ap.parse_args()
    for ds, root in (('tum', a.tum_root), ('e3s', a.e3s_root)):
        if root is None and any(x.startswith(ds + ':') for x in a.items):
            ap.error(f'--{ds}-root is needed for the {ds}:* items')
    setup_logging()
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), set='video', expected=list(a.items)), open(f'{a.out}/args.json', 'w'))
    zp = None
    gpu = torch.cuda.get_device_name(0)
    for name in a.items:
        fn = f'{a.out}/{name.replace(":", "_")}.npz'
        if os.path.exists(fn):
            continue
        it = load_item(name, a.tum_root, a.e3s_root, a.work)
        camera = 'pinhole' if 'K' in it else 'opencv'
        rs = dict(timestamps=it['t_in'], frame_period=it['period']) if a.rolling_shutter else {}
        if zp is None:
            zp = ZIPP(a.ckpt, ff_ckpt=a.ff_ckpt, config=config.from_args(a))
            for m in ('pinhole', 'opencv'):          # warm-up (compile, Triton) on 8 frames of the first item
                sub = {k: v[:8] for k, v in it.items() if k in ('paths', 'cam') or (k == 'K' and m == 'pinhole')}
                run_item(zp, sub, m, **(dict(rs, timestamps=it['t_in'][:8]) if rs else {}))
        o, ffo, tm = run_item(zp, it, camera, decode_first=a.decode_first, **rs)
        T = o['T'].cpu().numpy()
        ff_T = geometry.proj_so3(ffo['T']).cpu().numpy()
        ate, ate_ff = (metrics.ate(x, it['t_in'], it['t_gt'], it['c_gt']) for x in (T, ff_T))
        np.savez_compressed(fn, T=T, ff_T=ff_T, ate=ate, ate_ff=ate_ff,
                            t_ff=float(ffo['t']), gpu=gpu, info=json.dumps(o['info'], default=float), **tm)
        log.info('%s %d frames  ATE %.3f cm (FF %.3f)  FF %.1f s  method %.1f s', name, len(it['paths']), ate, ate_ff,
                 ffo['t'], tm['t_method'])


if __name__ == '__main__':
    main()
