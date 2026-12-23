"""Benchmark runner for unordered image sets: ETH3D (25 scenes), Texture-Poor SfM (840 bags), Eyeful Tower raw (all
views, OPENCV), Tanks and Temples Courthouse (all frames, OPENCV).  One result file per scene: <out>/<scene>.npz
(finished scenes are skipped).

python -m eval.run_unordered --set eth3d  --root ETH3D_ROOT  --out res/eth3d  [--gpu-decode] [--hr]
python -m eval.run_unordered --set tp840  --root TP_ROOT     --out res/tp840
python -m eval.run_unordered --set eyeful --root EYEFUL_ROOT --out res/eyeful [--scenes apartment]
python -m eval.run_unordered --set courthouse --root TNT_TRAIN_ROOT --out res/courthouse
(checkpoints: --ckpt / ZIPP_CKPT, --ff-ckpt / ZIPP_FF_CKPT; score with python -m eval.table; run from the repo root).
Every set uses the same settings except for the lens model (CAMERA); --hr turns on the high-resolution option (Config.hr).
--decode-first is the paper's timing protocol (computation starts from decoded images): the FF loader's decoding ends
before the prediction instead of overlapping it, and the file also stores t_load (decoding) and t_e2e (decoding +
prediction + refinement) in seconds."""
import argparse
import json
import os
import time

import numpy as np
import torch

from eval import datasets as DS
from zipp3d import backbones  # noqa: F401  (registers the other FF backbones)
from zipp3d import ZIPP, config, ff, frame, geometry
from zipp3d.runtime import log, setup_logging

# per benchmark: the lens model of its images (every other setting is a Config default)
CAMERA = {'eth3d': 'pinhole', 'tp840': 'pinhole', 'eyeful': 'opencv', 'courthouse': 'opencv'}


def run_item(zp, it, camera, gpu_decode=False, decode_first=False, **run_kw):
    """one item through load -> FF -> prepare -> run (run_kw: more arguments of ZIPP.run)
    -> ZIPP output, FF output, times (s) stored in the result file: t_method (+ t_load, t_e2e with decode_first)"""
    t_in = geometry.sync() if decode_first else None
    item = zp.load(it['paths'], gpu_decode)
    if decode_first:
        item['ff_src'].result()             # the FF loader, started in the background by zp.load
        t_dec = geometry.sync()
    ffo = zp.feedforward(item)
    t_ff = geometry.sync() if decode_first else None
    zp.prepare(item)
    K_gt = frame.k_to_frame(it['K'], item['frm']) if 'K' in it else None
    t0 = geometry.sync()
    o = zp.run(item, ffo, camera, it['cam'], K_gt=K_gt, **run_kw)
    tm = dict(t_method=geometry.sync() - t0)
    if decode_first:
        tm.update(t_load=t_dec - t_in, t_e2e=t_ff - t_in + tm['t_method'])
    return o, ffo, tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(CAMERA))
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--ff-backend', default=config.DEFAULT_FF, choices=sorted(ff.BACKENDS),
                    help='feed-forward model to start from (docs/backbones.md)')
    ap.add_argument('--gpu-decode', action='store_true',
                    help='decode the JPEGs with nvjpeg (the protocol of the paper\'s ETH3D rows; changes decoded pixels)')
    config.add_args(ap)
    ap.add_argument('--decode-first', action='store_true',
                    help='timing protocol of the paper: finish all image decoding before the prediction')
    a = ap.parse_args()
    setup_logging()
    scenes = a.scenes or {'eth3d': DS.ETH3D, 'tp840': DS.tp_scenes(a.root) if a.set == 'tp840' else None,
                          'eyeful': DS.EYEFUL, 'courthouse': DS.TNT}[a.set]
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), expected=list(scenes)), open(f'{a.out}/args.json', 'w'))     # expected: checked by eval.table
    zp = ZIPP(a.ckpt, ff_ckpt=a.ff_ckpt, config=config.from_args(a)).use_ff(a.ff_backend)
    gpu = torch.cuda.get_device_name(0)
    warm = True
    for sc in scenes:
        fn = f'{a.out}/{sc}.npz'
        if os.path.exists(fn):
            continue
        it = DS.LOADERS[a.set](a.root, sc)
        if warm:      # model loads, Triton / torch.compile warm-up outside the timed runs: an 8-view run
            sub = {k_: (v_[:8] if k_ in ('paths', 'cam', 'K') else v_) for k_, v_ in it.items()}
            try:
                run_item(zp, sub, CAMERA[a.set], a.gpu_decode)
            except ValueError as e:              # too few matches among these 8 views
                log.warning('warm-up failed: %s', repr(e)[:200])
            warm = False
        t0 = time.time()
        o, ffo, tm = run_item(zp, it, CAMERA[a.set], a.gpu_decode, a.decode_first)
        np.savez_compressed(fn, gt=it['w2c'], names=np.array(it['names']), gpu=gpu,
                            ff_T=geometry.proj_so3(ffo['T']).cpu().numpy(),
                            T=o['T'].cpu().numpy(), t_ff=float(ffo['t']),
                            info=json.dumps(o['info'], default=float), **tm)
        log.info('%s %d views  FF %.1f s  method %.1f s  (wall %.1f s)  %s', sc, len(it['paths']), ffo['t'],
                 tm['t_method'], time.time() - t0, json.dumps(o['info']['tim']))


if __name__ == '__main__':
    main()
