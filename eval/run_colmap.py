"""The paper's ETH3D COLMAP row (Table 5(b)): ZIPP started from one COLMAP model per scene (zipp3d/colmap.py), with the
dataset's undistorted-image camera (pinhole).

python -m eval.run_colmap --eth3d-root ETH3D --models COLMAP_MODELS --hr --out res/eth3d_colmap
    (score with python -m eval.table, registered pairs)"""
import argparse
import json
import os

import numpy as np

from eval import datasets
from zipp3d import ZIPP, config
from zipp3d.runtime import log, setup_logging


def main():
    ap = argparse.ArgumentParser(description="ZIPP from COLMAP on ETH3D (the paper's Table 5(b))")
    ap.add_argument('--eth3d-root', required=True, help='ETH3D root (docs/evaluation.md)')
    ap.add_argument('--models', required=True, help='one COLMAP model folder per ETH3D scene, <models>/<scene>')
    ap.add_argument('--out', required=True, help='output folder (eval.table)')
    config.add_args(ap)
    a = ap.parse_args()
    setup_logging()
    zp = ZIPP(a.ckpt, ff_ckpt=a.ff_ckpt, config=config.from_args(a))
    scenes = [s for s in datasets.ETH3D if os.path.isdir(f'{a.models}/{s}')]
    if not scenes:
        raise FileNotFoundError(f'{a.models}: no ETH3D scene folder')
    miss = sorted(set(datasets.ETH3D) - set(scenes))
    if miss:
        log.warning('%d of the %d scenes have no model and are left out: %s', len(miss), len(datasets.ETH3D), ' '.join(miss))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), set='eth3d', expected=scenes), open(f'{a.out}/args.json', 'w'))
    for sc in scenes:
        fn = f'{a.out}/{sc}.npz'
        if os.path.exists(fn):
            continue
        gt = datasets.load_eth3d(a.eth3d_root, sc)
        r = zp.refine(os.path.dirname(gt['paths'][0]), f'{a.models}/{sc}', camera='pinhole')
        sel = [gt['names'].index(n) for n in r['names']]           # scored on the registered images' pairs
        t = r['info']['tim']['total']
        np.savez_compressed(fn, gt=gt['w2c'][sel], names=np.array(r['names']), T=r['w2c'], ff_T=r['ff_w2c'],
                            t_method=t, info=json.dumps(r['info'], default=float))
        log.info('%s %d / %d registered  method %.2f s', sc, len(sel), len(gt['names']), t)


if __name__ == '__main__':
    main()
