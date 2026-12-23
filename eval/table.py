"""Score result folders.  python -m eval.table DIR [DIR ...] [--per-scene] [--time]
Unordered sets: pose AUC (%) of the unordered pairs per scene, mean over scenes (thresholds 1/3/5 deg; TP-840 3/5/10),
for ZIPP and for its FF initialization; video: mean ATE (cm) per dataset.  The benchmark (thresholds) and the expected
scenes come from the runner's args.json; a missing result file raises an error.

--time prints the paper's times instead: the mean over the items (scenes / bags / sequences) in seconds and, after
the slash, the sum over the items divided by their number of images in ms.  Folders written with the same arguments
are passes of one benchmark and also give the median over the passes (the paper: three; one for Texture-Poor, Eyeful
Tower and Courthouse).
  prediction      the feed-forward model (t_ff; from decoded images only if the runner had --decode-first)
  refinement      ZIPP.run on the prediction (t_method): pair graph, features, both alignment rounds, both BA solves
  correspondence  part of refinement: feature extraction and both alignment rounds (stages feats + meas0 + meas1);
                  the paper's runtime table also counts the pair graph here (stage graph)
  BA              part of refinement: both bundle adjustment solves (stages ba0 + ba1)
  compute         prediction + refinement, the paper's computation time
  decoding        image decoding on the CPU threads (t_load; --decode-first runs only)
  total           decoding + compute (t_e2e; --decode-first runs only)"""
import argparse
import glob
import json
import os

import numpy as np

from eval.metrics import pair_errors, pose_auc

TIMES = ('prediction', 'refinement', 'correspondence', 'BA', 'compute', 'decoding', 'total')
THRESH = {'tp840': (3, 5, 10), 'eth3d': (1, 3, 5), 'eyeful': (1, 3, 5), 'courthouse': (1, 3, 5)}   # per benchmark (degrees)


def run_args(d):
    """the runner's args.json of folder d -> (benchmark, expected result names); asserts that no result is missing"""
    a = json.load(open(f'{d}/args.json'))
    exp = [x.replace(':', '_') for x in a['expected']]
    have = {os.path.basename(f)[:-4] for f in glob.glob(f'{d}/*.npz')}
    miss = [x for x in exp if x not in have]
    if miss:
        raise RuntimeError(f'{d}: {len(miss)} of {len(exp)} expected results missing: {miss[:10]}')
    return a['set'], exp


def groups(st, exp):
    """-> [(label, result names)]: the benchmark; video: per dataset and calibration"""
    if st != 'video':
        return [(st, exp)]
    g = [(f'{ds} {cal}', [x for x in exp if x.startswith(f'{ds}_') and x.endswith(f'_{cal}')])
         for ds in ('tum', 'e3s') for cal in ('cal', 'unc')]
    return [x for x in g if x[1]]


def times(d):
    """-> {(run arguments, group label): (number of items, {quantity: (s per item, ms per image)})}"""
    st, exp = run_args(d)
    key = json.dumps({k: v for k, v in json.load(open(f'{d}/args.json')).items() if k != 'out'}, sort_keys=True)
    out = {}
    for g, names in groups(st, exp):
        R, nimg = [], 0
        for x in names:
            z = np.load(f'{d}/{x}.npz')
            tim = json.loads(str(z['info']))['tim']
            r = dict(prediction=float(z['t_ff']) if 't_ff' in z else 0.,
                     refinement=float(z['t_method']), BA=tim['ba0'] + tim['ba1'],
                     correspondence=sum(tim.get(k, 0.) for k in ('feats', 'meas0', 'meas1')))
            if 't_e2e' in z:      # --decode-first: prediction = the wall time between decoding and refinement
                r.update(decoding=float(z['t_load']), total=float(z['t_e2e']))
                r['prediction'] = r['total'] - r['decoding'] - r['refinement']
            r['compute'] = r['prediction'] + r['refinement']
            R.append(r)
            nimg += len(z['T'])
        out[key, g] = len(R), {k: (np.mean([r[k] for r in R]), 1000 * sum(r[k] for r in R) / nimg) for k in R[0]}
    return out


def time_table(dirs):
    rows, passes = [('s per item / ms per image', dict(zip(TIMES, TIMES)))], {}
    for d in dirs:
        for kg, (n, r) in times(d).items():
            rows.append((f'{d} [{kg[1]}: {n}]', {k: '%.3f / %.1f' % v for k, v in r.items()}))
            passes.setdefault(kg, []).append((d, r))
    for (_, g), v in passes.items():
        if len(v) > 1:
            r = {k: '%.3f / %.1f' % tuple(np.median([r[k] for _, r in v], 0)) for k in v[0][1]}
            rows.append((f'median [{g}] of ' + ' '.join(os.path.basename(os.path.normpath(d)) for d, _ in v), r))
    w = max(len(x) for x, _ in rows)
    return '\n'.join(f'{x:{w}s}' + ''.join(f'{r.get(k, "-"):>17s}' for k in TIMES) for x, r in rows)


def score(d, per_scene=False):
    st, exp = run_args(d)
    files = [f'{d}/{x}.npz' for x in exp]
    if st == 'video':
        out = []
        for g, names in groups(st, exp):
            z = [np.load(f'{d}/{x}.npz') for x in names]
            ate, ff = (np.mean([float(r[k]) for r in z]) for k in ('ate', 'ate_ff'))
            out.append(f'{g}: ATE {ate:.3f} cm (FF {ff:.3f}, {len(names)} seq.)')
            if per_scene:
                out[-1] += ' ' + ' '.join(f'{x}:{float(r["ate"]):.2f}' for x, r in zip(names, z))
        return f'{d}: ' + '; '.join(out)
    th = THRESH[st]
    A, F, tm, nimg, per = [], [], 0., 0, []
    for f in files:
        z = np.load(f)
        A.append(np.array(pose_auc(pair_errors(z['T'], z['gt']), th)) * 100)
        F.append(np.array(pose_auc(pair_errors(z['ff_T'], z['gt']), th)) * 100)
        tm += float(z['t_method'])
        nimg += len(z['gt'])
        per.append(f'{os.path.basename(f)[:-4]}:{A[-1][0]:.2f}')
    s = (f'{d}: {len(files)} scenes  AUC@{"/".join(map(str, th))} ' + '/'.join(f'{x:.3f}' for x in np.mean(A, 0)) +
         '  (FF ' + '/'.join(f'{x:.2f}' for x in np.mean(F, 0)) + f')  method {1000 * tm / nimg:.1f} ms/img')
    return s + ('\n  ' + ' '.join(per) if per_scene else '')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(prog='python -m eval.table')
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--per-scene', action='store_true')
    ap.add_argument('--time', action='store_true', help='print the time table instead of the accuracy')
    a = ap.parse_args()
    if a.time:
        print(time_table(a.dirs))
    else:
        for d in a.dirs:
            print(score(d, a.per_scene))
