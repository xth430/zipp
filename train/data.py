"""Training data: clips from MegaDepth, CO3D v2 and ScanNet++, sampled 1 : 1 : 1.

Each source is a processed store (built by train/prepare_*.py, see docs/training.md):
  train/splits/<source>.json   the scene list (a list of {"scene": ...} or
                               {"cat": ..., "seq": ...}, with the scene's view count n); no evaluation scene is included
  <root>/<scene>/meta.npz      names (S,), K (S,3,3) index convention, w2c (S,4,4)[, overlap (S,S) for MegaDepth /
                               ScanNet++ view sampling]
  <root>/<scene>/images/<name>.jpg, depth/<name>.png (float16 z-depth stored in a uint16 PNG, 0 = invalid)
  [<root>/<scene>/mask/<name>.png  CO3D foreground masks]
Clip: S ~ U{3..8} views; MegaDepth / ScanNet++: covisibility-band view sets (+ 30 % extra-wide); CO3D: turntable arcs.
Q = 160 GT queries per view on valid depth (sub-pixel), GT targets and
visibility from GT depth + poses with a 5 % depth-consistency test (CO3D background queries = unknown).
Framing identical to test time (zipp3d.frame): long side 518, aspect kept, nothing cropped; depth resampled exactly
(inverse-depth bilinear where consistent, else nearest); CNN canvases as at test time (coarse = FF input layout, fine =
2x when the clip's images are at least that large).  ScanNet++ canvases are rendered from the full-resolution
resized_undistorted DSLR images when spp_orig is given."""
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from zipp3d import frame
from zipp3d.runtime import log
from train.resample import nearest_index, resample_depth, scale_K

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits')


def native_of(long_sides, ffres):
    """as ZIPP.canvases: the fine pass at 2x the FF canvas when the images have >= 2x its size, else one pass"""
    w = float(np.median(long_sides))
    return 2 * ffres if w >= 2 * ffres else ffres


def read_depth(path):
    import cv2
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return d.view(np.float16).astype(np.float32)


class SceneStore:
    def __init__(self, root, name, splits, spp_orig=None):
        self.root, self.name, self.spp_orig = root, name, spp_orig
        idx = json.load(open(f'{splits}/{name}.json'))      # the scene list of the source
        self.scenes = [e['scene'] if 'scene' in e else f'{e["cat"]}/{e["seq"]}' for e in idx]
        miss = [s for s in self.scenes if not os.path.exists(f'{root}/{s}/meta.npz')]
        if miss:
            raise FileNotFoundError(f'{root}: {len(miss)} of the {len(self.scenes)} {name} scenes are not built, e.g. '
                                    f'{miss[0]} (python -m train.prepare_{name})')
        if name == 'scannetpp' and spp_orig:
            miss = [s for s in self.scenes if not os.path.isdir(f'{spp_orig}/{s}/dslr/resized_undistorted_images')]
            if miss:
                raise FileNotFoundError(f'{spp_orig}/{miss[0]}/dslr/resized_undistorted_images: not found (--spp-orig)')
        self.meta = {}

    def get(self, sc):
        if sc not in self.meta:
            m = np.load(f'{self.root}/{sc}/meta.npz')
            self.meta[sc] = {k: m[k] for k in m.files}
        return self.meta[sc]

    def load_views(self, sc, ids):
        import cv2
        m = self.get(sc)
        xs, Ks, ds, fgs, srcs, whs = [], [], [], [], [], []
        for i in ids:
            nm = str(m['names'][i])
            img = Image.open(f'{self.root}/{sc}/images/{nm}.jpg').convert('RGB')
            w, h = img.size
            # HR source = the highest-resolution copy of the SAME image (ScanNet++: the full-resolution originals)
            src = img
            if self.name == 'scannetpp' and self.spp_orig:
                src = Image.open(f'{self.spp_orig}/{sc}/dslr/resized_undistorted_images/{nm}.JPG').convert('RGB')
            dep = read_depth(f'{self.root}/{sc}/depth/{nm}.png')
            assert dep.shape == (h, w), (sc, nm, dep.shape, img.size)
            fgp = f'{self.root}/{sc}/mask/{nm}.png'
            fg = cv2.imread(fgp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255. if os.path.exists(fgp) else None
            nw, nh = frame.fit_size(w, h)
            x = np.asarray(img.resize((nw, nh), Image.Resampling.BICUBIC)).copy()
            x = torch.from_numpy(x).permute(2, 0, 1).float() / 255.
            K = scale_K(m['K'][i].astype(np.float64), nw / w, nh / h)
            d = torch.from_numpy(resample_depth(dep, nh, nw))
            f = torch.from_numpy(fg[nearest_index(h, nh)][:, nearest_index(w, nw)]) if fg is not None else None
            xs.append(x)
            Ks.append(K)
            ds.append(d)
            fgs.append(f)
            srcs.append(src)
            whs.append((w, h))
        P = frame.plan(whs)
        box = P['box']
        S = len(ids)
        Hf, Wf = P['Hf'], P['Wf']
        im = torch.ones(S, 3, Hf, Wf)
        dp = torch.zeros(S, Hf, Wf)
        fgm = torch.full((S, Hf, Wf), -1.0)
        for k in range(S):
            x0, y0, w_, h_ = [int(v) for v in box[k]]
            assert (h_, w_) == tuple(xs[k].shape[1:]), (box[k], xs[k].shape)
            im[k, :, y0:y0 + h_, x0:x0 + w_] = xs[k]
            dp[k, y0:y0 + h_, x0:x0 + w_] = ds[k]
            if fgs[k] is not None:
                fgm[k, y0:y0 + h_, x0:x0 + w_] = fgs[k]
            Ks[k][0, 2] += x0
            Ks[k][1, 2] += y0
        Rc = frame.ff_side(whs)
        Rn = native_of([max(x_.size) for x_ in srcs], Rc)
        rects, hrcs = {}, {}
        for R in sorted({Rc, Rn}):
            rect, (HH, WW) = frame.layout(box, whs, R)
            hrc = torch.zeros(S, 3, HH, WW, dtype=torch.uint8)
            for k in range(S):
                a0, b0, a1, b1 = [int(v) for v in rect[k]]
                hr = torch.from_numpy(np.asarray(srcs[k].resize((a1, b1), Image.Resampling.BICUBIC)).copy()).permute(2, 0, 1)
                hrc[k, :, b0:b0 + b1, a0:a0 + a1] = hr
            rects[R], hrcs[R] = rect, hrc
        w2c = torch.from_numpy(m['w2c'][list(ids)].astype(np.float64))
        return dict(images=im, K=torch.from_numpy(np.stack(Ks)), depth=dp, valid=dp > 0, fg=fgm,
                    w2c=w2c, hr=hrcs, rect=rects, native=Rn, coarse=Rc, box=box)


# ---------------------------------------------------------------------------------------------- view sampling
def sample_megadepth(m, S, rng):
    O = m['overlap']
    deg = (O >= 0.05).sum(1)
    anchors = np.nonzero(deg >= S)[0]
    if anchors.size == 0:
        return None
    mode = rng.choice(['wide', 'medium', 'narrow'])
    lo, hi = {'wide': (rng.uniform(.05, .15), rng.uniform(.4, .6)), 'medium': (rng.uniform(.15, .3), rng.uniform(.6, .8)),
              'narrow': (rng.uniform(.3, .5), rng.uniform(.9, 1.0))}[mode]
    for _ in range(10):
        a = int(rng.choice(anchors))
        sel = [a]
        while len(sel) < S:
            mx = O[sel].max(0)
            ok = (O[a] >= lo) & (mx >= lo) & (mx <= hi)
            ok[sel] = False
            c = np.nonzero(ok)[0]
            if c.size == 0:
                break
            sel.append(int(rng.choice(c)))
        if len(sel) == S:
            return sel
        lo, hi = lo * 0.7, min(1.0, hi + 0.1)
    return None


def sample_megadepth_x(m, S, rng, p_xwide=0.3):
    if rng.uniform() >= p_xwide:
        return sample_megadepth(m, S, rng)
    O = m['overlap']
    deg = (O >= 0.01).sum(1)
    anchors = np.nonzero(deg >= 2)[0]
    if anchors.size == 0:
        return None
    lo, hi = rng.uniform(0.005, 0.02), rng.uniform(0.1, 0.2)
    for _ in range(10):
        sel = [int(rng.choice(anchors))]
        while len(sel) < S:
            mx = O[sel].max(0)
            ok = (mx >= lo) & (mx <= hi)
            ok[sel] = False
            c = np.nonzero(ok)[0]
            if c.size == 0:
                break
            sel.append(int(rng.choice(c)))
        if len(sel) == S:
            return sel
        hi = min(1.0, hi + 0.1)
    return sample_megadepth(m, S, rng)


def sample_co3d(n, S, rng):
    frac = rng.uniform(0.15, 1.0)
    win = min(n, max(S, int(round(frac * n))))
    st = rng.randrange(n)
    pool = [(st + k) % n for k in range(win)]
    return sorted(rng.sample(pool, S))


# ---------------------------------------------------------------------------------------------- GT tracks
def project(X, K, T):
    Xc = X @ T[:3, :3].T + T[:3, 3]
    z = Xc[..., 2]
    p = Xc @ K.T
    return p[..., :2] / p[..., 2:3].clamp(min=1e-9), z


def unproject(uv, d, K, T):
    x = torch.cat([uv, torch.ones_like(uv[:, :1])], 1) @ torch.linalg.inv(K).T * d[:, None]
    return (x - T[:3, 3]) @ T[:3, :3]


def gt_correspondences(uv, qv, depth, K, w2c, valid, tau=0.05, tau_occ=0.05):
    S, H, W = depth.shape
    dt_ = torch.float64
    uv, K, w2c = uv.to(dt_), K.to(dt_), w2c.to(dt_)
    ui = uv[:, 0].round().long().clamp(0, W - 1)
    vi = uv[:, 1].round().long().clamp(0, H - 1)
    dq = depth[qv, vi, ui].to(dt_) * valid[qv, vi, ui]
    M = uv.shape[0]
    X = torch.zeros(M, 3, dtype=dt_)
    for v in torch.unique(qv).tolist():
        m = qv == v
        X[m] = unproject(uv[m], dq[m], K[v], w2c[v])
    tgt = torch.zeros(M, S, 2, dtype=dt_)
    z = torch.zeros(M, S, dtype=dt_)
    for j in range(S):
        tgt[:, j], z[:, j] = project(X, K[j], w2c[j])
    inb = (tgt[..., 0] > -0.5) & (tgt[..., 0] < W - 0.5) & (tgt[..., 1] > -0.5) & (tgt[..., 1] < H - 0.5) & (z > 1e-6)
    tu = tgt[..., 0].round().long().clamp(0, W - 1)
    tv = tgt[..., 1].round().long().clamp(0, H - 1)
    jj = torch.arange(S)[None].expand(M, S)
    dt = depth[jj, tv, tu].to(dt_)
    vt = valid[jj, tv, tu] & inb
    u0 = tgt[..., 0].floor().long().clamp(0, W - 2)
    v0 = tgt[..., 1].floor().long().clamp(0, H - 2)
    a = (tgt[..., 0] - u0).clamp(0, 1)
    bb = (tgt[..., 1] - v0).clamp(0, 1)
    d4 = torch.stack([depth[jj, v0, u0], depth[jj, v0, u0 + 1], depth[jj, v0 + 1, u0], depth[jj, v0 + 1, u0 + 1]]).to(dt_)
    v4 = torch.stack([valid[jj, v0, u0], valid[jj, v0, u0 + 1], valid[jj, v0 + 1, u0], valid[jj, v0 + 1, u0 + 1]]).all(0)
    v4 = v4 & (d4.max(0)[0] < d4.min(0)[0] * (1 + tau))
    dbl = d4[0] * (1 - a) * (1 - bb) + d4[1] * a * (1 - bb) + d4[2] * (1 - a) * bb + d4[3] * a * bb
    dt = torch.where(v4 & vt, dbl, dt)
    err = (z - dt) / z.clamp(min=1e-9)
    label = torch.full((M, S), -1, dtype=torch.int8)
    label[~inb] = 0
    label[vt & (err.abs() < tau)] = 1
    label[vt & (z > dt * (1 + tau_occ))] = 0
    label[dq <= 0] = -1
    self_ = jj == qv[:, None]
    label[self_ & (dq[:, None] > 0).expand(M, S)] = 1
    tgt[self_] = uv[:, None].expand(M, S, 2)[self_]
    return tgt, label


def gt_tracks(b, Q, gen):
    valid = b['valid']
    S, H, W = valid.shape
    uvs, qvs = [], []
    for v in range(S):
        c = torch.nonzero(valid[v].flatten())[:, 0]
        if c.numel() == 0:
            continue
        sel = c[torch.randint(c.numel(), (Q,), generator=gen)]
        u = (sel % W).double() + torch.rand(Q, generator=gen, dtype=torch.float64) * 0.98 - 0.49
        vv = (sel // W).double() + torch.rand(Q, generator=gen, dtype=torch.float64) * 0.98 - 0.49
        uvs.append(torch.stack([u, vv], 1))
        qvs.append(torch.full((Q,), v, dtype=torch.long))
    if not uvs:
        return None
    uv, qv = torch.cat(uvs), torch.cat(qvs)
    tgt, label = gt_correspondences(uv, qv, b['depth'], b['K'], b['w2c'], b['valid'])
    V = torch.where(label == 1, 1.0, torch.where(label == 0, 0.0, 0.5)).float()
    if b['dataset'] == 'co3d':
        fg = b['fg'][qv, uv[:, 1].round().long().clamp(0, H - 1), uv[:, 0].round().long().clamp(0, W - 1)]
        V = torch.where((fg >= 0.5)[:, None], V, torch.full_like(V, 0.5))
    return dict(uv=uv.float(), qv=qv, M=tgt.float(), V=V)


class GTClips(torch.utils.data.Dataset):
    def __init__(self, seed, roots, spp_orig=None, smin=3, smax=8, Q=160, p_xwide=0.3, splits=SPLITS):
        """roots: {'megadepth': dir, 'co3d': dir, 'scannetpp': dir} (equal sampling weights)"""
        self.seed, self.smin, self.smax, self.Q, self.p_xwide = seed, smin, smax, Q, p_xwide
        self.stores = {k: SceneStore(roots[k], k, splits, spp_orig) for k in roots}
        self.names = list(roots)
        self.cw = np.arange(1, len(roots) + 1) / len(roots)          # equal weights

    def __len__(self):
        return 10 ** 7

    def _clip(self, src, rng, S):
        st = self.stores[src]
        sc = rng.choice(st.scenes)
        m = st.get(sc)
        if src == 'co3d':
            n = len(m['names'])
            if n < S:
                return None
            ids = sample_co3d(n, S, rng)
        else:
            if len(m['names']) < S:
                return None
            ids = sample_megadepth_x(m, S, np.random.default_rng(rng.randrange(2 ** 31)), self.p_xwide)
            if ids is None:
                return None
        rng.shuffle(ids)
        b = st.load_views(sc, ids)
        b['dataset'] = src
        return b

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i)
        S = rng.randint(self.smin, self.smax)
        src = self.names[int(np.searchsorted(self.cw, rng.random()))]
        for t in range(60):
            if t >= 20:
                src = self.names[int(np.searchsorted(self.cw, rng.random()))]
            try:
                b = self._clip(src, rng, S)
            except Exception as e:  # noqa  corrupted file etc.
                log.warning('data skip %s: %s', src, repr(e)[:200])
                b = None
            if b is None:
                continue
            g = gt_tracks(b, self.Q, torch.Generator().manual_seed(self.seed * 7919 + i))
            if g is None:
                continue
            b.update(g)
            return b
        return None
