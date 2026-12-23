"""GPU memory budget, feature store and measurement driver.  The budget only moves data, the values are the same:

 - the budget (Config.gpu_mem_gb; default: the device memory free at start) decides the placement: plan() keeps the
   canvases, the FF weights and every view's features on the GPU when they fit next to the working memory, else moves
   them to pinned host memory and recomputes the features that do not fit there.
 - ViewStore: the feature maps (NHWC per level) of every view on the GPU, or in pinned host memory for the first views
   (PIN_GB) and recomputed on demand for the rest; host blocks are prefetched on a side stream.
 - stream_features: the CNN over all views, every batch straight into the store; the coarse maps stay on the GPU.
 - measure_stream: the measurements in blocks of partner views, with a cache of template taps per block of query
   views."""
import math
import os

import torch

from . import features, frame, geometry, fisheye, measure

dev = 'cuda'
POOL = {'buf': None, 'reg': False}
# pinned host memory: the store's host tier + the pinned input canvases (a host resource; at most half the RAM)
PIN_GB = min(32., os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 31)
OBS_BYTES = 400         # GPU working set of the bundle adjustment per measurement (incl. the measurement temporaries)
CNN_BYTES = 1800        # GPU working set of the CNN per pixel of its batch (two canvases), with a margin for fragmentation
CACHE_FRAC = 0.5        # share of the available budget one cache (A-taps, coarse heat maps) may take
BUDGET = {}


def set_budget(gb=None):
    """the process's GPU memory budget in GB (a hard cap of the caching allocator); None: the device memory free now"""
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1. if gb is None else min(1., gb * 2 ** 30 / total))
    if gb is None:
        gb = (free + torch.cuda.memory_reserved()) / 2 ** 30
    BUDGET['gb'] = float(gb)


def avail_gb():
    """budget not allocated right now (GB)"""
    return BUDGET['gb'] - torch.cuda.memory_allocated() / 2 ** 30


def cache_gb():
    """size of one cache (A-taps / coarse heat maps): resident when they fit, else built in blocks (same values)"""
    return CACHE_FRAC * max(0., avail_gb())


def store_gb(hr, mres):
    """size of the fine feature maps of every view"""
    V = next(iter(hr.values())).shape[0]
    return V * sum((hr[mres[s]].shape[-2] // s) * (hr[mres[s]].shape[-1] // s) * features.C for s in features.FINE) \
        * features.STORE.itemsize / 2 ** 30


def plan(hr, mres, n_q, n_obs):
    """placement from the budget (n_q queries, n_obs measurements) -> True: the canvases, FF weights and
    the whole store stay on the GPU next to the working memory = max(BA reserve: OBS_BYTES per measurement + 2 GB, the
    CNN on the largest canvas, measurement caches: the A-taps of every query in one block, divided by CACHE_FRAC).
    False: the store is pinned on the host and recomputed beyond that, and the whole GPU budget is working memory."""
    canv = sum(v.numel() * v.element_size() for v in hr.values()) / 2 ** 30
    reserve = OBS_BYTES * n_obs / 2 ** 30 + 2.
    cnn = 2 * max(v.shape[-2] * v.shape[-1] for v in hr.values()) * CNN_BYTES / 2 ** 30
    taps = n_q * measure.P_TAPS ** 2 * features.C * features.STORE.itemsize * len(features.FINE) / 2 ** 30
    return canv + store_gb(hr, mres) + max(reserve, cnn, taps / CACHE_FRAC) <= avail_gb()


def place(item, ffm, n_q, n_obs):
    """move the images of an item (ZIPP.load) where plan() says: everything on the GPU when it fits, else the FF model
    ffm and the frame canvases to the host, the CNN canvases pinned, the feature store pinned (the rest recomputed) and
    the whole GPU budget left as working memory -> host_gb of the feature store (None: on the GPU)"""
    if plan(item['hr'], item['frm']['mres'], n_q, n_obs):
        item['hr'] = {r_: v_.to(dev) for r_, v_ in item['hr'].items()}
        return None
    if ffm is not None:
        ffm.to('cpu')
    item['images'] = item['images'].cpu()
    item['hr'] = {r_: pin(v_.cpu()) for r_, v_ in item['hr'].items()}
    torch.cuda.empty_cache()

    # (torch's pinned allocator rounds to powers of two)
    cap = PIN_GB * 2 ** 30 - sum(geometry.np2(v_.numel() * v_.element_size()) for v_ in item['hr'].values())
    if POOL['buf'] is not None and POOL['buf'].numel() > cap:
        release_pool()
    cap = min(cap, (store_gb(item['hr'], item['frm']['mres']) + 2) * 2 ** 30)       # (+ 2: whole blocks of views)
    while cap >= 2 ** 30:
        try:
            pinned_pool(int(cap))
            return cap / 2 ** 30
        except RuntimeError:          # the system pins less memory (WSL, containers): the rest is recomputed
            cap /= 2
    return 0.


def pin(x):
    """x in pinned memory, or x itself where the system refuses it (slower copies)"""
    try:
        return x.pin_memory()
    except RuntimeError:
        return x


def pinned_pool(nbytes):
    """process-level pinned host pool, allocated once and reused across items (page-locking is slow)"""
    if POOL['buf'] is None or POOL['buf'].numel() < nbytes:
        release_pool()
        buf = torch.empty(int(nbytes), dtype=torch.uint8)     # plain host allocation + cudaHostRegister (torch's
        try:                                                   # pinned allocator rounds up to a power of two)
            err = int(torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), int(nbytes), 0))
        except Exception:
            err = -1
        if err != 0 or not buf.is_pinned():
            if err == 0:
                torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())
            else:              # CUDA would report this error at a later GPU allocation; an impossible request clears it
                try:
                    torch.empty(1 << 50, dtype=torch.uint8, pin_memory=True)
                except RuntimeError:
                    pass
            buf = torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)
            POOL['reg'] = False
        else:
            POOL['reg'] = True
        POOL['buf'] = buf
    return POOL['buf']


def release_pool():
    if POOL['buf'] is not None and POOL['reg']:
        torch.cuda.cudart().cudaHostUnregister(POOL['buf'].data_ptr())
    POOL['buf'], POOL['reg'] = None, False


class ViewStore:
    def __init__(self, V, specs, host_gb=None):
        """specs: {key: shape of one view's map} (features.STORE).  host_gb None: every view on the GPU; else the first
        views in pinned host RAM (host_gb; carved from the process pool) and the rest recomputed.  Views are streamed
        in blocks of 1/32 of the budget, at most 1 GB."""
        self.V, self.specs, self.on_gpu = V, specs, host_gb is None
        per = sum(math.prod(sh) for sh in specs.values()) * features.STORE.itemsize
        block = int(max(2, min(64, min(1., BUDGET['gb'] / 32) * 2 ** 30 // per)))
        self.block = block - block % 2           # even: recomputed blocks reuse the bs = 2 feature batches
        self.nh = 0 if self.on_gpu else min(V, int(host_gb * 2 ** 30 // per) // self.block * self.block)     # pinned views
        self.recompute = None                    # set by the producer: fn(v0, v1, keys) -> {key: GPU tensor}
        if self.on_gpu:
            self.m = {k: torch.empty(V, *sh, dtype=features.STORE, device=dev) for k, sh in specs.items()}
        elif self.nh > 0:
            buf, off, self.m = pinned_pool(self.nh * per), 0, {}
            for k, sh in specs.items():
                nb = self.nh * math.prod(sh) * features.STORE.itemsize
                self.m[k] = buf[off:off + nb].view(features.STORE).view(self.nh, *sh)
                off += nb
        self.cs = torch.cuda.Stream()
        self.bufs = None

    def put(self, key, i0, x):
        """x: GPU tensor (b, *shape) for views i0..i0+b-1"""
        if self.on_gpu:
            self.m[key][i0:i0 + len(x)] = x
        elif i0 < self.nh:
            x = x[:self.nh - i0]
            self.cs.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.cs):
                self.m[key][i0:i0 + len(x)].copy_(x, non_blocking=True)
            x.record_stream(self.cs)

    def finish(self):
        torch.cuda.current_stream().wait_stream(self.cs)
        self.cs.synchronize()

    def blocks(self, keys, ranges):
        """iterate over view ranges [(v0, v1)] -> yields (v0, v1, {key: GPU tensor (v1-v0, ...)}); host-tier blocks are
        prefetched one ahead on the side stream into two reusable buffers."""
        if self.on_gpu:
            for v0, v1 in ranges:
                yield v0, v1, {k: self.m[k][v0:v1] for k in keys}
            return
        cur = torch.cuda.current_stream()
        if self.bufs is None and self.nh > 0:
            self.bufs = [{k: torch.empty(self.block, *sh, dtype=features.STORE, device=dev) for k, sh in self.specs.items()}
                         for _ in range(2)]
            self.done = [torch.cuda.Event(), torch.cuda.Event()]
            for e in self.done:
                e.record(cur)
        ready = {}

        def issue(j):
            v0, v1 = ranges[j]
            if v0 < self.nh:
                slot = j % 2
                self.cs.wait_event(self.done[slot])
                with torch.cuda.stream(self.cs):
                    for k in keys:
                        self.bufs[slot][k][:v1 - v0].copy_(self.m[k][v0:v1], non_blocking=True)
                ready[j] = torch.cuda.Event()
                ready[j].record(self.cs)
        if ranges:
            issue(0)
        for j, (v0, v1) in enumerate(ranges):
            if j + 1 < len(ranges):
                issue(j + 1)
            if v0 < self.nh:
                cur.wait_event(ready.pop(j))
                slot = j % 2
                yield v0, v1, {k: self.bufs[slot][k][:v1 - v0] for k in keys}
                self.done[slot].record(cur)
            else:
                yield v0, v1, self.recompute(v0, v1, keys)

    def ranges(self, host=False):
        """view ranges: host / recompute tiers in blocks; on the GPU one range, or 4 blocks each for the A side (host)"""
        n = self.block if not self.on_gpu else 4 * self.block if host else self.V
        return [(a, min(a + n, self.V)) for a in range(0, self.V, n)]


# ======================================================================================================== features
@torch.no_grad()
def stream_features(meas, hr, rect, mres, host_gb, bs=2):
    """CNN features of every view: the fine maps NHWC (store dtype) in a ViewStore (host_gb None: on the GPU, else host_gb
    pinned, the rest recomputed on demand) -> store, aff {s: (V,4)}, coarse dict (c (V,C,h,w)
    coarse map, caff, cmask (V,h*w) content cells; on the GPU)"""
    levels = features.FINE
    byR = meas.passes(mres)
    V = next(iter(hr.values())).shape[0]
    aff = {s: frame.aff(rect[mres[s]], s).to(dev) for s in levels}
    specs = {}
    for s in levels:
        Hc, Wc = hr[mres[s]].shape[-2:]
        specs[s] = (Hc // s, Wc // s, features.C)
    store = ViewStore(V, specs, host_gb)
    Rc = mres[4]
    Hc, Wc = hr[Rc].shape[-2:]
    cs = features.COARSE_S
    coarse = dict(c=torch.empty(V, features.C, Hc // cs, Wc // cs, device=dev, dtype=features.STORE),
                  caff=frame.aff(rect[Rc], cs).to(dev), cmask=frame.content_mask(rect[Rc], cs, Hc, Wc).flatten(1))

    def maps_of(i0, nbv, need):
        out = {}
        for Rr, ss in byR.items():
            if need.isdisjoint(ss):
                continue
            for j0 in range(i0, i0 + nbv, bs):
                o, nb = meas.batch_maps(hr, Rr, ss, j0, min(j0 + bs, i0 + nbv), bs)
                for s, x in o.items():
                    if s in need:
                        out.setdefault(s, []).append(x.to(features.STORE).permute(0, 2, 3, 1).contiguous())
        return {s: torch.cat(v) for s, v in out.items()}
    store.recompute = lambda v0, v1, keys: maps_of(v0, v1 - v0, set(keys))
    for Rr, ss in byR.items():
        for i0 in range(0, V, bs):
            o, nb = meas.batch_maps(hr, Rr, ss, i0, min(i0 + bs, V), bs)
            if 4 in o:
                coarse['c'][i0:i0 + nb] = o.pop(cs)
            for s, x in o.items():
                x = x.to(features.STORE).permute(0, 2, 3, 1).contiguous()
                store.put(s, i0, x)
            del o
    store.finish()
    return store, aff, coarse


def fa_blocks(store, qv, nbytes_q, cap_gb):
    """host-view ranges for the A-tap cache: unions of whole store ranges (recomputed host blocks are batched as in
    the feature pass) holding at most cap_gb GB of A-taps (at least one store range)"""
    cnt = torch.bincount(qv, minlength=store.V).cpu()
    cap = float(cap_gb) * 2 ** 30
    out, cur, acc = [], [], 0.
    for v0, v1 in store.ranges(host=True):
        b = float(cnt[v0:v1].sum()) * nbytes_q
        if cur and acc + b > cap:
            out.append(cur)
            cur, acc = [], 0.
        cur.append((v0, v1))
        acc += b
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def fa_build(store, aff, qv, quv, levels, hranges, qsel):
    """A-taps of the queries qsel (all hosted in hranges) from the stored host feature maps -> {s: (len(qsel), P*P, C)}"""
    P = measure.P_TAPS
    fA = {s: torch.empty(len(qsel), P * P, features.C, device=dev, dtype=features.STORE) for s in levels}
    qvs = qv[qsel]
    xq = quv[qsel].float()
    for v0, v1, maps in store.blocks(levels, hranges):
        loc = torch.nonzero((qvs >= v0) & (qvs < v1))[:, 0]
        if not len(loc):
            continue
        for s in levels:
            posA = measure.tap_positions(xq[loc], aff[s], qvs[loc])
            fA[s][loc] = measure.samp_nhwc(maps[s], qvs[loc] - v0, posA, aff[s][v0:v1])
    return fA


@torch.no_grad()
def geo_cache(A, va_q, xq_q, ds_q, shape):
    """A-side geometry of the queries: tap camera points Pc (Q,P,4) (xyz + depth validity) and weights okA (Q,P)"""
    posA = measure.tap_positions(xq_q, A, va_q)
    okA = (posA.abs() < 1).all(-1).float()
    Pc, okd = geometry.cam_points(posA, va_q, shape, ds_q)
    return torch.cat([Pc, okd[..., None]], -1), okA


@torch.no_grad()
def measure_stream(store, aff, qv, quv, dl, qid, va, vb, y0, rnd, shape, chunk=1_000_000):
    """measurements (query qid of host va, partner vb, start address y0 normalized; shape: FF depth, current K / T,
    box, camera model) through the stage table of round rnd (0: from s8, 1: from s2), in target-view blocks
    of the store; A-side caches per block of host views (at most cache_gb() GB) -> dict(y (M,2) final address, logsig,
    ok (Lambda positive definite)) in input order.  Every measurement's value is independent
    of the blocking."""
    M = len(va)
    stages = features.STAGES[rnd]
    levels = sorted(set(s for s, _ in stages), reverse=True)
    xq_all = quv.float()
    ds_q = torch.exp(dl)
    out = dict(y=torch.empty(M, 2, device=va.device, dtype=torch.float32),
               logsig=torch.empty(M, device=va.device, dtype=torch.float32),
               ok=torch.empty(M, device=va.device, dtype=torch.bool))
    box = shape['box']
    ranges = store.ranges()
    nbq = measure.P_TAPS ** 2 * features.C * features.STORE.itemsize * len(levels)
    qblocks = fa_blocks(store, qv, nbq, cache_gb())
    for hr_ in qblocks:
        h0, h1 = hr_[0][0], hr_[-1][1]
        qsel = torch.nonzero((qv >= h0) & (qv < h1))[:, 0]
        msel = torch.nonzero((va >= h0) & (va < h1))[:, 0]
        if not len(msel):
            continue
        fAb = fa_build(store, aff, qv, quv, levels, [(h0, h1)] if store.on_gpu else hr_, qsel)
        qcb = {s: geo_cache(aff[s], qv[qsel], xq_all[qsel], ds_q[qsel], shape) for s in levels}
        gl = torch.full((len(qv),), -1, dtype=torch.long, device=qv.device)
        gl[qsel] = torch.arange(len(qsel), device=qv.device)
        if len(ranges) == 1:              # one target block: measurements in input order
            perm, bnd = msel, [0, len(msel)]
        else:                             # grouped by target view block
            perm = msel[torch.argsort(vb[msel], stable=True)]
            bnd = torch.searchsorted(vb[perm], torch.tensor([r[0] for r in ranges] + [store.V], device=vb.device)).tolist()
        for j, (v0, v1, maps) in enumerate(store.blocks(levels, ranges)):
            a, b = bnd[j], bnd[j + 1]
            for c0 in range(a, b, chunk):
                ii = perm[c0:min(b, c0 + chunk)]
                geo = geometry.meas_geometry(shape, va[ii], vb[ii], xq_all[qid[ii]], ds_q[qid[ii]])
                y = y0[ii].float().contiguous()
                qi = gl[qid[ii]].to(torch.int32).contiguous()
                vbl = (vb[ii] - v0).to(torch.int32).contiguous()
                for s, R_ in stages:
                    tn = fisheye.tap_targets(qcb[s][0], qi, geo) if 'kb' in geo else None    # fisheye per-tap warp
                    y, H, cmin, cB = measure.stage(maps[s], aff[s][v0:v1].contiguous(), fAb[s], *qcb[s], qi, vbl,
                                                   y.contiguous(), geo, R_, tn)
                    del tn
                _, logsig, ok = measure.information(H, cmin, cB, box[vb[ii]].float())
                out['y'][ii], out['logsig'][ii], out['ok'][ii] = y, logsig, ok
        del fAb, qcb, maps
    return out
