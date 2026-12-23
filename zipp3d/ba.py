"""Bundle adjustment (paper Sec. 3.3, Eq. 5; App. B): one sparse Levenberg-Marquardt solver for any number of images.

bundle_adjust() refines the poses, the focal length, principal point and lens distortion of every camera, and one
log-depth correction per query, from the measured matches and their confidence weights.  The energy is half of Eq. 5,
with the Cauchy loss rho(r) = log(1 + r^2) and w = sqrt(det Lambda) = 1 / sigma^2 (Eq. 4).

Steps of one LM iteration:
  1. Jacobians per match (jac: pinhole, jac_rad: OpenCV distortion, fisheye.jac), in fp32.
  2. Assembly: a Triton kernel eliminates the query depths (Schur complement), which leaves a system in the cameras.
  3. Solution: sparse Cholesky factorization in fp32 and iterative refinement in fp64.
  4. Acceptance: gain ratio, trust-region radius and stopping rules follow Ceres' Levenberg-Marquardt strategy.

Parameterization: R' = exp(om) R, t' = exp(om) t + s0 ta, with s0 the scale of the initial cameras.  No camera is fixed.
The gauge is set by a penalty (GAUGE_W) that keeps the mean rotation, the mean center and the scale of the cameras at
their initial values.
Conventions: T is world-to-camera (OpenCV); K has its principal point in index pixels of the frame (frame.py) and
carries the distortion coefficients (cameras.py).

Details of the LM rules: both the camera and the depth block are damped with clamp(diag, 1e-6, 1e32) / radius.  A point
behind a camera keeps its residual; only a non-finite residual has no cost.  A trial is invalid when the factorization
fails, the cost is not finite or the lens model is undefined at an observed pixel."""
import functools
import math

import torch
import triton
import triton.language as tl
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from . import cameras, geometry, fisheye, memory, rolling_shutter

DT = torch.float32          # per-observation Jacobians / products; the reduced camera system is fp64
HOST_CHUNK = 256            # cameras per block when the reduced system is assembled (memory only)
GAUGE_W = 1.6e9             # weight of the rank-7 inner-constraint gauge penalty (fixes only the gauge freedoms)
CAUCHY_PX = 1.0             # Cauchy scale (frame px), fixed
RADIUS0, MIN_RADIUS = 1e4, 1e-32       # LM trust region: initial radius (lambda = 1 / radius), lower bound (stop)
MIN_RHO = 1e-3              # a trial is accepted iff its gain ratio exceeds this
FTOL, GTOL, PTOL = 3e-4, 1e-10, 1e-8   # function / gradient / parameter tolerance (Ceres semantics)
MAX_INVALID = 5             # consecutive invalid trials (the trial cap per solve is Config.max_trials)


def _compiled(fn):
    """fn fused by torch.compile with dynamic shapes (one graph for every M / N); eager under a
    CUDA-graph capture (small N: the captured LM step replays the eager kernels; dynamo cannot run in a capture)"""
    fc = torch.compile(fn, dynamic=True)

    def f(*a, **k):
        return (fn if torch.cuda.is_current_stream_capturing() else fc)(*a, **k)
    f.__name__, f.__doc__ = fn.__name__, fn.__doc__
    return f


@functools.cache
def warm():
    """compile the four kernels, once per process: two synthetic calls per kernel (two scene scales s0; whole and sliced
    observation arrays) give one dynamic graph that serves every later N / M / s0."""
    dev = 'cuda'
    g = torch.Generator(device=dev).manual_seed(0)
    N, Q, M = 8, 512, 4096
    T = torch.eye(4, dtype=torch.float64, device=dev).repeat(N, 1, 1)
    T[:, 2, 3] = 3.
    K = torch.zeros(N, 3, 3, dtype=torch.float64, device=dev)
    K[:, 0, 0] = K[:, 1, 1] = 500.
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2], K[:, 2, 0] = 259., 194., 1., -0.05
    qv = torch.randint(0, N, (Q,), device=dev, generator=g)
    pa = torch.randint(0, Q, (2 * M,), device=dev, generator=g)
    ctx = dict(uv=torch.rand(Q, 2, dtype=torch.float64, device=dev, generator=g) * 400, qv=qv,
               dq=torch.ones(Q, dtype=torch.float64, device=dev), pa=pa, pi=qv[pa], pj=(qv[pa] + 1) % N)
    dl = torch.zeros(Q, dtype=torch.float64, device=dev)
    hq = host_rays(ctx, K)
    for s0, a in ((1.0, 0), (2.0, M)):       # a new s0; a chunk with a > 0
        jac(ctx, T, K, dl, a, a + M, s0, DT)
        jac_rad(ctx, T, K, dl, a, a + M, s0, DT, hq)
    for c_ in (ctx, dict(ctx, pa=pa[:M], pi=ctx['pi'][:M], pj=ctx['pj'][:M])):     # whole and sliced (chunked) inputs
        project_pin(c_, T, K, dl)
        project_rad(c_, T, K, dl, hq)
    torch.cuda.synchronize()


def _nd(cfg):
    """number of distortion coefficients per group: 0 (pinhole) or 4 (OPENCV k1, k2, p1, p2 / OPENCV_FISHEYE k1..k4)"""
    return cfg.get('nd', 0)


def _fish(cfg):
    return cfg.get('model') == 'fisheye'


def layout(cfg, N):
    """[poses] [log-f groups] [pp groups x 2] [distortion groups x nd, group-major (with a lens model)] (cached in cfg)"""
    if '_layout' not in cfg:
        nf = int(cfg['fg'].max()) + 1
        pg = cfg.get('pg')
        npp = 0 if pg is None else 2 * (int(pg.max()) + 1)
        cfg['_layout'] = 6 * N, nf, npp, 6 * N + nf + npp + _nd(cfg) * nf
    return cfg['_layout']


def structure(cfg, ctx, N, chunk):
    """constant sparsity structure (cached in ctx['_st']): per directed edge the parameter indices of its observations
    (host pose 6 + host log f, partner pose 6 + partner log f, host pp 2, partner pp 2[, host distortion nd, partner
    distortion nd]), per host view the local parameter index and the local query index (exact per-host Schur fill-in)"""
    if '_st' in ctx:
        return ctx['_st']
    dev = ctx['pa'].device
    o, nf, npp, P = layout(cfg, N)
    pa, pj, pi = ctx['pa'], ctx['pj'], ctx['pi']
    Q = ctx['uv'].shape[0]
    ekey = pi * N + pj
    ue, einv = torch.unique(ekey, return_inverse=True)
    epi, epj = ue // N, ue % N
    BIG = P
    ar3 = torch.arange(3, device=dev)
    fg, pg = cfg['fg'], cfg.get('pg')

    def pidx(c):
        om = 3 * c[:, None] + ar3
        ta = 3 * N + 3 * c[:, None] + ar3
        return torch.cat([om, ta, (o + fg[c])[:, None]], 1)

    def ppidx(c):
        if pg is None:
            return torch.full((len(c), 2), BIG, dtype=torch.long, device=dev)
        b0 = o + nf + 2 * pg[c]
        b = torch.stack([b0, b0 + 1], 1)
        return torch.where((pg[c] >= 0)[:, None], b, torch.full_like(b, BIG))   # pg -1 = pp fixed (one-image camera)
    cols = [pidx(epi), pidx(epj), ppidx(epi), ppidx(epj)]
    nd = _nd(cfg)
    if nd:                                     # host / partner distortion columns (layout after the pp groups)
        ard = torch.arange(nd, device=dev)
        cols += [o + nf + npp + nd * fg[epi][:, None] + ard, o + nf + npp + nd * fg[epj][:, None] + ard]
    egidx = torch.cat(cols, 1)                 # (E, 18) pinhole, (E, 18 + 2 nd) with a lens model
    host_q = torch.full((Q,), -1, dtype=torch.long, device=dev)
    host_q[pa] = pi
    used = host_q >= 0
    qh = torch.where(used, host_q, torch.full_like(host_q, N))
    oq = torch.argsort(qh * Q + torch.arange(Q, device=dev))
    cnt = torch.bincount(qh, minlength=N + 1)
    start = torch.cumsum(cnt, 0) - cnt
    qloc = torch.empty(Q, dtype=torch.long, device=dev)
    qloc[oq] = torch.arange(Q, device=dev) - start[qh[oq]]
    Qmax = int(cnt[:N].max())
    # host-local parameter index: it depends on an observation only through its directed edge -> built per edge (E, NC)
    hk = epi[:, None] * (P + 1) + egidx
    keys = torch.unique(hk[egidx < P])
    kh = keys // (P + 1)
    kp = keys % (P + 1)
    hcnt = torch.bincount(kh, minlength=N)
    hstart = torch.cumsum(hcnt, 0) - hcnt
    Lmax = int(hcnt.max())
    lpos = torch.arange(len(keys), device=dev) - hstart[kh]
    pid = torch.full((N, Lmax), P, dtype=torch.long, device=dev)
    pid[kh, lpos] = kp
    elidx = torch.searchsorted(keys, hk.clamp(max=keys[-1] + 1)) - hstart[epi][:, None]
    elidx = torch.where(egidx < P, elidx, torch.full_like(elidx, Lmax)).int()
    del hk, keys, kh, kp, lpos
    # segments of the assembly kernel: <= SEG_BM consecutive observations of one edge (observations sorted by edge),
    # never across an assembly chunk -> per chunk (start relative to the chunk, length, edge)
    M = len(pa)
    ar = torch.arange(M, device=dev)
    new = torch.ones(M, dtype=torch.bool, device=dev)
    new[1:] = einv[1:] != einv[:-1]
    new |= ar % chunk == 0
    rs = torch.nonzero(new)[:, 0]
    pos = ar - rs[torch.cumsum(new.long(), 0) - 1]
    s0 = torch.nonzero(pos % SEG_BM == 0)[:, 0]
    sl = torch.diff(s0, append=torch.tensor([M], device=dev))
    ck = s0 // chunk
    bnd = torch.searchsorted(ck, torch.arange(int(ck[-1]) + 2, device=dev)).tolist()
    seg = [(s0[u:v] - k * chunk, sl[u:v].int(), einv[s0[u:v]].int())
           for k, (u, v) in enumerate(zip(bnd[:-1], bnd[1:]))]
    uq = torch.nonzero(used)[:, 0]             # constant index sets precomputed (no host sync in the assembly)
    st = dict(seg=seg, uq=uq, uslot=qh[uq] * Qmax + qloc[uq], egidx=egidx, einv=einv, E=len(ue), qloc=qloc, host_q=qh,
              Qmax=Qmax, Lmax=Lmax, pid=pid, elidx=elidx, P=P, o=o, nf=nf, npp=npp)
    ctx['_st'] = st
    return st


def gauge_terms(cfg, T, s0):
    """inner constraints (rank 7): mean world-frame rotation deviation, mean center offset / scale and the scale of the
    camera centers w.r.t. the FF cameras cfg['T_ff'], as a penalty of weight GAUGE_W -> dict(Jg (7, 6N), rg (7), E)"""
    N = T.shape[0]
    Tff = cfg['T_ff'].to(T.dtype)
    R, Rf = T[:, :3, :3], Tff[:, :3, :3]
    C, Cf = geometry.centers(T), geometry.centers(Tff)
    sc = cfg['_scale']
    # world-frame rotation deviation R^T log(.)
    phi = torch.einsum('nji,nj->ni', R, geometry.so3_log(R @ Rf.transpose(1, 2)))
    cm = Cf.mean(0)
    dC = Cf - cm
    den = (dC ** 2).sum()
    r = torch.cat([phi.mean(0), (C - Cf).mean(0) / sc, ((dC * (C - Cf)).sum() / den)[None]])
    J = torch.zeros(7, 6 * N, dtype=T.dtype, device=T.device)
    Rt = R.transpose(1, 2)                                             # (N,3,3) = R^T
    J[0:3, :3 * N] = (Rt / N).transpose(0, 1).reshape(3, -1)           # d phi / d om_i = R_i^T
    J[3:6, 3 * N:] = (-s0 * Rt / (N * sc)).transpose(0, 1).reshape(3, -1)   # d C_i / d ta_i = -s0 R_i^T
    J[6, 3 * N:] = (torch.einsum('na,nab->nb', dC, -s0 * Rt) / den).reshape(-1)
    return dict(Jg=J * math.sqrt(GAUGE_W), rg=r * math.sqrt(GAUGE_W), E=0.5 * GAUGE_W * (r ** 2).sum())


def _pin_points(ctx, T, K, dl, pa, pj, pi, dt):
    """pinhole: query pa of host pi at depth dq exp(dl) -> partner pj camera point Y and pixel p = u + c_j (dtype dt),
    with the pieces the Jacobian reuses.  Small 3x3 products as broadcast sums (batched cuBLAS GEMVs are slow)."""
    T, K = T.to(dt), K.to(dt)
    R, t = T[:, :3, :3], T[:, :3, 3]
    f, c = torch.stack([K[:, 0, 0], K[:, 1, 1]], 1), torch.stack([K[:, 0, 2], K[:, 1, 2]], 1)
    d = (ctx['dq'][pa] * torch.exp(dl[pa])).to(dt)
    fi = f[pi]
    Pc = torch.cat([(ctx['uv'][pa].to(dt) - c[pi]) / fi * d[:, None], d[:, None]], 1)
    Ri, Rj = R[pi], R[pj]
    Y = (Rj * ((Pc - t[pi])[:, :, None] * Ri).sum(1)[:, None, :]).sum(2) + t[pj]
    z = Y[:, 2]                                   # behind the camera: projected as is (the residual stays in the cost)
    fj = f[pj]
    u = fj * Y[:, :2] / z[:, None]
    return dict(d=d, fi=fi, fj=fj, Pc=Pc, Ri=Ri, Rj=Rj, Y=Y, z=z, u=u, p=u + c[pj])


@_compiled
def jac(ctx, T, K, dl, a, b, s0, dt):
    """pinhole Jacobian of the reprojection of observations a:b: J (M,2,18) in the structure's column order, Jd (M,2)
    w.r.t. the query log-depth, p0 (M,2) the projection; dtype dt"""
    g = _pin_points(ctx, T, K, dl, ctx['pa'][a:b], ctx['pj'][a:b], ctx['pi'][a:b], dt)
    Pc, Y, z, fj = g['Pc'], g['Y'], g['z'], g['fj']
    Dp = torch.cat([torch.diag_embed(fj / z[:, None]), ((-fj) * Y[:, :2] / (z ** 2)[:, None])[:, :, None]], 2)
    DR = _bmm(Dp, _bmm(g['Rj'], g['Ri'].transpose(1, 2)))
    e = torch.eye(2, dtype=dt, device=T.device).expand(Pc.shape[0], 2, 2)
    J = torch.cat([_bmm(DR, geometry.skew(Pc)), -s0 * DR,
                   (DR[:, :, 0] * (-Pc[:, 0:1]) + DR[:, :, 1] * (-Pc[:, 1:2]))[:, :, None],
                   -_bmm(Dp, geometry.skew(Y)), s0 * Dp, g['u'][:, :, None],
                   DR[:, :, :2] * ((-g['d'])[:, None] / g['fi'])[:, None, :], e], 2)
    return J, _bmv(DR, Pc), g['p']


@triton.jit(do_not_specialize=['Lmax1', 'Qmax'])     # sizes vary per call: no per-value recompilation
def _accum_kernel(J, Jd, R, W, SEG, SL, SE, PA, HQ, QL, EL, Be, Ge, Hloc, Hdd, Gd, Hcd, Lmax1, Qmax,
                  NC: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    """one fused pass per segment of <= BM observations of ONE directed edge (observations sorted by edge): weighted
    J^T J into the edge's lower-triangle camera block (Be) and J^T W r (Ge), both summed over the segment before one
    atomic add; per observation the depth terms (Hdd, Gd, fp64), the camera-depth coupling hcd (stored) and its
    host-local scatter (Hloc)."""
    pid = tl.program_id(0)
    i = tl.arange(0, BM)
    mm = i < tl.load(SL + pid)
    e = tl.load(SE + pid).to(tl.int64)
    m64 = tl.load(SEG + pid) + i.to(tl.int64)
    c = tl.arange(0, BC)
    cm = c < NC
    msk = mm[:, None] & cm[None, :]
    j0 = tl.load(J + m64[:, None] * (2 * NC) + c[None, :], mask=msk, other=0.)
    j1 = tl.load(J + m64[:, None] * (2 * NC) + NC + c[None, :], mask=msk, other=0.)
    d0 = tl.load(Jd + 2 * m64, mask=mm, other=0.)
    d1 = tl.load(Jd + 2 * m64 + 1, mask=mm, other=0.)
    r0 = tl.load(R + 2 * m64, mask=mm, other=0.)
    r1 = tl.load(R + 2 * m64 + 1, mask=mm, other=0.)
    w = tl.load(W + m64, mask=mm, other=0.)
    q = tl.load(PA + m64, mask=mm, other=0)
    wr0 = w * r0
    wr1 = w * r1
    wj0 = j0 * w[:, None]
    wj1 = j1 * w[:, None]
    tl.atomic_add(Ge + e * NC + c, tl.sum(j0 * wr0[:, None] + j1 * wr1[:, None], axis=0), mask=cm)
    hdd = (w * d0) * d0 + (w * d1) * d1
    tl.atomic_add(Hdd + q, hdd.to(tl.float64), mask=mm)
    tl.atomic_add(Gd + q, (d0 * wr0 + d1 * wr1).to(tl.float64), mask=mm)
    hcd = wj0 * d0[:, None] + wj1 * d1[:, None]
    tl.store(Hcd + m64[:, None] * NC + c[None, :], hcd, mask=msk)
    hq = tl.load(HQ + q, mask=mm, other=0)
    ql = tl.load(QL + q, mask=mm, other=0)
    el = tl.load(EL + e * NC + c, mask=cm, other=0).to(tl.int64)
    tl.atomic_add(Hloc + (hq[:, None] * Lmax1 + el[None, :]) * Qmax + ql[:, None], hcd, mask=msk)
    for a in tl.static_range(NC):                 # row a of the lower triangle: columns b <= a
        ja0 = tl.load(J + m64 * (2 * NC) + a, mask=mm, other=0.) * w
        ja1 = tl.load(J + m64 * (2 * NC) + NC + a, mask=mm, other=0.) * w
        v = tl.sum(ja0[:, None] * j0 + ja1[:, None] * j1, axis=0)
        tl.atomic_add(Be + e * NT + (a * (a + 1) // 2) + c, v, mask=cm & (c <= a))


SEG_BM = 64                 # observations per segment of the assembly kernel


def assemble(cfg, ctx, T, K, dl, m, w, s0, pt, rays, maxobs=1_500_000):
    """the normal equations of one LM step at the state (T, K, dl): J^T W J (camera block per directed edge, query
    depths per host) and the gradients, undamped.  The camera block (+ priors + gauge) goes into the RCS panels once
    per step (_camera_block); eliminate() damps the depth block and Schur-eliminates it per trial.  -> dict of tensors
    (H0, gc, dg, gsq, Jg, gmax: camera part; Hloc, Hdd, gd, hcd: depth part)"""
    dt = DT
    N = T.shape[0]
    Q = ctx['uv'].shape[0]
    st = structure(cfg, ctx, N, maxobs)
    Lmax, Qmax = st['Lmax'], st['Qmax']
    M = len(ctx['pa'])
    NC = st['egidx'].shape[1]
    NT = NC * (NC + 1) // 2
    Be = torch.zeros(st['E'], NT, dtype=dt, device=T.device)          # lower triangle only (the RCS reads only it)
    ge = torch.zeros(st['E'], NC, dtype=dt, device=T.device)
    Hdd = torch.full((Q,), 1 / cfg['prior_d'] ** 2, dtype=torch.float64, device=T.device)
    gd = (dl / cfg['prior_d'] ** 2).contiguous()
    Hloc = torch.zeros(N * (Lmax + 1) * Qmax, dtype=dt, device=T.device)
    hcd = torch.empty(M, NC, dtype=dt, device=T.device)
    for a in range(0, M, maxobs):
        b = min(a + maxobs, M)
        jf = fisheye.jac if _fish(cfg) else jac_rad if _nd(cfg) else None
        J, Jd, p0 = jf(ctx, T, K, dl, a, b, s0, dt, rays) if jf else jac(ctx, T, K, dl, a, b, s0, dt)
        r = p0 - m[a:b].to(dt)
        wv = w[a:b].to(dt)
        # a non-finite observation (e.g. an unprojection outside the lens model's invertible domain) has no cost term
        # and no normal-equation term
        fin = torch.isfinite(J).all(2).all(1) & torch.isfinite(Jd).all(1) & torch.isfinite(r).all(1)
        J = torch.where(fin[:, None, None], J, torch.zeros_like(J))
        Jd = torch.where(fin[:, None], Jd, torch.zeros_like(Jd))
        r = torch.where(fin[:, None], r, torch.zeros_like(r))
        wv = torch.where(fin, wv, torch.zeros_like(wv))
        sg, sl, se = st['seg'][a // maxobs]
        _accum_kernel[(len(sg),)](J.contiguous(), Jd.contiguous(), r.contiguous(), wv.contiguous(), sg, sl, se,
                                  ctx['pa'][a:b], st['host_q'], st['qloc'], st['elidx'], Be, ge, Hloc, Hdd, gd, hcd[a:b],
                                  Lmax + 1, Qmax, NC=NC, NT=NT, BM=SEG_BM, BC=32, num_warps=4)
        del J
    cb = _camera_block(cfg, ctx, K, st, Be, ge, pt)
    return dict(cb, Hloc=Hloc, Hdd=Hdd, gd=gd, hcd=hcd, gmax=torch.maximum(cb['gc'].abs().max(), gd.abs().max()))


def _bmm(A, B):
    """batched small matrix product (M,a,b) x (M,b,c) as broadcast + sum (cuBLAS batched fp64 GEMMs are slow on GPUs
    with a reduced fp64 rate)"""
    return (A[:, :, :, None] * B[:, None, :, :]).sum(2)


def _bmv(A, x):
    """batched small matrix-vector product (M,a,b) x (M,b)"""
    return (A * x[:, None, :]).sum(2)


def _inv2(A):
    """batched 2 x 2 inverse in closed form"""
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    adj = torch.stack([torch.stack([A[:, 1, 1], -A[:, 0, 1]], -1), torch.stack([-A[:, 1, 0], A[:, 0, 0]], -1)], -2)
    return adj / det[:, None, None]


def host_rays(ctx, K):
    """the host-side unprojection of every QUERY under K: x_n (Q,2), x_d (Q,2) (= cameras.unproject of the query pixel
    with its host view's K); computed once per query and gathered per observation by jac_rad / project_rad"""
    _, xn, xd = cameras.unproject(ctx['uv'], torch.ones(ctx['uv'].shape[0], dtype=K.dtype, device=K.device), K[ctx['qv']])
    return dict(xn=xn, xd=xd)


@_compiled
def project_rad(ctx, T, K, dl, hq):
    """= cameras.proj_pts with the host rays hq (host_rays) gathered per observation"""
    pa, pj, pi = ctx['pa'], ctx['pj'], ctx['pi']
    d = ctx['dq'][pa] * torch.exp(dl[pa])
    Pc = torch.cat([hq['xn'][pa] * d[:, None], d[:, None]], 1)
    Ti, Tj = T[pi], T[pj]
    X = ((Pc - Ti[:, :3, 3])[:, :, None] * Ti[:, :3, :3]).sum(1)
    Y = (Tj[:, :3, :3] * X[:, None, :]).sum(2) + Tj[:, :3, 3]
    return cameras.proj_cam(Y, K[pj], clamp=False), Y[:, 2]


@_compiled
def project_pin(ctx, T, K, dl):
    """pinhole reprojection of every observation (3x3 products as broadcast sums)"""
    g = _pin_points(ctx, T, K, dl, ctx['pa'], ctx['pj'], ctx['pi'], T.dtype)
    return g['p'], g['Y'][:, 2]


@_compiled
def jac_rad(ctx, T, K, dl, a, b, s0, dt, hq):
    """jac with the OPENCV lens model (cameras.py): columns 0..17 as jac, 18 .. 21 = host (k1, k2, p1, p2),
    22 .. 25 = partner (k1, k2, p1, p2).  Host rays hq (host_rays, fp64 per query); exact host unprojection with
    implicit differentiation."""
    pa, pj, pi = ctx['pa'][a:b], ctx['pj'][a:b], ctx['pi'][a:b]
    T, K = T.to(dt), K.to(dt)          # fp32 like the pinhole Jacobian
    R, t = T[:, :3, :3], T[:, :3, 3]
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    d = (ctx['dq'][pa] * torch.exp(dl[pa])).to(dt)
    Ki, Kj = K[pi], K[pj]
    xn_i, xd_i = hq['xn'][pa].to(dt), hq['xd'][pa].to(dt)
    Pc = torch.cat([xn_i * d[:, None], d[:, None]], 1)
    Xw = ((Pc - t[pi])[:, :, None] * R[pi]).sum(1)
    Y = (R[pj] * Xw[:, None, :]).sum(2) + t[pj]
    z = Y[:, 2]
    xj = Y[:, :2] / z[:, None]
    M = Pc.shape[0]
    Pz = torch.zeros(M, 2, 3, dtype=dt, device=T.device)
    Pz[:, 0, 0] = 1 / z
    Pz[:, 1, 1] = 1 / z
    Pz[:, 0, 2] = -xj[:, 0] / z
    Pz[:, 1, 2] = -xj[:, 1] / z
    k1i, k2i, p1i, p2i = cameras.kdist(Ki)
    k1j, k2j, p1j, p2j = cameras.kdist(Kj)
    Pz = _bmm(cameras.dist_jac(xj, k1j, k2j, p1j, p2j), Pz)
    xdj = cameras.distort(xj, k1j, k2j, p1j, p2j)
    Dp = torch.stack([fx[pj], fy[pj]], 1)[:, :, None] * Pz
    DR = _bmm(Dp, _bmm(R[pj], R[pi].transpose(1, 2)))
    J = torch.zeros(M, 2, 26, dtype=dt, device=T.device)
    J[:, :, 0:3] = _bmm(DR, geometry.skew(Pc))
    J[:, :, 3:6] = -s0 * DR
    Ddi_inv = _inv2(cameras.dist_jac(xn_i, k1i, k2i, p1i, p2i))
    dPc_lf = d[:, None] * _bmv(Ddi_inv, -xd_i)
    J[:, :, 6] = _bmv(DR[:, :, :2], dPc_lf)
    J[:, :, 7:10] = -_bmm(Dp, geometry.skew(Y))
    J[:, :, 10:13] = s0 * Dp
    J[:, 0, 13] = fx[pj] * xdj[:, 0]
    J[:, 1, 13] = fy[pj] * xdj[:, 1]
    J[:, :, 14] = _bmv(DR[:, :, :2], d[:, None] * Ddi_inv[:, :, 0] * (-1 / fx[pi])[:, None])
    J[:, :, 15] = _bmv(DR[:, :, :2], d[:, None] * Ddi_inv[:, :, 1] * (-1 / fy[pi])[:, None])
    J[:, 0, 16] = 1.0
    J[:, 1, 17] = 1.0
    r2i, r2j = (xn_i * xn_i).sum(1), (xj * xj).sum(1)
    fj = torch.stack([fx[pj], fy[pj]], 1)
    for q in range(2):            # d x_d / d k_q = x r^(2(q+1)); host side through the implicit unprojection
        J[:, :, 18 + q] = _bmv(DR[:, :, :2], d[:, None] * _bmv(Ddi_inv, -xn_i * (r2i ** (q + 1))[:, None]))
        J[:, :, 22 + q] = fj * xj * (r2j ** (q + 1))[:, None]
    _, dp1i, dp2i = cameras.tang_terms(xn_i, p1i, p2i)   # d x_d / d p1 = (2xy, r^2 + 2y^2), d / d p2 = (r^2 + 2x^2, 2xy)
    _, dp1j, dp2j = cameras.tang_terms(xj, p1j, p2j)
    for q, (gi, gj) in enumerate(((dp1i, dp1j), (dp2i, dp2j))):
        J[:, :, 20 + q] = _bmv(DR[:, :, :2], d[:, None] * _bmv(Ddi_inv, -gi))
        J[:, :, 24 + q] = fj * gj
    Jd = _bmv(DR, Pc)
    p0 = torch.stack([fx[pj] * xdj[:, 0] + K[pj, 0, 2], fy[pj] * xdj[:, 1] + K[pj, 1, 2]], 1)
    return J.to(dt), Jd.to(dt), p0.to(dt)


# ================================================================ sparse (supernodal) reduced camera system
# The RCS couples two cameras only when they co-observe a query of some host (the pair graph), so it is sparse.
# Elimination nodes: one per view (its pose + the intrinsics it owns alone) and one per intrinsic parameter shared by
# >= 2 views (adjacent to every view using it; minimum degree eliminates it last, i.e. inside the root front).
# Ordering: minimum degree on the node co-observation graph (clique per host) -> elimination tree -> relaxed supernodes
# -> multifrontal fp32 Cholesky (dense fronts [own columns | struct], extend-add of the children's update matrices).
# Gauge: the rank-7 penalty G^T G (weight GAUGE_W; dense rows over all poses) is split exactly.  The part G_R^T G_R of the
# largest root front R is added inside that dense front (no fill); the rest is carried by 14 border rows [G, -I] and
# [G_R, +I], whose 14 x 14 Schur complement is inverted in fp64.  So the fp32 factor sees a gauge-fixed matrix (the
# gauge-free one is singular up to the LM damping).  When the root front holds every pose, the border cancels.
# fp64 iterative refinement against the exact system; a failed factorization makes the LM trial invalid.
MD_DENSE = 0.5     # minimum degree stops once the cheapest node touches >= this share of the rest (speed only)
SN_DENSE = 2048   # fronts up to this many parameters are merged regardless of zeros (speed only)
SN_RELAX = ((16, 1.0), (64, 0.5), (256, 0.15), (10 ** 9, 0.05))   # (max views, max zero fraction) for supernode merging


def _prior_vec(cfg, ctx, K, st):
    """focal prior (the gauge is added by the caller): diagonal (P,) and gradient (P,)"""
    f64 = dict(dtype=torch.float64, device=K.device)
    o, nf, P = st['o'], st['nf'], st['P']
    hd = torch.zeros(P, **f64)
    gp = torch.zeros(P, **f64)
    K0 = ctx['K0']
    fg = cfg['fg']
    lf = torch.log(0.5 * (K[:, 0, 0] + K[:, 1, 1]) / (0.5 * (K0[:, 0, 0] + K0[:, 1, 1])))
    hd[o:o + nf] += 1 / cfg['prior_f'] ** 2
    gp[o:o + nf].index_add_(0, fg, lf / cfg['prior_f'] ** 2)
    return hd, gp


def _min_degree(adj):
    """greedy minimum-degree elimination order of a graph given as a list of neighbor sets: repeatedly eliminate the node
    of least (degree, index) and join its neighbors into a clique (adjacency as Python-int bitsets)."""
    import numpy as np
    n = len(adj)
    nby = (n + 7) // 8
    A = np.zeros((n, 8 * nby), dtype=bool)
    for i, a in enumerate(adj):
        A[i, list(a)] = True
    bits = [int.from_bytes(r.tobytes(), 'little') for r in np.packbits(A, axis=1, bitorder='little')]
    deg = A.sum(1).astype(np.int64)
    del A
    key = deg * n + np.arange(n)                # argmin = least (degree, index) among the remaining nodes
    gone = np.iinfo(np.int64).max
    order = []
    for rem in range(n, 0, -1):
        i = int(key.argmin())
        if deg[i] >= MD_DENSE * (rem - 1):      # the remaining graph is (nearly) a clique: one dense root front
            rest = np.flatnonzero(key < gone)
            order += rest[np.argsort(key[rest])].tolist()
            break
        order.append(i)
        nb = bits[i]
        nbi = np.flatnonzero(np.unpackbits(np.frombuffer(nb.to_bytes(nby, 'little'), np.uint8), bitorder='little'))
        drop = 1 << i
        for u in nbi.tolist():
            b = (bits[u] | nb) & ~(drop | (1 << u))
            bits[u] = b
            deg[u] = b.bit_count()
        key[nbi] = deg[nbi] * n + nbi
        key[i] = gone
        bits[i] = 0
    return order


def _supernodes(adj_low, nv):
    """symbolic Cholesky on the view graph in elimination order (adj_low[j] = neighbors > j): elimination tree,
    fundamental supernodes, relaxed amalgamation (SN_RELAX), postorder.  -> list of (views (elimination positions),
    struct (positions)) in a postorder, parent index per supernode (-1 = root)"""
    N = len(adj_low)
    struct = [None] * N
    parent = [-1] * N
    kids = [[] for _ in range(N)]
    for j in range(N):
        s = set(adj_low[j])
        for c in kids[j]:
            s |= struct[c]
        s.discard(j)
        struct[j] = s
        if s:
            p = min(s)
            parent[j] = p
            kids[p].append(j)
    # fundamental supernodes (chains with nested structure)
    sn_of = [0] * N
    sns = []
    for j in range(N):
        if j > 0 and parent[j - 1] == j and len(kids[j]) == 1 and len(struct[j - 1]) == len(struct[j]) + 1:
            sn_of[j] = sn_of[j - 1]
            sns[-1][0].append(j)
        else:
            sn_of[j] = len(sns)
            sns.append([[j], None])
    for s in sns:
        s[1] = struct[s[0][-1]]
    ns = len(sns)
    sp = [sn_of[parent[s[0][-1]]] if parent[s[0][-1]] >= 0 else -1 for s in sns]
    ncol = [nv(s[0]) for s in sns]                     # parameter columns
    nview = [len(s[0]) for s in sns]
    true = [sum(nv([j]) * (nv([j]) + 1) // 2 + nv([j]) * nv(struct[j]) for j in s[0]) for s in sns]
    msz = [nv(sorted(s[1])) for s in sns]
    alive = [True] * ns
    skids = [[] for _ in range(ns)]
    for i in range(ns):
        if sp[i] >= 0:
            skids[sp[i]].append(i)
    for p in range(ns):                                # children (lower ids) are final when p is visited
        for c in sorted(skids[p], key=lambda c: -nview[c]):
            nvw = nview[c] + nview[p]
            k = ncol[c] + ncol[p]
            panel = k * (k + 1) // 2 + k * msz[p]
            z = 1. - (true[c] + true[p]) / panel
            if k <= SN_DENSE or any(nvw <= a and z <= b for a, b in SN_RELAX):
                alive[c] = False
                sns[p][0] = sns[c][0] + sns[p][0]
                nview[p], ncol[p], true[p] = nvw, k, true[c] + true[p]
                for g in skids[c]:
                    sp[g] = p
                skids[p] = [x for x in skids[p] if x != c] + skids[c]
    keep = [i for i in range(ns) if alive[i]]
    kids2 = {i: [c for c in skids[i] if alive[c]] for i in keep}
    out, par = [], {}
    stack = [(r, False) for r in reversed([i for i in keep if sp[i] < 0])]
    while stack:                                       # iterative DFS postorder
        i, vis = stack.pop()
        if vis:
            par[i] = len(out)
            out.append(i)
            continue
        stack.append((i, True))
        for c in reversed(sorted(kids2[i])):
            stack.append((c, False))
    pidx = [par[sp[i]] if sp[i] >= 0 else -1 for i in out]
    return [(sorted(sns[i][0]), sns[i][1]) for i in out], pidx


def _rcs_structure(cfg, st, N, dev):
    """ordering, supernodes, panel storage and maps of the reduced camera system (constant per BA call; cached)"""
    if 'rcs' in st:
        return st['rcs']
    held = cfg['rcs_keep']
    if held and held['rc']['P'] == st['P'] and _contained(held['rc'], st):
        # a later call (round 1) whose pattern lies inside the held FILLED pattern reuses the ordering / supernodes /
        # panels (missing entries are explicit zeros); only the index maps are rebuilt
        rc = {k_: v_ for k_, v_ in held['rc'].items() if k_ not in ('mapc', 'mapbytes')}
        hi_, hj_ = torch.tril_indices(st['Lmax'], st['Lmax'], device=dev)
        rc['htril'] = (hi_, hj_, hi_ * st['Lmax'] + hj_)
        st['rcs'] = held['rc'] = rc
        return rc
    o, nf, npp, P = st['o'], st['nf'], st['npp'], st['P']
    fg, pg = cfg['fg'], cfg.get('pg')
    v = torch.arange(N, device=dev)
    ar3 = torch.arange(3, device=dev)
    own = [3 * v[:, None] + ar3, 3 * N + 3 * v[:, None] + ar3, (o + fg)[:, None]]
    if pg is not None:
        b0 = o + nf + 2 * pg
        ppc = torch.stack([b0, b0 + 1], 1)
        own.append(torch.where((pg >= 0)[:, None], ppc, torch.full_like(ppc, P)))
    nd = _nd(cfg)
    if nd:                                     # the nd coefficients of the view's camera group (= structure())
        own.append(o + nf + npp + nd * fg[:, None] + torch.arange(nd, device=dev))
    own = torch.cat(own, 1)                                     # (N, n_own) parameters each view uses itself
    cnt = torch.bincount(own.reshape(-1), minlength=P + 1)[:P]
    owner = torch.full((P + 1,), -1, dtype=torch.long, device=dev)
    sel = (own < P) & (cnt[own.clamp(max=P - 1)] == 1)
    owner[own[sel]] = v[:, None].expand_as(own)[sel]
    # elimination nodes: the views, then the shared intrinsic parameters
    pb = torch.nonzero(owner[:P] < 0)[:, 0]
    nb = len(pb)
    owner[pb] = N + torch.arange(nb, device=dev)
    NN = N + nb
    own_np = owner[:P].cpu().numpy()
    vpar = [[] for _ in range(NN)]                              # parameters per node
    for p_ in range(P):
        vpar[own_np[p_]].append(p_)
    # co-observation graph of the nodes: clique per host (the host, its partners and the shared intrinsics they use)
    pid = st['pid']
    pv = owner[pid]
    m = pv >= 0
    hv = torch.unique(v[:, None].expand_as(pid)[m] * NN + pv[m]).cpu().numpy()
    hosts, views = hv // NN, hv % NN
    sets = [[] for _ in range(N)]
    for h_, w_ in zip(hosts.tolist(), views.tolist()):
        sets[h_].append(w_)
    adj = [set() for _ in range(NN)]
    for sv in sets:
        for a_ in sv:
            adj[a_].update(sv)
    for i in range(NN):
        adj[i].discard(i)
    order = _min_degree(adj)
    epos = [0] * NN
    for j, i in enumerate(order):
        epos[i] = j
    adj_low = [[epos[u] for u in adj[order[j]] if epos[u] > j] for j in range(NN)]
    nvp = [len(vpar[order[j]]) for j in range(NN)]
    sns, spar = _supernodes(adj_low, lambda js: sum(nvp[j] for j in js))
    # parameter positions: supernodes in postorder, each supernode's nodes contiguous
    vorder = [order[j] for s in sns for j in s[0]]
    gp = torch.full((P + 1,), -1, dtype=torch.long)
    vstart = [0] * NN
    c = 0
    for vi in vorder:
        vstart[vi] = c
        for p_ in vpar[vi]:
            gp[p_] = c
            c += 1
    roots = [si for si, p_ in enumerate(spar) if p_ < 0]
    groot = max(roots, key=lambda si: sum(nvp[j] for j in sns[si][0]))     # the largest root front carries G_R
    rcols = set(p_ for j in sns[groot][0] for p_ in range(vstart[order[j]], vstart[order[j]] + nvp[j]))
    pose_pos = gp[:6 * N].tolist()
    cancel = all(q in rcols for q in pose_pos)  # the root front holds every pose: G_R = G, the gauge rows cancel
    nbg = 0 if cancel else 14                   # gauge border rows [G, -I], [G_R, +I]
    S = []
    poff = [0]
    sn_of = torch.empty(max(P, 1), dtype=torch.long)
    rowmap = torch.full((len(sns), P), -1, dtype=torch.int32)     # local front row of each parameter, per supernode
    for si, (js, sv) in enumerate(sns):
        cols = [p_ for j in js for p_ in range(vstart[order[j]], vstart[order[j]] + nvp[j])]
        c0, k = cols[0], len(cols)
        rows = sorted(p_ for j in sv for p_ in range(vstart[order[j]], vstart[order[j]] + nvp[j]))
        sn_of[c0:c0 + k] = si
        fl = list(range(c0, c0 + k)) + rows
        rowmap[si, fl] = torch.arange(len(fl), dtype=torch.int32)
        poff.append(poff[-1] + len(fl) * k)
        S.append(dict(c0=c0, k=k, m=len(rows), rows=torch.tensor(rows, dtype=torch.long, device=dev), fl=fl,
                      flt=torch.tensor(fl, dtype=torch.long, device=dev)))
    kids = [[] for _ in S]
    for si, p_ in enumerate(spar):
        if p_ >= 0:
            kids[p_].append(si)
    for si, s in enumerate(S):                                  # extend-add maps (child update rows -> parent front)
        s['kids'] = kids[si]
        if spar[si] >= 0:
            pf = {x: i for i, x in enumerate(S[spar[si]]['fl'])}
            rel = [pf[x] for x in s['fl'][s['k']:]]
            s['rel'] = torch.tensor(rel, dtype=torch.long, device=dev)
        s.pop('fl')
    gp = gp.to(dev)
    rc = dict(gp=gp, P=P, nbg=nbg, S=S, rowmap=rowmap.to(dev).view(-1), groot=groot,
              poff=torch.tensor(poff, dtype=torch.long, device=dev), poffl=poff, sn_of=sn_of.to(dev),
              c0=torch.tensor([s['c0'] for s in S], dtype=torch.long, device=dev),
              kk=torch.tensor([s['k'] for s in S], dtype=torch.long, device=dev), trash=poff[-1])
    NC = st['egidx'].shape[1]
    rc['etril'] = torch.tril_indices(NC, NC, device=dev)
    hi_, hj_ = torch.tril_indices(st['Lmax'], st['Lmax'], device=dev)
    rc['htril'] = (hi_, hj_, hi_ * st['Lmax'] + hj_)
    rc['vpos'] = gp[:P].clone()                                # parameter -> solver slot (a permutation of 0..P-1)
    rc['vinv'] = torch.argsort(gp[:P].clone())                 # slot -> parameter
    rc['dpos'] = _fmap(rc, torch.arange(P, device=dev), torch.arange(P, device=dev))
    rmask = torch.zeros(max(P, 1), dtype=torch.float64)
    rmask[S[groot]['c0']:S[groot]['c0'] + S[groot]['k']] = 1.
    rc['rmask'] = rmask[:P].to(dev)
    rc['eye7'] = torch.eye(7, dtype=torch.float64, device=dev)
    st['rcs'] = held['rc'] = rc
    return rc


def _contained(rc, st):
    """every RCS entry of the structure st (the host-local parameter pairs) exists in rc's filled pattern"""
    P, pid = rc['P'], st['pid']
    hi, hj = torch.tril_indices(st['Lmax'], st['Lmax'], device=pid.device)
    for h0 in range(0, pid.shape[0], HOST_CHUNK):
        pg_ = pid[h0:h0 + HOST_CHUNK]
        a_, c_ = pg_[:, hi], pg_[:, hj]
        ga, gc_ = rc['gp'][a_], rc['gp'][c_]
        ra, rb = torch.maximum(ga, gc_), torch.minimum(ga, gc_)
        lrow = rc['rowmap'][rc['sn_of'][rb.clamp(0, P - 1)] * P + ra.clamp(0, P - 1)]
        if bool(((a_ < P) & (c_ < P) & ((rb < 0) | (lrow < 0))).any()):
            return False
    return True


MAP_CACHE_GB = 16.               # index maps cached per BA call up to this size and a quarter of the GPU memory budget
                                 # (speed only)
TRASH = 1 << 16                  # dropped entries (padding / fixed parameters) spread over a scratch area (no hot atomic)


def _fmap(rc, a, c):
    """flat index of the RCS entry {a, c} (an unordered pair of original parameter ids, P = none) in the lower triangle of
    the permuted RCS (supernodal panels); dropped pairs (padding / fixed parameters) -> scratch area"""
    ga, gc_ = rc['gp'][a], rc['gp'][c]
    ra, rb = torch.maximum(ga, gc_), torch.minimum(ga, gc_)
    P = rc['P']
    rbi = rb.clamp(0, max(P - 1, 0))
    s = rc['sn_of'][rbi]
    lrow = rc['rowmap'][s * P + ra.clamp(0, max(P - 1, 0))].long()
    pe = rc['poff'][s] + lrow * rc['kk'][s] + (rbi - rc['c0'][s])
    bad = (rb < 0) | (lrow < 0)
    return torch.where(bad, rc['trash'] + ((ra * 40503 + rb) & (TRASH - 1)), pe)


def _keep(rc, key, fn):
    """index maps are constant per BA call: cached in rc within MAP_CACHE_GB (else recomputed per call)"""
    cache = rc.setdefault('mapc', {})
    if key in cache:
        return cache[key]
    v_ = fn()
    sz = v_.numel() * 4
    if rc.get('mapbytes', 0) + sz <= min(MAP_CACHE_GB, 0.25 * memory.BUDGET.get('gb', math.inf)) * 2 ** 30:
        v_ = v_.int()
        cache[key] = v_
        rc['mapbytes'] = rc.get('mapbytes', 0) + sz
    return v_


def _camera_block(cfg, ctx, K, st, Be, ge, pt):
    """the lambda-independent part of the RCS: camera blocks per directed edge into the supernodal panel / border
    storage, focal prior, gauge -> H0 (panels, depths not yet eliminated), gc (camera gradient), dg (LM damping
    reference diag), gsq / Jg (gauge)"""
    f64 = dict(dtype=torch.float64, device=K.device)
    N = K.shape[0]
    P = st['P']
    rc = _rcs_structure(cfg, st, N, K.device)
    eg = st['egidx']
    H = torch.zeros(rc['trash'] + TRASH, **f64)
    ech = 16384
    ti, tj = rc['etril']
    for e0 in range(0, st['E'], ech):          # camera block per directed edge: one value per unordered column pair
        def emap(e0=e0):
            g = eg[e0:e0 + ech]
            ga, gb = g[:, ti], g[:, tj]
            return torch.where((ga == gb) & (ti != tj), -_fmap(rc, ga, gb) - 1, _fmap(rc, ga, gb))   # < 0: doubled
        mp = _keep(rc, ('e', e0), emap).long()
        val = Be[e0:e0 + ech].double()                 # columns = rc['etril'] order (tril_indices)
        val = torch.where(mp < 0, 2 * val, val)
        H.index_add_(0, torch.where(mp < 0, -mp - 1, mp).reshape(-1), val.reshape(-1))
    gc = torch.zeros(P + 1, **f64).index_add_(0, eg.reshape(-1), ge.double().reshape(-1))[:P].clone()
    hd, gp = _prior_vec(cfg, ctx, K, st)
    H.index_add_(0, rc['dpos'], hd)
    gc += gp
    Jg = pt['Jg'].double()
    n6 = Jg.shape[1]
    gsq = (Jg * Jg).sum(0)
    gc[:n6] += Jg.T @ pt['rg'].double()
    dg = H.index_select(0, rc['dpos'])
    dg[:n6] += gsq
    dg = dg.clamp(min=1e-9)                     # LM damping reference = diag(Hcc + priors + gauge)
    return dict(H0=H, gc=gc, dg=dg, gsq=gsq, Jg=Jg)


def eliminate(st, ls, lam):
    """one trial's reduced camera system from the step's assembly ls: the depth block damped (Hdd + lam clamp(Hdd,
    1e-6, 1e32)) and Schur-eliminated per host view (exact fill-in) into a copy of the camera panels H0
    -> H (camera block undamped; solve() damps it), rhs, damped Hdd, Lamd"""
    dt = DT
    rc = st['rcs']
    P, Lmax, Qmax = st['P'], st['Lmax'], st['Qmax']
    Hdd0, gd = ls['Hdd'], ls['gd']
    Lamd = lam * Hdd0.clamp(min=1e-6, max=1e32)
    Hdd = Hdd0 + Lamd
    H = ls['H0'].clone()
    N = st['pid'].shape[0]
    Hloc = ls['Hloc'].view(N, Lmax + 1, Qmax)[:, :Lmax]
    uq, us = st['uq'], st['uslot']             # queries with a host (= qh < N) and their host-local slot
    Dinv = torch.zeros(N * Qmax, dtype=dt, device=H.device)
    Dinv[us] = (1.0 / Hdd[uq]).to(dt)
    Dinv = Dinv.view(N, Qmax)
    gq = torch.zeros(N * Qmax, dtype=dt, device=H.device)
    gq[us] = (gd[uq] / Hdd[uq]).to(dt)
    gq = gq.view(N, Qmax)
    srhs = torch.zeros(P + 1, dtype=torch.float64, device=H.device)
    hc = HOST_CHUNK
    pid = st['pid']
    for h0 in range(0, N, hc):                 # exact per-host Schur fill-in, subtracted in the panels
        h1 = min(h0 + hc, N)
        Hl = Hloc[h0:h1]
        S_ = torch.bmm(Hl * Dinv[h0:h1, None, :], Hl.transpose(1, 2))
        pg_ = pid[h0:h1]
        hi, hj, hij = rc['htril']
        mp = _keep(rc, ('h', h0), lambda: _fmap(rc, pg_[:, hi], pg_[:, hj])).long()
        H.index_add_(0, mp.reshape(-1), S_.view(h1 - h0, -1).index_select(1, hij).double().reshape(-1), alpha=-1)
        srhs.index_add_(0, pg_.reshape(-1), torch.bmm(Hl, gq[h0:h1, :, None])[..., 0].double().reshape(-1))
        del S_
    return dict(H=H, rhs=-ls['gc'] + srhs[:P], Hdd=Hdd, Lamd=Lamd)


def solve(st, ls, el, lam, pa):
    """LM-damped solve of one trial's system (ls: the step's assembly, el: eliminate()) + depth back-substitution
    -> dth, ddl, ok (the fp32 factorization succeeded), pred (decrease of the undamped quadratic model at the step,
    depth terms included)"""
    f64 = dict(dtype=torch.float64, device=el['H'].device)
    Jg = ls['Jg']
    dth, ok, pr = _finish_sparse(st['rcs'], el['H'], el['rhs'], ls['dg'], ls['gsq'], Jg, lam, Jg.shape[1])
    hcd, Hdd = ls['hcd'], el['Hdd']
    dthx = torch.cat([dth, torch.zeros(1, **f64)])
    back = torch.zeros(Hdd.shape[0], **f64)
    einv = st['einv']
    ch = 2_000_000
    for a in range(0, len(pa), ch):
        b = min(a + ch, len(pa))
        back.index_add_(0, pa[a:b].long(), (hcd[a:b].double() * dthx[st['egidx'][einv[a:b]]]).sum(1))
    ddl = (-ls['gd'] - back) / Hdd
    # full-space model decrease = reduced camera model + the depth Newton term (Hdd: the damped depth block)
    # + the depth damping term of the undamped model
    pr = pr + 0.5 * (ls['gd'] ** 2 / Hdd).sum()
    pr = pr + 0.5 * (el['Lamd'] * ddl * ddl).sum()
    return dth, ddl, ok, pr


def _finish_sparse(rc, H, rhs, dg, gsq, Jg, lam, n6):
    """LM-damped (lam clamp(diag, 1e-6, 1e32)), Jacobi-scaled solve of (B + G^T G) dth = rhs, B in supernodal panel /
    border storage (block comment): fp32 factor + fp64 iterative refinement (no host synchronization).
    -> dth, ok (the factorization succeeded), pred (decrease of the undamped camera model at dth)"""
    from torch.linalg import solve_triangular as trs
    dev = H.device
    f64 = dict(dtype=torch.float64, device=dev)
    P, nbg, S = rc['P'], rc['nbg'], rc['S']
    poff, vpos = rc['poffl'], rc['vpos']
    lamd = lam * dg.clamp(min=1e-6, max=1e32)
    H.index_add_(0, rc['dpos'], lamd)
    hdiag = H.index_select(0, rc['dpos'])
    hdiag[:n6] += gsq
    d = hdiag.clamp(min=1e-30).rsqrt()
    ds = d.index_select(0, rc['vinv'])
    pan64 = []
    for si, s in enumerate(S):                  # Jacobi scaling; diagonal blocks made symmetric (assembled lower only)
        k, c0 = s['k'], s['c0']
        p = H[poff[si]:poff[si + 1]].view(k + s['m'], k)
        p[:k].mul_(ds[None, c0:c0 + k]).mul_(ds[c0:c0 + k, None])
        if s['m']:
            p[k:].mul_(ds[None, c0:c0 + k]).mul_(ds.index_select(0, s['rows'])[:, None])
        D = p[:k]
        D.copy_(D.tril() + D.tril(-1).mT)
        pan64.append(p)
    Gd = torch.zeros(7, P, **f64)              # gauge rows G D in solver order (pose columns only)
    Gd[:, vpos[:n6]] = Jg * d[None, :n6]
    bs = (rhs * d).index_select(0, rc['vinv'])
    if nbg:                                     # border [G, -I], [G_R, +I] (G_R = G restricted to the root front(s))
        Gr = Gd * rc['rmask']
        E64 = torch.cat([Gd, Gr])
        C64 = torch.block_diag(-rc['eye7'], rc['eye7'])
        Gr32 = Gr.float()
    else:                                       # the root front holds every pose: G_R = G, the border cancels exactly
        Gr32 = Gd.float()

    def mv(x):                                  # exact scaled system (B + G^T G) x in fp64
        y = torch.zeros_like(x)
        for si, s in enumerate(S):              # lower panel [D; L21]: y_cols += [D; L21]^T x_front, y_rows += L21 x_cols
            p, k, c0 = pan64[si], s['k'], s['c0']
            if s['m']:
                y[c0:c0 + k] += p.mT @ x.index_select(0, s['flt'])
                y.index_add_(0, s['rows'], p[k:] @ x[c0:c0 + k])
            else:
                y[c0:c0 + k] += p @ x[c0:c0 + k]
        y += Gd.mT @ (Gd @ x)
        return y

    def factor():                               # multifrontal fp32 Cholesky (fronts = [own columns | struct])
        Lp, U, infos = [None] * len(S), {}, []
        for si, s in enumerate(S):
            k, m, c0 = s['k'], s['m'], s['c0']
            n = k + m
            F = torch.zeros(n, n, dtype=torch.float32, device=dev)
            F[:, :k] = pan64[si]
            if si == rc['groot']:               # + G_R^T G_R in the largest root front (removed again by the G_R rows)
                gr = Gr32[:, c0:c0 + k]
                F[:k, :k].addmm_(gr.mT, gr)
            for ci in s['kids']:                # extend-add of the children's update matrices
                r = S[ci]['rel']
                F.view(-1).index_add_(0, (r[:, None] * n + r[None, :]).view(-1), U.pop(ci).view(-1))
            L, info = torch.linalg.cholesky_ex(F[:k, :k])
            infos.append(info)
            L21 = trs(L.mT, F[k:, :k], upper=True, left=False) if m else None
            Lp[si] = (L, L21)
            if 'rel' in s:
                U[si] = torch.addmm(F[k:, k:], L21, L21.mT, alpha=-1)
            del F
        W, Sinv, ok = None, None, torch.stack(infos).abs().max() == 0
        if nbg:                                 # W = (L^-1 E^T)^T by an fp64 forward substitution (14 right-hand sides) on
            Y = E64.mT.clone()                  # the fp32 factor (the border Schur complement can be ill-conditioned)
            for si, s in enumerate(S):
                L, L21 = Lp[si]
                k, c0 = s['k'], s['c0']
                ys = trs(L.double(), Y[c0:c0 + k], upper=False)
                Y[c0:c0 + k] = ys
                if L21 is not None:
                    Y.index_add_(0, s['rows'], L21.double() @ ys, alpha=-1)
            W = Y.mT.contiguous()
            Sinv, info = torch.linalg.inv_ex(C64 - W @ W.mT)       # 14 x 14 border Schur complement, fp64
            ok = ok & (info == 0) & torch.isfinite(Sinv).all()
        return (Lp, W, Sinv), ok

    def psolve(fac, r):                         # M^-1 r: fp32 supernodal factor (+ fp64 gauge border)
        Lp, W, Sinv = fac
        y = r.float()
        for si, s in enumerate(S):
            L, L21 = Lp[si]
            k, c0 = s['k'], s['c0']
            ys = trs(L, y[c0:c0 + k, None], upper=False)
            y[c0:c0 + k] = ys[:, 0]
            if L21 is not None:
                y.index_add_(0, s['rows'], (L21 @ ys)[:, 0], alpha=-1)
        if nbg:                                 # border block in fp64: x_b = S^-1 (0 - W y), y <- y - W^T x_b
            y64 = y.double()
            y = (y64 - W.mT @ (Sinv @ -(W @ y64))).float()
        for si in range(len(S) - 1, -1, -1):
            s = S[si]
            L, L21 = Lp[si]
            k, c0 = s['k'], s['c0']
            zk = y[c0:c0 + k, None]
            if L21 is not None:
                zk = zk - L21.mT @ y.index_select(0, s['rows'])[:, None]
            y[c0:c0 + k] = trs(L.mT, zk, upper=True)[:, 0]
        return y.double()

    nbs = bs.norm() + 1e-300

    def refine(fac, iters):                     # M^-1 bs + iterative refinement until the residual is <= 1e-12 |bs|
        x = psolve(fac, bs)                     # (masked updates = a loop that stops there, no host sync)
        go = torch.ones((), dtype=torch.bool, device=dev)
        for _ in range(iters):
            r = bs - mv(x)
            go = go & (r.norm() > 1e-12 * nbs)
            x = torch.where(go, x + psolve(fac, r), x)
        return x, bs - mv(x)
    fac, ok = factor()
    x, rf = refine(fac, 4)                      # a stalled refinement is accepted (only a failed factor is invalid)
    dth = x.index_select(0, vpos) * d
    pred = 0.5 * ((bs * x).sum() + (x * rf).sum() + (lamd * dth * dth).sum())    # x.A x = x.(bs - rf), exact for any x
    return dth, ok, pred


def apply_step(cfg, T, K, dl, dth, ddl, s0):
    N = T.shape[0]
    o, nf, npp, _ = layout(cfg, N)
    f64 = dict(dtype=torch.float64, device=T.device)
    om = dth[:3 * N].view(N, 3)
    tau = dth[3 * N:6 * N].view(N, 3) * s0
    Rr = geometry.so3_exp(om)
    T2 = torch.eye(4, **f64).repeat(N, 1, 1)
    T2[:, :3, :3] = Rr @ T[:, :3, :3]
    T2[:, :3, 3] = torch.einsum('nij,nj->ni', Rr, T[:, :3, 3]) + tau
    df = dth[o:o + nf][cfg['fg']]
    K2 = K.clone()
    K2[:, 0, 0] = K[:, 0, 0] * torch.exp(df)
    K2[:, 1, 1] = K[:, 1, 1] * torch.exp(df)
    f = 0.5 * (K2[:, 0, 0] + K2[:, 1, 1])      # focal bound f_lo / f_hi (pipeline: field of view in [1, 160] deg)
    sc = f.clamp(min=cfg['f_lo'], max=cfg['f_hi']) / f
    K2[:, 0, 0] = K2[:, 0, 0] * sc
    K2[:, 1, 1] = K2[:, 1, 1] * sc
    if npp:
        pg = cfg['pg']
        dc = dth[o + nf:o + nf + npp].view(-1, 2)[pg.clamp(min=0)] * (pg >= 0)[:, None]
        K2[:, 0, 2] = K[:, 0, 2] + dc[:, 0]
        K2[:, 1, 2] = K[:, 1, 2] + dc[:, 1]
    if _nd(cfg):                               # (k1, k2, p1, p2) carried in K (cameras.kdist)
        dk = dth[o + nf + npp:].view(-1, 4)[cfg['fg']]
        K2[:, 2, 0] = K[:, 2, 0] + dk[:, 0]
        K2[:, 2, 1] = K[:, 2, 1] + dk[:, 1]
        K2[:, 0, 1] = K[:, 0, 1] + dk[:, 2]
        K2[:, 1, 0] = K[:, 1, 0] + dk[:, 3]
    return T2, K2, dl + ddl


def init_K(cfg, Kinit):
    """grouped init: per camera group the geometric mean of the views' f (pixel aspect of K kept), the mean pp and lens"""
    K = Kinit.clone()
    fg = cfg['fg']
    lf = torch.log(0.5 * (K[:, 0, 0] + K[:, 1, 1]))
    ng = int(fg.max()) + 1
    g = torch.zeros(ng, dtype=torch.float64, device=K.device).index_add_(0, fg, lf)
    g = g / torch.bincount(fg, minlength=ng).double()
    f = torch.exp(g[fg])
    rho = K[:, 1, 1] / K[:, 0, 0]
    K[:, 0, 0] = 2 * f / (1 + rho)
    K[:, 1, 1] = 2 * f * rho / (1 + rho)
    for i, j in ((0, 2), (1, 2), (2, 0), (2, 1), (0, 1), (1, 0)):       # pp, distortion coefficients (cameras.py)
        K[:, i, j] = (torch.zeros_like(g).index_add_(0, fg, K[:, i, j]) / torch.bincount(fg, minlength=ng))[fg]
    return K


GRAPH_MAX_OBS = 4_000_000   # BA calls up to this many observations replay their LM steps as CUDA graphs (speed only)
CAPTURE = {}                # the capture stream and the graph memory pool that the two graphs of a BA call share;
                            # pipeline.run() clears it after the call, which gives the memory back


class _Graphed:
    """fn(x) for a pytree x of fixed-shape tensors, replayed as one CUDA graph (the same kernels, the same values):
    call 1 runs eagerly (warm-up), the next captures, later calls copy x into the static inputs and replay.  The outputs
    are static buffers, overwritten by the next call (of either BA graph: they share one memory pool).
    after: the graph whose outputs fn reads.  It must be captured first: a graph captured later could place its outputs
    in memory that the replay of this one overwrites."""

    def __init__(self, fn, on=True, after=None):
        self.fn, self.on, self.after, self.n, self.g = fn, on, after, 0, None

    def __call__(self, x):
        self.n += 1
        if not self.on or self.n == 1 or (self.after is not None and self.after.g is None):
            return self.fn(x)
        leaves, spec = tree_flatten(x)
        if self.g is None:
            self.xs = [v.clone() if torch.is_tensor(v) else v for v in leaves]
            if not CAPTURE:
                CAPTURE.update(side=torch.cuda.Stream(), pool=torch.cuda.MemPool())
            self.g, cur, side = torch.cuda.CUDAGraph(), torch.cuda.current_stream(), CAPTURE['side']
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                self.g.capture_begin(pool=CAPTURE['pool'].id)
                try:
                    self.out = self.fn(tree_unflatten(self.xs, spec))
                except torch.cuda.OutOfMemoryError:         # a capture cannot reuse the allocator's cached memory
                    self.on = False
                finally:
                    self.g.capture_end()
            cur.wait_stream(side)
            if not self.on:
                self.g = self.xs = None
                return self.fn(x)
        else:
            for a, b in zip(self.xs, leaves):
                if torch.is_tensor(a):
                    a.copy_(b)
        self.g.replay()
        return self.out


def weighted_median(x, w):
    x, i = x.sort()
    c = w[i].double().cumsum(0)
    return round(float(x[torch.searchsorted(c, c[-1:] / 2)]), 4)


def bundle_adjust(cfg, ctx, T0, Kinit, Kanchor, m, w, dl0):
    """levenberg_marquardt(), with a second attempt for 'opencv' cameras that start without distortion.

    Under strong distortion the first steps can overshoot to a lens that is not invertible, and the solver stops
    early.  It then solves for a pinhole camera first, starts again from there, and keeps the better result."""
    T, K, dl, info = levenberg_marquardt(cfg, ctx, T0, Kinit, Kanchor, m, w, dl0)
    if info['stop'] == 'invalid' and _nd(cfg) and not _fish(cfg) and not any(
            bool(x.any()) for x in cameras.kdist(Kinit)):
        pinhole = {k: v for k, v in cfg.items() if k not in ('nd', 'model')}
        T1, K1, dl1, first = levenberg_marquardt(dict(pinhole, rcs_keep={}), ctx, T0, Kinit, Kanchor, m, w, dl0)
        T1, K1, dl1, last = levenberg_marquardt(dict(cfg, rcs_keep={}), ctx, T1, K1, Kanchor, m, w, dl1)
        total = {k: info[k] + first[k] + last[k] for k in ('t_ba', 'n_acc', 'n_try', 'n_invalid')}
        if last['cost'] < info['cost']:
            T, K, dl = T1, K1, dl1
            info = dict(last, reproj_px=[info['reproj_px'][0], last['reproj_px'][1]])
        info.update(total)
    return T, K, dl, info


def levenberg_marquardt(cfg, ctx, T0, Kinit, Kanchor, m, w, dl0):
    """robust LM bundle adjustment (module doc).  cfg: intrinsics groups (fg, pg, nd), priors (prior_d, prior_f),
    T_ff (gauge reference), f_lo / f_hi (focal bounds).  ctx: uv / dq (query pixel, FF
    depth), pa / pi / pj (query, host, partner per observation), qv.  m (M,2) measured pixels, w (M,) weights, dl0 (Q,)
    log-depth start.  cfg['rs'] (video, rolling shutter; rolling_shutter.py): dict(ts (N,) timestamps, sigma (s) prior
    on the readout, box (N,4), grp (N,) camera of each view, rho (G,) start readout); info['rho'] is the
    fitted readout.
    -> T, K, dl, info (time, accepted / tried trials, stop reason, invalid trials, final cost, weighted
    median reprojection error at the start and the end in frame pixels)"""
    N = T0.shape[0]
    # observations sorted by directed edge (host, partner), then query (assembly segments)
    o_ = torch.argsort((ctx['pi'] * N + ctx['pj']) * ctx['uv'].shape[0] + ctx['pa'])
    ctx = dict(ctx, pa=ctx['pa'][o_], pj=ctx['pj'][o_], pi=ctx['pi'][o_])
    m, w = m[o_], w[o_]
    rs = cfg.get('rs')
    if rs is not None:       # rolling shutter: the solver works on corrected copies (updated in place at every LM step)
        uv0, m0 = ctx['uv'], m
        ctx = dict(ctx, uv=uv0.clone())
        m = m0.clone()
    T = T0.clone()
    K = init_K(cfg, Kinit)
    K0p = init_K(cfg, Kanchor)
    ctx = dict(ctx, K0=K0p)
    dl = dl0.clone()
    s0 = float(geometry.scene_scale(T0))
    cfg = dict(cfg, _scale=s0)
    ic, hc = 1.0 / CAUCHY_PX, 0.5 * CAUCHY_PX ** 2

    def meas_defined(K_, ch=3_000_000):
        """lens-model invertibility rule, partner side: the camera map must be invertible (unfolded, on the primary
        sheet) at every OBSERVED pixel; host query pixels are checked by the unprojection itself (NaN when undefined),
        the partner's measured pixels m here.  The model projections of outliers can land anywhere and are not
        observed pixels."""
        if _fish(cfg):
            pj_ = ctx['pj']
            return torch.cat([fisheye.meas_defined(m[a_:a_ + ch], K_[pj_[a_:a_ + ch]]) for a_ in range(0, len(pj_), ch)])
        return cameras.defined(m, ctx['pj'], K_)
    mdef = meas_defined(K) if _nd(cfg) else None

    def project(T_, K_, dl_, ch=3_000_000, cx=None):
        """-> (p, z), host rays (with a lens model: per query, reused by the assembly at this state; else None).  cx: another
        context (other query pixels; rolling shutter)"""
        cx = ctx if cx is None else cx
        if _fish(cfg):
            hq = fisheye.host_rays(cx, K_)
            pr = (lambda c_: fisheye.project_rad(c_, T_, K_, dl_, hq))
        else:
            hq = host_rays(cx, K_) if _nd(cfg) else None
            pr = (lambda c_: project_rad(c_, T_, K_, dl_, hq)) if _nd(cfg) else (lambda c_: project_pin(c_, T_, K_, dl_))
        M_ = len(cx['pa'])
        if M_ <= ch:
            return pr(cx), hq
        out = [pr(dict(cx, pa=cx['pa'][a_:a_ + ch], pj=cx['pj'][a_:a_ + ch], pi=cx['pi'][a_:a_ + ch]))
               for a_ in range(0, M_, ch)]           # chunked: bounded per-observation temporaries
        return (torch.cat([o_[0] for o_ in out]), torch.cat([o_[1] for o_ in out])), hq

    def cost(T_, K_, dl_, pz=None, gt=None):
        """-> E (0-d tensor), r, ok, ((p, z), host rays), gauge terms.  pz / gt: the projection / gauge terms of this
        state when already known (the next step starts at the accepted trial's state)"""
        (p, z), hq = project(T_, K_, dl_) if pz is None else pz
        r = (p - m).norm(dim=1)
        ok = torch.isfinite(r)                    # a non-finite r has no cost term
        rho = torch.where(ok, hc * torch.log1p((r * ic) ** 2), torch.zeros_like(r))
        lf = torch.log(0.5 * (K_[:, 0, 0] + K_[:, 1, 1]) / (0.5 * (K0p[:, 0, 0] + K0p[:, 1, 1])))
        E = (w * ok * rho).sum() + 0.5 * (dl_ ** 2).sum() / cfg['prior_d'] ** 2 + 0.5 * (lf ** 2).sum() / cfg['prior_f'] ** 2
        gt = gauge_terms(cfg, T_, s0) if gt is None else gt
        return E + gt['E'], r, ok, ((p, z), hq), gt

    if rs is not None:
        rho = rs['rho'].clone()
        sig2 = rs['sigma'] ** 2

        def rs_coords(T_, K_, dl_, rho_):
            """corrected query pixels and observations at the state (T_, K_, dl_) for readout rho_"""
            (_, zm), _ = project(T_, K_, dl_, cx=dict(ctx, uv=uv0))
            return rolling_shutter.correct(rs, rho_, T_, K_, ctx['qv'], ctx['pj'], uv0, m0, (ctx['dq'] * torch.exp(dl_), zm))

        def rs_resid(T_, K_, dl_, uvc, mc):
            (p, _), _ = project(T_, K_, dl_, cx=dict(ctx, uv=uvc))
            e = p - mc
            return e, torch.isfinite(e).all(1)

        def rs_energy(T_, K_, dl_, rho_, uvc, mc):     # the terms that depend on rho: data (Cauchy) + readout prior
            e, ok_ = rs_resid(T_, K_, dl_, uvc, mc)
            r = torch.where(ok_, e.norm(dim=1), torch.zeros_like(e[:, 0]))
            return float((w * hc * torch.log1p((r * ic) ** 2)).sum()) + 0.5 * float((rho_ ** 2).sum()) / sig2

        def rho_step(T_, K_, dl_, rho_, eps=1e-3):
            """one robust Gauss-Newton step per camera on rho (finite-difference Jacobian, IRLS weights of the Cauchy
            loss, prior), halved until the energy does not increase -> rho, corrected query pixels / observations"""
            uvc, mc = rs_coords(T_, K_, dl_, rho_)
            e0, ok_ = rs_resid(T_, K_, dl_, uvc, mc)
            e0 = torch.where(ok_[:, None], e0, torch.zeros_like(e0))
            wi_ = torch.where(ok_, w / (1 + (e0.norm(dim=1) / CAUCHY_PX) ** 2), torch.zeros_like(w))
            new = rho_.clone()
            for g in range(len(rho_)):
                rp = rho_.clone()
                rp[g] += eps
                e1, ok1 = rs_resid(T_, K_, dl_, *rs_coords(T_, K_, dl_, rp))
                Jr = torch.where((ok_ & ok1)[:, None], (e1 - e0) / eps, torch.zeros_like(e0))
                num = float((wi_[:, None] * Jr * e0).sum()) + float(rho_[g]) / sig2
                den = float((wi_[:, None] * Jr * Jr).sum()) + 1.0 / sig2
                new[g] = rho_[g] - num / den
            Eo = rs_energy(T_, K_, dl_, rho_, uvc, mc)
            for _ in range(4):
                uvn, mn = rs_coords(T_, K_, dl_, new)
                if rs_energy(T_, K_, dl_, new, uvn, mn) <= Eo:
                    return new, uvn, mn
                new = 0.5 * (new + rho_)
            return rho_, uvc, mc

    def xnorm(T_, K_, dl_):      # parameter-tolerance reference |x|: (rotation vector, t / s0, log f, pp, k) + log depth
        v = [geometry.so3_log(T_[:, :3, :3]).reshape(-1), T_[:, :3, 3].reshape(-1) / s0,
             torch.log(0.5 * (K_[:, 0, 0] + K_[:, 1, 1])), K_[:, :2, 2].reshape(-1), K_[:, 2, :2].reshape(-1),
             K_[:, 0, 1], K_[:, 1, 0], dl_]
        return torch.cat(v).norm()
    # one LM step = an assembly (graph A) and trials (graph B: Schur elimination with the damped depth block, solve,
    # step, the pinhole trial cost); small problems replay both as CUDA graphs.
    # One host sync per trial: [E1,] pred, |step|^2, factor ok, gradient max-norm, |x| (the step's tolerances)
    graphs = len(ctx['pa']) <= GRAPH_MAX_OBS
    own = (lambda x: tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, x)) if graphs else (lambda x: x)
    pa = ctx['pa']
    g_asm = _Graphed(lambda x: assemble(cfg, ctx, x['T'], x['K'], x['dl'], m, x['w'], s0, pt=x['pt'], rays=x['rays']),
                     graphs)

    def trial(x):
        st = ctx['_st']
        el = eliminate(st, x['ls'], x['lam'])
        dth, ddl, ok_, pred_ = solve(st, x['ls'], el, x['lam'], pa)
        del el
        T_, K_, dl_ = apply_step(cfg, x['T'], x['K'], x['dl'], dth, ddl, s0)
        ev = [pred_.double(), dth.norm() ** 2 + ddl.norm() ** 2, ok_.double(), x['ls']['gmax'], x['xn']]
        if _nd(cfg):             # lens models: the trial's cost runs eagerly (host Newton in the unprojection)
            return T_, K_, dl_, torch.stack(ev), None
        cst = cost(T_, K_, dl_)
        return T_, K_, dl_, torch.stack([cst[0]] + ev), cst
    g_trial = _Graphed(trial, graphs, after=g_asm)
    f64 = dict(dtype=torch.float64, device=T0.device)
    t0 = geometry.sync()
    radius, vfac = RADIUS0, 2.
    lam = 1. / radius
    nacc = ntry = ninv = ninv_tot = 0
    stop = None
    E0 = None                   # the cost of the current state = its accepting trial's E1 (the same computation)
    pz_cur, pt = None, None     # projection / gauge terms of the current state (from its accepting trial)
    r_start = None              # the residuals at the start (reported only)
    while True:                 # one LM step: one assembly at the current state, trials until one is accepted or a stop
        if rs is not None:      # rolling shutter: one rho step and the corrections at the current state
            if E0 is None:      # (first step: the energy at the start readout)
                uvc, mc = rs_coords(T, K, dl, rho)
                ctx['uv'].copy_(uvc)
                m.copy_(mc)
                E0 = float(cost(T, K, dl, None, pt)[0])
            Eb = E0             # the function tolerance compares with the energy before the readout / correction update
            rho, uvc, mc = rho_step(T, K, dl, rho)
            ctx['uv'].copy_(uvc)
            m.copy_(mc)
            del uvc, mc
            pz_cur, E0 = None, None
            if mdef is not None:
                mdef = meas_defined(K)
        E0_t, r, ok, pz_cur, pt = cost(T, K, dl, pz_cur, pt)
        if r_start is None:
            r_start = (r, ok)
        if E0 is None:
            E0 = float(E0_t)
        Ef = E0 if rs is None else Eb
        wi = (w * ok / (1 + (r / CAUCHY_PX) ** 2)).double()      # IRLS weight of the Cauchy loss
        wi = torch.where(ok, wi, torch.zeros_like(wi))
        ls = g_asm(dict(T=T, K=K, dl=dl, w=wi, pt=dict(Jg=pt['Jg'], rg=pt['rg']), rays=pz_cur[1]))
        xn = xnorm(T, K, dl)
        while True:
            if ntry >= cfg['max_trials']:
                stop = 'max_trials'
                break
            ntry += 1
            T2, K2, dl2, eo, cst = g_trial(dict(ls=ls, T=T, K=K, dl=dl, lam=torch.tensor(lam, **f64), xn=xn))
            eo = eo.tolist()         # the trial's one host sync
            if _nd(cfg):
                pred, snorm2, okf, gmax, xnf = eo
                cst = cost(T2, K2, dl2)
                E1 = float(cst[0])
            else:
                E1, pred, snorm2, okf, gmax, xnf = eo
            if gmax <= GTOL:         # gradient tolerance at this state (cameras, log depths): no trial is taken
                stop = 'gtol'
                ntry -= 1
                break
            _, _, _, pz1, pt1 = cst
            if not okf:              # failed factorization: invalid trial
                E1 = float('inf')

            def good(E1_):
                return pred > 0 and math.isfinite(E1_) and (E0 - E1_) > MIN_RHO * pred
            if _nd(cfg) and bool((torch.isfinite(pz_cur[0][0]).all(1) & ~torch.isfinite(pz1[0][0]).all(1)).any()):
                E1 = float('inf')        # the lens model must stay invertible wherever it is observed
            elif mdef is not None and good(E1):      # ... at the partners' observed pixels too
                mdef2 = meas_defined(K2)
                if bool((mdef & ~mdef2).any()):
                    E1 = float('inf')
                else:
                    mdef = mdef2
            if math.isfinite(E1) and pred > 0:      # Ceres order: parameter, then function tolerance on the candidate
                if snorm2 ** 0.5 <= PTOL * (xnf + PTOL):
                    stop = 'ptol'
                    break
                if abs(Ef - E1) <= FTOL * Ef:
                    stop = 'ftol'
                    break
            if good(E1):             # Ceres StepAccepted
                rho_ = (E0 - E1) / pred
                radius = min(1e16, radius / max(1. / 3., 1. - (2. * rho_ - 1.) ** 3))
                vfac = 2.
                lam = 1. / radius
                nacc += 1
                ninv = 0
                break
            radius /= vfac           # Ceres StepRejected (also for invalid trials)
            vfac *= 2.
            lam = 1. / radius
            if math.isfinite(E1):
                ninv = 0
            else:
                ninv += 1
                ninv_tot += 1
            if ninv >= MAX_INVALID:
                stop = 'invalid'
                break
            if radius < MIN_RADIUS:
                stop = 'min_radius'
                break
        del ls
        if stop:
            break
        T, K, dl = own((T2, K2, dl2))
        pz_cur, pt = own((pz1, pt1))
        E0 = E1
    seen = torch.bincount(torch.cat([ctx['pi'], ctx['pj']]), minlength=N) > 0
    T = torch.where(seen[:, None, None], T, T0)          # an image without matches keeps its pose
    info = dict(t_ba=geometry.sync() - t0, n_acc=nacc, n_try=ntry, stop=stop, n_invalid=ninv_tot, cost=E0)
    _, r, ok = cost(T, K, dl)[:3]
    info['reproj_px'] = [weighted_median(r_[ok_], w[ok_]) for r_, ok_ in (r_start, (r, ok))]        # frame pixels
    if rs is not None:
        info['rho'] = rho
        info['rho_ms'] = [round(1e3 * float(x), 3) for x in rho]
    return T, K, dl, info
