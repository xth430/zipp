"""Fine alignment and confidence (paper Sec. 3.2, Eqs. 1, 3, 4): one fused Triton kernel per coarse-to-fine stage.
The template, a 7 x 7 grid of samples around the query, is warped by the predicted depth, so each level only searches a
translation (Eq. 3).  The confidence, the precision Lambda and the weight w = sqrt(det Lambda) (Eq. 4), reuses the 3 x 3
costs of the search, so it needs no extra head.
Per query x (view a) and partner b, at level s with window radius R:
  A taps   : 7 x 7 taps, spacing 4 cells of view a's level-s map, around x; per tap the camera-frame point from the FF
             depth (times the query's BA depth correction); weight 1 for a tap inside a's content.
  candidate: y + rel_p + k * cell_b (k in [-R, R]^2, cell_b = one level-s cell of view b), rel_p = the tap's FF-depth
             warp relative to the warped query (with an opencv lens: the pinhole part of the cameras).
  cost     : zero padding: weighted mean over ALL taps of (1 - cos); a tap outside b's
             content or with an undefined warp (behind b / non-finite) has feature 0, i.e. 1 - cos = 1.
  readout  : hard argmin + per-axis 3-point parabola (at a window edge: in the nearest inner row /
             column); the next stage is centered at the vertex.
  sigma    : Lambda = H / (2 c_min) in frame px (cells -> px with cell_b * box_b / 2); log sigma = -1/4 log det Lambda;
             a measurement whose Lambda is not positive definite is dropped.
The differentiable twin used for training is train/ops.py (the same operator)."""
import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import features, geometry

P_TAPS, DIL = 7, 4      # A-side window: 7 x 7 taps spaced 4 cells of the level


def grid_off(P, device):
    k = torch.arange(P, device=device, dtype=torch.float32) - (P - 1) / 2
    gy, gx = torch.meshgrid(k, k, indexing='ij')
    return torch.stack([gx, gy], -1).reshape(-1, 2)


def cells(A, v):
    """(M,2) normalized size of one map cell of views v (A = (V,4) affine of the level)"""
    a = A[v]
    return torch.stack([1.0 / a[:, 0], 1.0 / a[:, 2]], 1)


def tap_positions(xq, A, v):
    """the 7 x 7 taps around queries xq (M,2) of views v (normalized; A = (V,4) affine of the level) -> (M,P*P,2)"""
    return xq[:, None] + grid_off(P_TAPS, xq.device)[None] * cells(A, v)[:, None] * DIL


def information(H, cmin, cell_b, box_b):
    """cost Hessian per cell^2 -> Lambda in frame px^-2, log sigma = -1/4 log det Lambda and ok = Lambda
    positive definite (a measurement whose Lambda is not PD is dropped; its log sigma is 0)"""
    cpx = cell_b * box_b[:, 2:4].to(cell_b) / 2                                 # frame px per cell (x, y)
    Hpx = H / (cpx[:, :, None] * cpx[:, None, :])
    Lam = Hpx / (2 * cmin.clamp(min=1e-4))[:, None, None]
    det = Lam[:, 0, 0] * Lam[:, 1, 1] - Lam[:, 0, 1] ** 2
    ok = (Lam[:, 0, 0] > 0) & (det > 0) & torch.isfinite(det)
    ls = torch.where(ok, -0.25 * torch.log(det.clamp(min=1e-30)), torch.zeros_like(det))
    return Lam, ls, ok


@triton.jit(do_not_specialize=['H', 'W'])     # canvas sizes vary per item: no per-value recompilation
def _stage_kernel(Fm, fA, PcA, okA, qid, vbi, yv, AFF, Rt, Kb, BB, TC, out_cost, out_den,
                  H, W, C, P, CSTR, ASTR,
                  R: tl.constexpr, NG: tl.constexpr, BLOCK_G: tl.constexpr, BLOCK_C: tl.constexpr,
                  NCB: tl.constexpr, BLOCK_P: tl.constexpr, TARGETS: tl.constexpr):
    """one coarse-to-fine stage for measurement m (one program per measurement): cost of the (2R+1)^2 candidates
    summed over the 7 x 7 A taps.  The candidates of a tap sit on integer map-cell offsets with ONE bilinear weight
    pair, so their corner reads are the (2R+2)^2 pixels of one patch: the feature dot product is computed once per
    pixel and the four corners are gathered from it.  Tap warp: the pinhole projection of the tap's camera point
    (PcA (Q,P,4)), or with TARGETS the per-(measurement, tap) targets PcA (M,P,3) = [tnx, tny, ok] computed outside
    (other camera models, fisheye.tap_targets)."""
    m = tl.program_id(0)
    q = tl.load(qid + m).to(tl.int64)
    vb = tl.load(vbi + m).to(tl.int64)
    y0 = tl.load(yv + 2 * m)
    y1 = tl.load(yv + 2 * m + 1)
    if not TARGETS:
        r00 = tl.load(Rt + 12 * m + 0)
        r01 = tl.load(Rt + 12 * m + 1)
        r02 = tl.load(Rt + 12 * m + 2)
        r10 = tl.load(Rt + 12 * m + 3)
        r11 = tl.load(Rt + 12 * m + 4)
        r12 = tl.load(Rt + 12 * m + 5)
        r20 = tl.load(Rt + 12 * m + 6)
        r21 = tl.load(Rt + 12 * m + 7)
        r22 = tl.load(Rt + 12 * m + 8)
        t0 = tl.load(Rt + 12 * m + 9)
        t1 = tl.load(Rt + 12 * m + 10)
        t2 = tl.load(Rt + 12 * m + 11)
        fx = tl.load(Kb + 4 * m + 0)
        fy = tl.load(Kb + 4 * m + 1)
        cx = tl.load(Kb + 4 * m + 2)
        cy = tl.load(Kb + 4 * m + 3)
        bx = tl.load(BB + 4 * m + 0)
        by = tl.load(BB + 4 * m + 1)
        bw = tl.load(BB + 4 * m + 2)
        bh = tl.load(BB + 4 * m + 3)
    tcx = tl.load(TC + 3 * m + 0)
    tcy = tl.load(TC + 3 * m + 1)
    okc = tl.load(TC + 3 * m + 2)
    ax = tl.load(AFF + 4 * vb + 0)
    axb = tl.load(AFF + 4 * vb + 1)
    ay = tl.load(AFF + 4 * vb + 2)
    ayb = tl.load(AFF + 4 * vb + 3)

    g = tl.arange(0, BLOCK_G)
    gok = g < NG
    n = 2 * R + 1
    ky = (g // n).to(tl.float32) - R
    kx = (g % n).to(tl.float32) - R
    kyi = g // n
    kxi = g % n
    cc = tl.arange(0, BLOCK_C)
    j = tl.arange(0, BLOCK_P)                    # pixels of the (n+1) x (n+1) patch
    jok = j < (n + 1) * (n + 1)
    jy = j // (n + 1)
    jx = j % (n + 1)
    i00 = tl.where(gok, kyi * (n + 1) + kxi, 0)  # patch pixel of each candidate's top-left corner
    num = tl.zeros([BLOCK_G], dtype=tl.float32)
    den = tl.zeros([BLOCK_G], dtype=tl.float32)
    for p in range(0, P):
        base = (q * P + p)
        oka = tl.load(okA + base)
        if TARGETS:
            mb = m.to(tl.int64) * P + p
            tnx = tl.load(PcA + 3 * mb + 0)
            tny = tl.load(PcA + 3 * mb + 1)
            okp = tl.load(PcA + 3 * mb + 2) > 0.5
        else:
            px = tl.load(PcA + 4 * base + 0)
            py = tl.load(PcA + 4 * base + 1)
            pz = tl.load(PcA + 4 * base + 2)
            dok = tl.load(PcA + 4 * base + 3)
            Xx = r00 * px + r01 * py + r02 * pz + t0
            Xy = r10 * px + r11 * py + r12 * pz + t1
            Xz = r20 * px + r21 * py + r22 * pz + t2
            zc = tl.maximum(Xz, 1e-6)
            ubx = fx * Xx / zc + cx
            uby = fy * Xy / zc + cy
            tnx = (ubx - bx + 0.5) / bw * 2 - 1
            tny = (uby - by + 0.5) / bh * 2 - 1
            okp = (dok > 0.5) & (Xz > 1e-6)
        relx = tnx - tcx
        rely = tny - tcy
        okw = okp & (okc > 0.5) & (relx == relx) & (rely == rely) & (tl.abs(tnx) < 1e30) & (tl.abs(tny) < 1e30)
        relx = tl.where(okw, relx, 0.)        # undefined warp = a tap outside b (zero feature)
        rely = tl.where(okw, rely, 0.)
        posx = (y0 + relx) + kx / ax
        posy = (y1 + rely) + ky / ay
        okg = gok & okw & (tl.abs(posx) < 1) & (tl.abs(posy) < 1) & (oka > 0.0)
        cxp = ax * (y0 + relx) + axb - R          # map index of the k = -R candidate
        cyp = ay * (y1 + rely) + ayb - R
        fx0 = tl.floor(cxp)
        fy0 = tl.floor(cyp)
        wx1 = cxp - fx0
        wy1 = cyp - fy0
        pxi = fx0.to(tl.int32) + jx
        pyi = fy0.to(tl.int32) + jy
        pm = jok & (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < H)
        rowp = ((vb * H + pyi) * W + pxi).to(tl.int64) * CSTR
        dp = tl.zeros([BLOCK_P], dtype=tl.float32)
        for cb in range(NCB):
            c = cb * BLOCK_C + cc
            cm = c < C
            a = tl.load(fA + base * ASTR + c, mask=cm, other=0.).to(tl.float32)
            t = tl.load(Fm + rowp[:, None] + c[None, :], mask=pm[:, None] & cm[None, :], other=0.).to(tl.float32)
            dp += tl.sum(t * a[None, :], axis=1)
        d00 = tl.gather(dp, i00, 0)
        d01 = tl.gather(dp, i00 + 1, 0)
        d10 = tl.gather(dp, i00 + (n + 1), 0)
        d11 = tl.gather(dp, i00 + (n + 2), 0)
        cosv = (1 - wy1) * ((1 - wx1) * d00 + wx1 * d01) + wy1 * ((1 - wx1) * d10 + wx1 * d11)
        okf = okg.to(tl.float32) * oka
        num += okf * (1 - cosv)
        den += okf
    tl.store(out_cost + m * NG + g, num, mask=gok)
    tl.store(out_den + m * NG + g, den, mask=gok)


@triton.jit
def _corner(acc, Fm, v, xi, yi, dx, dy, w, rm, c, H, W, C: tl.constexpr):
    xx = xi + dx
    yy = yi + dy
    ok = rm & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
    idx = (v * H + tl.minimum(tl.maximum(yy, 0), H - 1)) * W + tl.minimum(tl.maximum(xx, 0), W - 1)
    f = tl.load(Fm + idx[:, None] * C + c[None, :], mask=rm[:, None], other=0.).to(tl.float32)
    return acc + f * (w * ok.to(tl.float32))[:, None]


@triton.jit(do_not_specialize=['R', 'P', 'H', 'W'])
def _samp_kernel(Fm, V, POS, AFF, OUT, R, P, H, W, C: tl.constexpr, BLOCK_R: tl.constexpr):
    """bilinear (align_corners=False, zero pad) NHWC sample of rows (query, tap); fp32, the four corners accumulated
    one after the other"""
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    c = tl.arange(0, C)
    v = tl.load(V + r // P, mask=rm, other=0).to(tl.int64)
    px = tl.load(POS + 2 * r, mask=rm, other=0.)
    py = tl.load(POS + 2 * r + 1, mask=rm, other=0.)
    ix = tl.load(AFF + 4 * v, mask=rm, other=0.) * px + tl.load(AFF + 4 * v + 1, mask=rm, other=0.)
    iy = tl.load(AFF + 4 * v + 2, mask=rm, other=0.) * py + tl.load(AFF + 4 * v + 3, mask=rm, other=0.)
    x0 = tl.floor(ix)
    y0 = tl.floor(iy)
    wx = ix - x0
    wy = iy - y0
    xi = x0.to(tl.int64)
    yi = y0.to(tl.int64)
    acc = tl.zeros([BLOCK_R, C], dtype=tl.float32)
    acc = _corner(acc, Fm, v, xi, yi, 0, 0, (1 - wy) * (1 - wx), rm, c, H, W, C)
    acc = _corner(acc, Fm, v, xi, yi, 1, 0, (1 - wy) * wx, rm, c, H, W, C)
    acc = _corner(acc, Fm, v, xi, yi, 0, 1, wy * (1 - wx), rm, c, H, W, C)
    acc = _corner(acc, Fm, v, xi, yi, 1, 1, wy * wx, rm, c, H, W, C)
    tl.store(OUT + r[:, None].to(tl.int64) * C + c[None, :], acc.to(OUT.dtype.element_ty), mask=rm[:, None])


def samp_nhwc(Fm, vidx, pos, A):
    """bilinear (align_corners=False, zero pad) sample of NHWC canvases (V,H,W,C) at content-normalized pos (M,P,2)
    of views vidx with the level affine A (V,4) -> (M,P,C) in Fm's dtype (fp32 arithmetic)"""
    V, H, W, C = Fm.shape
    M, Pn, _ = pos.shape
    out = torch.empty(M, Pn, C, device=Fm.device, dtype=Fm.dtype)
    R = M * Pn
    if R:
        _samp_kernel[(triton.cdiv(R, 64),)](Fm.contiguous(), vidx.contiguous(), pos.float().contiguous(),
                                            A.float().contiguous(), out, R, Pn, H, W, C=C, BLOCK_R=64,
                                            num_warps=4, enable_fp_fusion=False)
    return out


def subcell(cost, n):
    """hard argmin of the cost (M,n*n) + per-axis 3-point parabola (differentiable through the cost) -> argmin (M,), offset
    from it (M,2) in cells, Hessian (M,2,2) per cell^2, minimum (M,)"""
    idx = cost.detach().argmin(1)
    iy, ix = idx // n, idx % n
    d3 = torch.arange(-1, 2, device=cost.device)
    nbi = ((iy.clamp(1, n - 2)[:, None] + d3)[:, :, None] * n + (ix.clamp(1, n - 2)[:, None] + d3)[:, None, :])
    nb = cost.gather(1, nbi.view(-1, 9)).view(-1, 3, 3)          # 3 x 3 cost neighborhood of the (clamped) argmin
    cxx = nb[:, 1, 2] - 2 * nb[:, 1, 1] + nb[:, 1, 0]
    cyy = nb[:, 2, 1] - 2 * nb[:, 1, 1] + nb[:, 0, 1]
    cxy = (nb[:, 2, 2] - nb[:, 2, 0] - nb[:, 0, 2] + nb[:, 0, 0]) / 4
    gx = (nb[:, 1, 2] - nb[:, 1, 0]) / 2
    gy = (nb[:, 2, 1] - nb[:, 0, 1]) / 2
    inx = (ix > 0) & (ix < n - 1)
    iny = (iy > 0) & (iy < n - 1)
    dx = torch.where(inx & (cxx > 1e-9), -gx / cxx.clamp(min=1e-9), torch.zeros_like(gx))
    dy = torch.where(iny & (cyy > 1e-9), -gy / cyy.clamp(min=1e-9), torch.zeros_like(gy))
    H = torch.stack([torch.stack([cxx, cxy], 1), torch.stack([cxy, cyy], 1)], 1)
    return idx, torch.stack([dx, dy], 1), H, cost.gather(1, idx[:, None])[:, 0]


@torch.no_grad()
def stage(Fm, A, fA, Pc, okA, qidx, vb, y, geo, R, tn=None):
    """one stage on canvases Fm (V,H,W,C) fp16 NHWC; A-side cache of the queries: taps fA (Q,P*P,C), camera
    points Pc (Q,P*P,4), weights okA (Q,P*P); tn (M,P*P,3): per-tap targets of a non-pinhole camera (fisheye.tap_targets)
    -> y (M,2), H, cmin, cell_b"""
    V, H, W, C = Fm.shape
    M = y.shape[0]
    n = 2 * R + 1
    G = n * n
    cost = torch.empty(M, G, device=y.device, dtype=torch.float32)
    den = torch.empty_like(cost)
    BG = max(16, geometry.np2(G))
    BC = 32 if C >= 32 else geometry.np2(C)
    _stage_kernel[(M,)](Fm, fA, Pc if tn is None else tn, okA, qidx, vb, y, A, geo['Rt'], geo['Kb'], geo['bb'],
                        geo['tc'], cost, den, H, W, C, P_TAPS * P_TAPS, C, fA.shape[-1],
                        R=R, NG=G, BLOCK_G=BG, BLOCK_C=BC, NCB=(C + BC - 1) // BC, BLOCK_P=geometry.np2((n + 1) ** 2),
                        TARGETS=tn is not None, num_warps=2)
    wsum = okA.sum(1)[qidx.long()]
    costv = (cost + (wsum[:, None] - den).clamp(min=0)) / wsum[:, None].clamp(min=1e-6)   # zero padding: missing taps cost 1
    cB = cells(A, vb.long())
    g = grid_off(n, y.device)
    idx, off, Hm, cmin = subcell(costv, n)
    return y + (g[idx] + off) * cB, Hm, cmin, cB


class Measurer:
    """the per-image CNN (features.py) on the canvases; the measurement itself is memory.measure_stream + stage()"""

    def __init__(self, path):
        self.net = features.load(path)       # channels-last, compiled per canvas shape
        self.net.dec.to(memory_format=torch.channels_last)
        self.net.dec = torch.compile(self.net.dec, mode='max-autotune-no-cudagraphs', dynamic=False)
        torch._inductor.config.autotune_num_choices_displayed = 0     # do not print the autotuning tables
        logging.getLogger('torch._inductor.select_algorithm').setLevel(logging.CRITICAL)      # nor skipped candidates
        self._shapes = set()

    @torch.no_grad()
    def warm(self, hr, mres, bs=2):
        """compile / autotune the decoder for this item's canvas shapes"""
        for Rr, ss in self.passes(mres).items():
            key = (tuple(hr[Rr].shape[-2:]), ss)
            if key in self._shapes:
                continue
            self._shapes.add(key)
            x = torch.zeros(bs, 3, *key[0], device='cuda').contiguous(memory_format=torch.channels_last)
            self.net.dec(x, levels=ss)
        torch.cuda.synchronize()

    @staticmethod
    def mres(fine, ffres):
        """per-level canvas key (long side): s8 / s4 on the FF canvas, s2 / s1 on the fine canvas"""
        return {8: ffres, 4: ffres, 2: fine, 1: fine}

    @staticmethod
    def passes(mres):
        """the decoder passes: {canvas key: its levels} (a pass with s4 also gives s16 and s8)"""
        return {R: tuple(s for s in (4, 2, 1) if mres[s] == R) for R in (mres[4], mres[1])}

    def batch_maps(self, hr, Rr, ss, j0, j1, bs=2):
        """decoder maps (normalized fp32) of canvas views j0:j1 (batches of bs; the last one padded)"""
        xb = hr[Rr][j0:j1].to('cuda', non_blocking=True).float() / 255.
        nb = xb.shape[0]
        if nb < bs:
            xb = torch.cat([xb, xb[-1:].expand(bs - nb, -1, -1, -1)])
        o = self.net.dec(xb.contiguous(memory_format=torch.channels_last), levels=ss)
        return {k_: F.normalize(v_[:nb].float(), dim=1) for k_, v_ in o.items()}, nb
