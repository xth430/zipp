"""Coarse alignment, one shared displacement per directed pair (paper Sec. 3.2, Eq. 2), on the s16 grid, round 0 only.
Shared by training and test time.
Large prediction errors are mostly common to all points of a view pair, so one shift per pair, from the summed
softmax maps of its queries, places them all; each query then refines within +-2 cells.

Coarse map Fc (S,C,h,w) = the network's s16 level on the FF canvas; caff (S,4) its affine (frame.aff).
Per query-direction (query feature fq = bilinear sample of the query view's coarse map at the query; partner b; FF
address y0): candidates = the partner's coarse CELLS (ci + kx, cj + ky), |k| <= R, around the cell nearest to y0
(cells whose center lies outside b's content are invalid); heat map = cosine similarity.
Pair alignment: per directed edge the heat maps of its queries are summed as softmax(cos / tau) on the window lattice;
the argmax of the sum (+ per-axis parabola) is ONE offset shared by the edge.  Each query then takes the
argmin of 1 - cos (+ parabola) over a +-2 cell window around its shifted start."""
from bisect import bisect_right

import torch
import torch.nn.functional as F

from . import features, frame

TAU = 0.02     # temperature of the per-query softmax summed per edge
RC = 13        # addressing window radius in coarse (s16) cells around the FF address, i.e. a 27 x 27 window


def query_feats(Fc, caff, qv, xq):
    """(Q,C) normalized coarse features of the queries (bilinear, align_corners=False, border)"""
    S, C, h, w = Fc.shape
    g = frame.to_grid(xq.float(), caff[qv].float(), w, h)
    out = frame.sample_views(Fc, qv, g[:, None], 'border')[:, 0]
    return F.normalize(out, dim=-1)


def cell_coords(y0n, caff, vb):
    """continuous map index (u, v) of the addresses and the nearest cell (ci, cj)"""
    a = caff[vb].double()
    u = a[:, 0] * y0n[:, 0].double() + a[:, 1]
    v = a[:, 2] * y0n[:, 1].double() + a[:, 3]
    return u, v, torch.round(u).long(), torch.round(v).long()


def to_norm(u, v, caff, vb):
    a = caff[vb].double()
    return torch.stack([(u - a[:, 1]) / a[:, 0], (v - a[:, 3]) / a[:, 2]], 1)


def _window_ids(ci, cj, h, w, R):
    e = torch.arange(-R, R + 1, device=ci.device)
    X = ci[:, None, None] + e[None, None, :]
    Y = cj[:, None, None] + e[None, :, None]
    ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    cid = (Y.clamp(0, h - 1) * w + X.clamp(0, w - 1)).reshape(len(ci), -1)
    return cid, ok


@torch.no_grad()
def heat_dense(Fc, cmask, fq, qidx, vb, ci, cj, R=RC):
    """one fp16 matmul per partner view, then a gather -> (M,P,P) fp16, -inf on invalid cells"""
    S, C, h, w = Fc.shape
    Ft = Fc.flatten(2).transpose(1, 2).contiguous()
    M = len(vb)
    P = 2 * R + 1
    out = torch.empty(M, P, P, device=Fc.device, dtype=features.STORE)
    fqh = fq.to(features.STORE)
    order = torch.argsort(vb)
    cnt = torch.bincount(vb[order], minlength=S).tolist()
    st = 0
    for b in range(S):
        n = cnt[b]
        if n == 0:
            continue
        j = order[st:st + n]
        st += n
        Sb = fqh[qidx[j]] @ Ft[b].T
        cid, ok = _window_ids(ci[j], cj[j], h, w, R)
        ok = ok & cmask[b][cid].reshape(n, P, P)
        s = Sb.gather(1, cid).reshape(n, P, P)
        out[j] = torch.where(ok, s, torch.full_like(s, float('-inf')))
    return out


def address_round0(Fd, vb, eid, nE, y0n, qa, xq_all, qv_all, cache_gb):
    """round-0 addresses (normalized in the partner) of the measurements (partner vb, edge id eid of nE directed edges,
    FF address y0n, query index qa into xq_all / qv_all) from the coarse map Fd['c'] -> (M,2) fp64.  The
    heat maps (M, P, P) are formed at once when they fit cache_gb GB, else in groups of WHOLE directed edges (the
    alignment is per edge; every quantity is per measurement or per edge)."""
    Fc, caff, cmask = Fd['c'], Fd['caff'], Fd['cmask']
    fq = query_feats(Fc, caff, qv_all, xq_all)
    P = 2 * RC + 1
    cap = int(float(cache_gb) * 2 ** 30 // (P * P * features.STORE.itemsize))
    end = torch.cumsum(torch.bincount(eid, minlength=nE), 0).tolist()       # the measurements are sorted by edge
    out = torch.empty(len(vb), 2, dtype=torch.float64, device=vb.device)
    e0, m0 = 0, 0
    while e0 < nE:
        e1 = max(e0 + 1, bisect_right(end, m0 + cap))
        j = slice(m0, end[e1 - 1])
        out[j] = _addr0(Fc, caff, cmask, fq, vb[j], eid[j] - e0, e1 - e0, y0n[j], qa[j])
        e0, m0 = e1, end[e1 - 1]
    return out


def _addr0(Fc, caff, cmask, fq, vb, eid, nE, y0n, qa):
    u, v, ci, cj = cell_coords(y0n, caff, vb)
    H = pair_stack(heat_dense(Fc, cmask, fq, qa, vb, ci, cj, RC), eid, nE)
    u2, v2 = pair_shift(Fc, cmask, fq, qa, vb, u, v, H, eid)
    return to_norm(u2, v2, caff, vb)


def softmax_q(Sj, tau=TAU):
    """per-query softmax(cos / tau) on the window (0 for a query without a valid cell) -> (m, P*P) fp64"""
    return torch.softmax(Sj.float().flatten(1) / tau, 1).nan_to_num(0.).double()


@torch.no_grad()
def pair_stack(Scap, eid, nE, chunk_elems=3e7):
    """per directed edge, the sum over its queries of softmax(cos / tau) on the window lattice -> (nE, P*P) fp64"""
    M = len(eid)
    P = Scap.shape[-1]
    el = eid.long()
    H = torch.zeros(nE, P * P, dtype=torch.float64, device=Scap.device)
    ch = max(1024, int(chunk_elems / (P * P)))
    for k0 in range(0, M, ch):
        j = slice(k0, min(M, k0 + ch))
        H.index_add_(0, el[j], softmax_q(Scap[j]))
    return H


def _para(e0, em, ep):
    """3-point parabola vertex offset of a MINIMUM (0 where not strictly convex or a neighbor is missing)"""
    den = em - 2 * e0 + ep
    good = torch.isfinite(em) & torch.isfinite(ep) & (den > 0)
    return torch.where(good, (em - ep) / (2 * torch.where(good, den, torch.ones_like(den))), torch.zeros_like(den))


def argmin_para(E):
    """per row of E (m, P, P) [y, x]: argmin + per-axis parabola -> (m, 2) lattice coords (x, y) as float, ok (m,)"""
    m, P = E.shape[0], E.shape[-1]
    v_, am = E.flatten(1).min(1)
    ok = torch.isfinite(v_)
    by, bx = am // P, am % P
    ar = torch.arange(m, device=E.device)
    inf = torch.full_like(v_, float('inf'))
    e0 = E[ar, by, bx]
    exm = torch.where(bx > 0, E[ar, by, (bx - 1).clamp(min=0)], inf)
    exp_ = torch.where(bx < P - 1, E[ar, by, (bx + 1).clamp(max=P - 1)], inf)
    eym = torch.where(by > 0, E[ar, (by - 1).clamp(min=0), bx], inf)
    eyp = torch.where(by < P - 1, E[ar, (by + 1).clamp(max=P - 1), bx], inf)
    return torch.stack([bx.double() + _para(e0, exm, exp_), by.double() + _para(e0, eym, eyp)], 1), ok


@torch.no_grad()
def pair_offset(H):
    """shared offset per edge (cells, relative to the FF address) = argmax of the summed heat map + per-axis parabola
    of the maximum; an edge without mass keeps 0 -> (nE, 2) fp64"""
    P = int(round(H.shape[1] ** 0.5))
    pos, _ = argmin_para(-H.view(-1, P, P))
    has = H.sum(1) > 0
    return torch.where(has[:, None], pos - P // 2, torch.zeros_like(pos))


@torch.no_grad()
def pair_shift(Fc, cmask, fq, qa, vb, u, v, H, eid, r=2):
    """start = FF address + the edge's shared offset; level 16 with radius r around the cell nearest to the start,
    argmin of 1 - cos + parabola -> (u', v') continuous map coords"""
    d = pair_offset(H)[eid.long()]
    us, vs = u.double() + d[:, 0], v.double() + d[:, 1]
    cs, cjs = torch.round(us).long(), torch.round(vs).long()
    return address_free(heat_dense(Fc, cmask, fq, qa, vb, cs, cjs, r), us, vs, cs, cjs, r)


@torch.no_grad()
def address_free(Scap, u, v, ci, cj, R, chunk_elems=3e7):
    """per query argmin over the window of 1 - cos + per-axis parabola -> (u', v') = (u, v) + offset (a query without
    a valid cell keeps (u, v))"""
    M = len(u)
    P = 2 * R + 1
    du = torch.zeros(M, 2, dtype=torch.float64, device=Scap.device)
    ch = max(1024, int(chunk_elems / (P * P)))
    for k0 in range(0, M, ch):
        j = slice(k0, k0 + ch)
        Sj = Scap[j].double()
        pos, ok = argmin_para(torch.where(torch.isfinite(Sj), 1 - Sj, torch.full_like(Sj, float('inf'))))
        bx, by = torch.round(pos[:, 0]).long().clamp(0, P - 1), torch.round(pos[:, 1]).long().clamp(0, P - 1)
        d = torch.stack([ci[j] - u[j] + (bx - R) + (pos[:, 0] - bx), cj[j] - v[j] + (by - R) + (pos[:, 1] - by)], 1)
        d[~ok] = 0
        du[j] = d
    return u + du[:, 0], v + du[:, 1]
