"""Differentiable (torch) twin of the test-time measurement operator, used for training: the fine stages
(measure.stage, Triton) and the coarse heat map (pair_shift.heat_dense) computed with the same formulas in fp32."""
import torch
import torch.nn.functional as F

from zipp3d import frame, geometry
from zipp3d.pair_shift import RC, _window_ids
from zipp3d.measure import cells, grid_off, tap_positions


def samp(Fm, vidx, pos, A):
    """Fm (V,C,H,W) canvas maps; vidx (M,); pos (M,P,2) content-normalized -> (M,P,C) fp32 (bilinear, zero pad)"""
    M, Pn, _ = pos.shape
    V, C, H, W = Fm.shape
    out = torch.zeros(M, Pn, C, device=Fm.device, dtype=torch.float32)
    for v in torch.unique(vidx).tolist():
        idx = torch.nonzero(vidx == v)[:, 0]
        g = frame.to_grid(pos[idx].float(), A[v].float(), W, H)
        s = F.grid_sample(Fm[v:v + 1].float(), g.reshape(1, -1, 1, 2), mode='bilinear', align_corners=False,
                          padding_mode='zeros')
        out = out.index_put((idx,), s[0, :, :, 0].t().reshape(len(idx), Pn, C))
    return out


def make_rel_fn(shape, va, vb, xq):
    """FF depth-induced warp of A points relative to the query's own warped address (= the kernel's formulas)"""
    tc, okc = geometry.window_field(xq[:, None], va, vb, shape['depth'], shape['K'], shape['T'], shape['box'])

    def rel_fn(posA):
        tn, ok = geometry.window_field(posA, va, vb, shape['depth'], shape['K'], shape['T'], shape['box'])
        rel = tn - tc
        ok = ok & okc & torch.isfinite(rel).all(-1)             # = the kernel's okw
        return rel.float(), ok
    return rel_fn


def cost_torch(Fm, A, va, vb, xq, y, rel_fn, R, cache, key):
    """differentiable cost over the (2R+1)^2 candidates -> c (M,G), g (M,G,2) normalized offsets, cell_b (M,2), n"""
    M = xq.shape[0]
    if key not in cache:
        posA = tap_positions(xq, A, va)
        fA = samp(Fm, va, posA, A)
        rel, okr = rel_fn(posA)
        rel = torch.where(okr[..., None], rel, torch.zeros_like(rel))         # undefined warp = a tap outside b (kernel)
        okA = (posA.abs() < 1).all(-1).float()                                  # weight 1 inside view a
        cache[key] = (fA, rel.detach(), okr.float(), okA)
    fA, rel, okr, okA = cache[key]
    n = 2 * R + 1
    cB = cells(A, vb)
    g = grid_off(n, xq.device)[None] * cB[:, None]                              # (M,G,2)
    pos = y[:, None, None] + rel[:, :, None] + g[:, None]                        # (M,P2,G,2)
    fB = samp(Fm, vb, pos.reshape(M, -1, 2), A).reshape(M, rel.shape[1], g.shape[1], -1)
    ok = (pos.abs() < 1).all(-1).float() * (okr * okA)[..., None]
    cosv = torch.einsum('mpc,mpgc->mpg', fA, fB)
    den = ok.sum(1)
    wsum = okA.sum(1, keepdim=True)
    c = (((1 - cosv) * ok).sum(1) + (wsum - den).clamp(min=0)) / wsum.clamp(min=1e-6)   # zero padding (= stage)
    return c, g, cB, n


def heat_train(Fc, cmask, fq, vb, ci, cj, R=RC):
    """training: same heatmap, differentiable (fp32) -> (M,P,P), -inf on invalid cells"""
    S, C, h, w = Fc.shape
    M = len(vb)
    P = 2 * R + 1
    out = torch.zeros(M, P * P, device=Fc.device, dtype=torch.float32)
    for b in torch.unique(vb).tolist():
        j = torch.nonzero(vb == b)[:, 0]
        Sb = fq[j] @ Fc[b].flatten(1)
        cid, ok = _window_ids(ci[j], cj[j], h, w, R)
        ok = ok.reshape(len(j), -1) & cmask[b][cid]
        s = Sb.gather(1, cid)
        out = out.index_put((j,), torch.where(ok, s, torch.full_like(s, float('-inf'))))
    return out.view(M, P, P)
