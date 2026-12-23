"""Pair graph, queries and the observation list (paper Sec. 3.1 and App. B.2: 588 queries, 256 candidates, pool of
64 above overlap 0.02, 32 leverage-sampled partners).  Pairs come from the predicted geometry alone.

graph(): FF-geometry candidates (per view the top-k views by 'look-at' point distance, views facing within 90 deg first) ->
covisibility of the candidate pairs from the FF depth (fraction of a 24 x 24 grid visible, in front and unoccluded) ->
leverage-sampled directed partners.  grid_queries(): a regular grid per view.  Every (query, directed edge of its view) pair
is one measurement."""
import math

import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import connected_components

from . import geometry, fisheye


def grid_shape(nq):
    """(nx, ny) of the query grid for nq requested queries per view (4:3)"""
    nx = max(2, int(round(math.sqrt(nq * 4 / 3))))
    return nx, max(1, int(round(nq / nx)))


def n_grid(nq):
    nx, ny = grid_shape(nq)
    return nx * ny


def grid_queries(S, nq):
    """per view a regular nx x ny grid of cell centers inside 95 % of the content box"""
    nx, ny = grid_shape(nq)
    jx, jy = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing='xy')
    pts = torch.stack([((jx + 0.5) / nx).flatten(), ((jy + 0.5) / ny).flatten()], 1) * 1.9 - 0.95
    return torch.arange(S).repeat_interleave(len(pts)).to('cuda'), pts.double().repeat(S, 1).to('cuda')


def lev_dirs(O, k, seed, cand_mult, omin):
    """edge selection: per source view, k DIRECTED targets sampled without replacement with probability ~ Laplacian
    edge leverage w_ij * R_ij (effective resistance of W = min(O, O^T)), among the cand_mult * k most covisible
    candidates with W > omin (covisibility floor).  Config.seed drives this sampling.  Host-side fp64:
    R_ij = (e_i - e_j)^T X (e_i - e_j) with X = (L + sum_c 1_c 1_c^T / n_c)^-1, one rank-1 term per connected
    component c of W > 0 (= the pseudo-inverse of the Laplacian L on every pair inside a component)."""
    S = O.shape[0]
    W = torch.minimum(O, O.T).double().cpu()
    nc, lab = connected_components((W > 0).numpy(), directed=False)
    lab = torch.from_numpy(lab)
    A = torch.diag(W.sum(1)) - W + (lab[:, None] == lab[None, :]).double() / torch.bincount(lab, minlength=nc)[lab, None]
    X = torch.cholesky_inverse(torch.linalg.cholesky(A))
    d = torch.diagonal(X)
    lev = (W * (d[:, None] + d[None, :] - 2 * X)).clamp(min=0)
    g = torch.Generator(device='cpu').manual_seed(seed)
    dirs = []
    for a in range(S):
        w = W[a].clone()
        w[a] = -1
        wn = w.numpy()
        order = torch.argsort(w, descending=True)
        cand = [b for b in order[:cand_mult * k].tolist() if wn[b] > omin]
        if len(cand) <= k:              # (a view without a candidate above the floor gets no outgoing edge)
            sel = cand
        else:
            pr = lev[a, cand].clamp(min=1e-12)
            sel = [cand[i] for i in torch.multinomial(pr / pr.sum(), k, replacement=False, generator=g).tolist()]
        dirs += [(a, b) for b in sel]
    return dirs


@torch.no_grad()
def grid_world(ff, box, n, cam):
    """FF depth d (S,G) at a regular n x n grid of every view's content box, the grid's world points Xw (S,G,3) and the
    inverse poses Tinv (S,4,4).  cam 'fisheye': KB4 rays, the depth map is a range map."""
    S = ff['T'].shape[0]
    g = geometry.ngrid(n, n, dtype=torch.float64).reshape(-1, 2)
    G = g.shape[0]
    u = geometry.n2px(g[None].expand(S, G, 2), box[:, None])
    H, W = ff['depth'].shape[-2:]
    gs = torch.stack([(u[..., 0] + 0.5) / W * 2 - 1, (u[..., 1] + 0.5) / H * 2 - 1], -1)
    d = F.grid_sample(ff['depth'][:, None].float(), gs[:, :, None].float(), align_corners=False,
                      padding_mode='border')[:, 0, :, 0].double()
    K, T = ff['K'], ff['T']
    Pc = torch.stack([(u[..., 0] - K[:, None, 0, 2]) / K[:, None, 0, 0] * d,
                      (u[..., 1] - K[:, None, 1, 2]) / K[:, None, 1, 1] * d, d], -1)
    if cam == 'fisheye':
        ray = fisheye.rays_at(u, K)
        Pc = torch.where(torch.isfinite(ray), ray, torch.zeros_like(ray)) * d[..., None]
    Tinv = torch.linalg.inv(T)
    Xw = torch.einsum('sij,sgj->sgi', Tinv[:, :3, :3], Pc) + Tinv[:, None, :3, 3]
    return d, Xw, Tinv


@torch.no_grad()
def covis_pairs(ff, box, src, dst, d, Xw, cam, occ_tau=0.1, chunk=4096):
    """covisibility on the directed pairs (src -> dst): O[src, dst] = fraction of src's
    grid points (grid_world: d, Xw) visible (in frame, in front, not occluded) in dst.  Returns a dense (S, S) matrix
    with zeros off the candidate set.  cam 'fisheye': KB4 rays / projection, the depth map is a range map."""
    S = ff['T'].shape[0]
    H, W = ff['depth'].shape[-2:]
    K, T = ff['K'], ff['T']
    O = torch.zeros(S, S, dtype=torch.float64, device=T.device)
    for c0 in range(0, len(src), chunk):
        a = src[c0:c0 + chunk]
        b = dst[c0:c0 + chunk]
        Pb = torch.einsum('pij,pgj->pgi', T[b, :3, :3], Xw[a]) + T[b, None, :3, 3]
        z = Pb[..., 2]
        zc = z.clamp(min=1e-6)
        ub = torch.stack([K[b, None, 0, 0] * Pb[..., 0] / zc + K[b, None, 0, 2],
                          K[b, None, 1, 1] * Pb[..., 1] / zc + K[b, None, 1, 2]], -1)
        if cam == 'fisheye':     # 'z' = range on the defined branch
            Kb_ = K[b]
            ub, okp = fisheye.project_Y(Pb, Kb_[:, None, 0, 0], Kb_[:, None, 1, 1], Kb_[:, None, 0, 2], Kb_[:, None, 1, 2],
                                    fisheye.kvals(Kb_)[:, None].expand(*Pb.shape[:2], 4))
            z = torch.where(okp, Pb.norm(dim=-1), -torch.ones_like(z))
        del Pb
        xb = geometry.px2n(ub, box[b][:, None])
        inb = (d[a] > 0) & (z > 1e-6) & (xb.abs() < 1).all(-1)
        gb = torch.stack([(ub[..., 0] + 0.5) / W * 2 - 1, (ub[..., 1] + 0.5) / H * 2 - 1], -1)
        db = F.grid_sample(ff['depth'][b][:, None].float(), gb[:, :, None].float().clamp(-2, 2), align_corners=False,
                           padding_mode='border')[:, 0, :, 0].double()
        vis = inb & (z < db * (1 + occ_tau))
        O[a, b] = vis.double().mean(-1)
    return O


@torch.no_grad()
def geometric_candidates(Xw, Tinv, M, blk=4096):
    """FF-geometry candidates: per view the 'look-at' point (median of its grid's world points Xw) and the viewing
    direction; partners = top-M nearest look-at points among views facing a similar way (cos > 0), row-blocked.
    -> (src, dst) symmetrized unique pairs"""
    S = Xw.shape[0]
    look = Xw.median(1).values.float()                                   # (S,3)
    vdir = Tinv[:, :3, 2].float()                                        # camera z axis in world
    Mm = min(M, S - 1)
    src, dst = [], []
    for a0 in range(0, S, blk):
        a1 = min(S, a0 + blk)
        D2 = torch.cdist(look[a0:a1], look)
        D2 = torch.where((vdir[a0:a1] @ vdir.T) > 0, D2, D2 + D2.max())
        D2[torch.arange(a1 - a0, device=D2.device), torch.arange(a0, a1, device=D2.device)] = float('inf')
        j = (-D2).topk(Mm, dim=1).indices
        src.append(torch.arange(a0, a1, device=D2.device)[:, None].expand(-1, Mm).reshape(-1))
        dst.append(j.reshape(-1))
    s, dd = torch.cat(src), torch.cat(dst)
    key = torch.unique(torch.cat([s * S + dd, dd * S + s]))
    return key // S, key % S


def graph(ff, box, retrieval_k, partners, cand_mult, covis_min, seed, cam='pinhole'):
    """-> directed edges [(a, b)]"""
    S = ff['T'].shape[0]
    d, Xw, Tinv = grid_world(ff, box, 24, cam)
    src, dst = geometric_candidates(Xw, Tinv, retrieval_k)                   # sorted unique pairs, no self pairs
    O = covis_pairs(ff, box, src, dst, d, Xw, cam)
    return lev_dirs(O, min(partners, S - 1), seed, cand_mult, covis_min)


def observations(qv, dirs, S):
    """every query of view a paired with every directed edge (a, b): -> qa (query index), vb (partner), eidq (edge id)"""
    dirt = torch.tensor(dirs, device=qv.device, dtype=torch.long).view(-1, 2)
    cntv = torch.bincount(qv, minlength=S)
    ordq = torch.argsort(qv, stable=True)
    stv = torch.cumsum(cntv, 0) - cntv
    rep = cntv[dirt[:, 0]]
    eidq = torch.repeat_interleave(torch.arange(len(dirt), device=qv.device), rep)
    offs = torch.arange(int(rep.sum()), device=qv.device) - torch.repeat_interleave(torch.cumsum(rep, 0) - rep, rep)
    qa = ordq[stv[dirt[eidq, 0]] + offs]
    vb = dirt[eidq, 1]
    return qa, vb, eidq
