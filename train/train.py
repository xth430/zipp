"""Training of the per-image network (zipp3d/features.py) through the alignment used at test time (App. B).

    python -m train.train --out OUT --megadepth DIR --co3d DIR --scannetpp DIR --spp-orig DIR

The defaults are the paper's recipe: 10,000 steps on one GPU.  Each step takes one clip of 3 to 8 images with ground-truth
correspondences (train/data.py) and VGGT-Omega's prediction on it, which provides the geometry of the alignment.

Fine loss (at most 1024 matches): the matches start at a random offset from the ground truth and run through the stages
of round 0 (60 % of the matches) or round 1 (40 %).
  - generalized Charbonnier loss on the final position, and with weight 0.5 on the intermediate ones
  - 0.2 x Gaussian negative log-likelihood of the predicted confidence, where the final error is below 4 px
  - 0.5 x cross-entropy between the matching costs of each stage and the ground-truth position
Coarse loss (at most 4096 matches, weight 0.5): the coarse alignment (zipp3d/pair_shift.py) starts from a simulated error
of the prediction, an offset shared by the image pair plus a small one per query.  The loss is the mean cross-entropy of
the full search window and of the small window after the shared offset is applied.

AdamW with learning rate 1e-4 (1e-5 for the VGG layers), 300 warm-up steps and a cosine decay to 5 %.  The VGG layers start
from ImageNet, and the checkpoint is an exponential moving average of the weights."""
import argparse
import copy
import json
import math
import os
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from zipp3d import features, ff, frame, geometry, measure, pair_shift
from zipp3d.runtime import log, seed_everything, setup_logging
from train import data as D
from train import ops

dev = 'cuda'
LR, LR_VGG, EMA = 1e-4, 1e-5, 0.999
MAX_FINE = 1024        # query-directions per step of the fine losses
W_COARSE = 0.5
STOP = {'sig': False}


# ============================================================================================ batch
def disk(M, R, gen):
    r = R * torch.sqrt(torch.rand(M, device=dev, generator=gen, dtype=torch.float64))
    th = torch.rand(M, device=dev, generator=gen, dtype=torch.float64) * 2 * math.pi
    return torch.stack([r * th.cos(), r * th.sin()], 1)


def make_train(b, gen, mpos=4096):
    """positive query-directions: va, vb, xq, t (normalized), scl (frame px per unit)"""
    uv, qv = b['uv'].to(dev).double(), b['qv'].to(dev).long()
    Mt, V = b['M'].to(dev).double(), b['V'].to(dev).float()
    box = b['box'].to(dev).double()
    Q, S = Mt.shape[:2]
    a = torch.arange(Q, device=dev).repeat_interleave(S)
    j = torch.arange(S, device=dev).repeat(Q)
    tn = geometry.px2n(Mt.view(-1, 2), box[j])
    pos = (j != qv[a]) & (tn.abs() < 0.98).all(1) & (V.view(-1) > 0.9)
    ip = torch.nonzero(pos)[:, 0]
    ip = ip[torch.randperm(ip.numel(), device=dev, generator=gen)[:mpos]]
    if ip.numel() < 64:
        return None
    qa, vb = a[ip], j[ip]
    va = qv[qa]
    return dict(va=va, vb=vb, xq=geometry.px2n(uv[qa], box[va]).float(), t=tn[ip].float(),
                scl=(box[vb, 2:4] / 2).float(), box=box)


def sub(tr, idx):
    return dict(tr, **{k: tr[k][idx] for k in ('va', 'vb', 'xq', 't', 'scl')})


def charb(e):
    e = e.clamp(max=8.0)
    return 3.0 * (((e / 0.26) ** 2 / 1.5 + 1) ** 0.25 - 1)


def bil_label(off, n):
    """soft bilinear label over an n x n lattice for continuous lattice coordinates off (M,2) -> (M,n*n), inside (M,)"""
    M = off.shape[0]
    x = off[:, 0].clamp(0, n - 1 - 1e-4)
    y = off[:, 1].clamp(0, n - 1 - 1e-4)
    x0, y0 = x.floor().long(), y.floor().long()
    fx, fy = x - x0, y - y0
    lab = torch.zeros(M, n * n, device=off.device)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = (x0 + dx).clamp(max=n - 1), (y0 + dy).clamp(max=n - 1)
        lab.scatter_add_(1, (yi * n + xi)[:, None], w[:, None].float())
    inside = ((off >= 0) & (off <= n - 1)).all(1).float()
    return lab, inside


# ============================================================================================ losses
def fine_losses(net, maps, A, tr, shape, gen, R_first, w_nce=0.5):
    M = tr['va'].shape[0]
    u = torch.rand(M, device=dev, generator=gen)
    out, lg = 0., {}
    s0 = features.STAGES[0][0][0]
    c1 = s0 * frame.TARGET / R_first                      # (S,) frame px per cell of the first fine level (long side)
    for rnd, msk in ((0, u < 0.6), (1, u >= 0.6)):
        idx = torch.nonzero(msk)[:, 0]
        if len(idx) < 16:
            continue
        t = tr['t'][idx]
        sc = tr['scl'][idx]
        if rnd == 0:
            rv = torch.where(torch.rand(len(idx), device=dev, generator=gen) < 0.5, 1.85, 4.3).double() * c1[tr['vb'][idx]]
            y0 = t + (disk(len(idx), 1.0, gen) * rv[:, None]).float() / sc
        else:
            y0 = t + disk(len(idx), 6.0, gen).float() / sc
        va, vb, xq = tr['va'][idx], tr['vb'][idx], tr['xq'][idx]
        rel_fn = ops.make_rel_fn(shape, va, vb, xq)
        cache = {}
        stages = features.STAGES[rnd]
        y = y0
        ys, st = [], []
        for k, (s, R) in enumerate(stages):
            c, g, cB, n = ops.cost_torch(maps[s], A[s], va, vb, xq, y, rel_fn, R, cache, s)
            st.append((c, g, cB, n, y, s))
            if k < len(stages) - 1:
                p = torch.softmax(-c / torch.exp(net.ltau[features.LI[s]]), 1)
                y = y.detach() + (p[..., None] * g).sum(1)
            else:
                idx, off, H, cmin = measure.subcell(c, n)
                y = y.detach() + g[torch.arange(len(g), device=dev), idx] + off * cB
            ys.append(y)
        l = 0.
        for k, yk in enumerate(ys):
            e = ((yk - t) * sc).norm(dim=1)
            l = l + (1.0 if k == len(ys) - 1 else 0.5) * charb(e).mean()
        ev = (ys[-1] - t) * sc
        en = ev.norm(dim=1)
        lg[f'E{rnd}_err'] = float(en.median())
        lg[f'E{rnd}_lt05'] = float((en < 0.5).float().mean())
        Lam = measure.information(H, cmin, cB, tr['box'][vb].float())[0]
        ok = (en < 4) & torch.isfinite(Lam).all(2).all(1)
        if ok.sum() > 16:
            Lm = Lam[ok] + 1e-6 * torch.eye(2, device=dev)
            nll = 0.5 * torch.einsum('mi,mij,mj->m', ev[ok], Lm, ev[ok]) - 0.5 * torch.logdet(Lm)
            nll = nll[torch.isfinite(nll)]
            if len(nll):
                l = l + 0.2 * nll.mean()
                lg[f'E{rnd}_nll'] = float(nll.mean())
        for (c, g, cB, n, center, s) in st:
            offc = (t - center.detach()) / cB + (n // 2)
            lab, inside = bil_label(offc, n)
            ce = -(lab * torch.log_softmax(-c / torch.exp(net.ltau[features.LI[s]]), 1)).sum(1)
            l = l + w_nce * (ce * inside).sum() / inside.sum().clamp(min=1) / len(st)
        out = out + l * len(idx) / M
    return out, lg


def coarse_loss(maps, caff, cmask, tr, gen, lg, R=pair_shift.RC, tau=pair_shift.TAU, r=2):
    """the pair alignment of the test (pair_shift.address_round0) from a simulated FF address (module docstring)"""
    Fc = maps['c']
    va, vb, xq, t = tr['va'], tr['vb'], tr['xq'], tr['t']
    S = Fc.shape[0]
    ue, eid = torch.unique(va * S + vb, return_inverse=True)
    nE = len(ue)
    cB = measure.cells(caff, vb)
    oe = disk(nE, 0.75 * R, gen).float()[eid]
    jq = disk(len(va), 2.0, gen).float()
    yc = t + (oe + jq) * cB
    u, v, ci, cj = pair_shift.cell_coords(yc, caff, vb)
    fq = pair_shift.query_feats(Fc, caff, va, xq)
    ut, vt, _, _ = pair_shift.cell_coords(t, caff, vb)

    def ce_win(Sc, c0, c1, rr):
        n = 2 * rr + 1
        logits = torch.where(torch.isfinite(Sc), (Sc - 1) / tau, torch.full_like(Sc, -1e4)).flatten(1)
        lab, inside = bil_label(torch.stack([ut - (c0 - rr).double(), vt - (c1 - rr).double()], 1).float(), n)
        lab = lab * torch.isfinite(Sc).flatten(1).float()
        ls = lab.sum(1)
        qok = (inside > 0) & (ls > 0.5)
        lab = lab / ls.clamp(min=1e-6)[:, None]
        return -(lab * torch.log_softmax(logits, 1)).sum(1), qok

    Sc = ops.heat_train(Fc, cmask, fq, vb, ci, cj, R)              # the per-query heat maps on the +-R window
    with torch.no_grad():                                          # the shared offset -> shifted start
        d = pair_shift.pair_offset(pair_shift.pair_stack(Sc.detach(), eid, nE))[eid]
        us, vs = u.double() + d[:, 0], v.double() + d[:, 1]
        cs, cjs = torch.round(us).long(), torch.round(vs).long()
    S5 = ops.heat_train(Fc, cmask, fq, vb, cs, cjs, r)
    ceA, okA = ce_win(Sc, ci, cj, R)
    ceB, okB = ce_win(S5, cs, cjs, r)
    if okA.sum() < 16:
        return None
    lA = ceA[okA].mean()
    lB = ceB[okB].mean() if okB.sum() >= 16 else lA * 0
    lg['C_ce'] = float(lA)
    lg['C_ceB'] = float(lB)
    return 0.5 * (lA + lB)


# ============================================================================================ CNN passes (= test time)
def passes_maps(model, b):
    """the test-time pass layout on the clip's canvases: coarse / s8 / s4 from the FF canvas and s2 / s1 from the
    fine canvas (data.native_of = ZIPP.canvases)"""
    Rc, Rf = int(b['coarse']), int(b['native'])
    x = {R: b['hr'][R].to(dev, non_blocking=True).float() / 255. for R in {Rc, Rf}}
    rect = b['rect']
    Hh, Wh = x[Rc].shape[-2:]
    kmask = frame.content_mask(rect[Rc], features.COARSE_S, Hh, Wh)
    if Rc == Rf:
        o = model.dec(x[Rc], levels=(4, 2, 1))
    else:
        o = model.dec(x[Rc], levels=(4,))
        o.update(model.dec(x[Rf], levels=(2, 1)))
    maps = {s: F.normalize(o[s].float(), dim=1) for s in o}
    maps['c'] = maps.pop(features.COARSE_S)
    A = {s: frame.aff(rect[Rc if s >= 4 else Rf], s).to(dev) for s in features.FINE}
    caff = frame.aff(rect[Rc], features.COARSE_S).to(dev)
    return maps, A, caff, kmask, rect[Rc][:, 2:4].max(1).values.to(dev)


# ============================================================================================ main
def ema_finite(m):
    return all(bool(torch.isfinite(t).all()) for t in m.state_dict().values() if t.is_floating_point())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='output folder (checkpoint + log)')
    ap.add_argument('--megadepth', required=True, help='processed MegaDepth store (format: train/data.py)')
    ap.add_argument('--co3d', required=True, help='processed CO3D v2 store')
    ap.add_argument('--scannetpp', required=True, help='processed ScanNet++ store')
    ap.add_argument('--spp-orig', default=None, help='ScanNet++ data root with dslr/resized_undistorted_images; without '
                                                     'it, no clip trains the 2x fine levels of the paper')
    ap.add_argument('--splits', default=D.SPLITS, help='folder of the scene lists megadepth.json, co3d.json and scannetpp.json '
                                                       '(default: the lists of the paper)')
    ap.add_argument('--ff-ckpt', default=os.environ.get('ZIPP_FF_CKPT'))
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0, help='global seed (python / numpy / torch, clip sampling)')
    ap.add_argument('--workers', type=int, default=10, help='data loading processes, at least 1')
    ap.add_argument('--save-steps', type=int, default=0, help='also write zipp_s<step>.pt (EMA) every N steps; 0: off')
    args = ap.parse_args()
    if os.path.exists(f'{args.out}/zipp.pt'):
        ap.error(f'{args.out} already holds a trained checkpoint: give a new folder')
    setup_logging()
    os.makedirs(args.out, exist_ok=True)
    ffm = ff.build('vggt-omega', args.ff_ckpt)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True      # training: TF32 on
    torch.backends.cudnn.allow_tf32 = True
    model = features.Net()
    log.info('VGG19-BN ImageNet init: %s', model.dec.load_imagenet())
    model = model.to(dev).train()
    signal.signal(signal.SIGTERM, lambda *a_: STOP.update(sig=True))
    vgg_p = [p for n_, p in model.named_parameters() if p.requires_grad and n_.startswith('dec.vgg.')]
    vid = set(id(p) for p in vgg_p)
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in vid]
    groups = [dict(params=other, lr=LR), dict(params=vgg_p, lr=LR_VGG)]
    base = [g['lr'] for g in groups]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    warm = 300
    lr_at = lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)) * 0.95 + 0.05)  # noqa
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    jlog = open(f'{args.out}/train.jsonl', 'a')
    jlog.write(json.dumps(dict(args=vars(args))) + '\n')
    ds = D.GTClips(args.seed, dict(megadepth=args.megadepth, co3d=args.co3d, scannetpp=args.scannetpp), args.spp_orig,
                   splits=args.splits)
    it = iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.workers, prefetch_factor=4,
                                          persistent_workers=True))
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    t0 = time.time()
    agg, nskip = [], 0
    for step in range(args.steps):
        if args.save_steps and step and step % args.save_steps == 0:
            torch.save(dict(sd=ema.state_dict(), args=vars(args), step=step), f'{args.out}/zipp_s{step}.pt')
        for g, b0 in zip(opt.param_groups, base):
            g['lr'] = b0 * lr_at(step)
        b = next(it)
        tr = None if b is None else make_train(b, gen)
        if tr is None:
            nskip += 1
            continue
        images = b['images'].to(dev, non_blocking=True)
        fo = ffm.forward_frame(images)
        maps, A, caff, kmask, Rc = passes_maps(model, b)
        cmask = kmask.reshape(kmask.shape[0], -1)
        M = tr['va'].shape[0]
        trf = sub(tr, torch.randperm(M, device=dev, generator=gen)[:MAX_FINE]) if M > MAX_FINE else tr
        shape = dict(depth=fo['depth'], K=fo['K'], T=fo['T'], box=tr['box'])
        loss, lg = fine_losses(model, maps, A, trf, shape, gen, Rc)
        lc = coarse_loss(maps, caff, cmask, tr, gen, lg)
        if lc is not None:
            loss = loss + W_COARSE * lc
        opt.zero_grad(set_to_none=True)
        finite = torch.isfinite(loss)
        if finite:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(other + vgg_p, 1.0)
            finite = torch.isfinite(gn)
        if finite:
            opt.step()
            with torch.no_grad():
                dk = min(EMA, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - dk)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            agg.append(dict(loss=float(loss), gn=float(gn), S=float(images.shape[0]), M=float(M), **lg))
        else:
            nskip += 1
            opt.zero_grad(set_to_none=True)
        if len(agg) == 50:
            keys = set().union(*[a_.keys() for a_ in agg])
            r = dict(step=step + 1, t=round(time.time() - t0, 1), skip=nskip,
                     **{k: float(np.mean([a_[k] for a_ in agg if k in a_])) for k in sorted(keys)})
            jlog.write(json.dumps(r) + '\n')
            jlog.flush()
            log.info(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))
            agg = []
        if STOP['sig']:
            break
    ok = ema_finite(ema)
    if ok:
        torch.save(dict(sd=ema.state_dict(), args=vars(args), step=step + 1), f'{args.out}/zipp.pt')
        log.info('saved %s/zipp.pt at step %d', args.out, step + 1)
    else:
        log.error('non-finite EMA weights: no checkpoint written')
    jlog.close()
    it._shutdown_workers()      # DataLoader workers must not outlive the trainer
    os._exit(0 if ok else 1)


if __name__ == '__main__':
    main()
