"""Image framing, shared by training and test time.

Frame (geometry container, 'frame px'): every image is scaled isotropically so that its LONG side is 518 px (aspect kept,
nothing cropped) and placed centered on a common white canvas whose sides are multiples of 14 (the max over the set).
box (S,4) = the content rectangle [x0, y0, w, h] of each image in the frame.  Normalized coordinates x in [-1, 1]^2 are
per view relative to its content box (geometry.px2n / n2px).

CNN inputs ('canvases', zero padded, content rect per view rect[R] (S,4) in canvas px; layout()):
  - the coarse canvas (s16 / s8 / s4) is the input layout of VGGT-Omega, for every FF model: each image at the official
    balanced-512 shape of its aspect (16-px patches, ~1024 patches), centered on the set's common canvas.  Its key R = ff_side(wh).
  - the fine canvas (s2 / s1, only when it is larger than ff_side): every image resampled ONCE, isotropically, to
    round(w * R / 518) x round(h * R / 518), centered on a canvas whose sides are the max over the set rounded up to 32.
A level-s map is the canvas / s; content-normalized x maps to the map index coordinate (align_corners=False)
    ix = ax * x + bx,  ax = w_R / (2 s),  bx = (x0_R + w_R / 2) / s - 0.5          (same for y)
so one map cell = 1 / ax normalized units in x and 1 / ay in y."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from .runtime import log

TARGET = 518
dev = 'cuda'
_POOL = ThreadPoolExecutor(max(12, len(os.sched_getaffinity(0))))     # host decode threads (the CPU allocation)
_BG = ThreadPoolExecutor(1)       # background driver of the FF loader prefetch (its work runs on _POOL)
_IO = ThreadPoolExecutor(16)      # file reads ahead of the decode (I/O bound: image headers, nvjpeg input bytes)
READ_AHEAD = 16                   # files read ahead of the nvjpeg decode (bounded host memory)


def rotated(im):
    """whether a JPEG asks viewers to rotate it (EXIF orientation)"""
    try:
        return im.format in ('JPEG', 'MPO') and im.getexif().get(274, 1) != 1
    except Exception:           # malformed EXIF
        return False


def image_sizes(paths):
    """original (w, h) of every image (header reads in parallel; the same values as Image.open(p).size in order)"""
    from PIL import Image

    def one(p):
        with Image.open(p) as im:
            if im.mode[0] in 'IF':
                raise ValueError(f'{p}: a {im.mode} image, convert it to 8 bits per channel')
            return im.size, rotated(im)
    wh, rot = zip(*_IO.map(one, paths))
    if any(rot):
        log.warning('%d images have an EXIF rotation, which is ignored: turn them upright first if they look rotated',
                    sum(rot))
    return list(wh)


def fit_size(w, h, target=TARGET):
    s = target / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


def plan(wh, target=TARGET):
    """wh: list of original (w, h) -> dict(box (S,4) f64 frame content rects, Hf, Wf, sxy (S,2) frame px per original px)"""
    nwh = [fit_size(w, h, target) for w, h in wh]
    Wf = int(math.ceil(max(a for a, _ in nwh) / 14) * 14)
    Hf = int(math.ceil(max(b for _, b in nwh) / 14) * 14)
    box = [[(Wf - a) // 2, (Hf - b) // 2, a, b] for a, b in nwh]
    sxy = [[a / w, b / h] for (a, b), (w, h) in zip(nwh, wh)]
    return dict(box=torch.tensor(box, dtype=torch.float64), Hf=Hf, Wf=Wf, sxy=torch.tensor(sxy, dtype=torch.float64))


def ff_shape(w, h, res=512, patch=16):
    """(w, h) of the FF input of an image: the whole number of patches per side that keeps its aspect ratio at a total of
    about (res / patch)^2 patches (the size that VGGT-Omega's own loader gives)"""
    side = res / patch
    return tuple(patch * max(1, round(side * math.sqrt(r))) for r in (w / h, h / w))


def ff_layout(wh):
    """the FF input layout of a set of original sizes wh [(w, h)]: balanced shapes centered on the common canvas
    -> rect (S,4) f64, (H, W)"""
    sz = torch.tensor([ff_shape(float(w), float(h)) for w, h in wh], dtype=torch.float64)
    W, H = int(sz[:, 0].max()), int(sz[:, 1].max())
    x0 = torch.div(W - sz[:, 0], 2, rounding_mode='floor')
    y0 = torch.div(H - sz[:, 1], 2, rounding_mode='floor')
    return torch.stack([x0, y0, sz[:, 0], sz[:, 1]], 1), (H, W)


def ff_side(wh):
    """long side of the FF canvas = the key R of the coarse canvas"""
    return max(ff_layout(wh)[1])


def layout(box, wh, R):
    """content rects and canvas size of the CNN canvas R: the FF layout if R == ff_side(wh), else the isotropic one"""
    return ff_layout(wh) if R == ff_side(wh) else hr_layout(box, R)


def hr_layout(box, R, target=TARGET, mult=32):
    """content rects of the HR canvas at resolution R (long side R px) -> rect (S,4) f64 [x0, y0, w, h], (H, W)"""
    wR = torch.round(box[:, 2] * R / target).clamp(min=1)
    hR = torch.round(box[:, 3] * R / target).clamp(min=1)
    W = int(math.ceil(float(wR.max()) / mult) * mult)
    H = int(math.ceil(float(hR.max()) / mult) * mult)
    x0 = torch.div(W - wR, 2, rounding_mode='floor')
    y0 = torch.div(H - hR, 2, rounding_mode='floor')
    return torch.stack([x0, y0, wR, hR], 1).double(), (H, W)


def aff(rect, s):
    """content rect (S,4) in canvas px of a level-s map -> (S,4) f32 [ax, bx, ay, by]: map index = a * x_norm + b"""
    r = rect.double()
    return torch.stack([r[:, 2] / (2 * s), (r[:, 0] + r[:, 2] / 2) / s - 0.5,
                        r[:, 3] / (2 * s), (r[:, 1] + r[:, 3] / 2) / s - 0.5], 1).float()


def to_grid(x, a, W, H):
    """content-normalized x (...,2) with per-row affine a (...,4) -> grid_sample coordinates of a (H, W) canvas map"""
    ix = a[..., 0] * x[..., 0] + a[..., 1]
    iy = a[..., 2] * x[..., 1] + a[..., 3]
    return torch.stack([(ix + 0.5) / W * 2 - 1, (iy + 0.5) / H * 2 - 1], -1)


def sample_views(maps, v, g, padding_mode, group=256):
    """F.grid_sample(maps[v_i], g_i) for every row i at once (bilinear, align_corners=False): maps (S,C,H,W), v (n,)
    view ids, g (n,P,2) grid coordinates -> (n,P,C) fp32.  Rows are batched per view (padded to the largest row count
    of a group of up to `group` views of similar counts), so one grid_sample call serves many views."""
    n, Pn = g.shape[:2]
    C = maps.shape[1]
    out = torch.empty(n, Pn, C, dtype=torch.float32, device=maps.device)
    if n == 0:
        return out
    uv, inv, cnt = torch.unique(v, return_inverse=True, return_counts=True)
    order = torch.argsort(inv, stable=True)
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.empty(n, dtype=torch.long, device=v.device)
    pos[order] = torch.arange(n, device=v.device) - start[inv[order]]
    byc = torch.argsort(cnt, stable=True)           # unique-view slots by row count (tight padding per group)
    cnt_h = cnt[byc].tolist()
    slot = torch.full_like(byc, -1)
    for a in range(0, len(cnt_h), group):
        sl = byc[a:a + group]
        L = cnt_h[min(a + group, len(cnt_h)) - 1]
        slot[sl] = torch.arange(len(sl), device=v.device)
        rows = torch.nonzero(slot[inv] >= 0)[:, 0]
        G = g.new_zeros(len(sl), L, Pn, 2)
        G[slot[inv[rows]], pos[rows]] = g[rows]
        o = F.grid_sample(maps[uv[sl]].float(), G.view(len(sl), L * Pn, 1, 2), mode='bilinear', align_corners=False,
                          padding_mode=padding_mode)
        out[rows] = o[..., 0].view(len(sl), C, L, Pn).permute(0, 2, 3, 1)[slot[inv[rows]], pos[rows]]
        slot[sl] = -1
    return out


def content_mask(rect, s, H, W):
    """(S, H/s, W/s) bool: level-s cell center inside the content rect"""
    h, w = H // s, W // s
    a = aff(rect, s).to(dev)
    ix = torch.arange(w, device=dev, dtype=torch.float32)
    iy = torch.arange(h, device=dev, dtype=torch.float32)
    xn = (ix[None] - a[:, 1:2]) / a[:, 0:1]
    yn = (iy[None] - a[:, 3:4]) / a[:, 2:3]
    return (yn.abs() < 1)[:, :, None] & (xn.abs() < 1)[:, None, :]


# ---------------------------------------------------------------------------------------------- loading
def _place(img, rect_row, H, W, fill):
    """img (3,h,w) float -> canvas (3,H,W) with img at rect_row (integer x0, y0)"""
    x0, y0, w, h = [int(v) for v in rect_row]
    out = torch.full((3, H, W), fill, dtype=img.dtype, device=img.device)
    out[:, y0:y0 + h, x0:x0 + w] = img
    return out


def to_rgb(im):
    """PIL image -> RGB, RGBA on white"""
    from PIL import Image
    if im.mode != 'RGBA':
        return im.convert('RGB')
    rgb = Image.new('RGB', im.size, 'white')
    rgb.paste(im, mask=im)
    return rgb


def _cpu_one(path, sizes):
    """one PIL decode -> {(w, h): uint8 (3,h,w)} resampled from the whole image (JPEG draft when >= 3x the largest)"""
    from PIL import Image
    im = Image.open(path)
    w0, h0 = im.size
    wmax = max(a for a, _ in sizes)
    if im.format == 'JPEG' and w0 >= 3 * wmax and h0 >= 3 * max(b for _, b in sizes):
        im.draft('RGB', (max(2 * wmax, w0 // 4), max(1, round(h0 * max(2 * wmax, w0 // 4) / w0))))
    w, h = im.size
    f = 1.0 if w == w0 else float(2 ** round(np.log2(w0 / w)))
    try:
        im = to_rgb(im)
    except OSError as e:                 # a damaged file
        raise OSError(f'{path}: {e}') from None
    return {sz: torch.from_numpy(np.asarray(im.resize(sz, Image.Resampling.BICUBIC, box=(0, 0, w0 / f, h0 / f))).copy())
            .permute(2, 0, 1) for sz in sizes}


def load(paths, ress, wh, gpu=False):
    """-> P (plan + 'rect' {R: (S,4)}, 'hw' {R: (H, W)}), images (S,3,Hf,Wf) float [0,1] frame canvas (white pad),
    hr {R: (S,3,H_R,W_R) uint8 canvases (zero pad)}.  One decode per image (gpu: nvjpeg + torch bicubic, in order, the
    files read ahead in threads; else PIL in the decode threads, each placing its image).  wh: original sizes
    (image_sizes())"""
    P = plan(wh)
    box = P['box']
    ress = sorted(set(int(r) for r in ress))
    P['rect'], P['hw'] = {}, {}
    for R in ress:
        P['rect'][R], P['hw'][R] = layout(box, wh, R)
    S = len(paths)
    sizes = [[(int(box[i, 2]), int(box[i, 3]))] + [(int(P['rect'][R][i, 2]), int(P['rect'][R][i, 3])) for R in ress]
             for i in range(S)]
    images = torch.empty(S, 3, P['Hf'], P['Wf'], device=dev if gpu else 'cpu')
    hr = {R: torch.zeros(S, 3, *P['hw'][R], dtype=torch.uint8, device=dev if gpu else 'cpu') for R in ress}
    if gpu:
        from torchvision.io import decode_jpeg, read_file
        ahead = [_IO.submit(read_file, p) for p in paths[:READ_AHEAD]]
        for i, p in enumerate(paths):
            if i + READ_AHEAD < S:
                ahead.append(_IO.submit(read_file, paths[i + READ_AHEAD]))
            x = decode_jpeg(ahead[i].result(), device=dev).float()[None]
            ahead[i] = None
            for k, (w, h) in enumerate(sizes[i]):
                y = F.interpolate(x, size=(h, w), mode='bicubic', antialias=True, align_corners=False)[0]
                y = y.clamp(0, 255).round()
                if k == 0:
                    images[i] = _place(y / 255., box[i], P['Hf'], P['Wf'], 1.)
                else:
                    R = ress[k - 1]
                    hr[R][i] = _place(y, P['rect'][R][i], *P['hw'][R], 0.).to(torch.uint8)
            del x
    else:
        def one(i):              # decode + place one image (disjoint rows of the outputs; PIL / torch release the GIL)
            o = _cpu_one(paths[i], list(dict.fromkeys(sizes[i])))
            images[i] = _place(o[sizes[i][0]].float() / 255., box[i], P['Hf'], P['Wf'], 1.)
            for k, R in enumerate(ress):
                hr[R][i] = _place(o[sizes[i][k + 1]], P['rect'][R][i], *P['hw'][R], 0)
        list(_POOL.map(one, range(S)))
    return P, images, hr


# ---------------------------------------------------------------------------------------------- cameras
def k_to_frame(K, P):
    """continuous-convention K at the original size -> frame (index convention) K (S,3,3) f64 on dev"""
    box, sxy = P['box'], P['sxy']
    out = torch.zeros(len(K), 3, 3, dtype=torch.float64)
    for v in range(len(K)):
        sx, sy = float(sxy[v, 0]), float(sxy[v, 1])
        Kv = np.asarray(K[v], dtype=np.float64)
        out[v] = torch.tensor([[Kv[0, 0] * sx, 0, Kv[0, 2] * sx - 0.5 + float(box[v, 0])],
                               [0, Kv[1, 1] * sy, Kv[1, 2] * sy - 0.5 + float(box[v, 1])], [0, 0, 1]], dtype=torch.float64)
    return out.to(dev)


def bookkeeping_K(f, box, wh, sxy):
    """FF mean focal f (S,) -> K with the known pixel aspect of the resize (sx, sy) and the pp at the mapped image center"""
    sx, sy = sxy[:, 0].to(f), sxy[:, 1].to(f)
    rho = sy / sx
    K = torch.zeros(len(f), 3, 3, dtype=torch.float64, device=f.device)
    K[:, 0, 0] = 2 * f / (1 + rho)
    K[:, 1, 1] = 2 * f * rho / (1 + rho)
    K[:, 0, 2] = (wh[:, 0].to(f) / 2) * sx - 0.5 + box[:, 0].to(f)
    K[:, 1, 2] = (wh[:, 1].to(f) / 2) * sy - 0.5 + box[:, 1].to(f)
    K[:, 2, 2] = 1
    return K
