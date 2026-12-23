"""Feed-forward (FF) initialization behind one interface (FFModel), so that the FF model is replaceable at
test time.  VGGT-Omega is the default backend, and the one of the training; backbones.py adds the other models.

predict() runs a backend on an item: one forward if N <= chunk, else anchored chunks: M = max(16,
16 sqrt(N / 1000)) anchor views (farthest-point sampling on the descriptor) shared by every chunk, the other views split
at random into balanced groups; each chunk is mapped to chunk 0 by a Sim(3) fitted on the anchors' depth points
(Umeyama + Cauchy IRLS).

Every backend uses its model's official preprocessing, checkpoint and inference call; T / K / depth are mapped into the
frame with one affine map per image."""
import importlib.util
import math
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F

from . import features, frame, geometry

dev = 'cuda'


class FFModel:
    """A feed-forward reconstruction model that ZIPP starts from.  Outputs are in the ZIPP frame convention (frame.py):
    w2c T (S,4,4) fp64, index-convention K (S,3,3) fp64 in frame px, depth (S,Hf,Wf) fp32 > 0 on the frame canvas.
    A backend implements:
        model()                        the network, loaded on first use into self.m
        prepare(paths)                 per-image source data of the original files (loaded once, reused by every chunk)
        forward(images, box, sxy, src) dict(T, K, depth) of ONE joint forward over these views
        descriptor(images)             (S, C) per-image descriptor for the chunk partition (only when N > chunk)
    and is registered by name in BACKENDS, e.g.
        class MyFF(ff.FFModel):
            def model(self): ...
            def prepare(self, paths): ...
            def forward(self, images, box, sxy, src): ...
        ff.BACKENDS['my-ff'] = MyFF          # then zipp3d.refine(images, ff_backend='my-ff')"""

    def __init__(self, ckpt=None):
        self.ckpt, self.m = ckpt, None

    def model(self):
        raise NotImplementedError

    def prepare(self, paths):
        raise NotImplementedError

    def forward(self, images, box, sxy, src):
        raise NotImplementedError

    def descriptor(self, images):
        raise NotImplementedError(f'{type(self).__name__}.descriptor(), needed for more images than --ff-chunk')

    def to(self, device):
        """move the weights (parked on the CPU when the memory budget is short)"""
        if self.m is not None:
            self.m.to(device)
        if device == 'cpu':
            torch.cuda.empty_cache()
        return self


# ------------------------------------------------------------------------------- VGGT-Omega backend
_TLS = threading.local()


def _load_rgb(path, official):
    """official (load_fn._load_rgb_image) for one image, with YCbCr JPEGs decoded by simplejpeg (accurate DCT and
    upsampling, as Pillow: byte-identical RGB) into a per-thread buffer; anything else -> official"""
    import simplejpeg
    from PIL import Image
    try:
        with open(path, 'rb') as f:
            b = f.read()
        if b[:2] != b'\xff\xd8':
            return official(path)
        h, w, cs, _ = simplejpeg.decode_jpeg_header(b)
        if cs != 'YCbCr':
            return official(path)
        buf = getattr(_TLS, 'buf', None)
        if buf is None or buf.size < h * w * 3:
            buf = _TLS.buf = np.empty(h * w * 3, np.uint8)
        a = simplejpeg.decode_jpeg(b, 'RGB', fastdct=False, fastupsample=False, buffer=buf[:h * w * 3].reshape(h, w, 3))
        return Image.fromarray(a)       # Pillow copies, so the buffer is reused by the next image of this thread
    except Exception:                   # unsupported JPEG variant, decode error
        return official(path)


def _to_frame(ext, Kc, d, ax, bx, ay, by, Hf, Wf, H2, W2):
    """canvas px u_c -> frame px a * u_c + b per axis: K, and the depth sampled at every frame pixel"""
    S = Kc.shape[0]
    K = torch.zeros_like(Kc)
    K[:, 0, 0] = Kc[:, 0, 0] * ax
    K[:, 1, 1] = Kc[:, 1, 1] * ay
    K[:, 0, 2] = Kc[:, 0, 2] * ax + bx
    K[:, 1, 2] = Kc[:, 1, 2] * ay + by
    K[:, 2, 2] = 1
    us = torch.arange(Wf, device=dev, dtype=torch.float64)
    vs = torch.arange(Hf, device=dev, dtype=torch.float64)
    uc = (us[None] - bx[:, None]) / ax[:, None]
    vc = (vs[None] - by[:, None]) / ay[:, None]
    gx = ((uc + 0.5) / W2 * 2 - 1)[:, None, :].expand(S, Hf, Wf)
    gy = ((vc + 0.5) / H2 * 2 - 1)[:, :, None].expand(S, Hf, Wf)
    g = torch.stack([gx, gy], -1).float()
    depth = F.grid_sample(d[:, None], g, mode='bilinear', align_corners=False, padding_mode='border')[:, 0]
    T = torch.eye(4, device=dev, dtype=torch.float64).repeat(S, 1, 1)
    T[:, :3, :] = ext
    return dict(T=T, K=K, depth=depth.clamp(min=1e-4))


def affine(rows, box, sxy):
    """rows (S,8) [cx0, cy0, cw, ch, tw, th, pl, pt] -> per axis canvas px -> frame px: u_f = a u_c + b"""
    g = torch.as_tensor(np.asarray(rows, np.float64), device=dev)
    sx, sy = sxy[:, 0].to(dev).double(), sxy[:, 1].to(dev).double()
    bxf, byf = box[:, 0].to(dev).double(), box[:, 1].to(dev).double()
    ax = g[:, 2] / g[:, 4] * sx
    bx = ((-g[:, 6] + 0.5) * g[:, 2] / g[:, 4] + g[:, 0]) * sx - 0.5 + bxf
    ay = g[:, 3] / g[:, 5] * sy
    by = ((-g[:, 7] + 0.5) * g[:, 3] / g[:, 5] + g[:, 1]) * sy - 0.5 + byf
    return ax, bx, ay, by


def center_pad(rows):
    """mixed shapes: (pl, pt) of each content on the common canvas (max over the set; centered, floor)
    -> rows, (H2, W2)"""
    W2 = int(max(r[4] for r in rows))
    H2 = int(max(r[5] for r in rows))
    out = [list(r[:6]) + [(W2 - int(r[4])) // 2, (H2 - int(r[5])) // 2] for r in rows]
    return out, (H2, W2)


def chw(im):
    """RGB image -> float tensor (3,h,w) in [0, 1]"""
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.


def tok_desc(t):
    """(S, n, C) tokens -> (S, C) L2-normalized token mean (the chunk-partition descriptor of every backend)"""
    return F.normalize(F.normalize(t.float(), dim=-1).mean(1), dim=-1).to(features.STORE)


class Base(FFModel):
    """The FFModel of a network that takes one batch of images.  A subclass implements model() and
        prep_one(path)      -> dict(x = the network input (3,h,w) of one image, row = [x0, y0, w0, h0, w, h]: the rectangle
                               of the original image that it shows, corner and size, and its own size)
        net(x (S,3,H,W))    -> w2c (S,3,4), K (S,3,3) in pixels of x, depth (S,H,W); images of mixed sizes are centered
                               on a common canvas, filled with `fill`
        descriptor(images)  as in FFModel, or enc_tokens() for a network without VGGT's encoder"""
    fill = 0.0          # canvas value outside a content rect (only for mixed shapes)
    desc_bs = 16        # images per batch of descriptor()
    desc_w = 518        # width of its input

    def canvas(self, src):
        rows, (H2, W2) = center_pad([s['row'] for s in src])
        x = torch.full((len(src), 3, H2, W2), self.fill, dtype=torch.float32)
        for i, (s, r) in enumerate(zip(src, rows)):
            a = s['x']
            x[i, :, r[7]:r[7] + a.shape[1], r[6]:r[6] + a.shape[2]] = a
        return x.to(dev), rows, (H2, W2)

    def forward(self, images, box, sxy, src):
        self.model()
        Hf, Wf = images.shape[-2:]
        x, rows, (H2, W2) = self.canvas(src)
        ext, Kc, d = self.net(x)
        assert d.shape[-2:] == (H2, W2), (d.shape, H2, W2)
        ax, bx, ay, by = affine(rows, box, sxy)
        return _to_frame(ext.double(), Kc.double(), d.float(), ax, bx, ay, by, Hf, Wf, H2, W2)

    def prepare(self, paths):
        return list(frame._POOL.map(self.prep_one, paths))

    def descriptor(self, images):
        """own per-image encoder on the frame canvases resampled to the backbone's resolution"""
        m = self.model()
        S, _, Hf, Wf = images.shape
        H2, W2 = self.desc_shape(Hf, Wf)
        out, bs = [], self.desc_bs
        for i in range(0, S, bs):
            x = F.interpolate(images[i:i + bs].to(dev).float(), size=(H2, W2), mode='bilinear', align_corners=False,
                              antialias=True).clamp(0, 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out.append(tok_desc(self.enc_tokens(m, x)))
        return torch.cat(out)

    def desc_shape(self, Hf, Wf):
        return int(round(Hf * self.desc_w / Wf / 14)) * 14, self.desc_w

    def enc_tokens(self, m, x):
        """the image encoder of the VGGT family, patch tokens"""
        return m.aggregator.patch_embed(features.imnorm(x))['x_norm_patchtokens']


def gated_download(repo, file):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, file)
    except Exception as e:
        raise FileNotFoundError(f'could not download {file} from https://huggingface.co/{repo} ({type(e).__name__}).  The '
                                'repository is gated: request access there and run `hf auth login`, or give a local '
                                'file with --ff-ckpt / ZIPP_FF_CKPT.  VGGT needs no access request: --ff-backend '
                                'vggt-1b') from e


class VGGTOmega(Base):
    """The VGGT-Omega FF model (official package and checkpoint)."""
    file, res = 'vggt_omega_1b_512.pt', 512
    fill = 1.0          # load_and_preprocess_images pads mixed shapes with 1.0
    desc_bs = 32
    package = 'vggt_omega'

    def model(self):
        if self.m is None:
            from vggt_omega.models import VGGTOmega as Net
            from vggt_omega.utils.pose_enc import encoding_to_camera
            if self.ckpt is None:
                self.ckpt = gated_download('facebook/VGGT-Omega', self.file)
            m = Net()
            m.load_state_dict(torch.load(self.ckpt, map_location='cpu', weights_only=True))
            self.m, self.dec = m.to(dev).eval(), encoding_to_camera
        return self.m

    def net(self, x):
        """the official forward (bf16 trunk, fp32 heads) on x (S,3,H2,W2) -> extrinsics, K, depth"""
        p = self.model()(x[None])
        ext, intr = self.dec(p['pose_enc'].float(), tuple(x.shape[-2:]))
        return ext[0].double(), intr[0].double(), p['depth'][0, ..., 0].float()

    def prep_one(self, p):
        """the official preprocessing of one ORIGINAL file (load_fn.load_and_preprocess_images, mode 'balanced': RGB, center
        crop to an aspect ratio in [0.5, 2], bicubic resize to the balanced shape)"""
        from PIL import Image
        from vggt_omega.utils.load_fn import _balanced_target_shape, _crop_to_supported_aspect_ratio, _load_rgb_image
        im0 = _load_rgb(p, _load_rgb_image)
        w, h = im0.size
        im = _crop_to_supported_aspect_ratio(im0)
        cw, ch = im.size
        th, tw = _balanced_target_shape(ch / cw, self.res, 16)
        return dict(row=[(w - cw) // 2, (h - ch) // 2, cw, ch, tw, th], x=chw(im.resize((tw, th), Image.Resampling.BICUBIC)))

    @torch.no_grad()
    def forward_frame(self, images):
        """training: the network on frame canvases (S,3,Hf,Wf) resampled to the balanced grid of the canvas aspect"""
        from vggt_omega.utils.load_fn import _balanced_target_shape
        self.model()
        S, _, Hf, Wf = images.shape
        H2, W2 = _balanced_target_shape(Hf / Wf, self.res, 16)
        x = F.interpolate(images.float(), size=(H2, W2), mode='bilinear', align_corners=False, antialias=True).clamp(0, 1)
        ext, Kc, d = self.net(x)
        sx, sy = Wf / W2, Hf / H2
        one = torch.ones(S, device=dev, dtype=torch.float64)
        return _to_frame(ext, Kc, d, one * sx, one * (0.5 * sx - 0.5), one * sy, one * (0.5 * sy - 0.5), Hf, Wf, H2, W2)

    def desc_shape(self, Hf, Wf):
        from vggt_omega.utils.load_fn import _balanced_target_shape
        return _balanced_target_shape(Hf / Wf, self.res, 16)


class VGGTOmega416(VGGTOmega):
    """The checkpoint that VGGT-Omega's authors retrained for benchmarking."""
    file, res = 'vggt_omega_1b_416_reproduce.pt', 416


# ------------------------------------------------------------------------------- chunked FF (any backend)
def fps(D, M):
    sim = D @ D.T
    first = int(sim.mean(1).argmax())
    sel = [first]
    dmin = 1 - sim[first]
    for _ in range(M - 1):
        dmin[sel] = -1
        j = int(dmin.argmax())
        sel.append(j)
        dmin = torch.minimum(dmin, 1 - sim[j])
    return sel


def random_groups(idx, cap):
    """split view indices idx into ceil(len / cap) groups of <= cap (random partition, fixed seed)"""
    n = len(idx)
    k = int(math.ceil(n / cap))
    perm = np.random.RandomState(0).permutation(n)
    return [[idx[i] for i in perm[j::k]] for j in range(k)]


def _grid_pts(depth, K, T, box, nx=24, ny=16):
    """world points of a nx x ny pixel grid inside the content box (518 frame)"""
    b = box
    xs = b[0] + (torch.arange(nx, device=dev, dtype=torch.float64) + 0.5) / nx * b[2] - 0.5
    ys = b[1] + (torch.arange(ny, device=dev, dtype=torch.float64) + 0.5) / ny * b[3] - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    u, v = xx.reshape(-1), yy.reshape(-1)
    H, W = depth.shape
    g = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1).float()
    d = torch.nn.functional.grid_sample(depth[None, None].float(), g[None, None], align_corners=False)[0, 0, 0].double()
    Pc = torch.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)
    return (T[:3, :3].T @ (Pc - T[:3, 3]).T).T


def umeyama_w(src, dst, w):
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    xs, xd = src - ms, dst - md
    Cm = (w[:, None] * xd).T @ xs
    U, Dg, Vt = torch.linalg.svd(Cm)
    Sg = torch.eye(3, dtype=src.dtype, device=src.device)
    if torch.det(U) * torch.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = (Dg * Sg.diagonal()).sum() / (w * (xs ** 2).sum(1)).sum()
    return s, R, md - s * R @ ms


def sim3_from_anchors(ffk, ff0, box_a):
    """Sim(3) mapping chunk-k world -> chunk-0 world from the depth points of the anchors, the first views of both
    chunks (IRLS Cauchy)"""
    src = torch.cat([_grid_pts(ffk['depth'][i], ffk['K'][i], ffk['T'][i], b) for i, b in enumerate(box_a)])
    dst = torch.cat([_grid_pts(ff0['depth'][i], ff0['K'][i], ff0['T'][i], b) for i, b in enumerate(box_a)])
    w = torch.ones(len(src), dtype=torch.float64, device=dev)
    for _ in range(4):
        s, R, t = umeyama_w(src, dst, w)
        r = ((s * (R @ src.T)).T + t - dst).norm(dim=1)
        c = 2 * r.median().clamp(min=1e-9)
        w = 1 / (1 + (r / c) ** 2)
    return s, R, t


def chunked_ff(ff_fn, S, box, desc, C, M):
    """ff_fn(idx list) -> ff dict for those views (T w2c, K, depth (n,H,W)).  -> merged ff of all S views
    (S > C; predict() runs one forward otherwise)"""
    anchors = fps(F.normalize(desc.float(), dim=1), M)
    rest = [i for i in range(S) if i not in set(anchors)]
    out = None
    for g in random_groups(rest, C - M):
        idx = anchors + g
        ff = ff_fn(idx)
        if out is None:
            ff0, out = ff, {k: v.new_zeros(S, *v.shape[1:]) for k, v in ff.items()}
        else:       # chunk -> chunk-0 frame: R' = Rc R^T, t' = s tc - Rc R^T t, depth' = s depth; the anchors are done
            s, R, t = sim3_from_anchors(ff, ff0, box[anchors])
            Rc = ff['T'][:, :3, :3] @ R.T
            ff['T'][:, :3, 3] = float(s) * ff['T'][:, :3, 3] - torch.einsum('nij,j->ni', Rc, t)
            ff['T'][:, :3, :3] = Rc
            ff['depth'] = ff['depth'] * float(s)
            idx, ff = g, {k: v[M:] for k, v in ff.items()}
        for k, v in ff.items():
            out[k][idx] = v
    return dict(out, depth=out['depth'].clamp(min=1e-4))


BACKENDS = {'vggt-omega': VGGTOmega, 'vggt-omega-416': VGGTOmega416}      # name -> FFModel; backbones.py adds more


def build(name, ckpt=None):
    """the FF backend registered as `name` (an FFModel subclass) with its checkpoint"""
    if name not in BACKENDS:
        from . import backbones  # noqa: F401  (registers the others)
    if name not in BACKENDS:
        raise ValueError(f'unknown feed-forward model {name!r}; one of {sorted(BACKENDS)}')
    pkg = getattr(BACKENDS[name], 'package', None)
    if pkg and importlib.util.find_spec(pkg) is None:
        raise ModuleNotFoundError(f"the feed-forward model {name!r} needs the package {pkg!r}: install its submodule "
                                  'as in the README (vggt-omega) or docs/backbones.md (the others)')
    if ckpt and not os.path.exists(ckpt):
        raise FileNotFoundError(f'checkpoint of {name} not found: {ckpt} (--ff-ckpt / ZIPP_FF_CKPT)')
    return BACKENDS[name](ckpt)


@torch.no_grad()
def predict(backend, images, box, sxy, chunk, src):
    """FF of an item: images (S,3,Hf,Wf) frame canvases, box / sxy (frame.load), src the Future
    of backend.prepare(paths) -> dict(T (S,4,4) w2c, K (S,3,3), depth (S,Hf,Wf), t (s))"""
    t0 = geometry.sync()
    S = images.shape[0]
    desc = backend.descriptor(images) if S > chunk else None        # frame canvases only: runs while src loads
    src = src.result()

    def fn(idx):
        ff = backend.forward(images[idx], box[idx], sxy[idx], [src[i] for i in idx])
        return dict(T=ff['T'].double(), K=ff['K'].double(), depth=ff['depth'].float())
    if S <= chunk:
        ff = fn(list(range(S)))
    else:
        M = max(16, int(round(16 * (S / 1000) ** 0.5)))       # anchors: M = 16 sqrt(N / 1000), at least 16
        if chunk < 2 * M:
            raise ValueError(f'ff_chunk = {chunk} is too small for {S} images: use at least {2 * M}')
        ff = chunked_ff(fn, S, box, desc, chunk, M)
    return dict(T=ff['T'], K=ff['K'], depth=ff['depth'], t=geometry.sync() - t0)
