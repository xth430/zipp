"""ZIPP: refine a feed-forward reconstruction with per-image features and a sparse bundle adjustment (paper Sec. 3).

ZIPP.run() follows the paper: partner views and a regular grid of query points with their FF depth (_queries) ->
per-image CNN features (memory.py) -> initial intrinsics (_cameras) -> two rounds of: initial projections (_project,
Eq. 1) -> coarse alignment, round 0 only (pair_shift.py, Eq. 2) -> fine alignment with confidence (measure.py,
Eqs. 3, 4) -> weights 1 / sigma^2 (_weights) -> self-calibrating bundle adjustment (ba.py, Eq. 5).
Output: poses, intrinsics, the depth of every query.

Terms used in the code:
  frame        the common image frame (frame.py): every image scaled so that its long side is 518 px and centered
               on one canvas; its content box (box) is where the image lies.  Internal pixels ('frame px') are in it.
  query        a point of the regular grid of a view (qv: its view, uv: its pixel, dq: its depth)
  partner      a view that a view is matched against (pair graph, graph.py); an observation is a (query, partner)
               pair (qa: its query, va / vb: the query's view / the partner; the paper's source i / target j,
               a / b or host / target in measure.py, memory.py and ba.py)
  address      the current estimate of a query's pixel in a partner: the projection u_ij (Eq. 1), then the aligned one
  levels       s16 / s8 / s4 / s2 / s1 are the feature maps at 1/16 ... 1/1 of the CNN input (frame.py)
  round 0 / 1  the initial alignment / the re-alignment after the first bundle adjustment
  tap          one sample of the 7 x 7 grid around a query (measure.py)
  ffo          the initialization (FF prediction or from_init): T (S,4,4) w2c, K (S,3,3), depth (S,Hf,Wf), frame px
  dl           the BA's log-depth correction of every query (eta in Eq. 5)"""
import json
import math
import os
from pickle import UnpicklingError
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import SafetensorError

from . import ba, cameras, colmap, ff, fisheye, frame, geometry, graph, memory, pair_shift, rolling_shutter, runtime
from .config import DEFAULT_FF, EXT, Config
from .measure import Measurer

dev = 'cuda'
HF_REPO = 'tianhanxu/zipp'      # the Hugging Face repository of the default checkpoint
CHUNK_ADDR = 2_000_000      # observations projected per chunk (memory only)
MIN_DEPTH = 1e-4    # floor of the initial query depths (scene units)
MIN_OBS = 30        # a round with fewer kept measurements cannot constrain the cameras: stop with an error


def download_checkpoint(repo):
    """the ZIPP checkpoint of a Hugging Face repository; its config.json names the file"""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    try:
        try:
            with open(hf_hub_download(repo, 'config.json')) as f:
                file = json.load(f)['checkpoint']
        except EntryNotFoundError:          # no config.json, or offline with only the checkpoint in the cache
            file = 'zipp.pt'
        return hf_hub_download(repo, file)
    except Exception as e:
        raise FileNotFoundError(f'ZIPP checkpoint {repo}: no such local file, and the download from '
                                f'https://huggingface.co/{repo} failed ({type(e).__name__})') from e


def bilinear_depth_all(depth, qv, uv):
    """FF depth (S,H,W) at the query pixels uv (Q,2) of views qv -> (Q,) fp64 (bilinear, border)"""
    _, H, W = depth.shape
    g = torch.stack([(uv[:, 0] + 0.5) / W * 2 - 1, (uv[:, 1] + 0.5) / H * 2 - 1], -1)
    return frame.sample_views(depth[:, None], qv, g[:, None].float(), 'border')[:, 0, 0].double()


def full_precision():
    """no TF32 in the CNN and the bundle adjustment"""
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


class ZIPP:
    """The method behind zipp3d.refine(): load -> feedforward (or an init) -> prepare -> run -> result.

    Constructing a ZIPP sets process-wide state: TF32 off and 'highest' fp32 matmul precision, the python / numpy /
    torch seeds and the GPU memory budget."""

    def __init__(self, ckpt=None, config=None, ff_ckpt=None):
        """Load the ZIPP network (the feed-forward model is loaded on first use).

        Args:
            ckpt: the ZIPP checkpoint, a local file or a Hugging Face repository such as 'tianhanxu/zipp-commercial';
                None: env ZIPP_CKPT, else 'tianhanxu/zipp'.
            config: a Config; None uses the defaults.
            ff_ckpt: the feed-forward model's checkpoint; None: the file in env ZIPP_FF_CKPT, else the Hugging Face
                hub (VGGT-Omega: the official vggt_omega_1b_512.pt).
        """
        if not torch.cuda.is_available():
            raise OSError('ZIPP needs an NVIDIA GPU, and PyTorch does not find one: check that nvidia-smi lists it, with '
                          'driver version 570 or newer')
        full_precision()
        ckpt = str(ckpt or os.environ.get('ZIPP_CKPT') or HF_REPO)
        if not os.path.isfile(ckpt):
            if ckpt.endswith('.pt') or ckpt.count('/') != 1:
                raise FileNotFoundError(f'ZIPP checkpoint not found: {ckpt}')
            ckpt = download_checkpoint(ckpt)
        self.cfg = config or Config()
        runtime.seed_everything(self.cfg.seed)
        memory.set_budget(self.cfg.gpu_mem_gb)
        self.meas = Measurer(ckpt)
        self.ff_ckpt = ff_ckpt or os.environ.get('ZIPP_FF_CKPT')
        self.ff, self.ff_name, self._ffs = None, None, {}

    def use_ff(self, name):
        """select the feed-forward model `name` (ff.BACKENDS; the others: backbones.py) for feedforward()"""
        if name not in self._ffs:
            self._ffs[name] = ff.build(name, self.ff_ckpt)
        if self.ff is not None and self.ff is not self._ffs[name]:
            self.ff.to('cpu')
        self.ff, self.ff_name = self._ffs[name], name
        return self

    # ------------------------------------------------------------------------------------------ inputs
    def canvases(self, wh):
        """per-level canvas key: every level on the FF canvas (one pass); Config.hr: s2 / s1 on 2x the FF
        canvas when the images have >= 2x its size (median long side)"""
        ffres = frame.ff_side(wh.tolist())
        w = float(wh.max(1).values.median())
        fine = 2 * ffres if (self.cfg.hr and w >= 2 * ffres) else ffres
        if self.cfg.hr and fine == ffres:
            runtime.log.warning('hr has no effect: the median long side of the images is %d px, it needs %d px', w,
                                2 * ffres)
        return self.meas.mres(fine, ffres)

    def load(self, paths, gpu_decode=False, prefetch=True):
        """decode the images once -> item (frame bookkeeping, 518 frame canvases for the FF, CNN canvases).  prefetch:
        the FF backend's loader starts now, in the background, and overlaps the decode (feedforward() waits for it)"""
        if prefetch and self.ff is None:
            self.use_ff(DEFAULT_FF)
        pre = frame._BG.submit(self.ff.prepare, list(paths)) if prefetch else None
        wh0 = frame.image_sizes(paths)          # one header pass (threads), shared with frame.load
        wh = torch.tensor(wh0, dtype=torch.float64, device=dev)
        mres = self.canvases(wh)
        frm, images, hr = frame.load(paths, set(mres.values()), wh0, gpu=gpu_decode)
        images = images.to(dev)
        frm['sxy'] = frm['sxy'].to(dev)
        frm['mres'] = mres
        return dict(paths=list(paths), wh=wh, frm=frm, images=images, hr=hr, box=frm['box'].to(dev), ff_src=pre)

    def _load_ff(self):
        try:
            self.ff.model()
        except (RuntimeError, KeyError, SafetensorError, UnpicklingError) as e:
            if not self.ff_ckpt or isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            raise ValueError(f'{self.ff_ckpt} is not a checkpoint of {self.ff_name}: give the right one with --ff-ckpt, or '
                             'unset ZIPP_FF_CKPT to download it') from e

    def feedforward(self, item):
        """the FF model's prediction -> dict(T (S,4,4) w2c, K (S,3,3), depth (S,Hf,Wf)) in frame px (frame.py)"""
        c = self.cfg
        self.ff.to(dev)
        try:
            self._load_ff()
            return ff.predict(self.ff, item['images'], item['box'], item['frm']['sxy'], chunk=c.ff_chunk,
                              src=item.pop('ff_src'))
        except torch.cuda.OutOfMemoryError:
            n = min(len(item['paths']), c.ff_chunk)
            chunk = ', a lower --ff-chunk (Config.ff_chunk, at least 32)' if n > 32 else ''
            raise MemoryError(f'{self.ff_name} runs out of GPU memory on {n} images at once: use fewer images{chunk} or '
                              'more GPU memory') from None
        finally:
            full_precision()             # some backbones turn TF32 on

    def from_init(self, item, init):
        """An initialization from any other model, in the format of feedforward().

        As from a feed-forward model, ZIPP takes the poses, the depth and the focal length; the principal point starts
        at the image center.

        Args:
            item: the loaded images (load()).
            init: dict with
                w2c: (S,4,4) or (S,3,4) world-to-camera poses, OpenCV convention.
                K: (S,3,3) intrinsics in pixels of the original images, OpenCV convention.
                depth: S depth maps, an (S,H,W) array or a list of (H,W) arrays at any resolution.  Each covers the
                    whole image (map a cropped prediction back first) with positive, finite z-depth (the range for
                    the 'fisheye' camera).
        Returns:
            dict(T, K, depth) in frame px, the input of run().
        """
        frm, box, wh = item['frm'], item['box'], item['wh']
        miss = [k for k in ('w2c', 'K', 'depth') if k not in init]
        if miss:
            raise ValueError(f'init: no {", ".join(miss)}; it needs w2c, K and depth')
        if not len(init['w2c']) == len(init['K']) == len(init['depth']) == len(box):
            raise ValueError(f"init: {len(init['w2c'])} poses, {len(init['K'])} K and {len(init['depth'])} depth maps "
                             f'for {len(box)} images')
        w2c = np.array(init['w2c'], np.float64, order='C')
        if w2c.shape[1:] not in ((4, 4), (3, 4)) or np.shape(init['K'])[1:] != (3, 3):
            raise ValueError(f"init: w2c {w2c.shape} and K {np.shape(init['K'])}; they must be (N,4,4) and (N,3,3)")
        if not (np.isfinite(w2c).all() and np.isfinite(np.asarray(init['K'], np.float64)).all()):
            raise ValueError('init: w2c and K must be finite')
        R = w2c[:, :3, :3]
        if np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() > 1e-2 or np.linalg.det(R).min() < 0:
            raise ValueError('init: the upper left 3x3 blocks of w2c must be rotation matrices')
        C = torch.as_tensor(-np.linalg.solve(R, w2c[:, :3, 3:]), device=dev)[..., 0]
        T = torch.eye(4, dtype=torch.float64, device=dev).repeat(len(box), 1, 1)
        T[:, :3, :3] = geometry.proj_so3(torch.as_tensor(R, device=dev))
        T[:, :3, 3] = -torch.einsum('nij,nj->ni', T[:, :3, :3], C)          # exact rotations, the same centers
        Hf, Wf = frm['Hf'], frm['Wf']
        u = torch.arange(Wf, device=dev, dtype=torch.float64)
        v = torch.arange(Hf, device=dev, dtype=torch.float64)
        depth = torch.empty(len(box), Hf, Wf, device=dev)
        for i, d in enumerate(init['depth']):      # frame px -> normalized original image coordinates
            gx = (u + 0.5 - box[i, 0]) / frm['sxy'][i, 0] / wh[i, 0] * 2 - 1
            gy = (v + 0.5 - box[i, 1]) / frm['sxy'][i, 1] / wh[i, 1] * 2 - 1
            g = torch.stack(torch.broadcast_tensors(gx[None], gy[:, None]), -1)
            d = np.asarray(d, np.float32)
            d = d[..., 0] if d.ndim == 3 and d.shape[-1] == 1 else d
            if d.ndim != 2 or not (np.isfinite(d) & (d > 0)).all():
                raise ValueError(f'init: depth map {i}, shape {d.shape}: it must be (H,W) with a finite depth > 0 at every '
                                 'pixel (before any masking)')
            d = torch.as_tensor(d, device=dev)
            depth[i] = F.grid_sample(d[None, None], g[None].float(), align_corners=False, padding_mode='border')[0, 0]
        if float((C - C[0]).norm(dim=1).max()) <= 1e-6 * float(depth.median()):
            raise ValueError('init: all cameras are at the same position; ZIPP needs images from different positions')
        return dict(T=T, K=frame.k_to_frame(cont_K(init['K']), frm), depth=depth)

    def prepare(self, item):
        """place the data on the GPU or the host (memory.place) and compile the kernels"""
        S = len(item['box'])
        n_q = S * graph.n_grid(self.cfg.queries_per_view)
        item['host_gb'] = memory.place(item, self.ff, n_q, n_q * min(self.cfg.partners, S - 1))
        self.meas.warm(item['hr'], item['frm']['mres'])
        ba.warm()                            # the BA's compiled kernels (once per process)

    # ------------------------------------------------------------------------------------------ the method
    @torch.no_grad()
    def run(self, item, ffo, camera='pinhole', cam=None, K_gt=None, valid=None, timestamps=None, frame_period=None):
        """item (load), ffo (feedforward); camera: the lens model, 'pinhole', 'opencv' (k1 k2 p1 p2) or 'fisheye'
        (OPENCV_FISHEYE k1..k4); cam: camera id per image (default: one camera per image); K_gt: (S,3,3) frame K to
        hold fixed (calibrated inputs).
        valid (Hf, Wf) bool: the camera's valid image area in frame px (fisheye.valid_area; None = the whole content box):
        a measurement whose query pixel or measured pixel lies outside it is dropped.  ffo may carry 'Kinit' (S,3,3)
        frame K with the lens coefficients inside: an init that estimates a full camera (e.g. COLMAP) starts from it
        instead of the FF focal; for 'fisheye' the init's depth map is a RANGE map.
        timestamps (S,) s, frame_period s (video; default: the median timestamp step): the BA fits one rolling-shutter
        readout per camera (rolling_shutter.py; prior sigma = frame_period, the native frame period).
        -> dict(T (S,4,4) w2c, K (S,3,3) frame K with the lens coefficients inside, qv / uv / depth of the queries and
        their number of matches, uv_gs (their global-shutter pixels; None without timestamps),
        K0 / depth0 (the initial K and query depths), info (per-stage time 'tim' and peak memory 'mem', counts))"""
        box = item['box']
        S = box.shape[0]
        cam = list(range(S)) if cam is None else [int(x) for x in cam]
        tim, mem, info = {}, {}, {}
        torch.cuda.reset_peak_memory_stats()

        def done(tag, t0):          # stage time and peak memory
            tim[tag] = geometry.sync() - t0
            mem[tag] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()
        T = geometry.proj_so3(ffo['T'])
        origin = geometry.centers(T).mean(0)       # of the cameras: fp32 is too coarse for large world coordinates
        T[:, :3, 3] += T[:, :3, :3] @ origin
        ffo = dict(ffo, T=T)
        proj_pts = {'pinhole': geometry.proj_pts, 'opencv': cameras.proj_pts, 'fisheye': fisheye.proj_pts}[camera]

        t0 = geometry.sync()
        q = self._queries(ffo, box, camera)
        done('graph', t0)
        t0 = geometry.sync()
        store, aff, Fc = memory.stream_features(self.meas, item['hr'], item['frm']['rect'], item['frm']['mres'],
                                                item['host_gb'])
        done('feats', t0)
        gcfg, Ksq, rs = self._cameras(item, ffo, cam, camera, K_gt, timestamps, frame_period, info)
        T, K = ffo['T'].clone(), Ksq.clone()
        dl = torch.zeros(len(q.qv), dtype=torch.float64, device=dev)     # log-depth correction of every query
        info.update(camera=camera, images=S, pairs=len(q.dirs), queries=len(q.qv))

        for k in (0, 1):      # round 0: coarse alignment + s8 -> s1; round 1: re-alignment s2 -> s1; BA after each
            t0 = geometry.sync()
            y0, idx = self._project(q, T, K, dl, box, rs, k, proj_pts)
            if k == 0:      # coarse alignment on the s16 grid (Eq. 2)
                t_c = geometry.sync()
                y0[idx] = pair_shift.address_round0(Fc, q.vb[idx], q.eidq[idx], len(q.dirs), y0[idx], q.qa[idx],
                                                    q.quv, q.qv, memory.cache_gb())
                done('coarse0', t_c)
            # fine alignment (Eqs. 3, 4): round 0 s8 -> s1, round 1 s2 -> s1
            shape = dict(depth=ffo['depth'], K=K, T=T, box=box, cam=camera)
            o = memory.measure_stream(store, aff, q.qv, q.quv, dl, q.qa[idx], q.va[idx], q.vb[idx], y0[idx], k,
                                      shape)
            del y0
            done(f'meas{k}', t0)
            obs, m, cw = self._weights(q, o, idx, box, valid)
            del o
            # bundle adjustment (Eq. 5)
            t0 = geometry.sync()
            if len(m) < MIN_OBS:
                raise ValueError(f'only {len(m)} matches found, too few for the bundle adjustment (do the images '
                                 'overlap?)')
            T, K, dl, ginfo = ba.bundle_adjust(gcfg, obs, T, K, Ksq, m, cw, dl)
            if rs is not None:                  # the readout, also the start of the next round
                rs['rho'] = ginfo.pop('rho')
            info[f'r{k}_matches'] = int(len(m))
            info[f'r{k}_ba'] = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in ginfo.items()}
            done(f'ba{k}', t0)
            ba.CAPTURE.clear()
        del store, Fc
        if all(info[f'r{k}_ba']['stop'] == 'invalid' and info[f'r{k}_ba']['n_acc'] == 0 for k in (0, 1)):
            runtime.log.warning('the bundle adjustment found no valid step: the result is the initial reconstruction')
        alone = S - len(torch.unique(torch.cat([obs['pi'], obs['pj']])))
        if alone:
            runtime.log.warning('%d image(s) without matches keep their initial poses', alone)
        tim['total'] = sum(v for kk, v in tim.items() if kk != 'coarse0')     # coarse0 is timed inside meas0
        info['tim'] = {kk: round(v, 4) for kk, v in tim.items()}
        info['mem'] = mem
        matches = torch.bincount(obs['pa'], minlength=len(q.qv))      # of round 1, per query
        uv_gs = None if rs is None else rolling_shutter.to_gs(rs, rs['rho'], T, K, q.qv, q.uv, q.dq * torch.exp(dl))
        T[:, :3, 3] -= T[:, :3, :3] @ origin
        return dict(T=T, K=K, matches=matches, qv=q.qv, uv=q.uv, uv_gs=uv_gs, depth=q.dq * torch.exp(dl), K0=Ksq,
                    depth0=q.dq, info=info)

    def _queries(self, ffo, box, camera):
        """partner views (pair graph), a regular grid of query points per image with their FF depth, and one
        observation per (query, directed edge): qa (index of the query), va / vb (its view / the partner), eidq (edge)"""
        c = self.cfg
        S = box.shape[0]
        dirs = graph.graph(ffo, box, c.retrieval_k, c.partners, c.cand_mult, c.covis_min, c.seed, cam=camera)
        qv, quv = graph.grid_queries(S, int(c.queries_per_view))
        uv = geometry.n2px(quv, box[qv])
        dq = bilinear_depth_all(ffo['depth'], qv, uv).clamp(min=MIN_DEPTH)
        qa, vb, eidq = graph.observations(qv, dirs, S)
        return SimpleNamespace(dirs=dirs, qv=qv, quv=quv, uv=uv, dq=dq, qa=qa, va=qv[qa], vb=vb, eidq=eidq)

    def _cameras(self, item, ffo, cam, camera, K_gt, timestamps, frame_period, info):
        """initial intrinsics and the BA's camera setup -> gcfg, Ksq, rs.  K from the FF focal (pixel aspect / pp from
        the frame bookkeeping), the init's own K (ffo['Kinit']) or K_gt (held fixed); one intrinsics group per camera
        id; with timestamps, one rolling-shutter readout per camera"""
        c = self.cfg
        box, wh, frm = item['box'], item['wh'], item['frm']
        S = box.shape[0]
        f = 0.5 * (ffo['K'][:, 0, 0] + ffo['K'][:, 1, 1])
        Ksq = frame.bookkeeping_K(f, box, wh, frm['sxy']) if ffo.get('Kinit') is None else ffo['Kinit'].clone()
        gcfg = dict(cameras.groups(cam, camera), prior_d=c.prior_depth, prior_f=float('inf'),
                    max_trials=c.max_trials)
        if K_gt is not None:     # calibrated: one group per image, f held by a tight prior, pp fixed
            Ksq = K_gt.clone()
            gcfg = dict(gcfg, fg=torch.arange(S, device=dev), pg=None, prior_f=1e-6)
        gcfg['T_ff'] = ffo['T']                 # gauge reference: the FF cameras
        gcfg['rcs_keep'] = {}                   # the solver's ordering, reused by round 1 (same edges, or a pattern inside
                                                # round 0's filled one)
        bw = box[:, 2].double()
        gcfg['f_lo'] = 0.5 * bw / math.tan(math.radians(c.fov_max_deg / 2))
        gcfg['f_hi'] = 0.5 * bw / math.tan(math.radians(c.fov_min_deg / 2))
        rs = None
        if timestamps is not None:      # video: rolling-shutter readout per physical camera
            ts = torch.as_tensor(np.asarray(timestamps, np.float64), device=dev)
            per = float(frame_period) if frame_period is not None else float(ts.diff().median())
            _, grp = np.unique(np.asarray(cam), return_inverse=True)
            grp = torch.as_tensor(grp, dtype=torch.long, device=dev)
            rs = dict(ts=ts, sigma=per, box=box.double(), grp=grp,
                      rho=torch.zeros(int(grp.max()) + 1, dtype=torch.float64, device=dev))
            gcfg['rs'] = rs
            info['rs_sigma_ms'] = round(1e3 * per, 3)
        return gcfg, Ksq, rs

    def _project(self, q, T, K, dl, box, rs, k, proj_pts):
        """the initial projection of every observation (Eq. 1): its query, at its current depth, projected into the
        partner with the current cameras -> y0 (M,2) in the partner's normalized box coordinates, and idx, the
        observations that land in front of the partner and inside its content box (the others are not measured)"""
        qa, va, vb = q.qa, q.va, q.vb
        y0 = torch.empty(len(qa), 2, dtype=torch.float64, device=dev)
        okA = torch.empty(len(qa), dtype=torch.bool, device=dev)
        rsA = rs is not None and k >= 1
        uvq = q.uv
        if rsA:     # rolling shutter: projection of the GS-equivalent query, moved by the partner row's readout shift
            uvq = rolling_shutter.to_gs(rs, rs['rho'], T, K, q.qv, q.uv, q.dq * torch.exp(dl))
        for a_ in range(0, len(qa), CHUNK_ADDR):
            j_ = slice(a_, a_ + CHUNK_ADDR)
            y0[j_], z = geometry.address_field(uvq[qa[j_]], q.dq[qa[j_]] * torch.exp(dl[qa[j_]]), va[j_], vb[j_], K, T,
                                               box, proj_pts)
            if rsA:
                pb = rolling_shutter.address_shift(rs, rs['rho'], T, K, vb[j_], geometry.n2px(y0[j_], box[vb[j_]]), z)
                y0[j_] = torch.where(torch.isfinite(pb).all(1, keepdim=True), geometry.px2n(pb, box[vb[j_]]), y0[j_])
            okA[j_] = (z > 1e-6) & torch.isfinite(y0[j_]).all(1) & (y0[j_].abs() < 1).all(1)
        return y0, torch.nonzero(okA)[:, 0]

    def _weights(self, q, o, idx, box, valid):
        """confidence weights w = 1 / sigma^2 from the measured sigma (Eq. 4) -> the BA's observation list, the measured
        pixels m and the weights.  A measurement that leaves the partner's content, falls outside the valid area or
        whose information is not positive definite is dropped"""
        ymeas = o['y'].double()
        keep = (ymeas.abs() < 1).all(1) & o['ok']
        if valid is not None:
            keep &= fisheye.in_valid(q.uv[q.qa[idx]], valid) & fisheye.in_valid(geometry.n2px(ymeas, box[q.vb[idx]]), valid)
        sel = idx[keep]
        m = geometry.n2px(ymeas[keep], box[q.vb[sel]])
        cw = (1 / torch.exp(2 * o['logsig']).double())[keep]
        obs = dict(uv=q.uv, dq=q.dq, qv=q.qv, pa=q.qa[sel], pj=q.vb[sel], pi=q.va[sel])
        return obs, m, cw

    # ------------------------------------------------------------------------------------------ entry point
    def refine(self, images, init=None, *, ff_backend=DEFAULT_FF, camera=None, single_camera=False, cam=None,
               K_gt=None, timestamps=None, frame_period=None):
        """see zipp3d.refine"""
        log = runtime.log
        if camera not in (None, 'pinhole', 'opencv'):
            raise ValueError(f"camera {camera!r}: 'pinhole' or 'opencv'")
        model = None
        if isinstance(init, (str, os.PathLike)):
            if os.path.isdir(init):
                if cam is not None or K_gt is not None or timestamps is not None:
                    raise ValueError('a COLMAP model comes with its own cameras: no cam, K_gt or timestamps')
                model = colmap.open_model(init, images, camera)
                names, paths, camera = model.names, model.paths, model.camera
                cam = None if single_camera else model.cam
            elif os.path.isfile(init):
                init = read_init(init)
            else:
                raise FileNotFoundError(f'init: no COLMAP model folder or .npz file {str(init)!r} (a feed-forward model '
                                        'is chosen with ff_backend)')
        if model is None:
            names, paths = list_images(images)
            if init is not None and 'names' in init:
                init = in_order(init, names)
        if single_camera and cam is not None:
            raise ValueError('give single_camera or cam, not both')
        if len(paths) < 2:
            found = f'registered in {init}' if model else 'found (.jpg, .jpeg or .png, not in subfolders)'
            raise ValueError(f'{images if isinstance(images, (str, os.PathLike)) else "images"}: {len(paths)} images '
                             f'{found}, at least 2 are needed')
        one_camera = single_camera or cam is not None and len(set(cam)) == 1
        if timestamps is not None and not (one_camera and (np.diff(timestamps) > 0).all()):
            raise ValueError('timestamps: the frames of one camera (single_camera=True) in time order')
        if frame_period is not None and timestamps is None:
            raise ValueError('frame_period needs the timestamps of the frames')
        if K_gt is not None and (camera or 'pinhole') != 'pinhole':
            raise ValueError("calibrated inputs (K_gt) need camera='pinhole'")
        for name, x in (('cam', cam), ('K_gt', K_gt), ('timestamps', timestamps)):
            if x is not None and len(x) != len(paths):
                raise ValueError(f'{name}: {len(x)} entries for {len(paths)} images')
        camera = camera or 'pinhole'
        if init is None:
            self.use_ff(ff_backend)
        log.info('loading %d images', len(paths))
        item = self.load(paths, prefetch=init is None)
        if cam is None:
            cam = [0] * len(paths) if single_camera else range(len(paths))
        cam = [int(c) for c in cam]
        # one K per camera and image size: portrait and landscape images do not share a K
        group = np.unique(np.column_stack([cam, item['wh'].cpu()]), axis=0, return_inverse=True)[1].reshape(-1)
        if camera == 'opencv' and len(set(group)) == len(paths):
            log.warning("camera='opencv' with one camera per image: a lens is hard to calibrate from one image; use "
                        'single_camera (--single-camera) if one camera took them')
        source = ff_backend if init is None else 'COLMAP' if model else 'prediction'
        log.info('initial reconstruction: %s', source)
        if init is None:
            ffo = self.feedforward(item)
        elif model:
            ffo = colmap.init(model, item['frm'], item['wh'])
        else:
            ffo = self.from_init(item, init)
        log.info('preparing: compiles the GPU kernels on first use (a few minutes; cached on disk afterwards)')
        self.prepare(item)
        log.info('refining: alignment and bundle adjustment, two rounds')
        o = self.run(item, ffo, camera, group,
                     K_gt=None if K_gt is None else frame.k_to_frame(cont_K(K_gt), item['frm']),
                     valid=fisheye.valid_area(paths, item['frm']) if camera == 'fisheye' else None,
                     timestamps=timestamps, frame_period=frame_period)
        r = self.result(item, ffo, o)
        r['info']['init'] = source
        return dict(names=names, paths=paths, cam=cam, **r)

    def result(self, item, ffo, o):
        """run()'s output -> the arrays of refine(), in original image pixels and the OpenCV convention"""
        K, dist = to_original_K(o['K'], item['frm'])
        K0, dist0 = to_original_K(o['K0'], item['frm'])
        sxy, bx = item['frm']['sxy'], item['box']

        def orig(uv):
            return ((uv - bx[o['qv'], :2] + 0.5) / sxy[o['qv']] - 0.5).cpu().numpy()
        info = dict(o['info'])
        info['reproj_px'] = dict(initial=info['r0_ba']['reproj_px'][0], refined=info['r1_ba']['reproj_px'][1])
        gs = {} if o['uv_gs'] is None else dict(query_gs_px=orig(o['uv_gs']))
        return dict(w2c=o['T'].cpu().numpy(), K=K, dist=dist, query_view=o['qv'].cpu().numpy(),
                    query_px=orig(o['uv']), query_depth=o['depth'].cpu().numpy(),
                    query_matches=o['matches'].cpu().numpy(),
                    ff_w2c=geometry.proj_so3(ffo['T']).cpu().numpy(), ff_K=K0, ff_dist=dist0,
                    ff_query_depth=o['depth0'].cpu().numpy(), info=info, **gs)


_LAST = {}          # refine(): the ZIPP of the last call and its settings


def refine(images, init=None, *, ff_backend=DEFAULT_FF, camera=None, single_camera=False, cam=None, K_gt=None,
           timestamps=None, frame_period=None, ckpt=None, ff_ckpt=None, **settings):
    """Predict a reconstruction of the images with a feed-forward model, or start from an existing one, and refine it.

    Args:
        images: a folder of .jpg / .jpeg / .png images (sorted by name) or a list of image files.
        init: an existing reconstruction to start from; None runs the feed-forward model ff_backend.
            A COLMAP sparse model folder: `images` is then the folder COLMAP was run on; its registered images are
                refined, starting from its cameras and lens model.
            The prediction of any model: dict(w2c (N,4,4) world-to-camera, OpenCV convention; K (N,3,3) in original
                image pixels, the focal length is used; depth: N z-depth maps over the whole images at any
                resolution, finite and > 0 at every pixel; optionally names (N,) to match the images), or an .npz file
                with these arrays.
        ff_backend: the feed-forward model to run: 'vggt-omega' or one of docs/backbones.md.
        camera: lens model, 'pinhole' (undistorted images, the default) or 'opencv' (k1 k2 p1 p2).  A COLMAP model
            keeps its own; 'pinhole' drops its distortion.
        single_camera: all images come from one camera; images of the same size share their intrinsics (default: one
            camera per image).
        cam: a camera id (integer) per image instead, for images from several cameras.
        K_gt: (N,3,3) known intrinsics in original pixels (OpenCV convention), held fixed.
        timestamps, frame_period: video frames of a rolling-shutter camera, whose readout time is then fitted: the time of
            each image and the duration of one video frame (default: the median step of the timestamps), in seconds.
        ckpt: the ZIPP checkpoint, a local file or a Hugging Face repository such as 'tianhanxu/zipp-commercial' (default:
            env ZIPP_CKPT, else 'tianhanxu/zipp').
        ff_ckpt: a local checkpoint of the feed-forward model (default: the file in env ZIPP_FF_CKPT, else the Hugging
            Face hub).
        settings: any field of zipp3d.Config, e.g. hr=True (the finest levels at 2x resolution, for a long side of at
            least 1024 (square) to 1376 px (16:9): more precise, slower) or gpu_mem_gb=16.
    Returns:
        dict with, in original image pixels and the OpenCV convention:
            names, paths: the images, in the order of all arrays.  cam: the camera id of each image.
            w2c: (N,4,4) refined world-to-camera poses.
            K: (N,3,3) refined intrinsics.  dist: (N,4) distortion k1 k2 p1 p2 (k1..k4 for a fisheye COLMAP model;
                zeros for 'pinhole').
            query_view, query_px, query_depth: the refined sparse points as (view, pixel, z-depth; the range along the
                ray for fisheye); export.points() turns them into 3D points (not for fisheye).
            query_matches: the matches of each query in the last bundle adjustment.  A query without matches keeps its
                initial depth, and export.points() leaves it out.
            query_gs_px: with timestamps only, query_px corrected for the readout; export.points() uses it.
            ff_w2c, ff_K, ff_dist, ff_query_depth: the same before refinement (the initial reconstruction).
            info: the median reprojection error of the matches before and after refinement ('reproj_px'; in
                pixels of the image scaled to a long side of 518, weighted by the confidence of the matches), counts,
                per-stage times ('tim', in s; the first call in a process also compiles) and peak GPU memory ('mem').

    The models stay loaded for the next call with the same settings."""
    config = Config(**settings)
    key = (config, ckpt, ff_ckpt)
    if _LAST.get('key') != key:
        _LAST.clear()
        _LAST.update(key=key, zipp=ZIPP(ckpt, config=config, ff_ckpt=ff_ckpt))
    return _LAST['zipp'].refine(images, init, ff_backend=ff_backend, camera=camera, single_camera=single_camera, cam=cam,
                                K_gt=K_gt, timestamps=timestamps, frame_period=frame_period)


def list_images(images):
    """a folder, or a list of files -> names (relative to the folder, or file names), paths"""
    if isinstance(images, (str, os.PathLike)):
        if not os.path.isdir(images):
            raise FileNotFoundError(f'{images}: no such image folder')
        files = [f for f in os.listdir(images) if not (os.path.isdir(f'{images}/{f}') or f.startswith('.'))]
        names = sorted(f for f in files if f.lower().endswith(EXT))
        other = sorted(set(files) - set(names))
        if other:
            runtime.log.warning('%d files that are not .jpg, .jpeg or .png are left out, e.g. %s', len(other), other[0])
        return names, [os.path.join(images, f) for f in names]
    paths = [str(p) for p in images]
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) < len(names):          # images of several folders: names relative to their common folder
        root = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in paths])
        names = [os.path.relpath(p, root) for p in paths]
    return names, paths


def cont_K(K):
    """OpenCV (index) convention K -> continuous convention (pixel centers at +0.5), as frame.k_to_frame expects"""
    K = np.array(K, np.float64).copy()
    K[:, 0, 2] += 0.5
    K[:, 1, 2] += 0.5
    return K


def to_original_K(Kf, frm):
    """frame K (lens coefficients inside) -> K (S,3,3) of the original images (OpenCV convention), dist (S,4)"""
    Kf = Kf.double().cpu()
    sxy, box = frm['sxy'].double().cpu(), frm['box'].double().cpu()
    k1, k2, p1, p2 = cameras.kdist(Kf)
    K = torch.zeros_like(Kf)
    K[:, 0, 0] = Kf[:, 0, 0] / sxy[:, 0]
    K[:, 1, 1] = Kf[:, 1, 1] / sxy[:, 1]
    K[:, 0, 2] = (Kf[:, 0, 2] + 0.5 - box[:, 0]) / sxy[:, 0] - 0.5
    K[:, 1, 2] = (Kf[:, 1, 2] + 0.5 - box[:, 1]) / sxy[:, 1] - 0.5
    K[:, 2, 2] = 1
    return K.numpy(), torch.stack([k1, k2, p1, p2], 1).numpy()


def read_init(fn):
    """an init .npz (w2c, K, depth; optionally names) -> dict"""
    try:
        return dict(np.load(fn))
    except (ValueError, EOFError, TypeError, BadZipFile):
        raise ValueError(f'{fn}: not an .npz file of plain arrays (the depth maps need one resolution)') from None


def in_order(init, names):
    """an init with its own image 'names' -> w2c, K and depth in the order of the images `names`"""
    keys = [k for k in ('w2c', 'K', 'depth') if k in init]
    if any(len(init[k]) != len(init['names']) for k in keys):
        raise ValueError('init: names, w2c, K and depth must have the same length')
    pos = {str(n): i for i, n in enumerate(init['names'])}
    if not set(names) <= set(pos):          # stored with their folders
        base = [os.path.basename(n) for n in pos]
        twice = [n for n in names if base.count(n) > 1]
        if twice:
            raise ValueError(f'init: several entries for {twice[0]}; name the images as in the input')
        pos = dict(zip(base, pos.values()))
    miss = [n for n in names if n not in pos]
    if miss:
        raise ValueError(f'init: no entry for {len(miss)} images, e.g. {miss[:3]}')
    return {k: [init[k][pos[n]] for n in names] for k in keys}
