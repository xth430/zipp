"""The other feed-forward models of the paper (Table 5(a)), behind the interface of ff.py.

Each backend uses its model's official preprocessing, checkpoint and inference call, and maps the output to the ZIPP
frame as the VGGT-Omega backend does: poses, intrinsics and a depth for every frame pixel.  The packages are the pinned
submodules in third_party/ (docs/backbones.md).

The network canvas of image i is described by one row [cx0, cy0, cw, ch, tw, th, pl, pt]: the original-pixel
rectangle [cx0, cx0 + cw) x [cy0, cy0 + ch) (float; resize-then-crop is expressed as a crop in original px) resized to
tw x th and placed at (pl, pt) on the common H2 x W2 canvas.  Pixel-center convention:
u_net = (u_orig - cx0 + 0.5) tw / cw - 0.5 + pl.
Descriptor for the chunk partition (only when N > ff_chunk): the backbone's own per-image encoder tokens (L2-normalized
token mean), as for VGGT-Omega."""
import os

import numpy as np
import torch

from . import features, frame
from . import ff as FF
from .ff import Base, chw

dev = 'cuda'


# pinned checkpoints: Hugging Face repository -> commit
REVISION = {'facebook/VGGT-1B': '860abec7937da0a4c03c41d3c269c366e82abdf9',
            'facebook/VGGT-1B-Commercial': 'ebb29a532abe92960eeb6903a5530f16990ef4ab',
            'yyfz233/Pi3': 'ae722e7039287d0c8fde9f11f197f804f44b510c',
            'facebook/map-anything': 'a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa',
            'depth-anything/DA3-GIANT-1.1': '72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19',
            'depth-anything/DA3-LARGE-1.1': '0e109ae307c5982f319a67cf6f9f99ccdc0ec97c',
            'nvidia/dvlt': 'c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846',
            'coast01/ZipMap': '71e449db70654da110dabdc8defb1bcc5737bf89'}


def download(repo, file=None):
    """one file of a Hugging Face repository, or the folder of the whole repository (downloaded on first use)"""
    from huggingface_hub import hf_hub_download, snapshot_download
    if file:
        return hf_hub_download(repo, file, revision=REVISION[repo])
    return snapshot_download(repo, revision=REVISION[repo])


# ------------------------------------------------------------------------------------------------ VGGT-1B
class VGGT1B(Base):
    """as in its README: load_and_preprocess_images (mode 'crop'), bf16 autocast over the whole forward"""
    fill = 1.0          # load_and_preprocess_images pads mixed shapes with 1.0
    repo = 'facebook/VGGT-1B'
    package = 'vggt'

    def model(self):
        if self.m is None:
            from safetensors.torch import load_file
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            m = VGGT(enable_point=False, enable_track=False)      # heads ZIPP does not read are not built
            sd = load_file(self.ckpt or download(self.repo, 'model.safetensors'))
            sd = {k: v for k, v in sd.items() if not k.startswith(('point_head.', 'track_head.'))}
            m.load_state_dict(sd, strict=True)
            self.m, self.dec = m.to(dev).eval(), pose_encoding_to_extri_intri
        return self.m

    @staticmethod
    def loader():
        from vggt.utils.load_fn import load_and_preprocess_images
        return load_and_preprocess_images

    def prep_one(self, p):
        from PIL import Image
        with Image.open(p) as im:
            w, h = im.size
        x = self.loader()([p], mode='crop')[0]              # width 518, height: a multiple of 14, center crop to <= 518
        th = x.shape[1]
        nh = max(th, round(h * (518 / w) / 14) * 14)        # the height before the crop
        return dict(row=[0., (nh - th) // 2 * h / nh, float(w), th * h / nh, 518., float(th)], x=x)

    def net(self, x):
        m = self.model()
        with torch.autocast('cuda', dtype=torch.bfloat16):   # README: model(images) under bf16 autocast (heads fp32 inside)
            pr = m(x[None])
        ext, intr = self.dec(pr['pose_enc'].float(), x.shape[-2:])
        return ext[0], intr[0], pr['depth'][0, ..., 0]


class VGGT1BCommercial(VGGT1B):
    """the same network with the weights that Meta licenses for commercial use (gated)"""
    repo = 'facebook/VGGT-1B-Commercial'


# ------------------------------------------------------------------------------------------------ pi3
class Pi3(Base):
    """as in its example.py.  Pi3 predicts no intrinsics: fx, fy per view are the least-squares fit of its local points
    (x/z, y/z) to the pixels, with the principal point at the canvas center, where sigmoid(conf) > 0.1 (its own mask)"""
    repo = 'yyfz233/Pi3'
    package = 'pi3'
    LIMIT = 255000
    desc_w = 616

    def model(self):
        if self.m is None:
            from safetensors.torch import load_file
            from pi3.models.pi3 import Pi3 as Net
            m = Net()
            m.load_state_dict(load_file(self.ckpt or download(self.repo, 'model.safetensors')), strict=True)
            self.m = m.to(dev).eval()
        return self.m

    def prepare(self, paths):
        """one size for the whole set, which pi3.utils.basic.load_images_as_tensor picks from the FIRST image; every image
        resized to it with LANCZOS (aspect not kept per image)"""
        import tempfile
        from PIL import Image
        from pi3.utils.basic import load_images_as_tensor
        with tempfile.TemporaryDirectory() as d:            # the official function reads a folder
            os.symlink(os.path.abspath(paths[0]), f'{d}/0.png')
            TH, TW = load_images_as_tensor(d, PIXEL_LIMIT=self.LIMIT, verbose=False).shape[-2:]

        def one(p):
            with Image.open(p) as im:
                w, h = im.size
                im = im.convert('RGB').resize((TW, TH), Image.Resampling.LANCZOS)
            return dict(row=[0., 0., float(w), float(h), float(TW), float(TH)], x=chw(im))
        return list(frame._POOL.map(one, paths))

    def net(self, x):
        m = self.model()
        with torch.autocast('cuda', dtype=torch.bfloat16):    # example.py
            r = m(x[None])
        lp = r['local_points'][0].double()                     # (S, H, W, 3), camera frame
        c2w = r['camera_poses'][0].double()
        conf = torch.sigmoid(r['conf'][0, ..., 0].float())
        S, H, W, _ = lp.shape
        cx, cy = (W - 1) / 2, (H - 1) / 2
        ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64),
                                torch.arange(W, device=dev, dtype=torch.float64), indexing='ij')
        K = torch.zeros(S, 3, 3, dtype=torch.float64, device=dev)
        for v in range(S):
            z = lp[v, ..., 2]
            ok = (z > 1e-6) & (conf[v] > 0.1)
            if ok.sum() < 100:
                ok = z > 1e-6
            a, b = lp[v, ..., 0][ok] / z[ok], lp[v, ..., 1][ok] / z[ok]
            fx = ((xs[ok] - cx) * a).sum() / (a * a).sum()
            fy = ((ys[ok] - cy) * b).sum() / (b * b).sum()
            K[v, 0, 0], K[v, 1, 1], K[v, 0, 2], K[v, 1, 2], K[v, 2, 2] = fx, fy, cx, cy, 1.
        return torch.linalg.inv(c2w)[:, :3], K, lp[..., 2].float()

    def enc_tokens(self, m, x):
        return m.encoder((x - m.image_mean) / m.image_std, is_training=True)['x_norm_patchtokens']


# ------------------------------------------------------------------------------------------------ MapAnything
class MapAnything(Base):
    """load_images and infer() with their defaults, except the output masks: ZIPP needs a depth at every pixel"""
    repo = 'facebook/map-anything'
    package = 'mapanything'

    def model(self):
        if self.m is None:
            from mapanything.models import MapAnything as Net
            self.m = Net.from_pretrained(self.ckpt or download(self.repo)).to(dev).eval()
        return self.m

    def prepare(self, paths):
        """= mapanything.utils.image.load_images(resize_mode='fixed_mapping', resolution_set=518): target from the MEAN
        aspect ratio of the set; crop_resize_if_necessary (isotropic LANCZOS rescale to cover, center crop).  Only its
        EXIF rotation is left out: ZIPP reads images as stored"""
        import PIL.Image
        from mapanything.utils.cropping import crop_resize_if_necessary
        from mapanything.utils.image import find_closest_aspect_ratio
        wh = [PIL.Image.open(p).size for p in paths]      # header sizes (the frame uses them too)
        tw, th = find_closest_aspect_ratio(sum(w / h for w, h in wh) / len(wh), 518)

        def one(p):
            im = PIL.Image.open(p).convert('RGB')
            W, H = im.size
            s = max(np.array((tw, th)) / np.array(im.size)) + 1e-8
            Wr, Hr = np.floor(np.array(im.size) * s).astype(int)
            out = crop_resize_if_necessary(im, resolution=(tw, th))[0]
            assert out.size == (tw, th), out.size
            l, t = (Wr - tw) // 2, (Hr - th) // 2
            return dict(row=[l * W / Wr, t * H / Hr, tw * W / Wr, th * H / Hr, float(tw), float(th)], x=chw(out))
        return list(frame._POOL.map(one, paths))

    def net(self, x):
        m = self.model()
        torch.backends.cuda.matmul.allow_tf32 = True       # as its package sets it; ZIPP.feedforward() turns it off again
        xn = features.imnorm(x)
        S, _, H, W = x.shape
        views = [dict(img=xn[v:v + 1], true_shape=np.int32([[H, W]]), idx=v, instance=str(v), data_norm_type=['dinov2'])
                 for v in range(S)]
        pr = m.infer(views, apply_mask=False, mask_edges=False)        # other arguments: the official defaults
        c2w = torch.stack([p['camera_poses'][0] for p in pr]).double()
        K = torch.stack([p['intrinsics'][0] for p in pr]).double()
        d = torch.stack([p['depth_z'][0, ..., 0] for p in pr]).float()
        return torch.linalg.inv(c2w)[:, :3], K, d

    def enc_tokens(self, m, x):
        from uniception.models.encoders import ViTEncoderInput
        f = m.encoder(ViTEncoderInput(image=features.imnorm(x), data_norm_type='dinov2')).features    # (S, C, h, w)
        return f.flatten(2).transpose(1, 2)


# ------------------------------------------------------------------------------------------------ Depth Anything 3
class DA3(Base):
    """InputProcessor (504, 'upper_bound_resize') and the forward with the defaults of its API ('saddle_balanced')"""
    repo = 'depth-anything/DA3-GIANT-1.1'
    package = 'depth_anything_3'
    desc_w = 504

    def model(self):
        if self.m is None:
            import json
            from depth_anything_3.cfg import create_object
            from safetensors.torch import load_file
            d = self.ckpt or download(self.repo)
            cfg = json.load(open(f'{d}/config.json'))['config']
            cfg.pop('gs_head', None)          # 3D-Gaussian branch: unused (infer_gs=False) and needs extra packages
            cfg.pop('gs_adapter', None)
            m = create_object(cfg)
            sd = {k[len('model.'):]: v for k, v in load_file(f'{d}/model.safetensors').items()
                  if not k.startswith('model.gs_')}
            miss, unexp = m.load_state_dict(sd, strict=False)    # the official loader is strict=False as well
            miss = [k for k in miss if not (k.startswith('head.scratch.output_conv2_aux.') and k.split('.')[4] == '2')]
            assert not miss and not unexp, (miss[:5], unexp[:5])
            self.m = m.to(dev).eval()
        return self.m

    def prepare(self, paths):
        """= depth_anything_3 InputProcessor(process_res=504, 'upper_bound_resize'): per image longest side 504
        (cv2 INTER_AREA), each side to the nearest multiple of 14 (small resize), then every image center-cropped to
        the smallest shape of the set (_unify_batch_shapes)"""
        from depth_anything_3.utils.io.input_processor import InputProcessor
        ip = InputProcessor()

        def one(p):
            im = ip._load_image(p)
            W, H = im.size
            im = ip._resize_image(im, 504, 'upper_bound_resize')
            im = ip._make_divisible_by_resize(im, ip.PATCH_SIZE)
            return (W, H), np.array(im)
        res = list(frame._POOL.map(one, paths))
        mh = min(a.shape[0] for _, a in res)
        mw = min(a.shape[1] for _, a in res)
        out = []
        for (W, H), a in res:
            h2, w2 = a.shape[:2]
            t, l = max(0, (h2 - mh) // 2), max(0, (w2 - mw) // 2)
            out.append(dict(row=[l * W / w2, t * H / h2, mw * W / w2, mh * H / h2, float(mw), float(mh)],
                            x=chw(a[t:t + mh, l:l + mw])))
        return out

    def net(self, x):
        m = self.model()
        with torch.autocast('cuda', dtype=torch.bfloat16):      # = DepthAnything3.forward (api.py)
            o = m(features.imnorm(x)[None], None, None, [], False, False, 'saddle_balanced')
        E = o['extrinsics'][0]
        K = o['intrinsics'][0]
        return E[:, :3].double(), K.double(), o['depth'][0].float()

    def enc_tokens(self, m, x):
        """the per-image blocks (before alternating attention starts) + final norm, patch tokens"""
        pt = m.backbone.pretrained
        xs = features.imnorm(x)[None]
        B, S, _, H, W = xs.shape
        t = pt.prepare_tokens_with_masks(xs)
        pos, _ = pt._prepare_rope(B, S, H, W, xs.device)
        for i, blk in enumerate(pt.blocks[:pt.alt_start]):
            lp = None if (i < pt.rope_start or pt.rope is None) else pos
            t = pt.process_attention(t, blk, 'local', pos=lp)
        t = pt.norm(t[0])
        return t[:, t.shape[1] - (H // 14) * (W // 14):]


class DA3Large(DA3):
    repo = 'depth-anything/DA3-LARGE-1.1'


# ------------------------------------------------------------------------------------------------ DVLT
class DVLT(Base):
    """as in the quick start of its README; the cameras come from its ray -> pose fit"""
    repo = 'nvidia/dvlt'
    package = 'dvlt'
    RES = desc_w = 504

    def model(self):
        if self.m is None:
            import json
            from accelerate import Accelerator
            from dvlt.model.dvlt.model import DVLT as Net
            d = self.ckpt or download(self.repo)
            self.acc = Accelerator(mixed_precision='bf16')     # README order: Accelerator first (its logging needs it)
            w = Net(**json.load(open(f'{d}/config.json')))     # the checkpoint's own config (load_patch_embed_weights False)
            w.load_pretrained(d, strict=True)
            w.setup_test(self.acc)
            self.w, self.m = w, w.model
        return self.m

    def prep_one(self, p):
        """the official preprocess_images on one image: longest side 504, center crop of each side to a multiple of 14"""
        from PIL import Image
        from dvlt.common.constants import DataField
        from dvlt.util.preprocess import preprocess_images
        with Image.open(p) as im:
            w, h = im.size
            x = preprocess_images([im], self.RES, 14, 'cpu')[DataField.IMAGES][0, 0]
        s = self.RES / max(h, w)
        nh, nw = round(h * s), round(w * s)                 # the size before the crop
        th, tw = x.shape[1:]
        return dict(row=[(nw - tw) // 2 * w / nw, (nh - th) // 2 * h / nh, tw * w / nw, th * h / nh, float(tw), float(th)],
                    x=x)

    def net(self, x):
        self.model()
        from dvlt.common.constants import DataField, PredictionField
        with self.acc.autocast():                               # README: accelerator.autocast() + model.predict
            pr = self.w.predict({DataField.IMAGES: x[None]}, self.acc)
        cams = pr[PredictionField.CAMERAS][0]
        S = x.shape[0]
        c2w = torch.eye(4, dtype=torch.float64, device=dev).repeat(S, 1, 1)
        c2w[:, :3, :] = cams.camera_to_worlds.double()
        K = cams.get_intrinsics_matrices().double()
        d = pr[PredictionField.DEPTHS][0].float()
        return torch.linalg.inv(c2w)[:, :3], K, d

    def enc_tokens(self, m, x):
        """DVLT's own per-image encoder (DINOv2-B patch embed, x_norm_patchtokens) = DVLT._encode_images"""
        return m._encode_images(x[None])


# ------------------------------------------------------------------------------------------------ ZipMap
class ZipMap(VGGT1B):
    """as run_model of its demo_gradio_zipmap.py; preprocessing as VGGT-1B"""
    repo = 'coast01/ZipMap'
    package = 'zipmap'
    CFG = {"img_size": 518, "patch_size": 14, "embed_dim": 1024, "enable_camera": True, "enable_depth": True,
           "enable_local_point": False,          # not built: ZIPP does not read it
           "ttt_config": {"ttt_mode": True, "params": {"bias": True, "head_dim": 1024, "inter_multi": 2, "base_lr": 0.01,
                                                       "muon_update_steps": 5, "use_gate_fn": True}},
           "other_config": {"use_gradient_checkpointing_local_point": False, "use_gradient_checkpointing_depth": False,
                            "affine_invariant": True}}          # otherwise = model_config of demo_gradio_zipmap.py

    def model(self):
        if self.m is None:
            from zipmap.models.ZipMap import ZipMap as Net
            from zipmap.utils.pose_enc import pose_encoding_to_extri_intri
            m = Net(**self.CFG)
            ck = torch.load(self.ckpt or download(self.repo, 'checkpoint_aff_inv.pt'), map_location='cpu',
                            weights_only=True)
            sd = ck['model'] if 'model' in ck else ck                # demo: checkpoint["model"], strict=False
            sd = {k: v for k, v in sd.items() if not k.startswith('local_point_head.')}
            inc = m.load_state_dict(sd, strict=False)
            assert not inc.missing_keys, inc.missing_keys[:10]
            self.m, self.dec = m.to(dev).eval(), pose_encoding_to_extri_intri
        return self.m

    @staticmethod
    def loader():
        from zipmap.utils.load_fn import load_and_preprocess_images
        return load_and_preprocess_images


FF.BACKENDS.update({'vggt-1b': VGGT1B, 'vggt-1b-commercial': VGGT1BCommercial, 'pi3': Pi3, 'mapanything': MapAnything,
                    'da3-giant': DA3, 'da3-large': DA3Large, 'dvlt': DVLT, 'zipmap': ZipMap})
