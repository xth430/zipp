"""The per-image network of ZIPP (paper Secs. 3.1 and 3.4, App. B.1; used by training and at test time).
It sees one image at a time: the prediction only places and shapes the search, so the descriptors need no
cross-view or viewpoint-invariant component and are computed once per image, shared by every partner view.

VGG19-BN trunk conv1-conv4 (every conv trainable, BN statistics and affine frozen; ImageNet init), its s8 output 2x2
average-pooled as the input of an s16 stage, and an FPN decoder (Lin et al. 2017) over s16 -> s1: merged map
M_s = lateral 1x1 (VGG output at stride s) + bilinear up2(M_2s); per level a 3x3 conv, ReLU and a 1x1 projection to
C = 64 channels.  Every level is L2-normalized; s16 is the coarse (addressing) level.

Layout: s16 / s8 / s4 come from the FF canvas, s2 / s1 from the fine canvas (frame.py).  Stage tables (level, window
radius R) of the fine measurement: every fine level once with R = 3,
  round 0: s8 -> s4 -> s2 -> s1;   round 1 (re-alignment): s2 -> s1."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RAW = {1: 64, 2: 128, 4: 256, 8: 512, 16: 512}     # VGG channels per stride (s16 = pooled s8)
C = 64                                             # decoder width and descriptor dimension at every level
COARSE_S = 16                                      # stride of the coarse (addressing) level
STAGES = {0: [(8, 3), (4, 3), (2, 3), (1, 3)],     # round 0: (level, window radius in cells)
          1: [(2, 3), (1, 3)]}                     # round 1 (re-alignment from s2)
FINE = (8, 4, 2, 1)                                # fine levels, coarse to fine
STORE = torch.float16                              # storage dtype of feature / coarse maps, taps, heat maps
LI = {16: 0, 8: 1, 4: 2, 2: 3, 1: 4}               # index of a level in Net.ltau
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def imnorm(x):
    """ImageNet normalization of RGB in [0, 1] (B,3,H,W)"""
    return (x - IMNET_MEAN.to(x)) / IMNET_STD.to(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision.models as tvm
        self.vgg = nn.ModuleList(tvm.vgg19_bn(weights=None).features[:40])
        for m in self.vgg:
            for p_ in m.parameters():
                p_.requires_grad_(isinstance(m, nn.Conv2d))
        self.inp, self.blk, self.out = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        for s in (16,) + FINE:
            self.inp[str(s)] = nn.Conv2d(RAW[s], C, 1)
            self.blk[str(s)] = nn.Conv2d(C, C, 3, 1, 1)
            self.out[str(s)] = nn.Conv2d(C, C, 1)

    def load_imagenet(self):
        """torchvision ImageNet VGG19-BN weights (training init)"""
        import torchvision.models as tvm
        sd = tvm.vgg19_bn(weights=tvm.VGG19_BN_Weights.IMAGENET1K_V1).features[:40].state_dict()
        return self.vgg.load_state_dict(sd, strict=True)

    def raw(self, x):
        """VGG outputs before each max-pool: {1, 2, 4, 8: map}"""
        x = imnorm(x)
        out, sc = {}, 1
        for layer in self.vgg:
            if isinstance(layer, nn.MaxPool2d):
                out[sc] = x
                if sc == 8:
                    break
                sc *= 2
            x = layer(x)
        return out

    def forward(self, x, levels=(4, 2, 1)):
        """-> {s: (B,C,h,w) fp32 un-normalized} for s in levels; the FF-canvas pass (4 in levels) also returns s16, s8"""
        with torch.autocast('cuda', dtype=torch.float16):
            r = self.raw(x)
            r[16] = F.avg_pool2d(r[8], 2)
        out, h, need = {}, None, min(levels)
        if 4 in levels:
            levels = tuple(levels) + (16, 8)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for s in (16,) + FINE:
                z = self.inp[str(s)](r[s].float())
                if h is not None:
                    z = z + F.interpolate(h, size=z.shape[-2:], mode='bilinear', align_corners=False)
                hs = self.blk[str(s)](z)
                h = z
                if s in levels:
                    out[s] = self.out[str(s)](F.relu(hs)).float()
                if s == need:
                    break
        return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec = Decoder()
        self.ltau = nn.Parameter(torch.full((5,), math.log(0.05)))     # training soft-argmin temperature per level

    def train(self, mode=True):
        super().train(mode)
        self.dec.vgg.eval()
        return self


def load(path, device='cuda'):
    m = Net()
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if 'sd' not in ck:
        raise ValueError(f'{path}: not a ZIPP checkpoint')
    m.load_state_dict(ck['sd'])
    return m.to(device).eval()
