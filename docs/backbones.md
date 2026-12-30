# Other feed-forward models

ZIPP refines the output of any feed-forward model that predicts cameras and depth. VGGT-Ω is the default; the paper's other backbones (Table 5(a)) are pinned submodules in `third_party/`. Fetch only the ones you need and install them with `--no-deps` so that the pinned PyTorch stays. Run the commands from the repository root.

| `--ff-backend` | Install | Then `uv pip install` |
|---|---|---|
| `vggt-1b`, `vggt-1b-commercial` | `git submodule update --init third_party/vggt && uv pip install --no-deps -e third_party/vggt` | |
| `pi3` | `git submodule update --init third_party/pi3 && uv pip install --no-deps -e third_party/pi3` | `plyfile==1.1.3` |
| `mapanything` | `git submodule update --init third_party/map-anything third_party/uniception && uv pip install --no-deps -e third_party/map-anything -e third_party/uniception` | `jaxtyping==0.3.11 timm==1.0.31 hydra-core==1.3.2` |
| `da3-giant`, `da3-large` | `git submodule update --init third_party/depth-anything-3 && uv pip install --no-deps -e third_party/depth-anything-3` | `addict==2.4.0 imageio==2.38.2 omegaconf==2.3.0` |
| `dvlt` | `git submodule update --init third_party/dvlt && uv pip install --no-deps -e third_party/dvlt` | `"numpy<2" accelerate==1.8.1 rich==14.3.3 hydra-core==1.3.2 open3d==0.19.0` (open3d needs the system package `libgl1`) |
| `zipmap` | `git submodule update --init third_party/zipmap && uv pip install --no-deps -e third_party/zipmap` | |

`vggt-omega-416` is the checkpoint that VGGT-Ω's authors retrained for benchmarking (see [evaluation.md](evaluation.md)). It needs no further packages.

Each backbone downloads its checkpoint, at a pinned commit, from the Hugging Face hub on first use. `--ff-ckpt` gives a local copy instead: the `.pt` file for the VGGT-Ω models and `zipmap`, the `.safetensors` file for `vggt-1b`, `vggt-1b-commercial` and `pi3`, and the snapshot folder for the others. Leave `ZIPP_FF_CKPT` unset when switching backbones. MapAnything also loads the code of DINOv2 from GitHub through `torch.hub`. Most of these checkpoints allow only noncommercial use; see each project. `vggt-1b-commercial` allows commercial use under the VGGT License: request access at [facebook/VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) and run `hf auth login`.

ZIPP extracts its features at the same resolution for every model, the input layout of VGGT-Ω at 512 px.

## Adding a model

To refine a model's output once, pass its poses, intrinsics and depth as `init` (see [formats.md](formats.md)). To run the model inside ZIPP, subclass `ff.Base` and register it by name:

```python
import zipp3d
from zipp3d import ff

class MyFF(ff.Base):
    def model(self): ...            # load the network into self.m on first use and return it
    def prep_one(self, path): ...   # one image -> dict(x=(3, h, w) network input, row=[x0, y0, w0, h0, w, h])
    def net(self, x): ...           # (S, 3, H, W) -> w2c (S, 3, 4), K (S, 3, 3) in pixels of x, depth (S, H, W)
    # def descriptor(self, images): ...   # (S, C) features, only for more than 100 images

ff.BACKENDS['my-ff'] = MyFF
out = zipp3d.refine('images/', ff_backend='my-ff')
```

`row` is the rectangle of the original image that the input shows (corner and size), followed by the size of the input. ZIPP maps the output of `net` to its own image frame. `VGGT1B` in `zipp3d/backbones.py` is a short example. For a model that does not fit this scheme, implement the more general `ff.FFModel`.
