# Third-party components

- The code of this repository is MIT-licensed (`LICENSE`) and contains no code of third parties. The feed-forward models, including their image loading, are called through their own packages, which are installed separately under the licenses of the tables below.
- The submodules in `third_party/` point to the upstream repositories at the commits used in the paper and keep their own licenses.
- The checkpoint `zipp.pt` is licensed CC BY-NC 4.0. It was trained on the datasets listed for it below and on predictions of VGGT-Ω; their terms also restrict it to noncommercial use.
- The checkpoint `zipp_commercial.pt` (Hugging Face `tianhanxu/zipp-commercial`) is MIT-licensed. It was trained on the datasets listed for it below and on predictions of VGGT-1B-Commercial.

| component | how ZIPP uses it | license / terms |
|---|---|---|
| VGGT-Ω code (`vggt_omega`, github.com/facebookresearch/vggt-omega, submodule `third_party/vggt-omega` @ 48b23c8) | dependency, imported unmodified (`zipp3d/ff.py`); not included here | FAIR Noncommercial Research License v1: noncommercial research use only |
| VGGT-Ω checkpoints `vggt_omega_1b_512.pt` (default) and `vggt_omega_1b_416_reproduce.pt` (Hugging Face `facebook/VGGT-Omega`, gated) | the initial reconstruction at test time; the default is also the initial geometry of every training clip of `zipp.pt` | FAIR Noncommercial Research License v1, which covers the materials and their outputs |
| VGGT-1B-Commercial (Hugging Face `facebook/VGGT-1B-Commercial`, gated) | the initial reconstruction for `zipp_commercial.pt` at test time, and the initial geometry of its training clips; not included here | VGGT License v1 (Meta) |
| VGG19-BN ImageNet weights (torchvision) | initialization of the CNN trunk for training both checkpoints (`features.Decoder.load_imagenet`) | torchvision code BSD-3-Clause; weights trained on ImageNet (ImageNet terms of access: noncommercial research and education) |
| PyTorch, torchvision, Triton, NumPy, SciPy, Pillow, simplejpeg, OpenCV, huggingface_hub, einops, safetensors; viser (viewer), h5py and Open3D (training data) | dependencies | BSD-style / MIT / Apache-2.0 / HPND |

## Optional feed-forward backbones

Installed on request from the submodules; no weights are redistributed (see each project for their terms).

| backbone | code license |
|---|---|
| [VGGT](https://github.com/facebookresearch/vggt) | VGGT License v1 (Meta) |
| [Pi3](https://github.com/yyfz/Pi3) | BSD 3-Clause, Copyright (c) 2025, the authors |
| [MapAnything](https://github.com/facebookresearch/map-anything), [UniCeption](https://github.com/castacks/UniCeption) | Apache 2.0, BSD 3-Clause |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Apache 2.0 |
| [DVLT](https://github.com/nv-tlabs/dvlt) | see its `LICENSE`: Apache 2.0, parts derived from VGGT under the VGGT License |
| [ZipMap](https://github.com/Haian-Jin/ZipMap) | VGGT License v1 (Meta) |

## Training data of `zipp.pt`

| dataset | terms |
|---|---|
| MegaDepth | research release; images from Flickr under their owners' licenses |
| CO3D v2 | CC BY-NC 4.0 (noncommercial) |
| ScanNet++ (official training scenes) | ScanNet++ Terms of Use: noncommercial research and education |

## Training data of `zipp_commercial.pt`

| dataset | terms |
|---|---|
| BlendedMVS | CC BY 4.0 |
| Hypersim | CC BY-SA 3.0 |
| TartanAir V2 | CC BY 4.0 |

## Evaluation data

ETH3D, Texture-Poor SfM, Eyeful Tower, Tanks and Temples, TUM RGB-D and ETH3D-SLAM are read from the user's own copies and are not redistributed. `assets/teaser.webp` shows a reconstruction of the Courthouse scene of [Tanks and Temples](https://www.tanksandtemples.org/) (CC BY 4.0).
