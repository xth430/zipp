<div align="center">

<h2>ZIPP: Fast and Pixel-Precise Refinement of 3D Reconstructions</h2>

[Tianhan Xu](https://xth430.github.io/)<sup>1</sup> &nbsp; [Tatsuya Harada](https://www.mi.t.u-tokyo.ac.jp/harada/)<sup>1,2</sup>
<br><sup>1</sup>The University of Tokyo &nbsp; <sup>2</sup>RIKEN

[![arXiv](https://img.shields.io/badge/arXiv-2612.33552-b31b1b)](https://arxiv.org/abs/2612.33552)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://xth430.github.io/zipp/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97-Model-ffd21e)](https://huggingface.co/tianhanxu/zipp)

<p>
<img src="assets/teaser.webp" width="100%" alt="Courthouse reconstructed by VGGT-Ω, then refined by ZIPP">
<br><sub>Dense points are shown for visualization; ZIPP outputs cameras and sparse points.</sub>
</p>

</div>

ZIPP refines a feed-forward 3D reconstruction to pixel precision, in less time than the prediction itself takes. It runs a small CNN once per image, aligns sampled points locally around their predicted projections, and refines cameras, intrinsics and 3D points with bundle adjustment. On ETH3D, it raises the pose AUC at 1° of VGGT-Ω from 23.3 to 87.1, and the same network refines eight feed-forward models and COLMAP without retraining.

It takes a folder of images, optionally with an existing reconstruction, and writes refined cameras and sparse points as a COLMAP model, which 3D Gaussian splatting code reads directly.

## Updates

- [Dec 30, 2026] We release [ZIPP-Commercial](https://huggingface.co/tianhanxu/zipp-commercial), a checkpoint for commercial use. See [License](#license).

## Installation

You need:

- Linux with `gcc`, and an NVIDIA GPU of the Ampere generation or newer (e.g. RTX 30, 40 or 50 series, A100)
- an NVIDIA driver of version 570 or newer (CUDA 12.8)
- [uv](https://docs.astral.sh/uv/), or `pip` (see below)
- access to the VGGT-Ω checkpoint (4.6 GB): request it at [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) with a Hugging Face account (not needed if you start from VGGT, see below, or from your own reconstruction)

```bash
git clone https://github.com/xth430/zipp && cd zipp
git submodule update --init third_party/vggt-omega
uv venv --python 3.11 --managed-python && source .venv/bin/activate
uv pip install --torch-backend=cu128 -e .
uv pip install --no-deps -e third_party/vggt-omega
```

Once access to VGGT-Ω is granted, run `hf auth login`, choose to paste a token, and give it a "Read" token from your [Hugging Face settings](https://huggingface.co/settings/tokens).

Run all commands below in the `zipp` folder.

<details>
<summary>With pip instead of uv</summary>

In a Python 3.11 or 3.12 environment with the Python headers (conda has them; for a system Python 3.11, install `python3.11-dev` and `python3.11-venv`):

```bash
git clone https://github.com/xth430/zipp && cd zipp
git submodule update --init third_party/vggt-omega
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e .
pip install --no-deps -e third_party/vggt-omega
```

In all later commands, use `pip` in place of `uv pip`.
</details>

<details>
<summary>No access to VGGT-Ω yet? Start from VGGT</summary>

VGGT needs no sign-up. Install it and add `--ff-backend vggt-1b` to the `zipp` commands below:

```bash
git submodule update --init third_party/vggt && uv pip install --no-deps -e third_party/vggt
```

For commercial use, see [ZIPP-Commercial](https://huggingface.co/tianhanxu/zipp-commercial).
</details>

## Quick start

Try it on an ETH3D scene of 11 images (121 MB). If you do not have `7z`, extract the file with `uvx py7zr x statue_dslr_undistorted.7z`:

```bash
wget https://www.eth3d.net/data/statue_dslr_undistorted.7z && 7z x statue_dslr_undistorted.7z
zipp statue/images/dslr_images_undistorted -o statue_zipp --single-camera
```

VGGT-Ω predicts the initial reconstruction and ZIPP refines it. The first run also downloads the checkpoints and compiles GPU kernels, which takes a few minutes. It ends with

```
11 images refined; median reprojection error 2.45 px -> 0.13 px (image long side scaled to 518 px)
written to statue_zipp: result.npz, sparse/0 (COLMAP), points.ply
compare before and after with: zipp-view statue_zipp
```

To see what changed, open the viewer:

```bash
uv pip install viser
zipp-view statue_zipp --gt statue/dslr_calibration_undistorted
```

Open the printed address in a browser; Ctrl+C stops the viewer. It shows the same points in two images, projected before and after refinement, and the cameras and points in 3D. `--gt` is optional and adds the dataset's ground-truth cameras.

### Your own images

```bash
zipp images/ -o out/ --single-camera          # one camera or phone, same lens and zoom
zipp images/ -o out/                          # different cameras, lenses or zoom settings
zipp images/ -o out/ --single-camera --hr     # more precise, slower; long side over 1,400 px
```

- `images/` holds `.jpg`, `.jpeg` or `.png` files, without subfolders. Convert HEIC photos first. ZIPP ignores the EXIF rotation that phones store; to turn such photos upright, run `mkdir images && mogrify -path images -auto-orient photos/*` (system package `imagemagick`).
- In a good result, the median reprojection error ends well below one pixel, as in the example. Images without matches keep their initial poses, and a warning lists how many there are.
- Phone and DSLR photos usually have little lens distortion, so the default pinhole camera fits them. If straight lines look curved, see "Video and lens distortion" below.
- The 87.1 on ETH3D quoted above is with `--hr`. Without it, ZIPP reaches 84.0.
- We recommend a GPU with 24 GB of memory. With less, add `--ff-chunk 32`, so that VGGT-Ω processes 32 images at a time instead of 100. The refinement adapts to the free memory by itself. To leave memory for other programs, set a limit with `--gpu-mem-gb`.

<details>
<summary>Video and lens distortion</summary>

```bash
mkdir frames && ffmpeg -i video.mp4 -vf fps=2 -q:v 2 frames/%05d.jpg      # 2 frames per second
zipp frames/ -o out_video/ --single-camera

# wide-angle or action camera
zipp frames/ -o out_video/ --single-camera --camera opencv

# with rolling-shutter readout, for a video of 30 frames per second
zipp frames/ -o out_video/ --single-camera --rolling-shutter --fps 30 --frame-step 15
```

For `--rolling-shutter`, `--fps` is the frame rate of the original video, and `--frame-step 15` means that every 15th of its frames was extracted (30 fps down to 2). An `opencv` camera keeps its distortion in the COLMAP model.
</details>

<details>
<summary>3D Gaussian splatting</summary>

Train 3D Gaussian splatting directly on the output, without running COLMAP. Link the images into the output folder first (for your own images, use their folder and your output folder):

```bash
ln -s $PWD/statue/images/dslr_images_undistorted statue_zipp/images
SCENE=$PWD/statue_zipp
```

Then clone one of these trainers, install it in its own environment as its README describes, and run it from its folder. The first two compile CUDA code and need a CUDA toolkit; PERF-GS does not.

```bash
# reference code: https://github.com/graphdeco-inria/gaussian-splatting
python train.py -s $SCENE

# gsplat, in examples/: https://github.com/nerfstudio-project/gsplat
mkdir $SCENE/images_4 && mogrify -path $SCENE/images_4 -resize 25% $SCENE/images/*
python simple_trainer.py default --data_dir $SCENE --data_factor 4 --disable_video

# PERF-GS: https://github.com/electronicarts/perf-gs
python -m trainer.frontend.app --scene $SCENE --downsample 4 --no-viewer --save-ply
```

The factor 4 suits photos of 4,000 px or more; for smaller images, choose one that leaves a width of about 1,000 to 1,600 px.

gsplat also reads the lens distortion of an `opencv` result. The other two need undistorted images, which COLMAP (system package `colmap`) writes. In the folder that holds `frames/` and `out_video/`, run:

```bash
colmap image_undistorter --image_path frames --input_path out_video/sparse/0 --output_path undistorted
mkdir undistorted/sparse/0 && mv undistorted/sparse/*.bin undistorted/sparse/0
SCENE=$PWD/undistorted
```
</details>

### Python

```python
import zipp3d

out = zipp3d.refine('statue/images/dslr_images_undistorted', single_camera=True)
print(out['w2c'].shape, out['K'][0])         # refined poses and intrinsics
zipp3d.export.save(out, 'statue_zipp')       # the same output folder as above
```

`out['w2c']` and `out['K']` are the refined world-to-camera poses and intrinsics, and `xyz, idx = zipp3d.export.points(out)` gives the sparse points and, for each, the index of its query pixel. [docs/formats.md](docs/formats.md) lists all outputs, and `help(zipp3d.refine)` all arguments, such as known intrinsics. To see the progress, call `logging.basicConfig(level=logging.INFO)` first.

## Choosing the initial reconstruction

By default, VGGT-Ω predicts the initial reconstruction. `ff_backend` runs another feed-forward model instead, and `init` starts from a reconstruction you already have:

| Start from | Command line | Python |
|---|---|---|
| VGGT-Ω | `zipp images/` | `zipp3d.refine('images/')` |
| another feed-forward model ([docs/backbones.md](docs/backbones.md)) | `zipp images/ --ff-backend pi3` | `zipp3d.refine('images/', ff_backend='pi3')` |
| a COLMAP model | `zipp images/ --init sparse/0` | `zipp3d.refine('images/', init='sparse/0')` |
| the output of any other model | `zipp images/ --init pred.npz` | `zipp3d.refine(paths, init=dict(...))` |

[docs/formats.md](docs/formats.md) describes what the COLMAP model or the output of another model must contain.

## Evaluation and training

[docs/evaluation.md](docs/evaluation.md) gives the benchmark commands and the timing protocol, and [docs/training.md](docs/training.md) the data preparation and the training, which takes 74 minutes on one GPU.

## Code

Start with `zipp3d/pipeline.py`, which runs the method step by step. Each step has its own file:

```
graph.py       selection of overlapping views, query pixels
features.py    the per-image CNN
pair_shift.py  coarse alignment (Eq. 2)
measure.py     fine alignment and confidence (Eqs. 1, 3, 4), one Triton kernel
ba.py          self-calibrating bundle adjustment (Eq. 5)
ff.py          the feed-forward model that predicts the initial reconstruction
```

`eval/` holds the benchmark runners and `train/` the training code.

## Citation

```bibtex
@article{xu2026zipp,
  title   = {{ZIPP}: Fast and Pixel-Precise Refinement of 3D Reconstructions},
  author  = {Xu, Tianhan and Harada, Tatsuya},
  journal = {arXiv preprint arXiv:2612.33552},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The checkpoint `zipp.pt` is released under CC BY-NC 4.0. VGGT-Ω, the default feed-forward model, is licensed for noncommercial research only. [THIRD_PARTY.md](THIRD_PARTY.md) lists all third-party models and data.

[ZIPP-Commercial](https://huggingface.co/tianhanxu/zipp-commercial) is an MIT-licensed checkpoint for commercial use. Pair it with a feed-forward model that also allows commercial use, such as [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial). See the ZIPP-Commercial page for commands and results.

## Acknowledgements

ZIPP builds on [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) for its initial reconstructions. The selection of views, the alignment of image chunks and the one-point-per-ray parameterization follow [DMap](https://arxiv.org/abs/2612.35478). We thank the authors of the feed-forward models and datasets used in this work for releasing them.
