# Training

ZIPP trains on MegaDepth, CO3D v2 and ScanNet++ in 74 minutes on one RTX PRO 6000. Training takes about 40 GB of GPU memory. On a 48 GB GPU, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to avoid running out of memory through fragmentation. Download the datasets from their owners, under their terms (see [THIRD_PARTY.md](../THIRD_PARTY.md)), build one store per dataset, and train, all from the repository root:

```bash
uv pip install h5py open3d==0.19.0 "numpy<2"      # for the prepare scripts; open3d needs libgl1
python -m train.prepare_megadepth --raw RAW_MEGADEPTH --scene-info SCENE_INFO --out MD
python -m train.prepare_co3d      --raw RAW_CO3D --out CO3D
python -m train.prepare_scannetpp --raw RAW_SCANNETPP --out SPP
python -m train.train --out runs/zipp --megadepth MD --co3d CO3D --scannetpp SPP --spp-orig RAW_SCANNETPP
```

The defaults are the paper's recipe: 10,000 steps on one GPU, clips drawn 1 : 1 : 1 from the three stores, seed 0. The network trains through the test-time alignment operator (`train/ops.py` is the differentiable version of the Triton kernel), with VGGT-Ω's prediction on every clip as the initial geometry. The first run downloads VGGT-Ω and the ImageNet VGG19-BN weights that initialize the CNN. The checkpoint `runs/zipp/zipp.pt` holds the EMA weights; `--save-steps 1000` also saves them every 1,000 steps. A log line appears every 50 steps, also in `train.jsonl`. An interrupted run cannot be resumed. Use the new checkpoint with `--ckpt runs/zipp/zipp.pt` in `zipp` and the evaluation runners.

Each prepare script builds the scenes listed in `train/splits/<dataset>.json`, which contain no evaluation scene, and resumes after the last complete scene. The MegaDepth and ScanNet++ scripts skip unreadable images, so if a scene reports fewer views than its split lists, complete the download, delete the scene's folder in the store and run the script again. The CO3D script stops at a missing file; complete the download and run it again.

To try the pipeline on a few scenes first, copy `train/splits` to a folder of your own, shorten its three lists, and pass `--split <folder>/<dataset>.json` to the prepare scripts and `--splits <folder> --steps 100` to the training.

## Raw data

**MegaDepth** (213 GB to download, 17 GB built). [MegaDepth v1](https://www.cs.cornell.edu/projects/megadepth/) and the D2-Net scene files (`scene_info/<scene>.npz`, distributed with [glue-factory](https://github.com/cvg/glue-factory) as [scene_info.tar.gz](https://cvg-data.inf.ethz.ch/megadepth/scene_info.tar.gz), 8 GB). These files hold pickled arrays, so use only the official archive.

```
RAW_MEGADEPTH/phoenix/S6/zl548/MegaDepth_v1/<scene>/dense*/imgs/<name>.jpg
RAW_MEGADEPTH/phoenix/S6/zl548/MegaDepth_v1/<scene>/dense*/depths/<name>.h5
SCENE_INFO/<scene>.npz
```

**CO3D v2** (5.5 TB to download for all categories, 14 GB built, about two CPU-hours). The full [CO3D v2](https://github.com/facebookresearch/co3d) release of the 41 categories in `train/splits/co3d.json`.

```
RAW_CO3D/<category>/frame_annotations.jgz
RAW_CO3D/<category>/<sequence>/{images,depths,depth_masks,masks}/
```

**ScanNet++** (2 GB built, about 40 minutes on 8 cores). The DSLR data and meshes of the 24 training scenes in `train/splits/scannetpp.json` from [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/), undistorted with the DSLR script of the [ScanNet++ toolkit](https://github.com/scannetpp/scannetpp), after setting `data_root`, `scene_ids` (the 24 scenes) and `out_image_dir: resized_undistorted_images` in its `dslr/configs/undistort.yml`. `RAW_SCANNETPP` is the `data` folder of the download. The DSLR images have no depth maps, so the script renders them from the mesh. `--spp-orig RAW_SCANNETPP` lets training read the full-resolution undistorted images, as in the paper, for the 2x fine levels.

```
RAW_SCANNETPP/<scene>/dslr/resized_undistorted_images/<name>.JPG
RAW_SCANNETPP/<scene>/dslr/nerfstudio/transforms_undistorted.json
RAW_SCANNETPP/<scene>/dslr/colmap/images.txt
RAW_SCANNETPP/<scene>/scans/mesh_aligned_0.05.ply
```

## Store format

```
<store>/<scene>/meta.npz           names (S,), K (S,3,3), w2c (S,4,4) [, overlap (S,S)]
<store>/<scene>/images/<name>.jpg  width at most 640, JPEG quality 95
<store>/<scene>/depth/<name>.png   z-depth, float16 stored in a uint16 PNG, 0 = invalid
<store>/<scene>/mask/<name>.png    CO3D only: foreground probability x 255
```

`K` places the center of the top-left pixel at (0, 0), `w2c` maps world to camera in OpenCV axes, and `overlap` is the pairwise covisibility used to sample MegaDepth and ScanNet++ views. A CO3D scene is `<category>/<sequence>`.

<details>
<summary>How the scene lists were made</summary>

- **MegaDepth**: 145 scenes. Left out are the MegaDepth-1500 scenes (0015, 0022), the eight scenes that show IMC 2021 landmarks, the 29 low-quality scenes dropped by DISK and glue-factory, and eight validation scenes (0004, 0013, 0027, 0086, 0099, 0200, 0271, 0455). An image is kept if its depth map has the same size, its principal point lies within 1% of the image center and at least 5% of its pixels have depth.
- **CO3D v2**: 1,174 sequences, up to 29 per category, drawn at random from the `train` sequences of `set_lists_fewview_dev` that appear in no `val` or `test` list, with a `viewpoint_quality_score` above 0.5, at least 60 frames and a shorter side of at least 360 pixels. Each gives 50 evenly spaced frames.
- **ScanNet++**: 24 scenes of the official training split, each with up to 400 frames that are not marked bad, evenly spaced by file name (7,573 views).

</details>
