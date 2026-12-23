# Evaluation

All commands run from the repository root. Each runner writes one `.npz` per scene, and `python -m eval.table DIR` prints the mean pose AUC of ZIPP and of its initialization (for video, the mean ATE per dataset). The benchmarks below are included. The paper's other datasets, matching baselines and ablations are not.

## Data

The datasets are read from their official releases and are not redistributed. `--root` points at the folder holding:

- [ETH3D](https://www.eth3d.net/datasets): the undistorted DSLR release of the high-res multi-view benchmark (`<scene>/dslr_calibration_undistorted`, `<scene>/images/dslr_images_undistorted`), the 25 scenes of `eval/datasets.py` (about 11 GB; `7z` as in the README):

  ```bash
  for s in $(python -c "from eval.datasets import ETH3D; print(*ETH3D)"); do
    wget https://www.eth3d.net/data/${s}_dslr_undistorted.7z && 7z x ${s}_dslr_undistorted.7z -oETH3D
  done
  ```

- [Texture-Poor SfM](https://github.com/zju3dv/DetectorFreeSfM/blob/main/DATASET_PREPARE.md): `<object>/<bag>/{images,poses,intrins}`, the 840 image sets of the 14 test objects (`TP_TEST` in `eval/datasets.py`).
- [Eyeful Tower](https://github.com/facebookresearch/EyefulTower): `<scene>/cameras.json` and `images-jpeg-2k/` for apartment and kitchen (all views, raw frames).
- [Tanks and Temples](https://www.tanksandtemples.org/download/) Courthouse (training set): the 1,106 frames of `Courthouse.zip` in `Courthouse/images/`, and the scene's "Camera Poses" file from the "Results on Training Data" table saved as `Courthouse/Courthouse_COLMAP_SfM.log`.
- [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) fr1 (`rgbd_dataset_freiburg1_<seq>`) and [ETH3D-SLAM](https://www.eth3d.net/slam_datasets) (`<seq>/{rgb.txt, groundtruth.txt, calibration.txt}`, the `*_mono` release). The 9 and 8 sequences are `TUM_SEQS` and `E3S_SEQS` in `eval/run_video.py`. Every 4th frame is used, and the calibrated TUM frames are undistorted into `--work` on first use.

## Benchmarks

| Dataset | Command | Paper |
|---|---|---|
| ETH3D | `python -m eval.run_unordered --set eth3d --root ETH3D --hr --gpu-decode --out res/eth3d` | AUC@1 87.10 (83.99 without `--hr`) |
| Texture-Poor SfM | `python -m eval.run_unordered --set tp840 --root TP --out res/tp840` | AUC@3 68.12 |
| Eyeful Tower | `python -m eval.run_unordered --set eyeful --root EYEFUL --out res/eyeful` | AUC@1 78.5 (apartment), 89.7 (kitchen) |
| Courthouse | `python -m eval.run_unordered --set courthouse --root TNT_TRAIN --out res/courthouse` | AUC@1 71.3 |
| TUM RGB-D and ETH3D-SLAM | `python -m eval.run_video --tum-root TUM --e3s-root E3S --work WORK --out res/video` | ATE 2.2 cm (TUM, known or estimated intrinsics), 0.4 cm (ETH3D-SLAM) |

Then run `python -m eval.table res/<dir>`; `--per-scene` adds the value of every scene or video. `--scenes NAME` runs a single scene (`--items tum:desk:cal` for video). Use a new `--out` folder for each setting: finished scenes are skipped, and `eval.table` averages the scenes of the last run.

- On ETH3D, `--gpu-decode` decodes the JPEGs with nvjpeg as in the paper; drop `--hr` for the standard resolution.
- `--rolling-shutter` adds the rolling-shutter readout to the video benchmark (paper: ATE 0.9 cm on TUM with known and 0.7 cm with estimated intrinsics).
- `eval.run_unordered --ff-backend NAME` starts from another feed-forward model ([backbones.md](backbones.md); the paper's ETH3D results use `--hr --gpu-decode`). As in the paper, the default is `vggt_omega_1b_512.pt`. VGGT-Ω's authors released `vggt_omega_1b_416_reproduce.pt` in September 2026, retrained on data re-checked for overlap with the benchmarks, and ask that it be used for benchmarking: `--ff-backend vggt-omega-416`, with `ZIPP_FF_CKPT` unset.
- `python -m eval.run_colmap --eth3d-root ETH3D --models COLMAP_MODELS --hr --out res/eth3d_colmap` starts from COLMAP's reconstructions, with the `cameras`, `images` and `points3D` files of each scene in `COLMAP_MODELS/<scene>` (paper: AUC@1 84.59; COLMAP alone 57.29). Both are scored on the images that COLMAP registered, 875 of 898. The paper's models come from SIFT, exhaustive matching and COLMAP's default incremental mapper, with one SIMPLE_RADIAL camera per image size: run `feature_extractor` once per size, with `--image_list_path` and `--ImageReader.single_camera 1`. If the mapper returns several models, take the one with the most images. Use `--image_path ETH3D/<scene>/images/dslr_images_undistorted`, so that the images are named by file name.

## Timing

The paper's times are compute times on one RTX PRO 6000 (96 GB) with 16 CPU threads, starting from decoded images. Add `--decode-first` to `eval.run_unordered` or `eval.run_video` and print the per-stage times with `python -m eval.table res/<dir> --time`. The paper gives the median of three runs (one run for Texture-Poor SfM, Eyeful Tower and Courthouse); list their folders together to get it. The `correspondence` column is the quantity of Table 1; the runtime table in the appendix also counts the view selection. The first item of a run compiles the CNN decoder and the bundle-adjustment kernels, which takes a few minutes on the first run. This, model loading and the transfer of the images to the GPU before the refinement are not timed. Eyeful Tower uses about 70 GB of GPU memory when available; limited to 32 GB (`--gpu-mem-gb 32`), it takes about 20% more time.

Runs are seeded (`--seed`, default 0). Float atomics in the bundle adjustment make repeated runs differ slightly.
