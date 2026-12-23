# Input and output formats

## Output

The output folder holds `sparse/0` (a COLMAP model), `points.ply` (the refined points) and `result.npz` (all values). `zipp3d.refine` returns the same values as a dictionary. Pixels are those of the original images, with the center of the top-left pixel at (0, 0) (OpenCV convention); the COLMAP model follows COLMAP's convention, (0.5, 0.5). Each of its points has one observation, the query pixel; to show them in the COLMAP GUI, lower the minimum track length in the render options to 1. Poses and points are in the world frame and scale of the initialization.

| Key | Shape | |
|---|---|---|
| `names`, `paths`, `cam` | (N,) | image names, image files (relative to the output folder in `result.npz`), camera ids; lists in Python |
| `w2c` | (N, 4, 4) | refined world-to-camera poses |
| `K`, `dist` | (N, 3, 3), (N, 4) | refined intrinsics and distortion k1 k2 p1 p2 (zeros for `pinhole`) |
| `points` | (P, 3) | refined sparse points, the queries with `query_matches` > 0 in the same order, without those outside the valid range of a strongly distorted lens (in Python, from `export.points`; not for fisheye) |
| `query_view`, `query_px`, `query_depth` | (Q,), (Q, 2), (Q,) | the queries behind the points: image, pixel, refined depth; 588 per image, a 4:3 grid (`queries_per_view` of `zipp3d.refine`) |
| `query_matches` | (Q,) | number of matches of each query; a query without matches keeps its initial depth |
| `query_gs_px` | (Q, 2) | with `--rolling-shutter` only: the query pixels corrected for the readout, which the points use |
| `ff_w2c`, `ff_K`, `ff_dist`, `ff_query_depth` | | `w2c`, `K`, `dist` and `query_depth` before refinement (`export.points(out, initial=True)` gives the points) |
| `query_rgb` | (Q, 3) | the color of each query pixel (`result.npz` only) |
| `info` | | median reprojection error before and after (`reproj_px`, with the image long side scaled to 518 px), counts, times and peak GPU memory; a JSON string in `result.npz` |

With `--rolling-shutter`, the refined cameras and points are those of a global shutter, at the time of each image's center row. In Python, pass `single_camera=True, timestamps=numpy.arange(N) * step / fps, frame_period=1 / fps` for every `step`-th frame of a video.

## Initialization from another model

The output of any model that predicts cameras and depth, as NumPy arrays (from PyTorch, `x.detach().float().cpu().numpy()`):

```python
out = zipp3d.refine(paths, init=dict(
    w2c=w2c,        # (N, 4, 4) or (N, 3, 4) world-to-camera poses, OpenCV convention
    K=K,            # (N, 3, 3) intrinsics in pixels of the original images; the focal length is used
    depth=depth))   # N z-depth maps over the whole images, any resolution, in the units of w2c; > 0 at every
                    # pixel, so use the depth before any masking
```

If your model needs other package versions than ZIPP, save its output to a file and run `zipp images/ --init pred.npz -o out/`. The file holds the same three arrays, with depth maps of one resolution and optionally the image file `names`. The principal point starts at the image center.

If the median reprojection error starts at tens of pixels, check the conventions first: world-to-camera poses, `K` in original pixels, z-depth in the units of the poses, and the order of the images.

To refine a result of ZIPP again, start from its COLMAP model with `--init out/sparse/0`. This needs matches in every image and does not apply to `--rolling-shutter` results.

## Initialization from COLMAP

`--init sparse/0` reads a binary or text model, and `images/` is the folder COLMAP was run on. The camera models SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV and OPENCV_FISHEYE are supported. Only registered images are refined, and each must observe at least 3 of the 3D points. The model provides the initial cameras and the lens model, and its 3D points give the initial depth. COLMAP creates one camera per image by default. If one camera took all images, add `--single-camera` to refine a shared one, which is more accurate. If the images are already undistorted, add `--camera pinhole`.

Fisheye (`OPENCV_FISHEYE`) models are refined into `result.npz` only, with `dist` holding k1..k4 and `query_depth` the range along the ray.
