"""zipp: refine the cameras and sparse points of a folder of images.

Starts from the prediction of VGGT-Omega (or another --ff-backend), or from an existing reconstruction given with
--init.  Writes to the output folder: result.npz (docs/formats.md), sparse/0 (COLMAP model) and points.ply.

examples:
  zipp images/ -o out/ --single-camera                     (photos of one camera, starting from VGGT-Omega)
  zipp images/ -o out/ --init sparse/0                     (start from a COLMAP model of these images)
  zipp images/ -o out/ --init pred.npz                     (start from another model's prediction)
  zipp frames/ -o out/ --single-camera --camera opencv     (lens distortion)
  zipp-view out/                                           (compare before and after refinement)"""
import argparse
import os

import numpy as np

from . import config


def main():
    ap = argparse.ArgumentParser(description=__doc__, usage='zipp IMAGES [-o OUT] [options]   (zipp --help lists them)',
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('images', help='folder of .jpg / .png images (sorted by name); with a COLMAP --init, the folder '
                                   'COLMAP was run on')
    ap.add_argument('-o', '--out', default='zipp_out', help='output folder (default: %(default)s)')
    ap.add_argument('--ff-backend', metavar='NAME',
                    help="feed-forward model that predicts the initial reconstruction: 'vggt-omega' (default) or one of "
                         "docs/backbones.md, e.g. 'pi3'")
    ap.add_argument('--init', metavar='PATH',
                    help='start from an existing reconstruction instead: a COLMAP sparse model folder, or an .npz with '
                         "another model's prediction: w2c (N,4,4), K (N,3,3) in original pixels and depth (N,H,W) over "
                         'the whole images (one resolution), in the order of the sorted image names, or in any order '
                         'with the file names in names (N,)')
    ap.add_argument('--camera', choices=['pinhole', 'opencv'],
                    help="lens model: 'pinhole' (default) for undistorted images, 'opencv' (k1 k2 p1 p2) for images "
                         'with lens distortion (use with --single-camera); a COLMAP --init keeps its own unless this is set')
    ap.add_argument('--single-camera', action='store_true',
                    help='all images come from one physical camera; images of the same size share their intrinsics '
                         '(default: one camera per image)')
    ap.add_argument('--rolling-shutter', action='store_true',
                    help='video frames of one camera (sorted by name = time order): fit its rolling-shutter readout; '
                         'needs --single-camera and --fps')
    ap.add_argument('--fps', type=float, help='frame rate of the video (with --rolling-shutter)')
    ap.add_argument('--frame-step', type=int, default=1,
                    help='the images are every n-th frame of the video (with --rolling-shutter; default: 1)')
    config.add_args(ap)
    a = ap.parse_args()
    if a.rolling_shutter and not (a.fps and a.single_camera):
        ap.error('--rolling-shutter needs --single-camera and --fps')
    if (a.fps or a.frame_step != 1) and not a.rolling_shutter:
        ap.error('--fps and --frame-step are for --rolling-shutter')
    if a.ff_backend and a.init:
        ap.error('--init replaces the feed-forward model: no --ff-backend')
    if not os.path.isdir(a.images):
        ap.error(f'{a.images}: no such image folder')
    if a.init and not os.path.exists(a.init):
        ap.error(f'--init {a.init}: no such COLMAP model folder or .npz file')

    import torch
    from . import export, refine
    from .pipeline import list_images
    from .runtime import setup_logging
    setup_logging()
    video = {}
    if a.rolling_shutter:
        n = len(list_images(a.images)[0])
        video = dict(timestamps=np.arange(n) * a.frame_step / a.fps, frame_period=1 / a.fps)
    try:
        export.make_folder(a.out)
        out = refine(a.images, a.init, ff_backend=a.ff_backend or config.DEFAULT_FF, camera=a.camera,
                     single_camera=a.single_camera, ckpt=a.ckpt, ff_ckpt=a.ff_ckpt, **video, **vars(config.from_args(a)))
        export.save(out, a.out)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit('zipp: out of GPU memory: use fewer images, or set --gpu-mem-gb (raise it if the refinement needs '
                         'more, else stay below the free GPU memory)') from None
    except (ValueError, OSError, ModuleNotFoundError, MemoryError) as e:      # wrong input, checkpoint or package
        raise SystemExit(f'zipp: {e}') from None


if __name__ == '__main__':
    main()
