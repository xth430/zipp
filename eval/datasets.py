"""Benchmark loaders.  Unordered sets return dict(names, paths, w2c (GT world->camera, only for scoring), cam) and, for
calibrated input, K (original pixels, pixel centers at +0.5; held fixed).

Camera rule: 'cam' = one id per image naming its PHYSICAL camera, from the dataset's own camera metadata (COLMAP
convention: images of one camera share its intrinsics; no metadata = one camera per image).
  ETH3D        camera id of images.txt / cameras.txt
  Texture-Poor GT K per image, held fixed
  Eyeful raw   the image's camera folder of images-jpeg-2k/<camera>/ (1:1 with the rig sensor); distorted frames
  Courthouse   Tanks and Temples training scene, all frames of one camera (raw video frames: OPENCV); GT = the
               official COLMAP SfM poses (scoring only)
  video        one camera per sequence (run_video.py)"""
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

# the 13 training + 12 test scenes of the high-res multi-view benchmark (the split of DF-SfM, He et al. 2024)
ETH3D = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes", "playground",
         "relief", "relief_2", "terrace", "terrains", "botanical_garden", "boulders", "bridge", "door",
         "exhibition_hall", "lecture_room", "living_room", "lounge", "observatory", "old_computer", "statue",
         "terrace_2"]
# Texture-Poor SfM (DF-SfM): the 14 test objects, 840 bags
TP_TEST = ['1000', '1002', '1003', '1005', '1006', '1007', '1008', '1010', '1014', '1021', '1024', '1025', '1027', '1030']
EYEFUL = ['apartment', 'kitchen']
TNT = ['Courthouse']


def load_eth3d(root, sc):
    """<root>/<scene>/dslr_calibration_undistorted/images.txt + images/dslr_images_undistorted/ (official
    multi-view undistorted DSLR release)"""
    d = f'{root}/{sc}'
    recs, cid = {}, {}
    for ln in open(f'{d}/dslr_calibration_undistorted/images.txt'):
        p = ln.split()
        if ln.startswith('#') or len(p) != 10 or not p[9].upper().endswith('.JPG'):
            continue
        cid[os.path.basename(p[9])] = int(p[8])
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c[:3, 3] = [tx, ty, tz]
        recs[os.path.basename(p[9])] = w2c
    names = sorted(recs)
    paths = [f'{d}/images/dslr_images_undistorted/{n}' for n in names]
    return dict(names=names, paths=paths, w2c=np.stack([recs[n] for n in names]), cam=np.array([cid[n] for n in names]))


def tp_scenes(root):
    return [f'{s_}_{b_}' for s_ in TP_TEST for b_ in sorted(os.listdir(f'{root}/{s_}'))]


def load_tp(root, name):
    """<root>/<object>/<bag>/{images/*.png, poses/*.txt (w2c), intrins/*.txt}; GT K per image (fixed)"""
    s_, b_ = name.split('_')
    d = f'{root}/{s_}/{b_}'
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{d}/images'))
    return dict(names=ids, paths=[f'{d}/images/{i}.png' for i in ids],
                w2c=np.stack([np.loadtxt(f'{d}/poses/{i}.txt') for i in ids]),
                K=np.stack([np.loadtxt(f'{d}/intrins/{i}.txt') for i in ids]), cam=np.arange(len(ids)))


def load_eyeful_raw(root, sc):
    """<root>/<scene>/cameras.json + images-jpeg-2k/<camera>/<camera>_DSC####.jpg: the RAW (distorted) 2K frames, one
    camera per folder; cameras.json gives the image list (all views) and the GT poses for scoring"""
    d = sorted(json.load(open(f'{root}/{sc}/cameras.json'))['KRT'], key=lambda x: x['cameraId'])
    paths = [f'{root}/{sc}/images-jpeg-2k/{x["cameraId"]}.jpg' for x in d]
    folders = [os.path.basename(os.path.dirname(p_)) for p_ in paths]
    u = {g: i for i, g in enumerate(sorted(set(folders)))}
    return dict(names=[x['cameraId'] for x in d], paths=paths, cam=np.array([u[g] for g in folders]),
                w2c=np.stack([np.array(x['T'], np.float64).reshape(4, 4).T for x in d]))


def load_tnt(root, sc):
    """<root>/<scene>/images/*.jpg and the official GT camera log (camera-to-world 4 x 4 per frame, 'id id 0' header
    lines, <root>/<scene>/<scene>_COLMAP_SfM.log); one camera"""
    d = f'{root}/{sc}'
    names = sorted(os.listdir(f'{d}/images'))
    fn = f'{d}/{sc}_COLMAP_SfM.log'
    L = [ln.split() for ln in open(fn) if ln.strip()]
    P = {int(L[i][0]): np.array([[float(x) for x in r] for r in L[i + 1:i + 5]]) for i in range(0, len(L), 5)}
    assert sorted(P) == list(range(len(names))), 'one GT pose per image'
    return dict(names=names, paths=[f'{d}/images/{n}' for n in names],
                w2c=np.stack([np.linalg.inv(P[i]) for i in range(len(names))]), cam=np.zeros(len(names), np.int64))


LOADERS = {'eth3d': load_eth3d, 'tp840': load_tp, 'eyeful': load_eyeful_raw, 'courthouse': load_tnt}
