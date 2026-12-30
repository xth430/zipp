"""ZIPP's settings (App. B).  The defaults are those of the paper; `hr` is the high-resolution option and
`gpu_mem_gb` trades speed for memory (same results)."""
import os
from dataclasses import dataclass
from typing import Optional

EXT = ('.jpg', '.jpeg', '.png')          # the images of an input folder
DEFAULT_FF = 'vggt-omega'


@dataclass
class Config:
    # ---- pair graph
    retrieval_k: int = 256         # FF-geometry candidates per view (nearest 'look-at' points, views facing within
                                   # 90 deg first)
    partners: int = 32             # directed partners per view, sampled by edge leverage among the candidates
    cand_mult: int = 2             # partners are sampled among the cand_mult x partners most covisible candidates
    covis_min: float = 0.02        # minimum overlap of a pair: the smaller of its two visible fractions
    seed: int = 0                  # python / numpy / torch RNGs and the leverage sampling
    # ---- queries and features
    queries_per_view: int = 588    # queries per view, a regular 4:3 grid of 28 x 21 points
    hr: bool = False               # s2 / s1 features on a 2x canvas when the images' long side is >= 2x that of the
                                   # FF canvas (two passes); default: every level on the FF canvas (one pass)
    # ---- bundle adjustment (measurement weight w = 1 / sigma^2, sigma in frame px)
    prior_depth: float = 2.5       # sigma of the weak Gaussian prior on each query's log-depth correction
    max_trials: int = 200          # LM iterations per BA solve (Ceres max_num_iterations)
    fov_min_deg: float = 1.        # focal lengths are bounded to a horizontal field of view in [fov_min, fov_max]
    fov_max_deg: float = 160.
    # ---- feed-forward initialization
    ff_chunk: int = 100            # one FF forward if N <= ff_chunk, else random-partition anchored chunks of this size
    # ---- memory
    gpu_mem_gb: Optional[float] = None   # GPU memory budget (hard cap); every placement / cache / tier derives from
                                         # it (memory.py).  None: the device memory free at start


def add_args(ap):
    """the command-line flags shared by zipp and the eval runners (argparse parser ap)"""
    ap.add_argument('--hr', action='store_true',
                    help='refine the finest levels at 2x resolution, for images with a long side of at least 1024 '
                         '(square) to 1376 px (16:9) (more precise, slower)')
    ap = ap.add_argument_group('advanced')
    ap.add_argument('--ckpt', default=os.environ.get('ZIPP_CKPT'),
                    help='ZIPP checkpoint: a local file or a Hugging Face repository, e.g. tianhanxu/zipp-commercial '
                         '(env ZIPP_CKPT; default: tianhanxu/zipp)')
    ap.add_argument('--ff-ckpt', default=os.environ.get('ZIPP_FF_CKPT'),
                    help='checkpoint of the feed-forward model (env ZIPP_FF_CKPT; default: Hugging Face hub)')
    ap.add_argument('--ff-chunk', type=int, default=Config.ff_chunk,
                    help='images per forward pass of the feed-forward model, at least 32; lower it if that model runs out of '
                         'GPU memory (default: %(default)s)')
    ap.add_argument('--gpu-mem-gb', type=float, default=None,
                    help='GPU memory budget in GB; lower it if the GPU runs out of memory (same result, slower; '
                         'default: the free device memory)')
    ap.add_argument('--seed', type=int, default=Config.seed, help='random seed (default: %(default)s)')


def from_args(a):
    """the flags of add_args -> Config"""
    return Config(hr=a.hr, ff_chunk=a.ff_chunk, gpu_mem_gb=a.gpu_mem_gb, seed=a.seed)
