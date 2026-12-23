"""The logger and the global seed."""
import logging
import random

import numpy as np
import torch

log = logging.getLogger('zipp3d')


def setup_logging(level: int = logging.INFO) -> None:
    """one handler on the 'zipp3d' logger (entry points call this once; a library user configures logging as usual)"""
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s', '%H:%M:%S'))
        log.addHandler(h)
    log.setLevel(level)
    log.propagate = False


def seed_everything(seed: int) -> None:
    """seed python, numpy and torch (CPU and every CUDA device)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

