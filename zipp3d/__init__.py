"""ZIPP: per-image features + sparse bundle adjustment refining a feed-forward (VGGT-Omega) reconstruction.

    import zipp3d
    out = zipp3d.refine('images/')                                      # refine VGGT-Omega's prediction
    out = zipp3d.refine('images/', ff_backend='pi3')                    # another feed-forward model
    out = zipp3d.refine('images/', init='sparse/0')                     # refine a COLMAP model
    out = zipp3d.refine(paths, init=dict(w2c=..., K=..., depth=...))    # refine any other prediction
    zipp3d.export.save(out, 'out/')                                     # result.npz, COLMAP model, point cloud
"""
from .config import Config

__all__ = ['Config', 'ZIPP', 'export', 'refine']


def __getattr__(name):          # these load torch: imported on first use, so `zipp --help` is instant
    if name in ('refine', 'ZIPP'):
        from . import pipeline
        return getattr(pipeline, name)
    if name == 'export':
        import importlib
        return importlib.import_module('.export', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
