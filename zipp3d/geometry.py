"""Geometry helpers.

Conventions: T world->camera (OpenCV), K index-pixel convention, pixels of the 518 'frame' (frame.py); normalized
content-box coordinates x_n in [-1, 1] (align_corners=False) with box = (x0, y0, w, h) in the frame."""
import time

import torch

from . import frame, fisheye


def sync():
    """wall-clock time (s) after the GPU work issued so far has finished"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def np2(x):
    """next power of two (Triton block sizes)"""
    return 1 << (int(x) - 1).bit_length()


def n2px(xn, box):
    """normalized content coords (...,2) -> frame index px"""
    return torch.stack([(xn[..., 0] + 1) / 2 * box[..., 2] - 0.5 + box[..., 0],
                        (xn[..., 1] + 1) / 2 * box[..., 3] - 0.5 + box[..., 1]], -1)


def px2n(u, box):
    return torch.stack([(u[..., 0] - box[..., 0] + 0.5) / box[..., 2] * 2 - 1,
                        (u[..., 1] - box[..., 1] + 0.5) / box[..., 3] * 2 - 1], -1)


def ngrid(h, w, device='cuda', dtype=torch.float32):
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device, dtype=dtype)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device, dtype=dtype)
    y, x = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([x, y], -1)  # (h,w,2)


def centers(T):
    """camera centers (n,3) of the w2c poses T"""
    return -torch.einsum('nji,nj->ni', T[:, :3, :3], T[:, :3, 3])


def scene_scale(T):
    C = centers(T)
    return (C[1:] - C[0]).norm(dim=1).mean().clamp(min=1e-9)


def proj_so3(T):
    """project the rotation block of w2c poses onto SO(3) (SVD); FF heads return slightly non-orthonormal rotations"""
    T = T.clone()
    U, _, Vt = torch.linalg.svd(T[:, :3, :3])
    d = torch.det(U @ Vt)
    Dg = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    T[:, :3, :3] = U @ Dg @ Vt
    return T


def skew(w):
    """vectors (...,3) -> cross-product matrices (...,3,3)"""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([torch.stack([o, -z, y], -1), torch.stack([z, o, -x], -1), torch.stack([-y, x, o], -1)], -2)


def so3_log(Rm):
    """rotation matrices (...,3,3) -> rotation vectors (...,3)"""
    tr = Rm[..., 0, 0] + Rm[..., 1, 1] + Rm[..., 2, 2]
    c = ((tr - 1) / 2).clamp(-1 + 1e-12, 1 - 1e-12)
    th = torch.acos(c)
    v = torch.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]], -1)
    s = torch.where(th[..., None] < 1e-6, torch.full_like(v, 0.5), (th / (2 * torch.sin(th)))[..., None])
    return v * s


def so3_exp(w):
    """Rodrigues with the first-order term explicit (autograd-safe at w = 0)"""
    th2 = (w * w).sum(-1, keepdim=True)[..., None]
    th = torch.sqrt(th2.clamp(min=1e-30))
    small = th2 < 1e-8
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / th2.clamp(min=1e-30))
    Kx = skew(w)
    I = torch.eye(3, dtype=w.dtype, device=w.device)
    return I + A * Kx + B * Kx @ Kx


# ------------------------------------------------------------------------------------------- pinhole projection
def proj_pts(uv, d, Ki, Ti, Kj, Tj):
    """pinhole: query pixels uv at depth d of views (Ki, Ti) -> pixels in views (Kj, Tj), camera depth"""
    x = (uv[:, 0] - Ki[:, 0, 2]) / Ki[:, 0, 0]
    y = (uv[:, 1] - Ki[:, 1, 2]) / Ki[:, 1, 1]
    Pc = torch.stack([x * d, y * d, d], 1)
    X = torch.einsum('mji,mj->mi', Ti[:, :3, :3], Pc - Ti[:, :3, 3])
    Xc = torch.einsum('mij,mj->mi', Tj[:, :3, :3], X) + Tj[:, :3, 3]
    z = Xc[:, 2]
    zc = z.clamp(min=1e-6)
    return torch.stack([Kj[:, 0, 0] * Xc[:, 0] / zc + Kj[:, 0, 2], Kj[:, 1, 1] * Xc[:, 1] / zc + Kj[:, 1, 2]], 1), z


def address_field(uv, d, va, vb, K, T, box, proj):
    """address of query uv (frame px, view va) at depth d in view vb under (K, T) -> y (M,2) normalized in vb, camera
    depth z (M,).  proj: the camera's point projection (pinhole proj_pts, or cameras.proj_pts with lens distortion)"""
    p0, z = proj(uv, d, K[va], T[va], K[vb], T[vb])
    return px2n(p0, box[vb]), z


# ------------------------------------------------------------------------- FF-depth warp of the measurement window
def depth_at(posA, va, depth, ba, dscale=None):
    """window points posA (M,P,2) normalized in views va (content boxes ba (M,4)) -> frame px u (M,P,2) and
    the FF depth map of va there (M,P) (bilinear, border; times dscale (M,) if given), fp32"""
    S, H, W = depth.shape
    u = n2px(posA.float(), ba[:, None])
    g = torch.stack([(u[..., 0] + 0.5) / W * 2 - 1, (u[..., 1] + 0.5) / H * 2 - 1], -1).float()
    d = frame.sample_views(depth[:, None], va, g, 'border')[..., 0]
    if dscale is not None:
        d = d * dscale[:, None].float()
    return u, d


def window_field(posA, va, vb, depth, K, T, box, dscale=None, cam='pinhole'):
    """address in view vb of window points posA (M,P,2) (normalized, view va), each unprojected with the FF depth MAP
    of view va (S,H,W, frame) under (K, T) -> (M,P,2) normalized in vb, ok (M,P).  The window keeps the surface slant
    and curvature of the FF depth.  cam 'opencv': the offsets of the window points use the pinhole part of the
    cameras, and only the query itself is projected with distortion; cam 'fisheye': fisheye.window_field (range map)."""
    box, K, T = box.float(), K.float(), T.float()
    ba, bb = box[va], box[vb]
    u, d = depth_at(posA, va, depth, ba, dscale)
    if cam == 'fisheye':
        return fisheye.window_field(u, d, va, vb, K, T, bb)
    Ka, Kb = K[va], K[vb]
    Ra, ta, Rb, tb = T[va, :3, :3], T[va, :3, 3], T[vb, :3, :3], T[vb, :3, 3]
    R = Rb @ Ra.transpose(1, 2)
    t = tb - torch.einsum('mij,mj->mi', R, ta)
    x = (u[..., 0] - Ka[:, None, 0, 2]) / Ka[:, None, 0, 0]
    y = (u[..., 1] - Ka[:, None, 1, 2]) / Ka[:, None, 1, 1]
    dc = d.clamp(min=1e-6)
    Pc = torch.stack([x * dc, y * dc, dc], -1)
    Xb = torch.einsum('mij,mpj->mpi', R, Pc) + t[:, None]
    z = Xb[..., 2]
    zc = z.clamp(min=1e-6)
    ub = torch.stack([Kb[:, None, 0, 0] * Xb[..., 0] / zc + Kb[:, None, 0, 2],
                      Kb[:, None, 1, 1] * Xb[..., 1] / zc + Kb[:, None, 1, 2]], -1)
    tn = px2n(ub, bb[:, None])
    ok = (d > 1e-6) & (z > 1e-6) & torch.isfinite(tn).all(-1)
    return tn, ok


def cam_points(posA, va, shape, dscale):
    """camera-frame points of A taps posA (Q,P,2) normalized in view va -> (Q,P,3) fp32 (z clamped as window_field),
    ok (d > 1e-6).  cam 'fisheye': fisheye.cam_points (range map)"""
    depth, K, box = shape['depth'], shape['K'], shape['box']
    u, d = depth_at(posA, va, depth, box.float()[va], dscale)
    if shape.get('cam') == 'fisheye':
        return fisheye.cam_points(u, d, K[va])
    Ka = K.float()[va]
    x = (u[..., 0] - Ka[:, None, 0, 2]) / Ka[:, None, 0, 0]
    y = (u[..., 1] - Ka[:, None, 1, 2]) / Ka[:, None, 1, 1]
    dc = d.clamp(min=1e-6)
    return torch.stack([x * dc, y * dc, dc], -1).float(), (d > 1e-6).float()


def meas_geometry(shape, va, vb, xq, dscale):
    """per measurement: relative pose (R | t) a->b, K_b, box_b, center address tc + okc (window_field at xq)"""
    K, T, box = shape['K'].float(), shape['T'].float(), shape['box'].float()
    Ra, ta, Rb, tb = T[va, :3, :3], T[va, :3, 3], T[vb, :3, :3], T[vb, :3, 3]
    R = Rb @ Ra.transpose(1, 2)
    t = tb - torch.einsum('mij,mj->mi', R, ta)
    Kb = K[vb]
    bb = box[vb]
    tc, okc = window_field(xq[:, None], va, vb, shape['depth'], shape['K'], shape['T'], shape['box'], dscale,
                           shape.get('cam', 'pinhole'))
    Rt = torch.cat([R.reshape(-1, 9), t], 1).float().contiguous()
    Kv = torch.stack([Kb[:, 0, 0], Kb[:, 1, 1], Kb[:, 0, 2], Kb[:, 1, 2]], 1).float().contiguous()
    tcv = torch.cat([tc[:, 0].float(), okc[:, 0:1].float()], 1).contiguous()
    geo = dict(Rt=Rt, Kb=Kv, bb=bb.float().contiguous(), tc=tcv)
    if shape.get('cam') == 'fisheye':     # KB4 coefficients of b and the end of their branch (fisheye.tap_targets)
        kb = fisheye.kvals(shape['K'].double()[vb])
        geo.update(kb=kb.float().contiguous(), tcb=fisheye.theta_c(kb).float().contiguous())
    return geo
