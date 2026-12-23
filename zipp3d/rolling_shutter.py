"""Rolling shutter (paper App. B.4), for video input with frame timestamps.  The readout is estimated
inside the BA.  Use it for rolling-shutter cameras: for a global-shutter one it only adds a parameter.

One readout time rho (s, over the content height) per physical camera, Gaussian prior N(0, sigma^2) with sigma = the
native frame period (a readout cannot exceed it).  A pixel at row v of view i is exposed at s = rho (v - v_c) / H
(v_c, H: the content box's center row and height), i.e. by the camera Exp(s omega_i) R_i moved by s v_i, where omega_i /
v_i are the camera-frame angular / linear velocities from the CURRENT poses (central differences over the input
timestamps).  A first-order correction maps each query pixel and each observed pixel to its global-shutter equivalent,
x - rotflow(x; s omega) - transflow(x; -s v, Z), with the current depth Z; both flows use the pinhole part of the
camera, also for 'opencv'.  The BA (ba.bundle_adjust, cfg['rs']) refreshes
the corrections at every LM step and updates rho by a 1-D robust Gauss-Newton step with the prior.  The second round's
addresses use the same model (address_shift)."""
import torch

from .geometry import centers, so3_log


def _nbrs(S, dev):
    ip = (torch.arange(S, device=dev) + 1).clamp(max=S - 1)
    im = (torch.arange(S, device=dev) - 1).clamp(min=0)
    return ip, im


def omega(T, ts):
    """camera-frame angular velocity (rad/s) per view from the w2c rotations, R(t + dt) ~ Exp(dt omega) R(t); central
    differences over the timestamps ts (S,) of the (time-ordered) views"""
    ip, im = _nbrs(T.shape[0], T.device)
    R = T[:, :3, :3]
    dt = (ts[ip] - ts[im]).clamp(min=1e-6)
    w = so3_log(R[ip] @ R[im].transpose(1, 2)) / dt[:, None]
    return torch.where((ip > im)[:, None], w, torch.zeros_like(w))


def velocity(T, ts):
    """camera-frame linear velocity (scene units / s) of each camera center, v = R dC/dt (central differences)"""
    ip, im = _nbrs(T.shape[0], T.device)
    R = T[:, :3, :3]
    C = centers(T)
    dt = (ts[ip] - ts[im]).clamp(min=1e-6)
    v = torch.einsum('nij,nj->ni', R, (C[ip] - C[im]) / dt[:, None])
    return torch.where((ip > im)[:, None], v, torch.zeros_like(v))


def rotflow(x, K, th):
    """pixel shift of the points seen at pixels x (n,2) when the camera rotates by the small angle th (n,3)"""
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    xn = (x[:, 0] - cx) / fx
    yn = (x[:, 1] - cy) / fy
    a = th[:, 1] - th[:, 2] * yn
    b = th[:, 2] * xn - th[:, 0]
    c = th[:, 0] * yn - th[:, 1] * xn
    return torch.stack([fx * (a - xn * c), fy * (b - yn * c)], 1)


def transflow(x, K, dY, Z):
    """pixel shift of the points at pixels x (camera depth Z) when they move by dY (n,3) in the camera frame; 0
    for points behind the camera"""
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    xn = (x[:, 0] - cx) / fx
    yn = (x[:, 1] - cy) / fy
    iz = (Z > 1e-6) / Z.clamp(min=1e-6)
    return torch.stack([fx * (dY[:, 0] - xn * dY[:, 2]) * iz, fy * (dY[:, 1] - yn * dY[:, 2]) * iz], 1)


def row_time(rho, grp, box, v, x):
    """exposure time offset s (n,) of pixels x (n,2) of views v: rho of the view's camera x the normalized row"""
    return rho[grp[v]] * (x[:, 1] - (box[v, 1] + box[v, 3] / 2)) / box[v, 3]


def to_gs(rs, rho, T, K, v, x, Z, om=None, ve=None):
    """global-shutter equivalents of the pixels x (n,2) seen by views v (n,) at camera depth Z (n,), readout rho per
    camera group rs['grp'] (rotational + translational first-order terms).  om / ve: omega / velocity of the views if
    already known"""
    s = row_time(rho, rs['grp'], rs['box'], v, x)
    om = omega(T, rs['ts']) if om is None else om
    ve = velocity(T, rs['ts']) if ve is None else ve
    y = x - rotflow(x, K[v], s[:, None] * om[v])
    return y - transflow(x, K[v], -s[:, None] * ve[v], Z)


def correct(rs, rho, T, K, qv, pj, uv0, m0, Z):
    """global-shutter equivalents of the query pixels uv0 (Q,2) of views qv and of the observed pixels m0 (M,2) in the
    partner views pj.  Z = (query depth (Q,), observation depth in the partner (M,))"""
    om = omega(T, rs['ts'])
    ve = velocity(T, rs['ts'])
    return to_gs(rs, rho, T, K, qv, uv0, Z[0], om, ve), to_gs(rs, rho, T, K, pj, m0, Z[1], om, ve)


def address_shift(rs, rho, T, K, vb, pb, z):
    """rolling-shutter address in the partner: the global-shutter projection pb (M,2) of view vb (point depth z in vb)
    moved by the partner row's readout shift (the inverse of correct's observation map, to first order)"""
    sm = row_time(rho, rs['grp'], rs['box'], vb, pb)
    p = pb + rotflow(pb, K[vb], sm[:, None] * omega(T, rs['ts'])[vb])
    return p + transflow(pb, K[vb], -sm[:, None] * velocity(T, rs['ts'])[vb], z)
