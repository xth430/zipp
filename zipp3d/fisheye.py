"""The 'fisheye' camera model = COLMAP's OPENCV_FISHEYE (Kannala-Brandt KB4): f, pp, k1..k4 per camera group.  Used
for COLMAP models with OPENCV_FISHEYE cameras (colmap.py).

Model (normalized coordinates):  th = atan2(r, z), r = |Y_xy|,
    th_d = th (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8),   u = fx th_d Y_x / r + cx,   v = fy th_d Y_y / r + cy.
atan2 extends the map past 90 deg off-axis.  The map is DEFINED on the increasing branch
th in [0, th_c), th_c = the first zero of d th_d / d th in (0, pi] (pi if none): a projection beyond it is invalid (not
measured, like a point behind a pinhole) and the unprojection of a pixel with r_d >= th_d(th_c) is undefined (NaN; a
LM trial that makes an observed pixel undefined is rejected by ba.bundle_adjust, as for 'opencv').
Unprojection: bracketed (safeguarded) Newton on th_d(th) = r_d over [0, th_c).
Storage (the 'opencv' slots, so ba.apply_step and pipeline.to_original_K serve both models): k1 = K[:,2,0],
k2 = K[:,2,1], k3 = K[:,0,1], k4 = K[:,1,0].
Depth: for this model the per-query depth (and the depth map handed to the pipeline) is the RANGE along the unit ray,
Pc = d * ray (z-depth is undefined at 90 deg off-axis).
Measurement: the per-tap warp goes through this model in torch (tap_targets) and the stage kernel reads the targets
instead of projecting in-kernel (measure._stage_kernel, TARGETS).  Valid image area (fisheye frames: the lens circle):
valid_area / in_valid.
Conventions as cameras.py: T world->camera, K index-pixel convention, 518-frame pixels."""
import math

import torch

from . import frame, geometry

NEWTON = 40
SER = 1e-4          # below this |m| (host) or r / |Y| (partner) the derivative coefficients use their series limits


def kvals(K):
    """(M,4) k1..k4 carried in K"""
    return torch.stack([K[:, 2, 0], K[:, 2, 1], K[:, 0, 1], K[:, 1, 0]], -1)


def thd(th, k):
    t2 = th * th
    return th * (1 + t2 * (k[..., 0] + t2 * (k[..., 1] + t2 * (k[..., 2] + t2 * k[..., 3]))))


def dthd(th, k):
    t2 = th * th
    return 1 + t2 * (3 * k[..., 0] + t2 * (5 * k[..., 1] + t2 * (7 * k[..., 2] + t2 * 9 * k[..., 3])))


def theta_c(k):
    """end of the increasing branch of th_d for k (...,4) -> (...,) in (0, pi] (grid scan + bisection per unique k)"""
    flat = k.reshape(-1, 4).double()
    uk, inv = torch.unique(flat, dim=0, return_inverse=True)
    G = 4097
    g = torch.linspace(0, math.pi, G, dtype=torch.float64, device=k.device)
    D = dthd(g[None], uk[:, None])
    bad = D <= 0
    has = bad.any(1)
    first = torch.where(has, bad.float().argmax(1), torch.full_like(has, G - 1, dtype=torch.long))
    tc = torch.full((len(uk),), math.pi, dtype=torch.float64, device=k.device)
    if bool(has.any()):
        lo = g[(first - 1).clamp(min=0)]
        hi = g[first]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            neg = dthd(mid, uk) <= 0
            hi = torch.where(neg, mid, hi)
            lo = torch.where(neg, lo, mid)
        tc = torch.where(has, lo, tc)
    return tc[inv].reshape(k.shape[:-1]).to(k.dtype)


def unproject_m(m, k, tc=None):
    """normalized distorted coordinates m (...,2), k (...,4) -> unit ray (...,3), th (...,); NaN where undefined"""
    dt = m.dtype
    m64, k64 = m.double(), k.double().expand(*m.shape[:-1], 4)
    rd = m64.norm(dim=-1)
    tc = theta_c(k64) if tc is None else tc.double().expand_as(rd)
    ok = (rd < thd(tc, k64)) & torch.isfinite(rd)
    lo = torch.zeros_like(rd)
    hi = tc.clone()
    th = torch.minimum(rd, 0.5 * tc)
    for it in range(NEWTON):
        f = thd(th, k64) - rd
        fp = dthd(th, k64)
        lo = torch.where(f < 0, th, lo)
        hi = torch.where(f > 0, th, hi)
        tn = th - f / torch.where(fp > 0, fp, torch.ones_like(fp))
        bad = ~((tn > lo) & (tn < hi) & (fp > 0))
        th = torch.where(f.abs() <= 1e-15 * (1 + rd), th, torch.where(bad, 0.5 * (lo + hi), tn))    # a converged th stays
        if it % 4 == 3:
            res = torch.where(ok, f.abs(), torch.zeros_like(f))
            if float(res.max() if res.numel() else 0.) <= 1e-15 * (1 + float(rd.max() if rd.numel() else 0.)):
                break
    s = torch.where(rd > 0, torch.sin(th) / torch.where(rd > 0, rd, torch.ones_like(rd)), torch.ones_like(rd))
    ray = torch.cat([m64 * s[..., None], torch.cos(th)[..., None]], -1)
    nan = torch.full_like(ray, float('nan'))
    return torch.where(ok[..., None], ray, nan).to(dt), torch.where(ok, th, torch.full_like(th, float('nan'))).to(dt)


def project_Y(Y, fx, fy, cx, cy, k, tc=None):
    """camera points Y (...,3) -> uv (...,2), ok (...,) (on the defined branch, |Y| > 0)"""
    r = Y[..., :2].norm(dim=-1)
    z = Y[..., 2]
    th = torch.atan2(r, z)
    tc = theta_c(k) if tc is None else tc
    ok = (th < tc) & (Y.norm(dim=-1) > 1e-12) & torch.isfinite(th)
    td = thd(th, k)
    s = torch.where(r > 0, td / torch.where(r > 0, r, torch.ones_like(r)),
                    1 / torch.where(z.abs() > 1e-30, z, torch.ones_like(z)))
    return torch.stack([fx * s * Y[..., 0] + cx, fy * s * Y[..., 1] + cy], -1), ok


def proj_cam(Y, K):
    """-> uv (M,2), zv (M,) = |Y| on the defined branch, -1 otherwise (the 'camera depth' of the validity tests)"""
    uv, ok = project_Y(Y, K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], kvals(K))
    return uv, torch.where(ok, Y.norm(dim=-1), -torch.ones_like(Y[:, 0]))


def to_m(uv, K):
    return torch.stack([(uv[..., 0] - K[..., 0, 2]) / K[..., 0, 0], (uv[..., 1] - K[..., 1, 2]) / K[..., 1, 1]], -1)


def proj_pts(uv, d, Ki, Ti, Kj, Tj):
    """= geometry.proj_pts with the KB4 camera (d = range) -> uv in j, zv (validity range)"""
    Pc = unproject_m(to_m(uv, Ki), kvals(Ki))[0] * d[:, None]
    X = torch.einsum('mji,mj->mi', Ti[:, :3, :3], Pc - Ti[:, :3, 3])
    Y = torch.einsum('mij,mj->mi', Tj[:, :3, :3], X) + Tj[:, :3, 3]
    return proj_cam(Y, Kj)


def meas_defined(mpx, Kp):
    """the camera map is invertible at observed pixels mpx (M,2) under Kp (M,3,3) (partner-side domain rule)"""
    return torch.isfinite(unproject_m(to_m(mpx, Kp), kvals(Kp))[0]).all(1)


# ---------------------------------------------------------------------------------------------- BA (per-query rays)
def host_rays(ctx, K):
    """host-side unprojection of every QUERY under its view's K (fp64): ray (Q,3), th (Q,), m (Q,2)"""
    Kq = K[ctx['qv']].double()
    m = to_m(ctx['uv'].double(), Kq)
    ray, th = unproject_m(m, kvals(Kq))
    return dict(ray=ray, th=th, m=m)


def project_rad(ctx, T, K, dl, hq):
    """= proj_pts with the host rays hq (host_rays) gathered per observation (same values)"""
    pa, pj, pi = ctx['pa'], ctx['pj'], ctx['pi']
    d = ctx['dq'][pa] * torch.exp(dl[pa])
    Pc = hq['ray'][pa].to(d.dtype) * d[:, None]
    Ti, Tj = T[pi], T[pj]
    X = ((Pc - Ti[:, :3, 3])[:, :, None] * Ti[:, :3, :3]).sum(1)
    Y = (Tj[:, :3, :3] * X[:, None, :]).sum(2) + Tj[:, :3, 3]
    return proj_cam(Y, K[pj])


def jac(ctx, T, K, dl, a, b, s0, dt, hq):
    """ba.jac_rad for the KB4 camera (columns 0..17 as ba.jac, 18..21 host k1..k4, 22..25 partner k1..k4).
    Host: Pc = d * ray(m), m = ((u - cx) / fx, (v - cy) / fy), th from th_d(th) = |m| (implicit derivatives; rays from
    host_rays).  Partner: uv = f * th_d / r * Y_xy + c, th = atan2(r, z).  fp64 maths, returned in dt."""
    pa, pj, pi = ctx['pa'][a:b], ctx['pj'][a:b], ctx['pi'][a:b]
    T, K = T.double(), K.double()
    R, t = T[:, :3, :3], T[:, :3, 3]
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    d = (ctx['dq'][pa] * torch.exp(dl[pa])).double()
    Ki, Kj = K[pi], K[pj]
    ki, kj = kvals(Ki), kvals(Kj)
    ray, th, m = hq['ray'][pa].double(), hq['th'][pa].double(), hq['m'][pa].double()
    Pc = ray * d[:, None]
    Xw = ((Pc - t[pi])[:, :, None] * R[pi]).sum(1)
    Y = (R[pj] * Xw[:, None, :]).sum(2) + t[pj]
    M = Pc.shape[0]
    # ---- partner: d (s Y_xy) / d Y, s = th_d / r
    r = Y[:, :2].norm(dim=1)
    z = Y[:, 2]
    nY = Y.norm(dim=1)
    rho2 = r * r + z * z
    thj = torch.atan2(r, z)
    tdj = thd(thj, kj)
    dtj = dthd(thj, kj)
    small = r <= SER * nY
    rs = torch.where(small, torch.ones_like(r), r)
    zz = torch.where(z.abs() > 1e-30, z, torch.ones_like(z))
    s = torch.where(r > 0, tdj / torch.where(r > 0, r, torch.ones_like(r)), 1 / zz)
    gexact = (dtj * z / rho2 - tdj / rs) / rs ** 2
    gser = (2 * kj[:, 0] - 2. / 3.) / zz ** 3
    gco = torch.where(small, gser, gexact)                         # ds/dY_xy = g Y_xy
    dsdz = torch.where(small, -1 / zz ** 2, -dtj * r / rho2 / rs)  # ds/dz = th_d' dth/dz / r = -th_d' / rho2
    Dn = torch.zeros(M, 2, 3, dtype=torch.float64, device=T.device)
    Dn[:, 0, 0] = s + Y[:, 0] * gco * Y[:, 0]
    Dn[:, 0, 1] = Y[:, 0] * gco * Y[:, 1]
    Dn[:, 1, 0] = Y[:, 1] * gco * Y[:, 0]
    Dn[:, 1, 1] = s + Y[:, 1] * gco * Y[:, 1]
    Dn[:, 0, 2] = Y[:, 0] * dsdz
    Dn[:, 1, 2] = Y[:, 1] * dsdz
    fj = torch.stack([fx[pj], fy[pj]], 1)
    Dp = fj[:, :, None] * Dn
    DR = Dp @ (R[pj] @ R[pi].transpose(1, 2))
    J = torch.zeros(M, 2, 26, dtype=torch.float64, device=T.device)
    J[:, :, 0:3] = DR @ geometry.skew(Pc)
    J[:, :, 3:6] = -s0 * DR
    # ---- host: d ray / d m (3x2) and d ray / d th
    rd = m.norm(dim=1)
    smh = rd <= SER
    rds = torch.where(smh, torch.ones_like(rd), rd)
    thp = 1 / dthd(th, ki)                                         # d th / d r_d
    sn, cs = torch.sin(th), torch.cos(th)
    a0 = torch.where(smh, torch.ones_like(rd), sn / rds)          # sin th / r_d
    c2 = torch.where(smh, -1. / 3. - 2 * ki[:, 0], (cs * thp * rds - sn) / rds ** 3)
    dray = torch.zeros(M, 3, 2, dtype=torch.float64, device=T.device)
    dray[:, 0, 0] = a0 + c2 * m[:, 0] * m[:, 0]
    dray[:, 0, 1] = c2 * m[:, 0] * m[:, 1]
    dray[:, 1, 0] = c2 * m[:, 1] * m[:, 0]
    dray[:, 1, 1] = a0 + c2 * m[:, 1] * m[:, 1]
    dray[:, 2, :] = -(sn * thp * torch.where(smh, torch.ones_like(rd), 1 / rds))[:, None] * m
    dray[:, 2, :] = torch.where(smh[:, None], -m * thp[:, None], dray[:, 2, :])    # sin th / r_d -> 1
    dPc_dm = d[:, None, None] * dray
    J[:, :, 6] = (DR @ (dPc_dm @ (-m)[:, :, None]))[:, :, 0]
    J[:, :, 7:10] = -(Dp @ geometry.skew(Y))
    J[:, :, 10:13] = s0 * Dp
    J[:, 0, 13] = fx[pj] * s * Y[:, 0]
    J[:, 1, 13] = fy[pj] * s * Y[:, 1]
    J[:, :, 14] = (DR @ dPc_dm[:, :, 0:1])[:, :, 0] * (-1 / fx[pi])[:, None]
    J[:, :, 15] = (DR @ dPc_dm[:, :, 1:2])[:, :, 0] * (-1 / fy[pi])[:, None]
    J[:, 0, 16] = 1.0
    J[:, 1, 17] = 1.0
    phi = torch.where(smh[:, None], torch.zeros_like(m), m / rds[:, None])
    dray_dth = torch.cat([cs[:, None] * phi, -sn[:, None]], 1)    # (M,3)
    uxy = torch.where(small[:, None], torch.zeros_like(Y[:, :2]), Y[:, :2] / rs[:, None])
    for q in range(4):
        e = 2 * q + 3                                              # d th_d / d k_q = th^(2q+3)
        dth_dk = -(th ** e) * thp
        J[:, :, 18 + q] = (DR @ (d[:, None] * dray_dth * dth_dk[:, None])[:, :, None])[:, :, 0]
        J[:, :, 22 + q] = fj * uxy * (thj ** e)[:, None]
    Jd = (DR @ Pc[:, :, None])[:, :, 0]
    p0 = torch.stack([fx[pj] * s * Y[:, 0] + K[pj, 0, 2], fy[pj] * s * Y[:, 1] + K[pj, 1, 2]], 1)
    return J.to(dt), Jd.to(dt), p0.to(dt)


# ------------------------------------------------------------------------------------ measurement geometry
def rays_at(u, Ka):
    """frame px u (Q,P,2) of views with K rows Ka (Q,3,3) -> unit rays (Q,P,3) fp64 (NaN where undefined)"""
    Ka = Ka.double()
    return unproject_m(to_m(u.double(), Ka[:, None]), kvals(Ka)[:, None])[0]


def window_field(u, d, va, vb, K, T, bb):
    """= geometry.window_field with the KB4 camera: address in view vb of the window points at frame px u (M,P,2) of
    view va with RANGE d (M,P) (geometry.depth_at; K, T, content boxes bb of vb in d's dtype) -> (M,P,2) normalized in
    vb, ok (M,P)"""
    dt = d.dtype
    Ra, ta, Rb, tb = T[va, :3, :3], T[va, :3, 3], T[vb, :3, :3], T[vb, :3, 3]
    R = Rb @ Ra.transpose(1, 2)
    t = tb - torch.einsum('mij,mj->mi', R, ta)
    ray = rays_at(u, K[va]).to(dt)
    Pc = ray * d.clamp(min=1e-6)[..., None]
    Xb = torch.einsum('mij,mpj->mpi', R, Pc) + t[:, None]
    Kb = K[vb]
    M, Pn = u.shape[:2]
    ub, okp = project_Y(Xb, Kb[:, None, 0, 0], Kb[:, None, 1, 1], Kb[:, None, 0, 2], Kb[:, None, 1, 2],
                        kvals(Kb)[:, None].expand(M, Pn, 4))
    tn = geometry.px2n(ub, bb[:, None])
    ok = (d > 1e-6) & okp & torch.isfinite(tn).all(-1) & torch.isfinite(ray).all(-1)
    return tn, ok


def cam_points(u, d, Ka):
    """= geometry.cam_points with the KB4 camera: frame px u (Q,P,2), RANGE d (Q,P) (geometry.depth_at), K rows Ka ->
    Pc = range * unit ray (Q,P,3) fp32, ok (Q,P) as float"""
    ray = rays_at(u, Ka)
    okr = torch.isfinite(ray).all(-1)
    Pc = torch.where(okr[..., None], ray, torch.zeros_like(ray)) * d.clamp(min=1e-6).double()[..., None]
    return Pc.float(), ((d > 1e-6) & okr).float()


def tap_targets(Pc4, qi, geo, chunk=262144):
    """per (measurement, tap) target in view b: Pc4 (Qc,P,4) camera-a points + ok of the geometry cache, qi (M,) cache
    rows, geo = geometry.meas_geometry (Rt (M,12), Kb (M,4), kb (M,4), tcb (M,) th_c, bb (M,4)) -> (M,P,3) fp32
    [tnx, tny, ok] (the projection the stage kernel computes in-kernel for pinhole cameras, here through KB4)"""
    M = len(qi)
    Pn = Pc4.shape[1]
    out = torch.empty(M, Pn, 3, device=Pc4.device, dtype=torch.float32)
    for a in range(0, M, chunk):
        b = min(M, a + chunk)
        q = qi[a:b].long()
        P = Pc4[q]
        Rt = geo['Rt'][a:b]
        R = Rt[:, :9].view(-1, 3, 3)
        X = torch.einsum('mij,mpj->mpi', R, P[..., :3]) + Rt[:, None, 9:12]
        Kb = geo['Kb'][a:b]
        ub, okp = project_Y(X, Kb[:, None, 0], Kb[:, None, 1], Kb[:, None, 2], Kb[:, None, 3], geo['kb'][a:b, None],
                            geo['tcb'][a:b, None])
        tn = geometry.px2n(ub, geo['bb'][a:b, None])
        out[a:b, :, :2] = torch.nan_to_num(tn)
        out[a:b, :, 2] = (P[..., 3] > 0.5) & okp & torch.isfinite(tn).all(-1)
    return out


# ------------------------------------------------------------------------------------------ valid image area
def valid_area(paths, frm):
    """the camera's valid image area, from the images only: M(x) = max over channels and over all the
    camera's frames; a pixel is invalid iff M(x) < 0.5 x median M (it never shows scene content, e.g. outside the lens
    circle); the valid set is eroded by a 5 x 5 square (from invalid content inward; the image border is already the
    |y| < 1 rule).  -> (Hf, Wf) bool in frame px (nearest original pixel).  One camera (one image size) per call."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_erosion
    M = None
    for p in paths:
        with Image.open(p) as im:
            x = np.asarray(frame.to_rgb(im)).max(-1)
        if M is not None and M.shape != x.shape:
            raise ValueError('fisheye images of different sizes: refine the images of one camera at a time')
        M = x.copy() if M is None else np.maximum(M, x)
    med, dark = np.median(M), 0.1 * M.max()
    if med < dark:                                   # the lens circle covers less than half of the image
        med = np.median(M[M >= dark])
    thr = 0.5 * float(med)
    valid = binary_erosion(M >= thr, structure=np.ones((5, 5), bool), border_value=1)
    H0, W0 = valid.shape
    box, sxy = frm['box'][0].double().cpu().numpy(), frm['sxy'][0].double().cpu().numpy()
    jj, ii = np.meshgrid(np.arange(frm['Wf'], dtype=np.float64), np.arange(frm['Hf'], dtype=np.float64))
    xo = np.round((jj - box[0] + 0.5) / sxy[0] - 0.5).astype(np.int64)
    yo = np.round((ii - box[1] + 0.5) / sxy[1] - 0.5).astype(np.int64)
    inb = (xo >= 0) & (xo < W0) & (yo >= 0) & (yo < H0)
    vF = np.zeros((frm['Hf'], frm['Wf']), bool)
    vF[inb] = valid[yo[inb], xo[inb]]
    return torch.from_numpy(vF)


def in_valid(u, vm):
    """frame px u (M,2) inside the valid area vm (Hf, Wf) bool (nearest frame pixel; outside the frame = invalid)"""
    Hv, Wv = vm.shape
    vm = vm.to(u.device)
    ix, iy = torch.round(u[:, 0]).long(), torch.round(u[:, 1]).long()
    inb = (ix >= 0) & (ix < Wv) & (iy >= 0) & (iy < Hv)
    return inb & vm[iy.clamp(0, Hv - 1), ix.clamp(0, Wv - 1)]
