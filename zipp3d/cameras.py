"""Camera models and the camera-group rule.

Models (one per run; 'fisheye' = COLMAP OPENCV_FISHEYE, see fisheye.py):
  'pinhole' : f (one per camera group), principal point (one per camera group).
  'opencv'  : COLMAP OPENCV = pinhole + k1, k2 (radial) + p1, p2 (tangential) per camera group, for raw (distorted)
              frames.  x_d = x s(r) + [2 p1 x y + p2 (r^2 + 2 x^2), p1 (r^2 + 2 y^2) + 2 p2 x y],
              s = 1 + k1 r^2 + k2 r^4.
The distortion coefficients are carried INSIDE K in otherwise unused entries: k1 = K[:,2,0], k2 = K[:,2,1],
p1 = K[:,0,1], p2 = K[:,1,0] (all zero for 'pinhole'); every projection here reads them.  The unprojection is exact on
the model's invertible domain (Newton's method; NaN outside it), derivatives by implicit differentiation (ba.jac_rad)."""
import torch
import triton
import triton.language as tl

N_DIST = {'pinhole': 0, 'opencv': 4, 'fisheye': 4}   # distortion coefficients per camera group ('fisheye': fisheye.py)


# ------------------------------------------------------------------------------------------- distortion
def dist_s(x, k1, k2):
    r2 = (x * x).sum(-1)
    return 1 + k1 * r2 + k2 * r2 * r2, r2


def _tang(p1, p2):
    """True iff a tangential coefficient is non-zero (else the radial path runs)"""
    return bool((p1 != 0).any() or (p2 != 0).any())


def tang_terms(x, p1, p2):
    """tangential displacement t(x) (...,2) and its derivatives w.r.t. p1, p2 (each (...,2))"""
    xx, yy = x[..., 0], x[..., 1]
    r2 = xx * xx + yy * yy
    xy2 = 2 * xx * yy
    dp1 = torch.stack([xy2, r2 + 2 * yy * yy], -1)
    dp2 = torch.stack([r2 + 2 * xx * xx, xy2], -1)
    return p1[..., None] * dp1 + p2[..., None] * dp2, dp1, dp2


def distort(x, k1, k2, p1, p2):
    s, _ = dist_s(x, k1, k2)
    return x * s[..., None] + tang_terms(x, p1, p2)[0]     # zero coefficients add exact zeros


def radial_rc(k1, k2):
    """end of the invertible domain of h(r) = r (1 + k1 r^2 + k2 r^4): the smallest r > 0 with h'(r) = 0 (closed form,
    quadratic in r^2); +inf if h is increasing for every r"""
    a, b = 5 * k2, 3 * k1
    disc = b * b - 4 * a
    sq = disc.clamp(min=0).sqrt()
    qq = -0.5 * (b + torch.where(b >= 0, sq, -sq))              # stable roots u1 = qq / a, u2 = 1 / qq
    inf = torch.full_like(b, float('inf'))
    u1 = torch.where(a != 0, qq / torch.where(a != 0, a, torch.ones_like(a)), inf)
    u2 = torch.where(qq != 0, 1 / torch.where(qq != 0, qq, torch.ones_like(qq)), inf)
    u1 = torch.where(u1 > 0, u1, inf)
    u2 = torch.where(u2 > 0, u2, inf)
    u = torch.where(disc >= 0, torch.minimum(u1, u2), inf)
    return u.sqrt()


def undistort(xd, k1, k2, p1, p2, iters=40):
    """x_n = U(x_d).  p1 = p2 = 0: the radial solve.  Otherwise 2-D Newton on D(x) = x_d, seeded from one
    radial fixed-point step; DEFINED only if it converged, lies on the radial primary sheet |x| < r_c and the map does
    not fold there (det dD/dx > 0); else NaN."""
    if not _tang(p1, p2):
        return _undistort_rad(xd, k1, k2, iters)
    shp = xd.shape[:-1]
    s0, _ = dist_s(xd, k1, k2)
    x = xd / torch.where(s0 > 0, s0, torch.ones_like(s0))[..., None]
    eps = torch.finfo(xd.dtype).eps
    tol = 16 * eps * (1 + float(xd.norm(dim=-1).max())) if xd.numel() else 1.
    for it in range(iters):
        F = distort(x, k1, k2, p1, p2) - xd
        J = dist_jac(x.reshape(-1, 2), k1.reshape(-1), k2.reshape(-1), p1.reshape(-1), p2.reshape(-1)).reshape(*shp, 2, 2)
        det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        dsafe = torch.where(det != 0, det, torch.ones_like(det))
        dx = torch.stack([J[..., 1, 1] * F[..., 0] - J[..., 0, 1] * F[..., 1],
                          -J[..., 1, 0] * F[..., 0] + J[..., 0, 0] * F[..., 1]], -1) / dsafe[..., None]
        x = x - dx
        if it % 2 == 1:
            res = F.abs().amax(-1)
            if float(torch.where(torch.isfinite(res), res, torch.zeros_like(res)).max()) <= tol:
                break
    F = distort(x, k1, k2, p1, p2) - xd
    J = dist_jac(x.reshape(-1, 2), k1.reshape(-1), k2.reshape(-1), p1.reshape(-1), p2.reshape(-1)).reshape(*shp, 2, 2)
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    ok = (F.abs().amax(-1) <= 1e-2 * eps ** 0.5 * (1 + xd.norm(dim=-1))) & (det > 0) & \
        (x.norm(dim=-1) < radial_rc(k1, k2))
    return torch.where(ok[..., None], x, torch.full_like(x, float('nan')))


def _undistort_rad(xd, k1, k2, iters=40):
    """radial x_n = U(x_d): bracketed (safeguarded) Newton solve of h(r) = |x_d| on the invertible domain [0, r_c); a
    solution exists and is unique iff |x_d| < h(r_c), else the unprojection is undefined (NaN)"""
    rd = xd.norm(dim=-1)

    def h(r):
        u = r * r
        return r * (1 + k1 * u + k2 * u * u), 1 + 3 * k1 * u + 5 * k2 * u * u
    rc = radial_rc(k1, k2)
    hi = torch.where(torch.isfinite(rc), rc, rd)
    for _ in range(16):          # monotone everywhere (rc = inf): grow the bracket until h(hi) >= |x_d|
        grow = torch.isinf(rc) & (h(hi)[0] < rd)
        if not bool(grow.any()):
            break
        hi = torch.where(grow, 2 * hi + 1e-12, hi)
    ok = (h(hi)[0] >= rd) | (rd == 0)
    lo = torch.zeros_like(rd)
    r = torch.where(rd < hi, rd, 0.5 * hi)
    tol = 16 * torch.finfo(xd.dtype).eps * (1 + float(rd.max())) if rd.numel() else 1.
    for it in range(iters):
        f, fp = h(r)
        f = f - rd
        lo = torch.where(f < 0, r, lo)
        hi = torch.where(f > 0, r, hi)
        rn = r - f / fp
        bad = ~((rn > lo) & (rn < hi) & (fp > 0))
        r = torch.where(f.abs() <= tol, r, torch.where(bad, 0.5 * (lo + hi), rn))          # a converged r stays
        if it % 4 == 3 and float(torch.where(ok, f.abs(), torch.zeros_like(f)).max()) <= tol:
            break
    sc = torch.where(rd > 0, r / torch.where(rd > 0, rd, torch.ones_like(rd)), torch.ones_like(rd))
    sc = torch.where(ok, sc, torch.full_like(sc, float('nan')))
    return xd * sc[..., None]


def dist_jac(x, k1, k2, p1, p2):
    """dD/dx (M,2,2) at undistorted x"""
    s, r2 = dist_s(x, k1, k2)
    sp = k1 + 2 * k2 * r2
    I = torch.eye(2, dtype=x.dtype, device=x.device)
    J = s[:, None, None] * I + 2 * sp[:, None, None] * x[:, :, None] * x[:, None, :]
    xx, yy = x[:, 0], x[:, 1]
    off = 2 * p1 * xx + 2 * p2 * yy
    Jt = torch.stack([torch.stack([2 * p1 * yy + 6 * p2 * xx, off], -1),
                      torch.stack([off, 6 * p1 * yy + 2 * p2 * xx], -1)], -2)
    return J + Jt


def kdist(K):
    """(k1, k2, p1, p2) carried in K"""
    return K[:, 2, 0], K[:, 2, 1], K[:, 0, 1], K[:, 1, 0]


def unproject(uv, d, K):
    """uv (M,2) px, d (M,), K (M,3,3) [with the coefficients inside] -> Pc (M,3), x_n (M,2), x_d (M,2)"""
    xd = torch.stack([(uv[:, 0] - K[:, 0, 2]) / K[:, 0, 0], (uv[:, 1] - K[:, 1, 2]) / K[:, 1, 1]], 1)
    k = kdist(K)
    xn = undistort(xd, *k) if any(bool(c.any()) for c in k) else xd
    return torch.cat([xn * d[:, None], d[:, None]], 1), xn, xd


def proj_cam(Y, K, clamp=True):
    """camera points Y (M,3) -> pixels (M,2); clamp: depth clamped at 1e-6 (addressing); False: x / z as is (BA cost)"""
    z = Y[:, 2].clamp(min=1e-6) if clamp else Y[:, 2]
    x = Y[:, :2] / z[:, None]
    k1, k2, p1, p2 = kdist(K)
    xd = distort(x, k1, k2, p1, p2)
    return torch.stack([K[:, 0, 0] * xd[:, 0] + K[:, 0, 2], K[:, 1, 1] * xd[:, 1] + K[:, 1, 2]], 1)


def proj_pts(uv, d, Ki, Ti, Kj, Tj):
    """= geometry.proj_pts with lens distortion; depth -1 beyond the invertible domain, where the model folds back"""
    Pc, _, _ = unproject(uv, d, Ki)
    X = torch.einsum('mji,mj->mi', Ti[:, :3, :3], Pc - Ti[:, :3, 3])
    Y = torch.einsum('mij,mj->mi', Tj[:, :3, :3], X) + Tj[:, :3, 3]
    z, (k1, k2, _, _) = Y[:, 2], kdist(Kj)
    fold = Y[:, :2].norm(dim=1) >= radial_rc(k1, k2) * z
    return proj_cam(Y, Kj), torch.where(fold, -torch.ones_like(z), z)


# ------------------------------------------------------------------------------------------- camera groups
def groups(cam, model):
    """The camera rule, one for every input: cam = one id per image naming its physical camera (from the dataset's
    camera metadata; one id per image when there is none, e.g. internet photos).  Per group: one focal length,
    one principal point and the model's distortion coefficients.
    A group of ONE image keeps its pp at the image center (pg = -1): one image cannot separate the pp from its rotation.
    So do the images of a pair: two views do not determine the pp and the focal length together.
    -> dict(fg (focal group per view), pg (pp group per view, -1 fixed; None = all fixed), nd, model)"""
    S = len(cam)
    u = {x: i for i, x in enumerate(sorted(set(cam)))}
    fg = torch.tensor([u[x] for x in cam], device='cuda')
    multi = torch.bincount(fg)[fg] > 1
    pg = None
    if S > 2 and bool(multi.any()):
        v = {x: i for i, x in enumerate(sorted(set(fg[multi].tolist())))}
        pg = torch.tensor([v.get(x, -1) for x in fg.tolist()], device='cuda')
    g = dict(fg=fg, pg=pg)
    if N_DIST[model]:
        g = dict(g, nd=N_DIST[model], model=model)
    return g


# ------------------------------------------------------------------------------------------- domain test
@triton.jit(do_not_specialize=['M'])
def _defined_kernel(XY, PJ, KV, OUT, M, EPS, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """per pixel (fp64) the definedness of undistort(): a radial lens (p1 = p2 = 0) by the radial solve's rule, else
    the 2-D Newton per pixel (converged pixels stop) and its test (residual, det > 0, radial primary sheet)"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mk = i < M
    v = tl.load(PJ + i, mask=mk, other=0).to(tl.int64)
    fx = tl.load(KV + 8 * v + 0, mask=mk, other=1.)
    fy = tl.load(KV + 8 * v + 1, mask=mk, other=1.)
    cx = tl.load(KV + 8 * v + 2, mask=mk, other=0.)
    cy = tl.load(KV + 8 * v + 3, mask=mk, other=0.)
    k1 = tl.load(KV + 8 * v + 4, mask=mk, other=0.)
    k2 = tl.load(KV + 8 * v + 5, mask=mk, other=0.)
    p1 = tl.load(KV + 8 * v + 6, mask=mk, other=0.)
    p2 = tl.load(KV + 8 * v + 7, mask=mk, other=0.)
    ux = (tl.load(XY + 2 * i, mask=mk, other=0.) - cx) / fx
    uy = (tl.load(XY + 2 * i + 1, mask=mk, other=0.) - cy) / fy
    r2d = ux * ux + uy * uy
    rd = tl.sqrt(r2d)
    s0 = 1 + k1 * r2d + k2 * r2d * r2d
    s0 = tl.where(s0 > 0, s0, 1.)
    x = ux / s0
    y = uy / s0
    tol = 16 * EPS * (1 + rd)
    go = mk
    n = 0
    while (n < ITERS) & (tl.max(go.to(tl.int32), 0) > 0):     # leave once every pixel of the block has converged
        n += 1                                                # (converged pixels are frozen by the masked update)
        r2 = x * x + y * y
        s = 1 + k1 * r2 + k2 * r2 * r2
        Fx = x * s + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - ux
        Fy = y * s + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - uy
        sp = k1 + 2 * k2 * r2
        off = 2 * p1 * x + 2 * p2 * y
        a = s + 2 * sp * x * x + 2 * p1 * y + 6 * p2 * x
        b = 2 * sp * x * y + off
        d = s + 2 * sp * y * y + 6 * p1 * y + 2 * p2 * x
        det = a * d - b * b
        det = tl.where(det != 0, det, 1.)
        x = tl.where(go, x - (d * Fx - b * Fy) / det, x)
        y = tl.where(go, y - (-b * Fx + a * Fy) / det, y)
        go = go & (tl.maximum(tl.abs(Fx), tl.abs(Fy)) > tol)
    r2 = x * x + y * y
    s = 1 + k1 * r2 + k2 * r2 * r2
    Fx = x * s + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - ux
    Fy = y * s + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - uy
    sp = k1 + 2 * k2 * r2
    off = 2 * p1 * x + 2 * p2 * y
    det = (s + 2 * sp * x * x + 2 * p1 * y + 6 * p2 * x) * (s + 2 * sp * y * y + 6 * p1 * y + 2 * p2 * x) - \
        (2 * sp * x * y + off) * (2 * sp * x * y + off)
    aa = 5 * k2                                  # radial_rc: the first r > 0 with d (r s(r)) / dr = 0
    bb = 3 * k1
    disc = bb * bb - 4 * aa
    sq = tl.sqrt(tl.maximum(disc, 0.))
    qq = -0.5 * (bb + tl.where(bb >= 0, sq, -sq))
    inf = 1e300                                  # (beyond any r^2 of a finite pixel)
    u1 = tl.where(aa != 0, qq / tl.where(aa != 0, aa, 1.), inf)
    u2 = tl.where(qq != 0, 1 / tl.where(qq != 0, qq, 1.), inf)
    u1 = tl.where(u1 > 0, u1, inf)
    u2 = tl.where(u2 > 0, u2, inf)
    u = tl.where(disc >= 0, tl.minimum(u1, u2), inf)
    ok = (tl.maximum(tl.abs(Fx), tl.abs(Fy)) <= 1e-2 * tl.sqrt(EPS) * (1 + rd)) & (det > 0) & (r2 < u)
    # radial lens (p1 = p2 = 0): the radial solve's rule, |x_d| <= h(r_c) (h increasing everywhere: the grown bracket)
    rc = tl.sqrt(u)
    okr = rc * (1 + k1 * (rc * rc) + k2 * (rc * rc) * (rc * rc)) >= rd
    hi = rd
    okg = hi * (1 + k1 * (hi * hi) + k2 * (hi * hi) * (hi * hi)) >= rd
    for _ in range(16):
        hi = tl.where(okg, hi, 2 * hi + 1e-12)
        okg = okg | (hi * (1 + k1 * (hi * hi) + k2 * (hi * hi) * (hi * hi)) >= rd)
    okr = (rd == 0) | tl.where(u < inf, okr, okg)
    ok = tl.where((p1 == 0) & (p2 == 0), okr, ok)
    tl.store(OUT + i, ok.to(tl.int8), mask=mk)


def defined(px, view, K, iters=40):
    """the lens model is invertible at the pixels px (M,2) fp64 of views `view` (M,) under K (V,3,3) (= undistort is
    defined there; one fused fp64 kernel) -> (M,) bool"""
    k1, k2, p1, p2 = kdist(K)
    KV = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], k1, k2, p1, p2], 1).double().contiguous()
    out = torch.empty(len(px), dtype=torch.int8, device=px.device)
    _defined_kernel[(triton.cdiv(len(px), 256),)](px.double().contiguous(), view.int().contiguous(), KV, out, len(px),
                                                  torch.finfo(torch.float64).eps, BLOCK=256, ITERS=iters)
    return out.bool()
