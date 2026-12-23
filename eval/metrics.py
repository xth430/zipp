"""Evaluation metrics.
  - pair_errors: relative-pose error of every unordered image pair i < j, err = max(rotation angle,
    translation-direction angle) in degrees;
  - pose_auc: area under the recall curve of the pair errors up to each threshold, divided by the threshold;
  - ate: video ATE RMSE (cm) under the BLASt3R protocol (GT association within 80 ms, camera centers of the input frames
    linearly interpolated / extrapolated to every GT frame, Sim(3) Umeyama alignment)."""
import numpy as np


def _inv(P):
    """(n,4,4) rigid transforms -> inverses"""
    R, t = P[:, :3, :3], P[:, :3, 3]
    out = np.tile(np.eye(4), (len(P), 1, 1))
    Rt = R.transpose(0, 2, 1)
    out[:, :3, :3] = Rt
    out[:, :3, 3] = (-Rt @ t[:, :, None])[:, :, 0]
    return out


def _h(P):
    """(S,3|4,4) -> (S,4,4) fp64"""
    P = np.asarray(P, np.float64)
    if P.shape[1] == 3:
        P = np.concatenate([P, np.broadcast_to([[[0, 0, 0, 1.]]], (len(P), 1, 4))], 1)
    return P


def _dot(a, b):
    """row-wise dot products of (n,3) arrays"""
    return (a[:, None, :] @ b[:, :, None])[:, 0, 0]


def pair_errors(pred, gt, chunk=200_000):
    """pred, gt: (S,3|4,4) w2c -> errors of the unordered pairs i < j (row-major order)"""
    P, G = _h(pred), _h(gt)
    Pi, Gi = _inv(P), _inv(G)
    i, j = np.triu_indices(len(G), 1)
    out = []
    for a in range(0, len(i), chunk):
        ii, jj = i[a:a + chunk], j[a:a + chunk]
        rel, relg = P[jj] @ Pi[ii], G[jj] @ Gi[ii]
        dR = np.rad2deg(np.arccos(np.clip((np.trace((_inv(rel) @ relg)[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
        x, y = rel[:, :3, 3], relg[:, :3, 3]
        x = x / np.maximum(1e-10, np.sqrt(_dot(x, x)))[:, None]
        y = y / np.maximum(1e-10, np.sqrt(_dot(y, y)))[:, None]
        dt = np.rad2deg(np.arccos(np.clip(_dot(x, y), -1., 1.)))
        out.append(np.where(dt > dR, dt, dR))
    return np.concatenate(out) if out else np.zeros(0)


def pose_auc(errors, thresholds=(1, 3, 5, 10, 20, 30)):
    """per threshold t: the area under the recall curve (fraction of pairs with error <= e, for e in [0, t]) divided by
    t.  The recall curve is piecewise linear through (0, 0) and (e_k, k / n) for the sorted errors e_k (trapezoid rule),
    and flat from the last error below t to t.  No errors: 0."""
    e = np.sort(np.asarray(errors, np.float64))
    n = len(e)
    out = []
    for t in thresholds:
        if n == 0:
            out.append(0.)
            continue
        k = int(np.searchsorted(e, t))                       # errors below t
        x = np.concatenate([[0.], e[:k], [t]])
        y = np.concatenate([np.arange(k + 1) / n, [k / n]])
        out.append(float(np.sum(np.diff(x) * (y[1:] + y[:-1])) / 2 / t))
    return out


def umeyama(P, G):
    """Sim(3) (s, R, t) with G ~ s R P + t"""
    mp, mg = P.mean(0), G.mean(0)
    X, Yg = P - mp, G - mg
    U, D, Vt = np.linalg.svd(Yg.T @ X / len(P))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    Rm = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (X ** 2).sum(1).mean()
    return s, Rm, mg - s * Rm @ mp


def ate(w2c, t_in, t_gt, c_gt):
    """w2c (S,4,4) of the input frames at times t_in; GT camera centers c_gt (G,3) at times t_gt -> ATE RMSE (cm)"""
    from scipy.interpolate import interp1d
    w2c = np.asarray(w2c, np.float64)
    C = -np.einsum('nji,nj->ni', w2c[:, :3, :3], w2c[:, :3, 3])
    P = interp1d(t_in, C.T, kind='linear', fill_value='extrapolate')(t_gt).T
    s, Rm, t = umeyama(P, c_gt)
    A = s * P @ Rm.T + t
    return 100 * float(np.sqrt(((A - c_gt) ** 2).sum(1).mean()))
