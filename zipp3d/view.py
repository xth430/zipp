"""zipp-view: the initial and the refined reconstruction of a ZIPP result in the browser (viser).

    zipp-view out/ [--gt sparse/0]

The 3D view switches between the two states: the same cameras and points move from where the initial reconstruction
puts them (gray) to where ZIPP puts them (orange).  The panel shows points of one image (white crosshair) and where the
cameras and depth before (gray) and after (orange) refinement project them in another image: the crosshair should lie on
the same detail.  --gt adds the cameras of a reference COLMAP model (teal), aligned to the result by a similarity
transform of the camera centers."""
import argparse
import functools
import json
import os
import time

import numpy as np

BEFORE, AFTER, REFERENCE = (190, 190, 190), (240, 113, 61), (42, 157, 176)      # RGB


def load(folder):
    """a result folder -> z (the arrays of result.npz), info, (before, after): dict(w2c, K (torch, lens coefficients inside),
    X (Q,3) world point of every query, NaN where undefined)"""
    from . import export
    z = dict(np.load(f'{folder}/result.npz'))
    z['paths'] = [os.path.join(folder, str(p)) for p in z['paths']]
    info = json.loads(str(z['info']))
    if info['camera'] == 'fisheye':
        raise SystemExit('zipp-view: pinhole and OpenCV cameras only')
    states = []
    for f in ('ff_', ''):
        xyz, i = export.points(z, initial=bool(f))
        X = np.full((len(z['query_view']), 3), np.nan)
        X[i] = xyz
        states.append(dict(w2c=z[f + 'w2c'], K=export.lens_K(z, f), X=X))
    return z, info, states


class Matches:
    """crops that compare the projections of query points before and after refinement"""
    def __init__(self, z, states):
        self.paths, self.view, self.px, self.states = z['paths'], z['query_view'], z['query_px'], states
        self.image = functools.lru_cache(8)(self.read)

    def project(self, state, j, q):
        """the query points q in image j -> pixels, NaN behind the camera"""
        import torch
        from . import cameras
        T = state['w2c'][j]
        Y = state['X'][q] @ T[:3, :3].T + T[:3, 3]
        p = cameras.proj_cam(torch.as_tensor(Y), state['K'][[j] * len(q)]).numpy()
        return np.where(Y[:, 2:] > 0, p, np.nan)

    def read(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return im.convert('RGB')

    def crop(self, i, p, r, size):
        """the (2r)^2 px around p, resized to size px; None at the image border"""
        from PIL import Image
        im = self.image(i)
        x, y = p + 0.5              # PIL puts the center of the first pixel at 0.5
        if not (r < x < im.width - r and r < y < im.height - r):          # also NaN
            return None
        return im.resize((size, size), Image.BICUBIC, box=(x - r, y - r, x + r, y + r))

    def partner(self, i):
        """the other image that sees most points of image i"""
        q = np.nonzero(self.view == i)[0]
        wh = 2 * self.states[1]['K'][:, :2, 2].numpy()
        n = np.zeros(len(self.paths))
        for j in range(len(n)):
            p = self.project(self.states[1], j, q)
            n[j] = -1 if j == i else ((p > 0) & (p < wh[j])).all(1).sum()
        return int(n.argmax())

    def select(self, i, j, r, rows):
        """up to `rows` textured points of image i, spread over it, that match in image j before or after refinement
        -> [(pixel in i, before in j, after in j)]"""
        def gray(im):
            return np.asarray(im.convert('L').resize((24, 24)), np.float64)

        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            return (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        q = np.nonzero(self.view == i)[0]
        cand = []
        for p in zip(self.px[q], *(self.project(s, j, q) for s in self.states)):
            c = [self.crop(v, x, r, 48) for v, x in zip((i, j, j), p)]
            if None in c:
                continue
            a, before, after = map(gray, c)
            if max(corr(a, before), corr(a, after)) > 0.8:
                gy, gx = np.gradient(a)                   # texture: the smaller eigenvalue of the structure tensor
                tex = np.linalg.eigvalsh([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]])[0]
                cand.append((tex, p))
        pick = []
        for _, p in sorted(cand, key=lambda x: -x[0]):
            if len(pick) < rows and all(np.linalg.norm(p[0] - o[0]) > 8 * r for o in pick):
                pick.append(p)
        return pick

    def figure(self, i, rows=4, size=200):
        """image (H,W,3) uint8 with rows of (point in image i, before, after in another image)"""
        from PIL import Image, ImageDraw, ImageFont
        j = self.partner(i)
        r = max(12, round(max(self.image(i).size) / 80))
        pick = self.select(i, j, r, rows)
        gap, top = 6, 28
        fig = Image.new('RGB', (3 * size + 2 * gap, top + max(1, len(pick)) * (size + gap)), (16, 16, 16))
        d = ImageDraw.Draw(fig)
        colors, titles = ((255, 255, 255), BEFORE, AFTER), (f'image {i}', f'image {j}, before', f'image {j}, after')
        for c in range(3):
            d.text((c * (size + gap) + 4, 3), titles[c], fill=colors[c], font=ImageFont.load_default(18))
            for n, p in enumerate(pick):
                x, y = c * (size + gap), top + n * (size + gap)
                fig.paste(self.crop((i, j, j)[c], p[c], r, size), (x, y))
                x, y = x + size // 2, y + size // 2
                for color, w in (((0, 0, 0), 5), (colors[c], 3)):         # a dark outline, visible on any image
                    for a, b in ((6, 30), (-30, -6)):
                        d.line((x + a, y, x + b, y), fill=color, width=w)
                        d.line((x, y + a, x, y + b), fill=color, width=w)
        return np.asarray(fig)


def quat(R):
    """(N,3,3) -> (N,4) wxyz"""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]


def align(c2w, ref):
    """reference cameras ref (N,4,4) moved to the cameras c2w by the similarity transform of their centers (Umeyama)
    -> the moved cameras, the median rotation error of c2w (deg)"""
    src, dst = ref[:, :3, 3], c2w[:, :3, 3]
    a, b = src - src.mean(0), dst - dst.mean(0)
    U, D, Vt = np.linalg.svd(b.T @ a / len(a))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = (D * S.diagonal()).sum() / (a ** 2).sum(1).mean()
    out = ref.copy()
    out[:, :3, :3] = R @ ref[:, :3, :3]
    out[:, :3, 3] = s * a @ R.T + dst.mean(0)
    c = (np.einsum('nij,nij->n', out[:, :3, :3], c2w[:, :3, :3]) - 1) / 2
    return out, float(np.median(np.degrees(np.arccos(c.clip(-1, 1)))))


def reference(folder, names, c2w):
    """a COLMAP model of the same images -> its cameras aligned to the refined ones, their images, a text with the
    rotation errors before and after refinement (c2w: the two states)"""
    from .colmap import qvec2rot, read_model
    w2c = {}
    for n, (q, t, *_) in read_model(folder)[1].items():
        w2c[n] = np.eye(4)
        w2c[n][:3] = np.c_[qvec2rot(q), t]
    if not set(names) & set(w2c):           # stored with other folders: match by file name
        names = [os.path.basename(n) for n in names]
        base = [os.path.basename(n) for n in w2c]
        if len(set(base)) < len(base) or len(set(names)) < len(names):
            raise SystemExit('--gt: the image names do not match, and the file names alone are not unique')
        w2c = dict(zip(base, w2c.values()))
    sel = [i for i, n in enumerate(names) if n in w2c]
    if len(sel) < 3:
        raise SystemExit(f'--gt: {len(sel)} of the {len(names)} images found in {folder}')
    ref = np.linalg.inv(np.stack([w2c[names[i]] for i in sel]))
    (_, before), (cams, after) = (align(c[sel], ref) for c in c2w)
    return cams, sel, (f'Median rotation error to the reference: {before:.3f}° before, **{after:.3f}°** after '
                       f'({len(sel)} images)')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='zipp-view', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('result', help='the output folder of zipp')
    ap.add_argument('--gt', metavar='DIR', help='a reference COLMAP model of the same images (.txt or .bin)')
    ap.add_argument('--host', default='localhost', help='0.0.0.0: also reachable from other machines (default: %(default)s)')
    ap.add_argument('--port', type=int, default=8080, help='(default: %(default)s)')
    a = ap.parse_args(argv)
    if not os.path.isfile(f'{a.result}/result.npz'):
        ap.error(f'{a.result}: no result.npz (give the output folder of zipp)')
    if a.gt and not any(os.path.exists(f'{a.gt}/images.{e}') for e in ('txt', 'bin')):
        ap.error(f'--gt {a.gt}: not a COLMAP model (no images.txt or images.bin)')
    try:
        import viser
    except ModuleNotFoundError:
        raise SystemExit('zipp-view needs viser: uv pip install viser') from None
    z, info, states = load(a.result)
    names = [str(n) for n in z['names']]
    keep = np.isfinite(states[0]['X']).all(1) & np.isfinite(states[1]['X']).all(1)      # points of both states
    c2w = [np.linalg.inv(s['w2c']) for s in states]
    origin = c2w[1][:, :3, 3].mean(0)
    for s in c2w:
        s[:, :3, 3] -= origin
    xyz = [(s['X'][keep] - origin).astype(np.float32) for s in states]
    wxyz = [quat(c[:, :3, :3]) for c in c2w]
    wxyz[0] *= np.where((wxyz[0] * wxyz[1]).sum(1, keepdims=True) < 0, -1, 1)            # the short way around

    centers = c2w[1][:, :3, 3]
    scale = float(np.median(np.linalg.norm(centers - np.median(centers, 0), axis=1))) or 1.0       # of the cameras
    look = np.median(xyz[1], 0)
    dist = float(np.median(np.linalg.norm(xyz[1] - look, axis=1)))                                  # of the points
    up = -c2w[1][:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    ahead = look - centers.mean(0)          # the first view: behind and above the cameras, toward the points
    ahead = ahead - (ahead @ up) * up
    ahead /= np.linalg.norm(ahead) + 1e-9

    server = viser.ViserServer(host=a.host, port=a.port, verbose=False)
    server.gui.configure_theme(control_width='large', dark_mode=True, brand_color=AFTER)
    server.scene.set_up_direction(up)
    server.initial_camera.position = look - 1.8 * dist * ahead + 0.9 * dist * up
    server.initial_camera.look_at = look
    cloud = server.scene.add_point_cloud('/points', xyz[0], z['query_rgb'][keep], point_size=0.004 * dist,
                                         point_shape='circle')

    def frustum(name, i, q, p, color):
        K = z['K'][i]
        w, h = 2 * (K[:2, 2] + 0.5)         # the image size, from the principal point (display only)
        return server.scene.add_camera_frustum(name, fov=2 * np.arctan(h / (2 * K[1, 1])), aspect=w / h,
                                               scale=0.08 * scale, thickness=0.002 * scale, color=color, wxyz=q,
                                               position=p)
    cams = [frustum(f'/cameras/{i}', i, wxyz[0][i], c2w[0][i, :3, 3], BEFORE) for i in range(len(names))]

    e = info['reproj_px']
    server.gui.add_markdown(f'Median reprojection error: {e["initial"]:.2f} px before, **{e["refined"]:.2f} px** after '
                            '(long side scaled to 518 px)')
    if a.gt:
        ref, sel, text = reference(a.gt, names, c2w)
        server.gui.add_markdown(text)
        gt = [frustum(f'/reference/{i}', i, q, T[:3, 3], REFERENCE) for i, q, T in zip(sel, quat(ref[:, :3, :3]), ref)]
    before = info['init']
    show = server.gui.add_button_group('Show', (before, 'ZIPP'))
    auto = server.gui.add_checkbox('Switch every 2 s', True)
    show_cams = server.gui.add_checkbox('Cameras (gray: before, orange: after)', True)
    show_cams.on_update(lambda _: [setattr(f, 'visible', show_cams.value) for f in cams])
    if a.gt:
        show_gt = server.gui.add_checkbox('Reference cameras (teal)', True)
        show_gt.on_update(lambda _: [setattr(f, 'visible', show_gt.value) for f in gt])
    if 'query_gs_px' in z:
        server.gui.add_markdown('No image comparison with `--rolling-shutter`: the refined cameras are those of a global shutter')
    elif all(map(os.path.exists, z['paths'])):
        matches = Matches(z, states)
        with server.gui.add_folder('Same point in two images'):
            pick = server.gui.add_slider('Image', 0, len(names) - 1, 1, 0)
            crops = server.gui.add_image(matches.figure(0), label='')

        @pick.on_update
        def _(_):
            i = pick.value
            fig = matches.figure(i)
            if i == pick.value:         # the slider has not moved on meanwhile
                crops.image = fig
    else:
        server.gui.add_markdown('No image comparison: the images are not where `result.npz` expects them, relative to its folder')
    size = server.gui.add_slider('Point size', 0.2, 5.0, 0.1, 1.0)
    size.on_update(lambda _: setattr(cloud, 'point_size', 0.004 * dist * size.value))
    state = dict(t=0., target=0., switched=time.time())           # t: 0 = before, 1 = after

    @show.on_click
    def _(event):
        auto.value = False
        state['target'] = float(event.target.value == 'ZIPP')

    port = server.get_port()            # another one if a.port is taken
    print(f'zipp-view: open http://localhost:{port} (on a remote machine: ssh -L {port}:localhost:{port} <host>)',
          flush=True)
    try:
        while True:
            if auto.value and time.time() - state['switched'] > 2:
                state.update(target=1 - state['target'], switched=time.time())
            if state['t'] != state['target']:
                state['t'] += float(np.clip(state['target'] - state['t'], -0.06, 0.06))
                s = 0.5 - 0.5 * np.cos(np.pi * state['t'])       # ease in and out
                cloud.points = (1 - s) * xyz[0] + s * xyz[1]
                q = (1 - s) * wxyz[0] + s * wxyz[1]
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                p = (1 - s) * c2w[0][:, :3, 3] + s * c2w[1][:, :3, 3]
                color = tuple(round((1 - s) * b + s * c) for b, c in zip(BEFORE, AFTER))
                with server.atomic():
                    for i, f in enumerate(cams):
                        f.wxyz, f.position, f.color = q[i], p[i], color
            time.sleep(1 / 30)
    except KeyboardInterrupt:       # Ctrl+C stops the viewer
        pass


if __name__ == '__main__':
    main()
