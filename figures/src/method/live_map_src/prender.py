"""Point-splat renderer for the atlas (z-buffered squares), light background."""
import numpy as np
from PIL import Image
A = "/media/lairlab/exos/pi-atlas/supermap/reconstruction_v9/viewer_assets/atlas/"
def load(objects=False):
    p = np.fromfile(A + "scene.bin", np.float32).reshape(-1, 3); c = np.fromfile(A + "colors.bin", np.uint8).reshape(-1, 3)
    return p.astype(np.float64), c
def lookat(eye, tgt, up=(0, 0, 1)):
    eye, tgt = np.array(eye, float), np.array(tgt, float)
    z = tgt - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z]), eye
def render(p, c, eye, tgt, W=1200, H=750, f=0.9, ps=3, bg=(250, 250, 248), zmax=None):
    R, e = lookat(eye, tgt); q = (p - e) @ R.T
    k = q[:, 2] > 0.1; q, cc = q[k], c[k]
    F = f * W; u = (F * q[:, 0] / q[:, 2] + W / 2).astype(int); v = (F * q[:, 1] / q[:, 2] + H / 2).astype(int)
    o = np.argsort(-q[:, 2]); u, v, cc, z = u[o], v[o], cc[o], q[o, 2]
    img = np.zeros((H, W, 3), np.uint8); img[:] = bg
    s = np.maximum(1, (ps * 2.5 / z)).astype(int).clip(1, 8)
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            m = (np.abs(dx) <= s // 2) & (np.abs(dy) <= s // 2)
            uu, vv = u[m] + dx, v[m] + dy; ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[ok], uu[ok]] = cc[m][ok]
    return img, (R, e, F, W, H)
def project(P, cam):
    R, e, F, W, H = cam; q = (np.atleast_2d(P) - e) @ R.T
    return np.c_[F * q[:, 0] / q[:, 2] + W / 2, F * q[:, 1] / q[:, 2] + H / 2]
