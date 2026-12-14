"""Paper figure, step 3: corner view of the segmented kitchen splat as a clean cut-away room, with YOR holding a pepper.

Per pixel (wall-aligned coordinates u, v, z; see figure_kitchen_splat.py and figure_proxy.py):
  - outside the room box (beyond the walls, above the wall cut, below/beside the floor slab): white -> straight edges;
  - blurry zones the handheld scan barely saw (walls above ~1.9 m, fridge and cupboard tops, the outer floor band, holes):
    clean proxy surfaces (fitted planes/boxes, colours from the sharp parts, real floor texture), soft blends;
  - everything else: the splat as rendered (unchanged).
Then the YOR render (sim/figure_robot_render.py, envs/sophia) by depth, with a soft contact shadow. Supersampled --ss x.
Runs in envs/splat:
  envs/splat/bin/python mobipi_port/real/figure_kitchen_compose.py --out outputs/fig/kitchen_yor.png
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = "/home/lairlab/projects/baselines_pi_atlas"
sys.path.insert(0, ROOT)
from mobipi_port.real.figure_proxy import build_faces, in_poly, raycast, segments, wall_v_at  # noqa: E402
from mobipi_port.real.splat_renderer import SplatRenderer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=os.path.join(ROOT, "data/splats/fig_kitchen"))
ap.add_argument("--out", default=os.path.join(ROOT, "outputs/fig/kitchen_yor.png"))
ap.add_argument("--size", type=int, nargs=2, default=[2400, 1600])
ap.add_argument("--ss", type=int, default=2, help="supersampling factor")
ap.add_argument("--yaw", type=float, default=20.95)
ap.add_argument("--eye", type=float, nargs=3, default=[-1.2, 2.8, 3.6], help="camera (u, v, z), wall-aligned m")
ap.add_argument("--target", type=float, nargs=3, default=[-2.1, 6.4, 0.7])
ap.add_argument("--focal", type=float, default=0.95, help="focal length / image width")
ap.add_argument("--robot", type=float, nargs=3, default=[-3.3, 5.5, 0.0], help="robot (u, v, yaw deg relative to the wall axis)")
ap.add_argument("--no-robot", action="store_true")
ap.add_argument("--state", default="/home/lairlab/paper_writing/PiAtlas_RSS27_ExtendedAbstract/figures/src/method/splat/s17_state37.npy")
ap.add_argument("--grip", type=float, default=1.0)
ap.add_argument("--unit", type=float, nargs=3, default=None, help="proxy drawer unit: front-centre u v, drawer opening")
ap.add_argument("--lift", type=float, default=0.3, help="m; the Sophia model's column shows a gap above ~0.4 m")
ap.add_argument("--hand", type=float, nargs=3, default=None, help="right gripper offset from the real pick pose (base frame, m; old: 0.15 0 0.5)")
ap.add_argument("--mirror-arm", action="store_true", help="right arm posed as the mirror image of the left arm")
ap.add_argument("--clean-base", action="store_true", help="neutral colours on the robot base")
ap.add_argument("--shadow", type=float, default=0.35, help="contact shadow darkness (0 = off)")
ap.add_argument("--wall-clean", type=float, nargs=2, default=[1.9, 2.05], help="z band where walls blend into the clean surface")
ap.add_argument("--floor-clean", type=float, nargs=2, default=[0.12, 0.45], help="distance from the floor edge where it blends")
ap.add_argument("--floor-open", type=float, nargs=2, default=[0.7, 1.2],
                help="distance from the back wall beyond which the open floor uses the clean texture (scan kept near furniture)")
ap.add_argument("--clean-tops", action="store_true",
                help="replace the fridge top (and its clutter) and the cupboard top by clean fitted faces (off: the splat as scanned)")
ap.add_argument("--erase-wall", type=float, nargs="*", default=[-1.76, -1.43, 1.48, 2.16, 7.3],
                help="u0 u1 z0 z1 v ...: paint wall Gaussians in these rectangles (within 12 cm of the plane v) the surrounding wall "
                     "colour (default: the tag poster and the small sign above the coffee machine)")
ap.add_argument("--straight-floor", action="store_true", help="with --no-proxy: cut the floor along the room box edges")
ap.add_argument("--wardrobe-top", action="store_true", help="with --box-sides: flat fitted top face on the wardrobe")
ap.add_argument("--tint", nargs="*", default=["box=-2.985,-2.05,6.25,7.8,0.04,1.76:0.62,0.40,0.92", "174:0.30,0.62,1.0"],
                help="ids:r,g,b or box=u0,u1,v0,v1,z0,z1:r,g,b ... light transparent colour overlays (default: fridge box purple, coffee machine blue)")
ap.add_argument("--tint-strength", type=float, default=0.42)
ap.add_argument("--rgba-out", default=None, help="also write a PNG with a transparent background (--no-proxy)")
ap.add_argument("--box-sides", action="store_true", help="with --no-proxy: straight left end and wardrobe box side")
ap.add_argument("--no-proxy", action="store_true", help="splat only (old look)")
ap.add_argument("--fit", type=float, default=0.93, help="auto-frame: the room box fills this share of the frame (0 = use --focal)")
ap.add_argument("--bake-clean", type=float, nargs=2, default=[2.05, 2.2], help="z band where baked wall textures blend to clean wall")
ap.add_argument("--floor-patches", type=float, nargs="*", default=[-3.6, -3.0, 5.9, 6.45],
                help="u0 u1 v0 v1 ... floor rectangles replaced by clean floor (floor tag)")
args = ap.parse_args()

edit = json.load(open(os.path.join(args.run, "figure_edit.json")))["args"]
u0, u1 = edit["u"]
v0 = edit["v"][0]
ztop = edit["ztop"]
poly = np.reshape(edit["poly"], (-1, 2)) if edit.get("poly") else None  # splat cropped to a (u, v) polygon (lab views)
a = np.radians(args.yaw)
Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])  # uvz -> world
w = lambda u, v, z=0.0: Rz @ np.array([u, v, z])


def lookat(eye, target, up=(0, 0, 1.0)):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


Wo, Ho = args.size
W, H = Wo * args.ss, Ho * args.ss
f = args.focal * W
c2w = lookat(w(*args.eye), w(*args.target))
if args.fit > 0:  # look at the angular centre of the room box and zoom so it fills --fit of the frame
    segs = segments(u0, u1)
    corners = [(pu, pv, pz) for pu, pv in poly for pz in (0.0, ztop)] if poly is not None else [(u0, v0, -0.12), (u1, v0, -0.12), (u0, v0, 0), (u1, v0, 0), (u0, segs[0][2] + 0.12, ztop), (u1, segs[-1][2] + 0.12, ztop),
               (u0, v0, 0.0), (u1, segs[-1][2], 0)] + [(us, v + 0.12, ztop) for us, ue, v in segs]
    Cw = np.array([w(*c) for c in corners])
    for _ in range(3):
        pc = (Cw - c2w[:3, 3]) @ c2w[:3, :3]
        xn, yn = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
        d = c2w[:3, :3] @ np.array([(xn.max() + xn.min()) / 2, (yn.max() + yn.min()) / 2, 1.0])
        c2w = lookat(c2w[:3, 3], c2w[:3, 3] + d)
    pc = (Cw - c2w[:3, 3]) @ c2w[:3, :3]
    xn, yn = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
    f = args.fit * min(W / (xn.max() - xn.min()), H / (yn.max() - yn.min()))
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
rx, ry = w(args.robot[0], args.robot[1])[:2]
ryaw = a + np.radians(args.robot[2])
out_dir = os.path.dirname(os.path.abspath(args.out))
os.makedirs(out_dir, exist_ok=True)
cam = {"c2w": c2w.tolist(), "K": K.tolist(), "width": W, "height": H, "robot_pose": [float(rx), float(ry), float(ryaw)],
       "args": vars(args)}
cam_path = os.path.join(out_dir, "camera.json")
json.dump(cam, open(cam_path, "w"), indent=1)

R = SplatRenderer(os.path.join(args.run, "splat.pt"))
_objdir = json.load(open(os.path.join(args.run, "figure_edit.json")))["args"]["objects"]
g_inst = np.load(os.path.join(_objdir, "gauss_instance.npy"))[np.load(os.path.join(args.run, "source_index.npy"))]
upm = json.load(open(os.path.join(args.run, "scale.json")))["units_per_metre"]
if args.box_sides:  # loose splat on the floor at the wardrobe's front-right foot
    import torch
    _gu = (R.means[:, 0] * np.cos(a) + R.means[:, 1] * np.sin(a)) / upm
    _gv = (-R.means[:, 0] * np.sin(a) + R.means[:, 1] * np.cos(a)) / upm
    _gz = R.means[:, 2] / upm
    junk = (_gu > -0.35) & (_gv > 5.6) & (_gv < 6.55) & (_gz > 0.012) & (_gz < 0.8)
    keep = ~junk
    R.means, R.quats, R.scales, R.opac, R.colors = R.means[keep], R.quats[keep], R.scales[keep], R.opac[keep], R.colors[keep]
    g_inst = g_inst[keep.cpu().numpy()]
    print(f"[fig] dropped {int(junk.sum())} Gaussians at the wardrobe foot", flush=True)
if args.no_proxy and args.floor_patches:  # floor tag(s): floor Gaussians there take the surrounding floor colour
    import torch
    _gu = (R.means[:, 0] * np.cos(a) + R.means[:, 1] * np.sin(a)) / upm
    _gv = (-R.means[:, 0] * np.sin(a) + R.means[:, 1] * np.cos(a)) / upm
    _gz = R.means[:, 2] / upm
    for fu0, fu1, fv0, fv1 in np.reshape(args.floor_patches, (-1, 4)):
        inside = (_gu > fu0 - 0.15) & (_gu < fu1 + 0.15) & (_gv > fv0 - 0.15) & (_gv < fv1 + 0.05) & (_gz < 0.10)
        ring = (_gu > fu0 - 0.4) & (_gu < fu1 + 0.4) & (_gv > fv0 - 0.4) & (_gv < fv1 + 0.1) & ~inside & (torch.abs(_gz) < 0.03) & (R.opac > 0.5)
        R.colors[inside, 0] = R.colors[ring, 0].median(0).values
        R.colors[inside, 1:] = 0
        print(f"[fig] floor patch: {int(inside.sum())} Gaussians recoloured", flush=True)
if args.erase_wall:
    import torch
    _gu = (R.means[:, 0] * np.cos(a) + R.means[:, 1] * np.sin(a)) / upm
    _gv = (-R.means[:, 0] * np.sin(a) + R.means[:, 1] * np.cos(a)) / upm
    _gz = R.means[:, 2] / upm
    for eu0, eu1, ez0, ez1, ev in np.reshape(args.erase_wall, (-1, 5)):
        near = torch.abs(_gv - ev) < 0.12
        inside = near & (_gu > eu0) & (_gu < eu1) & (_gz > ez0) & (_gz < ez1)
        ring = near & (_gu > eu0 - 0.25) & (_gu < eu1 + 0.25) & (_gz > ez0 - 0.1) & (_gz < ez1 + 0.1) & ~inside & (R.opac > 0.5)
        dc = R.colors[ring, 0].median(0).values  # plain wall around the poster (SH DC)
        R.colors[inside, 0] = dc
        R.colors[inside, 1:] = 0
        print(f"[fig] erased {int(inside.sum())} wall Gaussians at u {eu0}..{eu1} z {ez0}..{ez1}", flush=True)


def splat_render(T, Kc, w_, h_):
    Ts = T.copy()
    Ts[:3, 3] *= upm  # the renderer works in splat units
    r = R.render(Ts, Kc, w_, h_)
    return r["rgb"].astype(np.float32) / 255, r["alpha"], r["depth"] / upm


cs, alpha, zs = splat_render(c2w, K, W, H)
tints = []
if args.tint:  # visibility of each tinted object: render a copy whose colour is 1 on the object and 0 elsewhere (occlusion kept)
    import torch
    C0 = 0.28209479177387814
    col_bak = R.colors
    for spec in args.tint:
        ids, rgb_ = spec.split(":")
        if ids.startswith("box="):  # the fridge segment misses part of its front: select by its measured box instead
            bu0, bu1, bv0, bv1, bz0, bz1 = map(float, ids[4:].split(","))
            gu_ = (R.means[:, 0] * np.cos(a) + R.means[:, 1] * np.sin(a)) / upm
            gv_ = (-R.means[:, 0] * np.sin(a) + R.means[:, 1] * np.cos(a)) / upm
            gz_ = R.means[:, 2] / upm
            on = (gu_ > bu0) & (gu_ < bu1) & (gv_ > bv0) & (gv_ < bv1) & (gz_ > bz0) & (gz_ < bz1)
        else:
            on = torch.from_numpy(np.isin(g_inst, [int(x) for x in ids.split(",")])).to(R.colors.device)
        cm = torch.zeros_like(col_bak)
        cm[:, 0, :] = (0.0 - 0.5) / C0
        cm[on, 0, :] = (1.0 - 0.5) / C0
        R.colors = cm
        mv, _, _ = splat_render(c2w, K, W, H)
        tints.append((mv[..., 0].reshape(-1).clip(0, 1), np.array([float(x) for x in rgb_.split(",")], np.float32)))
        print(f"[fig] tint {ids}: {int(on.sum())} Gaussians", flush=True)
    R.colors = col_bak
ys, xs = np.mgrid[0:H, 0:W]
dcam = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones((H, W))], -1).reshape(-1, 3)
dlen = np.linalg.norm(dcam, axis=1)
dirs = (dcam / dlen[:, None]) @ (Rz.T @ c2w[:3, :3]).T  # unit rays in uvz
eye = Rz.T @ c2w[:3, 3]
ts = (zs.reshape(-1) * dlen).astype(np.float32)  # splat z-depth -> distance along the ray
a_ = alpha.reshape(-1)
csf = cs.reshape(-1, 3)

cov = None
if args.no_proxy:
    img = csf + (1 - a_[:, None])
    cov = a_.astype(np.float32).copy()  # coverage (alpha) for the transparent-background output
    if args.floor_patches:  # the tag left thin spots in the splat: show floor colour (not the white background) through them
        tf_ = np.where(dirs[:, 2] < -1e-6, -eye[2] / np.minimum(dirs[:, 2], -1e-6), np.inf)
        Pf_ = eye + np.where(np.isfinite(tf_), tf_, 0)[:, None] * dirs
        for fu0, fu1, fv0, fv1 in np.reshape(args.floor_patches, (-1, 4)):
            pm = np.isfinite(tf_) & (Pf_[:, 0] > fu0 - 0.15) & (Pf_[:, 0] < fu1 + 0.15) & (Pf_[:, 1] > fv0 - 0.15) & \
                 (Pf_[:, 1] < fv1 + 0.05) & (ts > tf_ - 0.1)
            ringp = np.isfinite(tf_) & (Pf_[:, 0] > fu0 - 0.5) & (Pf_[:, 0] < fu1 + 0.5) & (Pf_[:, 1] > fv0 - 0.5) & ~pm & (a_ > 0.97)
            fc = np.median(csf[ringp] / a_[ringp, None], 0)
            img[pm] = csf[pm] + (1 - a_[pm, None]) * fc[None]
            cov[pm] = 1.0
    if args.straight_floor:  # straight floor edges (front, left, right): white where the floor plane lies outside the room box,
        # unless the splat there is something standing inside the box (walls, fridge... seen past the edge); top left as rendered
        tf = np.where(dirs[:, 2] < -1e-6, -eye[2] / np.minimum(dirs[:, 2], -1e-6), np.inf)
        Pf = eye + np.where(np.isfinite(tf), tf, 0)[:, None] * dirs
        Ps = eye + np.where(np.isfinite(ts), ts, 0)[:, None] * dirs
        if poly is not None:  # floor cut along the polygon; anything standing inside it (walls, desks seen past the edge) kept
            floor_out = np.isfinite(tf) & ~in_poly(Pf[:, 0], Pf[:, 1], poly)
            standing = (a_ > 0.3) & (Ps[:, 2] > 0.15) & in_poly(Ps[:, 0], Ps[:, 1], poly)
        else:
            floor_out = np.isfinite(tf) & ((Pf[:, 0] < u0) | (Pf[:, 0] > u1) | (Pf[:, 1] < v0))
            standing = (a_ > 0.3) & (Ps[:, 0] > u0) & (Ps[:, 0] < u1) & (Ps[:, 2] > 0.15) & \
                       (Ps[:, 1] > wall_v_at(Ps[:, 0], u0, u1) - 1.0)  # real things here stand within 1 m of the back wall; haze beyond
        cut = floor_out & ~standing
        from scipy.ndimage import binary_fill_holes  # noisy splat depth punches holes into the wardrobe/door: keep enclosed ones
        cut = ~binary_fill_holes(~cut.reshape(H, W)).reshape(-1)
        img[cut] = 1.0
        cov[cut] = 0.0
        print(f"[fig] straight floor edges: {int(cut.sum())} px whitened", flush=True)
    if args.box_sides:  # straight left end (left of the left doors) and the wardrobe as a box with a straight cut right side
        from mobipi_port.real.figure_proxy import LEFT_WALL_V
        faces_ = build_faces((u0, u1, v0), ztop=ztop)
        nm = [fc.name for fc in faces_]
        side = np.zeros(H * W, bool)
        fid_all = np.empty(H * W, np.int16)
        prgb_all = np.empty((H * W, 3), np.float32)
        Pp_all = np.empty((H * W, 3), np.float32)
        for s0 in range(0, H * W, 200 * W):
            sl = slice(s0, min(s0 + 200 * W, H * W))
            _, fid_all[sl], Pp_all[sl], prgb_all[sl] = raycast(faces_, eye, dirs[sl], seed=s0)
        Ps = eye + np.where(np.isfinite(ts), ts, 0)[:, None] * dirs
        # left: rays crossing the plane u = u0 in front of the wall (v < wall face), between floor and wall top, with nothing
        # opaque before that crossing -> outside the room
        with np.errstate(divide="ignore", invalid="ignore"):
            tl = (u0 - eye[0]) / dirs[:, 0]
        Pl = eye + np.where(np.isfinite(tl) & (tl > 0), tl, 0)[:, None] * dirs
        left = (tl > 0) & (Pl[:, 1] < LEFT_WALL_V) & (Pl[:, 2] > -0.01) & (Pl[:, 2] < ztop)  # only the robot (added later) could stand there
        # right: same with the plane u = u1 up to the wardrobe top (cupboard front v 6.53, top 2.10)
        cu_v, cu_z = 6.53, 2.10
        with np.errstate(divide="ignore", invalid="ignore"):
            tr_ = (u1 - eye[0]) / dirs[:, 0]
        Pr = eye + np.where(np.isfinite(tr_) & (tr_ > 0), tr_, 0)[:, None] * dirs
        right = (tr_ > 0) & (Pr[:, 1] < 7.3) & (Pr[:, 2] > -0.01) & (Pr[:, 2] < ztop) & ~((Pr[:, 1] >= cu_v) & (Pr[:, 2] < cu_z))
        img[left | right] = 1.0
        cov[left | right] = 0.0
        # thin or missing splat along those edges: lay the splat over the plain surface behind it (wall left of the doors,
        # wardrobe front/top) so the outline stays solid up to the straight line
        backfill = np.isin(fid_all, [nm.index(k) for k in ["wall0", "end_l", "cup_front", "end_r"]
                                     + (["cup_top"] if args.wardrobe_top else [])]) & ~(left | right)
        wall_c = np.median(csf[(a_ > 0.95) & (fid_all == nm.index("wall0"))] / a_[(a_ > 0.95) & (fid_all == nm.index("wall0"))][:, None], 0)
        cup_c = np.median(csf[(a_ > 0.95) & (fid_all == nm.index("cup_front"))] / a_[(a_ > 0.95) & (fid_all == nm.index("cup_front"))][:, None], 0)
        isw = np.isin(fid_all, [nm.index("wall0"), nm.index("end_l")])
        base_c = np.where(isw[:, None], wall_c[None], cup_c[None])
        shade = np.where(fid_all == nm.index("cup_top"), 1.03, np.where(np.isin(fid_all, [nm.index("end_l"), nm.index("end_r")]), 0.85, 1.0))
        bf = backfill & (a_ < 0.98)
        img[bf] = csf[bf] + (1 - a_[bf, None]) * (base_c[bf] * shade[bf, None])
        cov[bf] = 1.0
        # wardrobe top: a clean flat face (box look; the scan barely saw it)
        top = (fid_all == nm.index("cup_top")) & args.wardrobe_top
        fr = fid_all == nm.index("cup_front")  # its top strip (streaky in the scan) blends into the plain front colour
        wtop = smooth(Pp_all[fr, 2], 1.90, 2.04)[:, None]
        img[fr] = (1 - wtop) * img[fr] + wtop * cup_c[None]
        cov[top] = 1.0
        img[top] = np.clip(np.minimum(cup_c[None] * 1.10, 0.97) + np.random.default_rng(3).normal(0, 0.006, (int(top.sum()), 3)), 0, 1)
        # wardrobe cut side and the wall end beside it: flat box faces (the cube look)
        cube = np.isin(fid_all, [nm.index("cup_right"), nm.index("end_r")])
        img[cube] = prgb_all[cube]
        print(f"[fig] box sides: left {int(left.sum())} right {int(right.sum())} cube {int(cube.sum())} px", flush=True)
    t_final = np.where(a_ > 0.5, ts, np.inf)
    floor_pt = None
else:
    # floor texture: procedural concrete with the scan's floor colour and variation (no tiling repeats, no smears)
    from scipy.ndimage import gaussian_filter
    tex_m, tex_px = 4.0, 2048
    rng = np.random.default_rng(7)
    base = np.array([0.40, 0.392, 0.352])  # median of well-observed floor Gaussians (0.386, 0.379, 0.337), lifted to the render
    n = np.zeros((tex_px, tex_px))
    for amp, sig in ((0.022, 90), (0.014, 25), (0.009, 6)):
        g = gaussian_filter(rng.normal(0, 1, (tex_px, tex_px)), sig, mode="wrap")
        n += amp * g / g.std()
    floor_tex = np.clip(base[None, None] * (1 + n[..., None]) + rng.normal(0, 0.008, (tex_px, tex_px, 1)), 0, 1).astype(np.float32)
    Image.fromarray((floor_tex[:512, :512] * 255).astype(np.uint8)).save(os.path.join(out_dir, "floor_texture.png"))
    # bake the door-side wall segments from frontal near-orthographic renders (sharp; the corner view sees them edge-on)
    from scipy.ndimage import gaussian_filter
    textures, res = {}, 0.003
    wall_rgb = np.array([0.80, 0.79, 0.74])

    import torch
    gu = (R.means[:, 0] * np.cos(a) + R.means[:, 1] * np.sin(a)) / upm  # Gaussian centres, wall-aligned (m)
    gv = (-R.means[:, 0] * np.sin(a) + R.means[:, 1] * np.cos(a)) / upm
    gz = R.means[:, 2] / upm

    def bake(us, ue, v, z1, fill, clean_band=None, dechroma=False, slab_m=0.12, exclude_u=(), exclude_box=()):
        """Frontal near-orthographic render of the plane v (u in [us, ue], z in [0, z1]); rows from the top. Only Gaussians
        within slab_m of the plane are rendered, so whatever stands in front of it (fridge, appliances) cannot leak in."""
        tw, th = int((ue - us) / res), int(z1 / res)
        dist = 20.0
        Tb = np.eye(4)
        Tb[:3, 0], Tb[:3, 1], Tb[:3, 2] = Rz @ [1, 0, 0], Rz @ [0, 0, -1], Rz @ [0, 1, 0]
        Tb[:3, 3] = w((us + ue) / 2, v - dist, z1 / 2) * upm
        fb = dist / res
        keep = (torch.abs(gv - v) < slab_m) & (gu > us - 0.05) & (gu < ue + 0.05)
        for eu0, eu1 in exclude_u:  # e.g. the fridge's footprint on the recess wall (its top clutter touches the wall)
            keep &= ~((gu > eu0) & (gu < eu1))
        for bu0, bu1, bv1, bz0, bz1 in exclude_box:  # clutter standing against the wall (u range, in front of v, z range)
            keep &= ~((gu > bu0) & (gu < bu1) & (gv < bv1) & (gz > bz0) & (gz < bz1))
        sub = SplatRenderer.__new__(SplatRenderer)
        sub.__dict__.update(R.__dict__)
        sub.means, sub.quats, sub.scales, sub.opac, sub.colors = (R.means[keep], R.quats[keep], R.scales[keep], R.opac[keep],
                                                                  R.colors[keep])
        rb = sub.render(Tb, np.array([[fb, 0, tw / 2], [0, fb, th / 2], [0, 0, 1.0]]), tw, th)
        brgb, ba = rb["rgb"].astype(np.float32) / 255, rb["alpha"]
        # fill what the bake did not cover from the surrounding surface (normalised blur), not with a flat colour
        good = ba > 0.9
        if good.sum() > 100:
            fill = np.median(brgb[good] / np.maximum(ba[good][:, None], 1e-3), 0)
        num = np.stack([gaussian_filter(brgb[..., c], 40) for c in range(3)], -1)
        den = gaussian_filter(ba, 40)[..., None]
        smooth_fill = np.where(den > 0.05, num / np.maximum(den, 1e-3), fill)
        smooth_fill = np.where(den > 0.05, smooth_fill, fill)
        tex = brgb + (1 - ba[..., None]) * smooth_fill
        if exclude_box:  # wall never seen behind the removed clutter: plain wall colour, feathered
            cols = us + (np.arange(tw) + 0.5) * res
            rows = z1 - (np.arange(th) + 0.5) * res
            hole = np.zeros((th, tw), np.float32)
            patch = tex.copy()
            for bu0, bu1, bv1, bz0, bz1 in exclude_box:
                rr = np.flatnonzero((rows > bz0) & (rows < bz1))
                cc = np.flatnonzero((cols > bu0) & (cols < bu1))
                if len(rr) == 0 or len(cc) == 0:
                    continue
                c0, c1 = max(cc[0] - 6, 0), min(cc[-1] + 6, tw - 1)
                left = np.median(tex[rr, max(c0 - 30, 0):c0 + 1], 1)  # each row: wall left / right of the hole (median:
                right = np.median(tex[rr, c1:min(c1 + 31, tw)], 1)     # robust to small marks like the tape roll)
                t_ = np.linspace(0, 1, c1 - c0 + 1)[None, :, None]
                patch[rr[0]:rr[-1] + 1, c0:c1 + 1] = (1 - t_) * left[:, None] + t_ * right[:, None]
                hole[rr[0]:rr[-1] + 1, c0:c1 + 1] = 1
            hole = gaussian_filter(hole, 4)[..., None]
            tex = (1 - hole) * tex + hole * patch
        bake.medians.append(fill)
        if dechroma:  # remnants of removed coloured objects (extinguisher, exit sign) on plain wall -> wall colour
            chroma = tex.max(-1) - tex.min(-1)
            m = gaussian_filter((chroma > 0.10).astype(np.float32), 6)[..., None].clip(0, 1)
            tex = (1 - m) * tex + m * fill
        if clean_band is not None:
            wc = smooth(np.linspace(z1, 0, th)[:, None, None], *clean_band)
            tex = (1 - wc) * tex + wc * fill
        return np.clip(tex, 0, 1).astype(np.float32)

    bake.medians = []
    segs_ = segments(u0, u1)
    for i, (us, ue, v) in enumerate(segs_):
        if i == 0:
            continue  # narrow plain strip left of the door: flat wall (its bake is mostly streaks)
        last = i == len(segs_) - 1
        excl = (((-3.02, -2.06),) if args.clean_tops else ()) + ((-0.9, u1 + 0.1),) if last else ()
        textures[f"wall{i}"] = bake(us, ue, v, ztop, wall_rgb, args.bake_clean, dechroma=(i != 1), exclude_u=excl,
                                    slab_m=0.2 if last else 0.12,  # i = 1: the door
                                    exclude_box=((-1.75, -0.85, 7.26, 0.965, 1.5),) if last else ())
        if i == 2:
            wall_rgb = np.array(bake.medians[-1])  # plain-wall colour as rendered: used for every flat wall face
    textures["fridge_front"] = bake(-2.97, -2.11, 6.47, 1.78, np.array([0.60, 0.60, 0.58]), (1.70, 1.76))
    textures["cup_front"] = bake(-0.88, 0.30, 6.53, 2.10, np.array([0.86, 0.86, 0.83]), (1.95, 2.08))
    for k, t in textures.items():
        Image.fromarray((t * 255).astype(np.uint8)).save(os.path.join(out_dir, f"bake_{k}.png"))
    faces = build_faces((u0, u1, v0), ztop=ztop, textures=textures, wall_rgb=tuple(wall_rgb), cap_rgb=tuple(np.minimum(wall_rgb * 1.1, 1)))
    baked = np.array([fc.tex is not None for fc in faces] + [False])
    n_seg = len(segments(u0, u1))
    always = np.array([fc.name in [f"wall{i}" for i in range(n_seg - 1)] + ["fridge_front", "cup_front"] + (["cup_top", "fridge_top"] if args.clean_tops else [])
                       or fc.kind in ("cap", "slab", "cut") for fc in faces] + [False])
    f_n = np.array([fc.n for fc in faces] + [[0, 0, 1.0]])
    f_o = np.array([fc.o for fc in faces] + [[0, 0, 0.0]])
    names = [fc.name for fc in faces]
    kinds = np.array([fc.kind for fc in faces] + ["none"])
    img = np.empty((H * W, 3), np.float32)
    t_final = np.empty(H * W, np.float32)
    floor_pt = np.full((H * W, 3), np.nan, np.float32)
    fridge_fp = (-3.02, -2.06, 6.42, 7.45, 1.66, 1.76)
    step = 200 * W
    for s0 in range(0, H * W, step):
        sl = slice(s0, min(s0 + step, H * W))
        d = dirs[sl]
        tp, fid, Pp, prgb = raycast(faces, eye, d, floor_tex=floor_tex, tex_m=tex_m, seed=s0)
        kind = kinds[fid]  # fid -1 -> "none"
        Ps = eye + np.where(np.isfinite(ts[sl]), ts[sl], 0)[:, None] * d
        al = a_[sl]
        valid = al > 0.3
        wall_v = wall_v_at(Ps[:, 0], u0, u1)
        outside = (Ps[:, 0] < u0 - 0.02) | (Ps[:, 0] > u1 + 0.02) | (Ps[:, 1] < v0 - 0.02) | (Ps[:, 2] > ztop + 0.02) | \
                  (Ps[:, 2] < -0.04) | (Ps[:, 1] > wall_v + 0.06)
        dedge = np.minimum.reduce([Ps[:, 0] - u0, u1 - Ps[:, 0], Ps[:, 1] - v0])
        wz = np.maximum.reduce([
            smooth(Ps[:, 2], *args.wall_clean),
            ((Ps[:, 0] > fridge_fp[0]) & (Ps[:, 0] < fridge_fp[1]) & (Ps[:, 1] > fridge_fp[2]) & (Ps[:, 1] < fridge_fp[3]))
            * smooth(Ps[:, 2], fridge_fp[4], fridge_fp[5]) * args.clean_tops,
            (Ps[:, 2] < 0.06) * np.maximum(1 - smooth(dedge, *args.floor_clean), smooth(wall_v - Ps[:, 1], *args.floor_open)),
            (Ps[:, 2] < 0.06) * np.any([(Ps[:, 0] > fp_[0]) & (Ps[:, 0] < fp_[1]) & (Ps[:, 1] > fp_[2]) & (Ps[:, 1] < fp_[3])
                                         for fp_ in np.reshape(args.floor_patches, (-1, 4))] or [np.zeros(len(Ps), bool)], 0),
            outside.astype(np.float32)])
        on_or_behind = ts[sl] >= tp - 0.08  # splat sits on (or behind) the proxy surface
        # edge-on views: a few cm of splat depth noise is a lot of ray distance -> also test the distance to the face plane
        on_or_behind |= np.abs(np.einsum("ij,ij->i", Ps - f_o[fid], f_n[fid])) < 0.15
        wf = np.where(baked[fid] & (on_or_behind | ~valid), 1.0, 0.0)
        wf = np.where(always[fid], 1.0, wf)  # nothing real in front of these faces in this scene (robot is added later)
        last_wall = np.array([fc.name == f"wall{n_seg - 1}" for fc in faces] + [False])[fid]
        wf = np.maximum(wf, last_wall * smooth(Pp[:, 2], 1.15, 1.25))  # recess wall above the appliances: nothing in front
        # splat bulging a few cm past the cupboard's left side (in front of the cabinets, or above the microwave): junk
        bulge = (Ps[:, 0] > -1.05) & (Ps[:, 0] < -0.88) & (((Ps[:, 1] > 6.35) & (Ps[:, 1] < 6.66)) | ((Ps[:, 2] > 1.0) & (Ps[:, 1] < 7.3)))
        wz = np.maximum(wz, (bulge & valid).astype(np.float32))
        # leftover clutter on top of the microwave (kettle/cup remnants): show the recess wall behind it
        clutter = (Ps[:, 0] > -1.75) & (Ps[:, 0] < -0.85) & (Ps[:, 1] > 6.35) & (Ps[:, 1] < 7.35) & (Ps[:, 2] > 0.965)
        wz = np.maximum(wz, (clutter & valid).astype(np.float32) * smooth(Ps[:, 2], 0.965, 0.99))
        wpp = np.maximum(smooth(Pp[:, 2], *args.wall_clean) * np.isin(kind, ["wall", "cup_side", "fridge_side"]),
                         (kind == "floor") * np.maximum(1 - smooth(np.minimum.reduce([Pp[:, 0] - u0, u1 - Pp[:, 0], Pp[:, 1] - v0]),
                                                                    *args.floor_clean),
                                                         smooth(wall_v_at(Pp[:, 0], u0, u1) - Pp[:, 1], *args.floor_open)))
        wgt = np.where(valid, wz, 0.0)
        wgt = np.maximum(wgt, wf)
        wgt = np.maximum(wgt, np.where(on_or_behind | ~valid | (kind == "floor"), wpp, 0.0))  # open floor: floaters are junk
        if not args.clean_tops:  # fridge and cupboard tops: keep the splat wherever it covers them
            wgt = np.where(np.isin(kind, ["fridge_top", "cup_top"]) & valid & ~outside, 0.0, wgt)
        wgt = np.clip(wgt, 0, 1)[:, None]
        bg = np.where((fid >= 0)[:, None], prgb, 1.0)
        over = csf[sl] + (1 - al[:, None]) * bg
        img[sl] = (1 - wgt) * over + wgt * bg
        img[sl][fid < 0] = 1.0
        t_final[sl] = np.where((wgt[:, 0] < 0.5) & valid & (ts[sl] < tp + 0.05), ts[sl], tp)
        fl = (kind == "floor")
        fp = floor_pt[sl]
        fp[fl] = Pp[fl]
        floor_pt[sl] = fp

for mv, rgb_ in tints:  # light transparent colour: the object stays visible through a pale wash of the colour
    k = (args.tint_strength * mv)[:, None]
    img = (1 - k) * img + k * rgb_[None]
img = img.reshape(H, W, 3)
t_final = t_final.reshape(H, W)
if not args.no_robot:
    rob = os.path.join(out_dir, "robot")
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    subprocess.run([os.path.join(ROOT, "envs/sophia/bin/python"), "/home/lairlab/paper_writing/PiAtlas_RSS27_ExtendedAbstract/figures/src/method/splat/robot_render.py",
                    "--camera", cam_path, "--out", rob, "--lift", str(args.lift), "--no-pepper", "--state", args.state, "--grip", str(args.grip)] + (["--unit", *map(str, args.unit), str(args.yaw)] if args.unit else [])
                   + (["--right-ee-offset", *map(str, args.hand)] if args.hand else []) + (["--mirror-left"] if args.mirror_arm else [])
                   + (["--clean-base"] if args.clean_base else []),
                   check=True, env=env)
    z = np.load(rob + ".npz")
    if args.shadow > 0 and floor_pt is not None:  # soft elliptical contact shadow on the (proxy) floor under the base
        fp = floor_pt.reshape(H, W, 3)
        ru, rv, ryr = args.robot[0], args.robot[1], np.radians(args.robot[2])
        lu = (fp[..., 0] - ru) * np.cos(ryr) + (fp[..., 1] - rv) * np.sin(ryr)
        lv = -(fp[..., 0] - ru) * np.sin(ryr) + (fp[..., 1] - rv) * np.cos(ryr)
        sh = np.nan_to_num(np.exp(-((lu / 0.36) ** 2 + (lv / 0.32) ** 2) ** 1.5))
        img *= (1 - args.shadow * sh)[..., None]
    tr = z["depth"] * dlen.reshape(H, W)
    front = z["mask"] & (tr < t_final + 0.02)
    img[front] = z["rgb"][front].astype(np.float32) / 255
    if cov is not None:
        cov.reshape(H, W)[front] = 1.0
    print("[fig] robot pixels", int(front.sum()), "visible", flush=True)

out = Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).resize((Wo, Ho), Image.LANCZOS)
out.save(args.out)
if args.rgba_out and cov is not None:  # same figure, white background -> transparent (white = 1 - coverage, un-premultiplied)
    A = cov.reshape(H, W).clip(0, 1)
    A = np.where(A < 0.02, 0.0, A)
    from scipy.ndimage import binary_erosion, binary_fill_holes  # thin spots inside the scene: opaque (soft fade only at the rim)
    inner = binary_erosion(binary_fill_holes(A > 0.5), iterations=12)
    A = np.where(inner, 1.0, A)
    rgb_s = np.where(A[..., None] > 0, (img - (1 - A[..., None])) / np.maximum(A[..., None], 1e-3), 0).clip(0, 1)
    rgba = np.concatenate([rgb_s, A[..., None]], -1)
    Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").resize((Wo, Ho), Image.LANCZOS).save(args.rgba_out)
    print("[fig] ->", args.rgba_out, flush=True)
print("[fig] ->", args.out, flush=True)
