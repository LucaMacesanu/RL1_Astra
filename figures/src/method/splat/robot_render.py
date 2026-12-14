"""Paper figure, step 2: render the YOR model (Sophia MuJoCo) holding a pepper, from the figure camera, as RGB + depth + mask.

The robot is placed in the C003 room frame (SophiaBackend.set_base_pose) with joint angles from a real pi-atlas frame
(observation.state, 37-dim: joints, grippers, lift, neck), so the pose is one YOR actually had after grasping a red chili.
The pepper is a green capsule drawn between the right fingertips (added to the scene, not to the physics). Only visual
geoms are drawn (floor plane and collision geoms hidden), so depth is inf where there is no robot.
Runs in envs/sophia (from anywhere):
  envs/sophia/bin/python sim/figure_robot_render.py --camera outputs/fig/camera.json --out outputs/fig/robot
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = "/home/lairlab/projects/baselines_pi_atlas"
sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser()
ap.add_argument("--camera", required=True, help="json: c2w (4x4 metric, OpenCV), K (3x3, centred), width, height, robot pose")
ap.add_argument("--state", default=os.path.join(ROOT, "outputs/fig_robot_state.npy"), help="37-dim pi-atlas observation.state")
ap.add_argument("--grip", type=float, default=0.22, help="right gripper opening shown (0..1): sized to the pepper")
ap.add_argument("--pepper-rgba", type=float, nargs=4, default=[0.15, 0.75, 0.15, 1.0])
ap.add_argument("--pepper-size", type=float, nargs=2, default=[0.022, 0.065], help="capsule radius, half length (m)")
ap.add_argument("--lift", type=float, default=None, help="override the lift height (m)")
ap.add_argument("--right-ee-offset", type=float, nargs=3, default=None,
                help="move the right gripper centre by (dx, dy, dz) in the base frame (m), same orientation (DLS IK)")
ap.add_argument("--mirror-left", action="store_true", help="right arm = mirror image of the left arm's pose (natural, symmetric)")
ap.add_argument("--clean-base", action="store_true", help="neutral base colours (placeholder red box, blue plate, yellow rails)")
ap.add_argument("--out", required=True)
ap.add_argument("--no-pepper", action="store_true")
ap.add_argument("--unit", type=float, nargs=4, default=None,
                help="proxy wooden drawer unit: front-centre u v (wall frame, m), drawer opening (m), room yaw (deg); front faces +v")
ap.add_argument("--right-grip-from-state", type=float, default=None)
args = ap.parse_args()
args.camera, args.state, args.out = map(os.path.abspath, (args.camera, args.state, args.out))
os.chdir(os.path.join(ROOT, "external", "sophia-sim"))

from hal.interface import Pose2D  # noqa: E402
from sim.sophia_backend import SophiaBackend  # noqa: E402

cam = json.load(open(args.camera))
W, H = int(cam["width"]), int(cam["height"])
K = np.array(cam["K"], float)
c2w = np.array(cam["c2w"], float)
b = SophiaBackend(splat_address=None)
b.set_base_pose(Pose2D(*cam["robot_pose"]))
m, d, s = b.m, b.d, b.sim
st = np.load(args.state)
d.qpos[s.arms["left"].qpos_adr] = st[0:7]
d.qpos[s.arms["right"].qpos_adr] = st[7:14]
for side, g in (("left", float(st[14])), ("right", args.grip)):
    arm = s.arms[side]
    for act, q_open, q_closed in arm.gripper_acts:
        d.qpos[m.jnt_qposadr[m.actuator_trnid[act, 0]]] = q_closed + g * (q_open - q_closed)
d.qpos[s._lift_adr] = float(st[30]) if args.lift is None else args.lift
z0 = s._neck_zero_deg
d.qpos[s._pan_adr] = -math.radians(float(st[31]) - z0[0])
d.qpos[s._tilt_adr] = math.radians(float(st[32]) - z0[1])
mujoco.mj_forward(m, d)

if args.clean_base:
    for name, rgba in (("base_material", (0.12, 0.12, 0.13, 1)), ("sophia_red", (0.15, 0.15, 0.16, 1)),
                       ("sophia_blue", (0.20, 0.20, 0.22, 1)), ("sophia_yellow", (0.62, 0.64, 0.66, 1)),
                       ("sophia_board", (0.15, 0.15, 0.16, 1))):
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        if mid >= 0:
            m.mat_rgba[mid] = rgba
    # textures could override material colours: none on these materials (checked)

if args.mirror_left:
    # mirror the left gripper pose across the base's sagittal plane and pick the joint sign pattern that reproduces it
    yaw0 = b.get_base_pose().yaw
    Rb0 = np.array([[math.cos(yaw0), -math.sin(yaw0), 0], [math.sin(yaw0), math.cos(yaw0), 0], [0, 0, 1.0]])
    base0 = d.xpos[m.body("sophia_chassis").id].copy()
    M = np.diag([1.0, -1.0, 1.0])
    sl, sr = m.site("left_gripper_center").id, m.site("right_gripper_center").id
    pl = M @ (Rb0.T @ (d.site_xpos[sl] - base0))
    Rl = M @ (Rb0.T @ d.site_xmat[sl].reshape(3, 3)) @ M
    ql = d.qpos[s.arms["left"].qpos_adr].copy()
    best = None
    for k in range(128):
        sg = np.array([1 if (k >> i) & 1 else -1 for i in range(7)], float)
        d.qpos[s.arms["right"].qpos_adr] = sg * ql
        mujoco.mj_forward(m, d)
        pr = Rb0.T @ (d.site_xpos[sr] - base0)
        Rr = Rb0.T @ d.site_xmat[sr].reshape(3, 3)
        err = np.linalg.norm(pr - pl) + 0.1 * np.linalg.norm(Rr @ np.diag([1, 1, 1]) - Rl) * 0  # position first
        err_o = min(np.linalg.norm(Rr - Rl), np.linalg.norm(Rr - Rl @ np.diag([-1, -1, 1])))  # finger axis may be rolled 180
        tot = err + 0.05 * err_o
        if best is None or tot < best[0]:
            best = (tot, sg, err, err_o)
    d.qpos[s.arms["right"].qpos_adr] = best[1] * ql
    mujoco.mj_forward(m, d)
    print(f"[robot] mirrored left arm: signs {best[1].astype(int).tolist()} pos err {best[2]*1000:.1f} mm orient err {best[3]:.3f}",
          flush=True)


def ik_right(offset_base, iters=200, damp=1e-2):
    """Damped least squares on the right arm joints: gripper-centre position + offset (base frame), orientation kept."""
    sid = m.site("right_gripper_center").id
    yaw = b.get_base_pose().yaw
    Rb = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    p_goal = d.site_xpos[sid] + Rb @ np.asarray(offset_base)
    R_goal = d.site_xmat[sid].reshape(3, 3).copy()
    adr = s.arms["right"].qpos_adr
    dofs = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in s.arms["right"].act_ids])
    lo, hi = m.jnt_range[[m.actuator_trnid[a, 0] for a in s.arms["right"].act_ids]].T
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        e_p = p_goal - d.site_xpos[sid]
        Rc = d.site_xmat[sid].reshape(3, 3)
        dR = R_goal @ Rc.T
        e_r = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, dofs], 0.5 * jr[:, dofs]])
        e = np.r_[e_p, 0.5 * e_r]
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
        d.qpos[adr] = np.clip(d.qpos[adr] + dq, lo, hi)
    mujoco.mj_forward(m, d)
    return float(np.linalg.norm(p_goal - d.site_xpos[sid]))


ik_err = None
if args.right_ee_offset is not None:
    ik_err = ik_right(args.right_ee_offset)

# pepper between the right fingertips: centre a little beyond the finger roots along the gripper axis,
# long axis perpendicular to both the gripper axis and the closing direction
site = m.site("right_gripper_center").id
Rg = d.site_xmat[site].reshape(3, 3)
fa = d.xpos[m.body("right_gripper_finger_a").id]
fb = d.xpos[m.body("right_gripper_finger_b").id]
ga = d.geom_xpos[m.geom("right_finger_a_collision").id]
gb = d.geom_xpos[m.geom("right_finger_b_collision").id]
approach = Rg[:, 2]
close = gb - ga
close -= approach * (close @ approach)
close /= max(np.linalg.norm(close), 1e-9)
axis = np.cross(approach, close)
centre = 0.5 * (ga + gb) + 0.012 * approach
R = np.stack([close, np.cross(axis, close), axis], 1)  # capsule z = its long axis

m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
m.vis.global_.offheight = max(m.vis.global_.offheight, H)
m.vis.global_.fovy = math.degrees(2 * math.atan(H / (2 * K[1, 1])))
m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
m.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
r = mujoco.Renderer(m, height=H, width=W)
opt = mujoco.MjvOption()
opt.geomgroup[:] = 0
opt.geomgroup[2] = 1  # visual geoms only
fwd = c2w[:3, 2]
mc = mujoco.MjvCamera()
mc.type = mujoco.mjtCamera.mjCAMERA_FREE
mc.distance = 3.0
mc.lookat[:] = c2w[:3, 3] + 3.0 * fwd
mc.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
mc.elevation = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))


def drawer_unit(sc):
    """Low-poly copy of the lab's rolling drawer unit (wood top and drawers, metal frame, casters), top drawer open
    with the T block inside. Local frame: x along the wall (u), y towards the robot (+v), z up; origin floor, front centre."""
    uf, vf, op, yaw = args.unit
    a = np.radians(yaw)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    W_, D_ = 0.40, 0.48
    wood, wood_l, metal, dark = (0.70, 0.54, 0.36, 1), (0.80, 0.70, 0.55, 1), (0.72, 0.73, 0.75, 1), (0.12, 0.12, 0.12, 1)
    red = (0.92, 0.28, 0.12, 1)

    def box(cx, cy, cz, hx, hy, hz, rgba, kind=mujoco.mjtGeom.mjGEOM_BOX):
        g = sc.geoms[sc.ngeom]
        c = Rz @ np.array([uf + cx, vf + cy, cz])
        mujoco.mjv_initGeom(g, kind, np.array([hx, hy, hz]), c, Rz.flatten(), np.array(rgba, np.float32))
        sc.ngeom += 1

    yc = -D_ / 2  # body centre (front face at y = 0)
    for sx_ in (-1, 1):
        for sy_ in (-1, 1):
            box(sx_ * (W_ / 2 - 0.03), yc + sy_ * (D_ / 2 - 0.03), 0.03, 0.028, 0, 0, dark, mujoco.mjtGeom.mjGEOM_SPHERE)
            box(sx_ * (W_ / 2 - 0.008), yc + sy_ * (D_ / 2 - 0.008), 0.335, 0.008, 0.008, 0.265, metal)
    box(0, yc, 0.075, W_ / 2, D_ / 2, 0.012, metal)  # bottom frame
    box(0, yc, 0.605, W_ / 2 + 0.015, D_ / 2 + 0.015, 0.014, wood_l)  # top
    for sx_ in (-1, 1):  # side panels
        box(sx_ * (W_ / 2 - 0.006), yc, 0.34, 0.006, D_ / 2 - 0.01, 0.25, wood)
    box(0, yc - D_ / 2 + 0.006, 0.34, W_ / 2 - 0.01, 0.006, 0.25, wood)  # back
    box(0, -0.01, 0.20, W_ / 2 - 0.012, 0.01, 0.11, wood)  # lower drawer front (closed)
    box(0, -0.01, 0.30, 0.05, 0.012, 0.012, dark)  # its handle
    # top drawer, pulled out by op
    z0, z1, fy = 0.33, 0.585, op - 0.01
    box(0, fy, (z0 + z1) / 2, W_ / 2 - 0.012, 0.01, (z1 - z0) / 2, wood)  # front
    box(0, fy + 0.012, z1 - 0.03, 0.05, 0.004, 0.01, dark)  # handle slot
    dl = D_ - 0.06
    box(0, fy - dl / 2, z0 + 0.006, W_ / 2 - 0.03, dl / 2, 0.006, wood_l)  # drawer bottom
    for sx_ in (-1, 1):
        box(sx_ * (W_ / 2 - 0.035), fy - dl / 2, (z0 + z1 - 0.04) / 2, 0.005, dl / 2, (z1 - z0 - 0.04) / 2, wood_l)
    box(0, fy - dl, (z0 + z1 - 0.04) / 2, W_ / 2 - 0.035, 0.005, (z1 - z0 - 0.04) / 2, wood_l)
    tx, ty, tz = 0.03, fy - 0.17, z0 + 0.04  # T block lying in the drawer
    box(tx, ty, tz, 0.08, 0.022, 0.02, red)
    box(tx, ty - 0.075, tz, 0.022, 0.055, 0.02, red)


def scene_with_pepper():
    r.update_scene(d, camera=mc, scene_option=opt)
    if args.unit:
        drawer_unit(r.scene)
    if args.no_pepper:
        return
    sc = r.scene
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.array([args.pepper_size[0], args.pepper_size[1], 0]),
                        centre, R.flatten(), np.array(args.pepper_rgba, np.float32))
    sc.ngeom += 1
    stem = sc.geoms[sc.ngeom]  # small dark-green stem at one end
    mujoco.mjv_initGeom(stem, mujoco.mjtGeom.mjGEOM_CAPSULE, np.array([0.004, 0.008, 0]),
                        centre + axis * (args.pepper_size[1] + 0.012), R.flatten(), np.array([0.05, 0.35, 0.05, 1], np.float32))
    sc.ngeom += 1


scene_with_pepper()
rgb = r.render().copy()
r.enable_depth_rendering()
scene_with_pepper()
depth = r.render().copy()
r.disable_depth_rendering()
far = 0.5 * float(m.vis.map.zfar * m.stat.extent)
mask = depth < far
depth[~mask] = np.inf
os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
np.savez_compressed(args.out + ".npz", rgb=rgb, depth=depth.astype(np.float32), mask=mask)
info = {"robot_pose": cam["robot_pose"], "pepper_centre": centre.tolist(), "base_pose_read_back": [b.get_base_pose().x, b.get_base_pose().y, b.get_base_pose().yaw],
        "mask_pixels": int(mask.sum()), "ik_error_m": ik_err, "lift": float(d.qpos[s._lift_adr]),
        "right_arm_q": d.qpos[s.arms["right"].qpos_adr].round(3).tolist()}
json.dump(info, open(args.out + ".json", "w"), indent=1)
print(json.dumps(info))
