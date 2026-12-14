"""Pose YOR at (u, v, yaw_rel) in the C003 wall frame with a 37-dim state; print the head_zed_left camera (OpenCV c2w, K)."""
import json, math, os, sys, numpy as np, mujoco
ROOT = "/home/lairlab/projects/baselines_pi_atlas"; sys.path.insert(0, ROOT); os.chdir(os.path.join(ROOT, "external", "sophia-sim"))
from hal.interface import Pose2D
from sim.sophia_backend import SophiaBackend
u, v, yrel = map(float, sys.argv[1:4]); st = np.load(sys.argv[4]); out = sys.argv[5]; W, H = 640, 360
a = math.radians(20.95); x, y = math.cos(a) * u - math.sin(a) * v, math.sin(a) * u + math.cos(a) * v
b = SophiaBackend(splat_address=None); b.set_base_pose(Pose2D(x, y, a + math.radians(yrel)))
m, d, s = b.m, b.d, b.sim
d.qpos[s.arms["left"].qpos_adr] = st[0:7]; d.qpos[s.arms["right"].qpos_adr] = st[7:14]
d.qpos[s._lift_adr] = float(st[30]); z0 = s._neck_zero_deg
d.qpos[s._pan_adr] = -math.radians(float(st[31]) - z0[0]); d.qpos[s._tilt_adr] = math.radians(float(st[32]) - z0[1])
mujoco.mj_forward(m, d)
c = m.camera("head_zed_left").id
T = np.eye(4); T[:3, :3] = d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]); T[:3, 3] = d.cam_xpos[c]
fy = H / 2 / math.tan(math.radians(m.cam_fovy[c]) / 2)
json.dump({"c2w": T.tolist(), "K": [[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], "width": W, "height": H,
           "robot_world": [x, y, a + math.radians(yrel)], "fovy": float(m.cam_fovy[c])}, open(out, "w"), indent=1)
print("cam", np.round(T[:3, 3], 3), "fovy", m.cam_fovy[c], flush=True); os._exit(0)
