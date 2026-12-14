"""Local map at one moment: RGB-D frames within +-W s of an anchor frame, ICP-registered to it, placed in the live
memory's (map) frame with the memory's corrected camera pose for the anchor. Objects from that memory snapshot."""
import glob, json, os, sys, numpy as np, open3d as o3d
from PIL import Image, ImageDraw
C = "/media/lairlab/exos/pi-atlas/figure_capture/seq-20261205-045600-35ada9_partial/"
L = [json.loads(l)["snapshot"] for l in open(C + "api/objects.jsonl")]
snaps = [s for s in L if s.get("camera") and os.path.exists(C + f"raw/{s['camera']['t_ns']}.json")]
t_anchor = int(sys.argv[2]); W = float(sys.argv[3])
s = min(snaps, key=lambda x: abs(x["camera"]["t_ns"] - t_anchor)); ta = s["camera"]["t_ns"]
Tc = np.array(s["camera"]["T_world_cam"])
h0 = json.load(open(C + f"raw/{ta}.json")); fx, fy, cx, cy = h0["K"]
intr = o3d.camera.PinholeCameraIntrinsic(640, 360, fx, fy, cx, cy)
def frame(t, near=900):
    c = o3d.io.read_image(C + f"raw/{t}.jpg"); d = np.asarray(o3d.io.read_image(C + f"raw/{t}.png")).copy()
    d[d < near] = 0
    r = o3d.geometry.RGBDImage.create_from_color_and_depth(c, o3d.geometry.Image(d), 1000.0, 3.5, False)
    p = o3d.geometry.PointCloud.create_from_rgbd_image(r, intr).voxel_down_sample(0.012)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.05, 20)); return p
ts = sorted(int(os.path.basename(f)[:-5]) for f in glob.glob(C + "raw/*.json"))
ts = [t for t in ts if abs(t - ta) <= W * 1e9]
Raw = {t: np.array(json.load(open(C + f"raw/{t}.json"))["T_world_cam"]) for t in ts}
anchor = frame(ta); model = o3d.geometry.PointCloud(anchor); ok = 0
for t in ts:
    if t == ta: continue
    p = frame(t); init = np.linalg.inv(Raw[ta]) @ Raw[t]
    reg = o3d.pipelines.registration.registration_icp(p, anchor, 0.05, init,
          o3d.pipelines.registration.TransformationEstimationPointToPlane())
    if reg.fitness > 0.5:
        p.transform(reg.transformation); model += p; ok += 1
model = model.voxel_down_sample(0.012); model.transform(Tc)
P = np.asarray(model.points); Cc = (np.asarray(model.colors) * 255).astype(np.uint8)
objs = s["objects"]
np.savez_compressed(sys.argv[1], xyz=P.astype(np.float32), rgb=Cc, Tc=Tc, Tb=np.array(s["camera"]["T_world_base"]), t=ta)
json.dump(objs, open(sys.argv[1] + ".objects.json", "w"))
# check: memory objects projected into the anchor image
im = Image.open(C + f"raw/{ta}.jpg").convert("RGB"); d = ImageDraw.Draw(im)
for o in objs:
    q = (np.array(o["position"]) - Tc[:3, 3]) @ Tc[:3, :3]
    if q[2] > 0.2:
        u, v = fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy
        if -50 < u < 690 and -50 < v < 410:
            d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 0, 0), width=2); d.text((u + 8, v - 8), o["object_id"], fill=(255, 0, 0))
im.save(sys.argv[1] + ".check.jpg")
print(len(ts), "frames,", ok, "registered,", len(P), "points; base", np.round(s["camera"]["T_world_base"][0][3], 2), np.round(s["camera"]["T_world_base"][1][3], 2))
