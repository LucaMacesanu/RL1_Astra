"""GUI-style render of the local live map (light background): cloud, memory objects with stems, robot footprint."""
import json, sys, numpy as np; sys.path.insert(0, sys.argv[1]); from prender import *
from PIL import ImageDraw, ImageFont
z = np.load(sys.argv[2]); p, c = z["xyz"].astype(float), z["rgb"]; Tb, Tc = z["Tb"], z["Tc"]
k = (p[:, 2] > -0.06) & (p[:, 2] < 1.3); p, c = p[k], c[k]
eye, tgt, f = json.loads(sys.argv[4]), json.loads(sys.argv[5]), float(sys.argv[6])
W, H = 1350, 804
im, cam = render(p, c, eye, tgt, W, H, f, ps=float(sys.argv[7]))
I = Image.fromarray(im); d = ImageDraw.Draw(I)
# robot: footprint, heading, head-camera frustum (console MapView style)
RC = (56, 189, 248)
fp = np.array([[0.31, 0.26, 0.02], [0.31, -0.26, 0.02], [-0.31, -0.26, 0.02], [-0.31, 0.26, 0.02]])
q = project((Tb[:3, :3] @ fp.T).T + Tb[:3, 3], cam)
d.polygon([tuple(x) for x in q], outline=RC, fill=None, width=4)
tri = np.array([[0.55, 0, 0.03], [0.36, 0.09, 0.03], [0.36, -0.09, 0.03]])
d.polygon([tuple(x) for x in project((Tb[:3, :3] @ tri.T).T + Tb[:3, 3], cam)], fill=RC)
fr = np.array([[0, 0, 0], [-0.16, -0.09, 0.3], [0.16, -0.09, 0.3], [0.16, 0.09, 0.3], [-0.16, 0.09, 0.3]])
fq = project((Tc[:3, :3] @ fr.T).T + Tc[:3, 3], cam)
for a in range(1, 5):
    d.line([tuple(fq[0]), tuple(fq[a])], fill=RC, width=2); d.line([tuple(fq[a]), tuple(fq[a % 4 + 1])], fill=RC, width=2)
d.line([tuple(project(Tb[:3, 3], cam)[0]), tuple(project(np.r_[Tb[:2, 3], Tc[2, 3]], cam)[0])], fill=RC, width=3)
# objects
O = {o["object_id"]: o for o in json.load(open(sys.argv[2] + ".objects.json"))}
spec = json.loads(sys.argv[8])  # {object_id: [label, "#rrggbb"]}
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
out = {}
for oid, (lab, col) in spec.items():
    P = np.array(O[oid]["position"]); a = project(P, cam)[0]; b = project(P * [1, 1, 0], cam)[0]
    rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
    d.line([tuple(a), tuple(b)], fill=rgb, width=3)
    d.ellipse([a[0] - 12, a[1] - 12, a[0] + 12, a[1] + 12], fill=rgb, outline=(30, 30, 30), width=3)
    out[oid] = [round(a[0], 1), round(a[1], 1)]
rb = project(np.r_[Tb[:2, 3], Tc[2, 3]], cam)[0]; out["robot"] = [round(rb[0], 1), round(rb[1], 1)]
I.save(sys.argv[3]); json.dump(out, open(sys.argv[3] + ".px.json", "w")); print(out)
