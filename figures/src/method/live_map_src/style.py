import sys, json, numpy as np; sys.path.insert(0, sys.argv[1]); from prender import *
from PIL import ImageDraw
p, c = load(); m = p[:, 2] < 1.9; p, c = p[m], c[m]
c = (0.55 * c + 0.45 * 235).astype(np.uint8)  # lighter, like the GUI on a light background
eye, tgt = (3.5, -4.5, 3.6), (-0.6, 1.2, 0.4)
im, cam = render(p, c, eye, tgt, 1350, 804, 0.75, ps=4)
I = Image.fromarray(im); d = ImageDraw.Draw(I)
man = json.load(open(A + "manifest.json"))
col = {"table": (42, 157, 143), "plate": (201, 162, 39), "eggplant": (124, 58, 237), "chili": (220, 38, 38), "basket": (140, 109, 70)}
pts = []
for o in man["objects"]:
    q = project(np.array(o["center"]), cam)[0]
    if 0 < q[0] < 1350 and 0 < q[1] < 804 and np.dot(np.array(o["center"]) - eye, np.array(tgt) - eye) > 0:
        pts.append((q, col.get(o["label"], (90, 90, 90)), o["label"]))
for i, (a, ca, _) in enumerate(pts):
    for b, cb, _ in pts[i + 1:i + 3]:
        if np.linalg.norm(a - b) < 180: d.line([tuple(a), tuple(b)], fill=(140, 154, 163), width=2)
for q, cc, lab in pts:
    d.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=cc, outline=(30, 30, 30), width=2)
I.save(sys.argv[2]); print(len(pts))
