"""Render the full C003 splat at a camera json (metric c2w) and put it beside a real frame."""
import json, sys, numpy as np
from PIL import Image
sys.path.insert(0, "/home/lairlab/projects/baselines_pi_atlas")
from mobipi_port.real.splat_renderer import SplatRenderer
run = "/home/lairlab/projects/baselines_pi_atlas/data/splats/c003_v3"
upm = json.load(open(run + "/scale.json"))["units_per_metre"]
R = SplatRenderer(run + "/splat.pt")
real = Image.open(sys.argv[2]).convert("RGB").resize((640, 360))
rows = []
for cj in sys.argv[3:]:
    c = json.load(open(cj)); T = np.array(c["c2w"]); T[:3, 3] *= upm
    r = R.render(T, np.array(c["K"]), c["width"], c["height"])
    sp = Image.fromarray(r["rgb"]).resize((640, 360))
    blend = Image.blend(real, sp, 0.5)
    row = Image.new("RGB", (1920, 360)); row.paste(real, (0, 0)); row.paste(sp, (640, 0)); row.paste(blend, (1280, 0)); rows.append(row)
out = Image.new("RGB", (1920, 360 * len(rows)))
for i, r_ in enumerate(rows): out.paste(r_, (0, 360 * i))
out.save(sys.argv[1])
