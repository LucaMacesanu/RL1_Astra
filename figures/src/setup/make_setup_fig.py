"""Setup figure (single column): the robot, next to cut-outs of the objects it picks and places and the articulated
objects it loco-manipulates, as two side-by-side pastel clusters. The loco-manipulation targets are drawn larger,
roughly in proportion to their real size (the fridge tallest). Navigation targets are left to the method figure. Every object is cut out
of a real evaluation-rollout frame (crops.py).

  uv run --with matplotlib --with pillow python figures/src/setup/make_setup_fig.py

Writes figures/fig_setup.pdf. Cached in figures/src/setup/assets/: <name>.png (the frame crop) and cut_<name>.png
(the cut-out). Missing files are rebuilt, which needs ffmpeg, the rollout videos on the exos drive and
  uv run --with "rembg[cpu]" --with scipy --with matplotlib --with pillow python figures/src/setup/make_setup_fig.py
The robot is cut out of ~/Downloads/sophia.jpeg (see robot()).
"""

from __future__ import annotations

import glob
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
from crops import C4, CROPS, RF  # noqa: E402

ASSETS = HERE / "assets"
OUT = REPO / "figures" / "fig_setup.pdf"
ROBOT_SRC = Path.home() / "Downloads" / "sophia.jpeg"

GROUPS = {"pnp": ("Manipulate", "#E0F2F7"), "loco": ("Loco-manipulate", "#FFF4CF")}

# How each object is cut out (default: rembg birefnet-general on the crop, upscaled 3x):
#   ("sam", points)        SAM with point prompts ((x, y) in crop pixels, label 1 = object, 0 = not)
#   ("keep", box)          birefnet, then keep only this box (crop pixels): drops the gripper holding the object
#   ("frame", seek, box)   birefnet on another frame of the C4 run (the closed fridge, seen whole from afar)
CUT = {
    "soda": ("keep", (22, 12, 108, 78)),
    "microwave": ("sam", [((83, 45), 1), ((148, 45), 1), ((25, 50), 1), ((88, 6), 0), ((160, 80), 0)]),
    "food": ("keep", (0, 0, 135, 100)),
    "fridge": ("frame", (290.0, 20.0), (248, 22, 345, 178)),
}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "Times"],
                     "font.size": 6, "pdf.fonttype": 42, "mathtext.fontset": "stix"})  # fmt: skip


def slug(label):
    return label.replace(" ", "_").replace("-", "_")


def grab(task, sess, seek, box):
    video = glob.glob(f"{RF}/{task}*/{sess}/cameras/zed_left_color.mp4")[0]
    with tempfile.TemporaryDirectory() as tmp:
        frame = Path(tmp) / "f.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(seek[0]), "-i", video, "-ss", str(seek[1]),
                        "-frames:v", "1", str(frame)], check=True)  # fmt: skip
        return Image.open(frame).convert("RGB").crop(box)


def crop(label, task, sess, seek, box):
    out = ASSETS / f"{slug(label)}.png"
    if not out.exists():
        grab(task, sess, seek, box).save(out)
    return Image.open(out).convert("RGB")


def largest_parts(alpha):
    """Drop specks: keep the mask's connected pieces at least 5% the size of the largest."""
    import numpy as np
    from scipy import ndimage

    a = np.array(alpha)
    lab, n = ndimage.label(a > 20)
    if n <= 1:
        return alpha
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.isin(lab, np.flatnonzero(sizes >= 0.05 * sizes.max()) + 1)
    return Image.fromarray(np.where(ndimage.binary_dilation(keep, iterations=2), a, 0).astype(np.uint8))


def cutout(label, im):
    out = ASSETS / f"cut_{slug(label)}.png"
    if out.exists():
        return Image.open(out)
    from rembg import new_session, remove

    how = CUT.get(label, ("bi",))
    s = 3
    if how[0] == "frame":
        im, s = grab(*C4, how[1], how[2]), 4
    big = im.resize((im.width * s, im.height * s), Image.LANCZOS)
    if how[0] == "sam":
        prompt = [{"type": "point", "data": [x * s, y * s], "label": lab} for (x, y), lab in how[1]]
        cut = remove(big, session=new_session("sam"), sam_prompt=prompt)
    else:
        cut = remove(big, session=new_session("birefnet-general"))
    alpha = cut.getchannel("A")
    if how[0] == "keep":
        box = tuple(v * s for v in how[1])
        kept = Image.new("L", alpha.size, 0)
        kept.paste(alpha.crop(box), box[:2])
        alpha = kept
    alpha = largest_parts(alpha)
    cut.putalpha(alpha)
    cut = cut.crop(alpha.point(lambda a: 255 if a > 20 else 0).getbbox())
    cut.save(out)
    return cut


def robot():
    """The robot cut out of ~/Downloads/sophia.jpeg (background removed with rembg's birefnet-general model, which
    also removes the bystander), on white, cropped to the robot."""
    out = ASSETS / "robot.png"
    if not out.exists():
        from rembg import new_session, remove  # uv run --with "rembg[cpu]" --with scipy ... (only to rebuild)

        cut = remove(Image.open(ROBOT_SRC).convert("RGB"), session=new_session("birefnet-general"))
        alpha = cut.getchannel("A")
        alpha.paste(0, (0, 0, 120, alpha.height))  # stray ceiling cables at the left edge
        alpha.paste(0, (780, 480, alpha.width, 640))  # a background cable stub right of the robot
        import numpy as np
        from scipy import ndimage

        a = np.array(alpha)
        lab, _ = ndimage.label(a > 20)  # keep only the robot: the largest connected piece of the mask
        keep = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        alpha = Image.fromarray(np.where(ndimage.binary_dilation(keep, iterations=2), a, 0).astype(np.uint8))
        cut.putalpha(alpha)
        cut.crop(alpha.point(lambda a: 255 if a > 20 else 0).getbbox()).save(out)
    cut = Image.open(out)
    im = Image.new("RGB", cut.size, "white")
    im.paste(cut, (0, 0), cut)
    return im


FIG_W, FIG_H = 3.45, 1.42  # inches
# layout in inches: (x, y) of the image's bottom-left and its height; labels go under each image
MANIP_ROWS = [["chili", "eggplant", "T block", "soda"], ["food", "plate", "basket"]]
MANIP_H = 0.27
LOCO = {"fridge": 1.00, "drawer": 0.40, "microwave": 0.27}  # image heights: roughly the real relative sizes


def place(fig, im, x, y, h, label):
    w = h * im.width / im.height
    a = fig.add_axes((x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H))
    a.imshow(im)
    a.axis("off")
    fig.text((x + w / 2) / FIG_W, (y - 0.015) / FIG_H, label, ha="center", va="top", fontsize=5.6)
    return w


def panel(fig, x, w, key):
    from matplotlib.patches import FancyBboxPatch

    title, colour = GROUPS[key]
    fig.patches.append(FancyBboxPatch((x / FIG_W, 0.01), w / FIG_W, 0.98, boxstyle="round,pad=0,rounding_size=0.025",
                                      transform=fig.transFigure, fc=colour, ec="#9a9a9a", lw=0.5,
                                      zorder=-1))  # fmt: skip
    fig.text((x + w / 2) / FIG_W, (FIG_H - 0.05) / FIG_H, title, ha="center", va="top", fontsize=6.2, weight="bold")


def main():
    ASSETS.mkdir(exist_ok=True)
    cut = {label: cutout(label, crop(label, task, sess, seek, box))
           for row, label, task, sess, seek, box in CROPS if row in GROUPS}  # fmt: skip
    rob = robot()

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    rob_w = FIG_H * rob.width / rob.height
    ax = fig.add_axes((0, 0, rob_w / FIG_W, 1))
    ax.imshow(rob)
    ax.axis("off")

    gap, sep, lab = 0.04, 0.05, 0.10  # between panels, between objects, label height
    x0 = rob_w + 0.03
    loco_w = 1.30
    manip_w = FIG_W - x0 - gap - loco_w - 0.01

    # manipulation: rows of equal-height objects, each row centred
    panel(fig, x0, manip_w, "pnp")
    top = FIG_H - 0.20
    body = 2 * (MANIP_H + lab) + 0.04
    y = top - (top - 0.03 - body) / 2 - MANIP_H
    for row in MANIP_ROWS:
        ws = [MANIP_H * cut[k].width / cut[k].height for k in row]
        slots = [max(w, 0.034 * len(k)) for k, w in zip(row, ws)]  # as wide as the image or its label
        x = x0 + (manip_w - sum(slots) - 0.04 * (len(row) - 1)) / 2
        for k, w, sw in zip(row, ws, slots):
            place(fig, cut[k], x + (sw - w) / 2, y, MANIP_H, k)
            x += sw + 0.04
        y -= MANIP_H + lab + 0.04

    # loco-manipulation: the fridge, with the drawer and microwave stacked beside it
    lx = x0 + manip_w + gap
    panel(fig, lx, loco_w, "loco")
    fw = LOCO["fridge"] * cut["fridge"].width / cut["fridge"].height
    side = max(LOCO[k] * cut[k].width / cut[k].height for k in ("drawer", "microwave"))
    x = lx + (loco_w - fw - sep - side) / 2
    yb = 0.13
    place(fig, cut["fridge"], x, yb, LOCO["fridge"], "fridge")
    sx = x + fw + sep
    for k, yy in (("microwave", yb), ("drawer", yb + LOCO["microwave"] + lab + 0.08)):
        w = LOCO[k] * cut[k].width / cut[k].height
        place(fig, cut[k], sx + (side - w) / 2, yy, LOCO[k], k)

    fig.savefig(OUT, dpi=600)
    fig.savefig(REPO / "output_figures" / "fig_setup_preview.png", dpi=300)
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
