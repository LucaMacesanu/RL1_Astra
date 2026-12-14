"""Cartographer method figure (v2): an editable SVG layout, after the whiteboard sketch
(cartographer_method_outline.jpeg) and in the VICTR paper's colour scheme.

  uv run python figures/src/method/make_method_svg.py          # writes the SVG, then the PDF/PNG via Chrome

Outputs
  figures/src/method/method_figure.svg   the editable figure (open in Inkscape; one layer per column; images are
                                         linked from assets/, so keep the folder together)
  figures/method_figure_v2.pdf           vector PDF for the paper (rendered by headless Chrome)
  output_figures/method_figure_v2.png    preview (git-ignored folder)

Data (assets/, built by build_assets.py): the kitchen bird's-eye view (kitchen_bev.jpg, a crop of the lab splat), the head-camera frames and the progress traces
are real, from the deployed system's C5 kitchen run; the short-term memory strip is the stalled "close the drawer"
step. Hand-placed, to check and adjust in Inkscape:
  * graph node positions, and each object's bounding box in the bird's-eye view (the splat render is not registered
    to the map frame here); node and box share one colour per object
  * the predicted-chunk dots on the Act image (drawn toward the T, not projected from the policy output)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SVG_OUT = HERE / "method_figure.svg"
PDF_OUT = REPO / "figures" / "method_figure_v2.pdf"
PNG_OUT = REPO / "output_figures" / "method_figure_v2.png"
TR = json.loads((HERE / "assets" / "traces.json").read_text())

W, H = 1428, 600  # user units; printed at 7.16 in wide (IEEE two-column text width)
WIDTH_IN = 7.16
FONT = "'Times New Roman', 'Nimbus Roman', 'Liberation Serif', Times, serif"

# VICTR palette (figures/src/make_results_figs.py) and lighter panel tints
RED, MINT, GREEN, BLUE, YELLOW = "#FFC5C5", "#C7EFE0", "#B4E5A2", "#C0E5EF", "#FFE89F"
TINT = {"perceive": "#F1F9FC", "plan": "#FFF4F4", "act": "#FFFAE8", "reflect": "#F0FAF5"}
INK, GREY, FAINT = "#222222", "#6b6b6b", "#b5b5b5"
# step / target colours, shared by the plan list and the map (like the pull figure's numbered steps)
# deeper tones of the VICTR hues, for marks too small or thin for the pastels (nodes, box outlines, tag text)
V_RED, V_MINT, V_GREEN, V_BLUE, V_YELLOW, V_GREY = "#D9686A", "#4FAE8C", "#6AAE52", "#3F9BBB", "#D9AE2B", "#8F969B"
C_TBLOCK, C_DRAWER = V_RED, V_BLUE
C_SUCCESS, C_FAIL, C_STALL, C_NONE = "#3E9B4F", "#D0473F", "#E58A2E", "#9a9a9a"
C_VALUE = "#E8613C"  # VICTR's value-curve orange
C_ACT, C_ACT_LINE = "#C9D2F6", "#4A5BC4"  # action chunk: tokens / chip, and the motion line on the image
C_VAL = "#F7CDB8"  # value-chunk tokens / chip
C_XYZ = "#F2C94C"  # the spatial target p_k: token, chip and the marker on the image
# plan step numbers (and the matching route legs / badges on the map) are coloured by skill; target tags and graph
# nodes keep the target object's colour
SKILL_COL = {"pick up": "#B84A4C", "go to": "#5F676D", "place": "#4E8F3A", "open": "#2D7F9C", "close": "#2F8C6B"}

parts: list[str] = []


def add(s: str) -> None:
    parts.append(s)


def rect(x, y, w, h, r=10, fill="white", stroke=INK, sw=1.6, extra=""):
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def text(x, y, s, size=17, anchor="start", weight="normal", style="normal", fill=INK, extra=""):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'font-style="{style}" fill="{fill}" {extra}>{s}</text>')


def line(x1, y1, x2, y2, stroke=INK, sw=1.4, dash=None, marker=None):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    m = f'marker-end="url(#{marker})"' if marker else ""
    add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}" {d} {m}/>')


def path(d, stroke=INK, sw=1.6, fill="none", dash=None, marker=None, marker_start=None, extra=""):
    ds = f'stroke-dasharray="{dash}"' if dash else ""
    m = f'marker-end="url(#{marker})"' if marker else ""
    ms = f'marker-start="url(#{marker_start})"' if marker_start else ""
    add(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}" {ds} {m} {ms} {extra}/>')


def image(x, y, w, h, href, r=6, clip_id=None, stroke=INK):
    cid = clip_id or f"clip{len(parts)}"
    add(f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/></clipPath>')
    add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{href}" xlink:href="{href}" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>')
    rect(x, y, w, h, r, fill="none", stroke=stroke, sw=1.2)


def layer(name):
    add(f'<g id="{name.lower().replace(" ", "_")}" inkscape:groupmode="layer" inkscape:label="{name}">')



def target(cx, cy):
    """The spatial target p_k: a yellow crosshair with its label (same marker on the map and the Act image)."""
    for col, w_ in ((INK, 4.4), (C_XYZ, 2.4)):
        add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" fill="none" stroke="{col}" stroke-width="{w_}"/>')
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            line(cx + 6 * dx, cy + 6 * dy, cx + 15 * dx, cy + 15 * dy, stroke=col, sw=w_)
    text(cx + 17, cy - 10, it("p" + sub("k", 11)), size=16, fill=C_XYZ, weight="bold",
         extra=f'stroke="{INK}" stroke-width="3" paint-order="stroke"')

def end():
    add("</g>")


def tokens(x, y, w, n, h, fill="white"):
    """A row of n rounded-rectangle tokens filling [x, x + w]; fill is one colour or one per token."""
    gap = w / n
    fills = fill if isinstance(fill, list) else [fill] * n
    for i in range(n):
        rect(x + gap * (i + 0.15), y, gap * 0.7, h, r=min(4, h / 3), fill=fills[i], stroke=INK, sw=0.9)


def transformer(x, y, w, h, peek, inset, n, bar_fill, tok_h, top="white", bottom="white"):
    """VICTR-style block: a white body on a lighter bar that peeks out above and below, tokens in the peeks.
    (x, y, w, h) is the bar's outer extent including the peeks; returns the white body's (x, y, w, h)."""
    rect(x + inset, y, w - 2 * inset, h, r=8, fill=bar_fill, stroke=INK, sw=1.2)
    tokens(x + inset + 6, y + (peek - tok_h) / 2, w - 2 * inset - 12, n, tok_h, top)
    tokens(x + inset + 6, y + h - peek + (peek - tok_h) / 2, w - 2 * inset - 12, n, tok_h, bottom)
    fy, fh = y + peek, h - 2 * peek
    rect(x, fy, w, fh, r=9, fill="white", sw=1.4)
    return x, fy, w, fh


def chip(x, y, w, h, label, fill="white", size=14, style="normal", stroke=INK):
    rect(x, y, w, h, r=5, fill=fill, stroke=stroke, sw=1.0)
    text(x + w / 2, y + h / 2 + size * 0.35, label, size=size, anchor="middle", style=style)


def panel(key, x, title):
    rect(x, 8, COLW[key], H - 16, r=14, fill=TINT[key], stroke="#9a9a9a", sw=1.2)
    text(x + COLW[key] / 2, 36, title, size=25, anchor="middle", weight="bold")


CHEV_ACROSS, CHEV_P, CHEV_T = 34, 9, 12  # every chevron: 34 across, notch 9, 21 along the flow
CHEV_GAP = CHEV_P + CHEV_T + 8  # the gap a chevron sits in between two submodules


def step(x, y, d="down", col=INK, w=CHEV_ACROSS / 2, h=None, p=CHEV_P, t=CHEV_T):
    """A thin white chevron between two submodules, pointing along the flow (centred on (x, y))."""
    k = 1 if d == "down" else -1
    y0 = y - k * (p + t) / 2  # the notched edge
    pts = [(x - w, y0), (x, y0 + k * p), (x + w, y0), (x + w, y0 + k * t), (x, y0 + k * (p + t)), (x - w, y0 + k * t)]
    path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + " Z", stroke=col, sw=1.1, fill="white",
         extra='stroke-linejoin="round"')


def sub(s, size=11):
    return f"<tspan baseline-shift='sub' font-size='{size}'>{s}</tspan>"


def it(s):
    return f"<tspan font-style='italic'>{s}</tspan>"


# ---------------------------------------------------------------- layout
GAP = 6  # between columns; the interface chevrons sit across it
COLW = {"perceive": 444, "plan": 306, "act": 322, "reflect": 322}
COLX = {"perceive": 8}
COLX["plan"] = COLX["perceive"] + COLW["perceive"] + GAP
COLX["act"] = COLX["plan"] + COLW["plan"] + GAP
COLX["reflect"] = COLX["act"] + COLW["act"] + GAP
assert COLX["reflect"] + COLW["reflect"] + 8 == W

add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
    f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    f'width="{WIDTH_IN}in" height="{WIDTH_IN * H / W:.3f}in" viewBox="0 0 {W} {H}" font-family="{FONT}">')
add("<defs>")
for mid, col in (("arr", INK), ("arr_red", C_FAIL), ("arr_grey", GREY), ("arr_blue", C_DRAWER)):
    add(f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
add("</defs>")
rect(0, 0, W, H, r=0, fill="white", stroke="none", sw=0)

# ================================================================ PERCEIVE
layer("Perceive")
X = COLX["perceive"]
IW_P = COLW["perceive"] - 24  # inner width
panel("perceive", X, "Perceive")

# language query
rect(X + 12, 50, IW_P, 40, r=8, fill="white", sw=1.3)
text(X + 22, 76, f"<tspan font-weight='bold'>Query {it('ℓ')}:</tspan> "
     f"{it('“Put the T block into the kitchen drawer.”')}", size=17)

# obs + proprio
OBW = 200
rect(X + 12, 100, OBW, 78, r=8, fill="white", sw=1.3)
image(X + 18, 106, 118, 66, "assets/obs_head.jpg", r=4)
text(X + 144, 126, f"obs {it('o' + sub('t', 12))}", size=17, weight="bold")
text(X + 144, 146, "head + wrist", size=13, fill=GREY)
text(X + 144, 162, "cameras", size=13, fill=GREY)
PRX = X + 12 + OBW + 8
rect(PRX, 100, IW_P - OBW - 8, 78, r=8, fill="white", sw=1.3)
text(PRX + 10, 126, f"proprio {it('q' + sub('t', 12))} ∈ ℝ<tspan baseline-shift='super' font-size='11'>22</tspan>",
     size=17, weight="bold")
for i, hgt in enumerate([14, 22, 9, 26, 17, 12, 24, 19, 8, 21, 15, 25, 11, 18, 23, 10, 16, 20, 13, 26, 9, 17]):
    rect(PRX + 12 + i * 8.4, 168 - hgt, 5.6, hgt, r=1, fill=BLUE, stroke=INK, sw=0.6)

# map
MX, MY, MW, MH = X + 12, 188, IW_P, 400
rect(MX, MY, MW, MH, r=10, fill="white", sw=1.3)
text(MX + 10, MY + 22, f"Dynamic spatial map {it('ℳ' + sub('t', 12))}", size=18, weight="bold")

# bird's-eye view (kitchen crop of the lab splat): 1350 x 804 px
IW = MW - 16
IH = IW * 804 / 1350
IX, IY = MX + 8, MY + MH - 8 - IH
image(IX, IY, IW, IH, "assets/kitchen_bev.jpg", r=6, clip_id="bev")


def bev(px, py):
    return IX + px * IW / 1350, IY + py * IH / 804


# Spatio-temporal graph above the map. Every object has one colour, shared by its graph node and its bounding box
# in the splat. (label, node xy, bbox in BEV pixels (x0, y0, x1, y1), colour). Hand-placed: adjust in Inkscape.
GY0 = MY + 40
sx = MW / 444
NODES = {
    "robot": ((MX + 40 * sx, GY0 + 58), (578, 240, 628, 356), "#5F676D"),
    "drawer": ((MX + 134 * sx, GY0 + 82), (680, 468, 762, 562), C_DRAWER),
    "T block": ((MX + 120 * sx, GY0 + 22), (721, 487, 750, 514), C_TBLOCK),
    "shelf": ((MX + 214 * sx, GY0 + 24), (654, 158, 748, 302), V_YELLOW),
    "cabinets": ((MX + 262 * sx, GY0 + 76), (748, 252, 868, 324), V_MINT),
    "microwave": ((MX + 330 * sx, GY0 + 20), (800, 198, 872, 250), V_GREY),
    "fridge": ((MX + 404 * sx, GY0 + 62), (878, 158, 965, 302), V_GREEN),
}
EDGES = [("robot", "drawer"), ("T block", "drawer"), ("drawer", "cabinets"),
         ("shelf", "cabinets"), ("cabinets", "microwave"), ("cabinets", "fridge"),
         ("microwave", "fridge"), ("robot", "shelf")]
for name, ((nx, ny), (x0, y0, x1, _), col) in NODES.items():  # splat object -> its node
    bx, by = bev((x0 + x1) / 2, y0)
    line(nx, ny + 8, bx, by, stroke=col, sw=1.2, dash="2.5,2.5")
for a, b in EDGES:
    (x1, y1), (x2, y2) = NODES[a][0], NODES[b][0]
    line(x1, y1, x2, y2, stroke="#8a9aa3", sw=1.3)
for name, ((nx, ny), _, col) in NODES.items():
    add(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="7.5" fill="{col}" stroke="{INK}" stroke-width="1.1"/>')
    text(nx, ny - 13, name, size=12.5, anchor="middle", fill=INK,
         extra='paint-order="stroke" stroke="white" stroke-width="3"')

# bounding boxes in the splat
for name, (_, (x0, y0, x1, y1), col) in NODES.items():
    (bx0, by0), (bx1, by1) = bev(x0, y0), bev(x1, y1)
    rect(bx0, by0, bx1 - bx0, by1 - by0, r=2, fill=col, stroke=col, sw=2.0, extra='fill-opacity="0.16"')

# the active step's spatial target p_k (drawer#734), marked as on the Act image (hand-placed on the drawer's front)
target(*bev(718, 540))

# ================================================================ PLAN
layer("Plan")
X = COLX["plan"]
panel("plan", X, "Plan")
PX, PW = X + 12, COLW["plan"] - 24

# agentic planner, with its real tool calls on the stalled "close the drawer" (the rollout in Reflect's memory):
# report -> object(drawer#734, view=best) -> replan "close the drawer | drawer#734" (planner.log, event 49)
MONO = "'DejaVu Sans Mono', 'Liberation Mono', monospace"
APH = 162
rect(PX, 50, PW, APH, r=10, fill=RED, sw=1.6)
text(PX + PW / 2, 78, "Agentic Planner", size=21, anchor="middle", weight="bold")
mono = f'font-family="{MONO}"'
# its steps on the stall (planner.log, event 49): the report, the map's drawer tracks, the rollout frame against
# drawer#734's best view, then the re-grounded skill
TX, TY, TW, TH = PX + 10, 88, PW - 20, APH - 46
rect(TX, TY, TW, TH, r=6, fill="white", stroke="#c98d8d", sw=1.0)
RW_ = TH / 5
rows_y = [TY + RW_ * (i + 0.5) + 4.5 for i in range(5)]
KX = TX + 8  # step name
VX_ = TX + 106  # its result
for i, k_ in enumerate(["report", "query map", "compare images", "select object", "select skill"]):
    text(KX, rows_y[i], k_, size=12, fill="#8c3b3b", weight="bold")
text(VX_, rows_y[0], "stalled", size=12, fill=C_STALL, weight="bold", style="italic")
text(VX_, rows_y[1], "“drawer” → #734, #163, #408", size=12.5)
ty_ = TY + RW_ * 2 + 2
image(VX_, ty_, 32, RW_ - 4, "assets/mem_6.jpg", r=2, clip_id="cmpmem", stroke=C_STALL)
text(VX_ + 39, rows_y[2], "vs", size=11, fill=GREY)
image(VX_ + 54, ty_, 32, RW_ - 4, "assets/obj_drawer734.jpg", r=2, clip_id="obj734", stroke=C_DRAWER)
text(VX_ + 94, rows_y[2], "✓", size=14, fill=C_SUCCESS, weight="bold")
text(VX_, rows_y[3], f"<tspan fill='{C_DRAWER}' font-weight='bold'>#734</tspan>", size=12.5)
text(VX_, rows_y[4], f"close the drawer | <tspan fill='{C_DRAWER}' font-weight='bold'>#734</tspan>", size=12.5)

# plan harness
BX, BY, BW = PX, 50 + APH + CHEV_GAP, PW
QY = H - 16 - 12 - 32  # shared with the Act column's query box, so the Plan -> Act flow runs straight
QH = 32  # one-line boxes
BH = QY + QH + 12 - BY
rect(BX, BY, BW, BH, r=9, fill="white", sw=1.6)
text(BX + 12, BY + 27, "Plan Harness", size=19, weight="bold")
text(BX + BW - 12, BY + 27, "step 7 / 7", size=13, anchor="end", fill=GREY)

# (label, target tag, colour, state); "stall" and the planner-inserted rows ("prim", "regrounded") are from the run
PLAN = [("pick up the T", "T block", C_TBLOCK, "done"), ("go to the kitchen drawer", "drawer", C_DRAWER, "done"),
        ("place the T on the drawer", "drawer", C_DRAWER, "done"), ("open the drawer", "drawer", C_DRAWER, "done"),
        ("pick up the T", "T block", C_TBLOCK, "done"), ("place the T", "drawer", C_DRAWER, "done"),
        ("close the drawer", "stalled", C_STALL, "stall"),
        ("move back 0.1 m · right 0.1 m · home arms", "", GREY, "prim"),
        ("close the drawer", "#734", C_DRAWER, "active")]
RY0 = BY + 38
RH = (QY - 8 - RY0) / len(PLAN)
ins = [len(PLAN) - 2, len(PLAN) - 1]  # inserted by the planner
rect(BX + 6, RY0 + ins[0] * RH, BW - 12, len(ins) * RH - 3, r=6, fill="#FFF0F0", stroke="#e3a5a5", sw=1.0)
num = 0
for i, (st_, tgt, col, state) in enumerate(PLAN):
    ry = RY0 + i * RH
    cy = ry + (RH - 3) / 2
    if state == "active":
        rect(BX + 6, ry, BW - 12, RH - 3, r=6, fill="#FFF3D1", stroke="#d9b54a", sw=1.2)
    if i in ins:  # inserted by the planner
        text(BX + 18, cy + 5, "↳", size=15, fill="#b65454", weight="bold")
        text(BX + 34, cy + 5, st_, size=13.5 if state == "prim" else 15, fill=GREY if state == "prim" else INK,
             style="italic" if state == "prim" else "normal", weight="bold" if state == "active" else "normal")
    else:
        num += 1
        ccol = SKILL_COL[next(k for k in SKILL_COL if st_.startswith(k))]
        add(f'<circle cx="{BX + 20}" cy="{cy:.1f}" r="8" fill="{ccol}" stroke="{INK}" stroke-width="0.9"/>')
        text(BX + 20, cy + 4.5, str(num), size=12, anchor="middle", weight="bold", fill="white")
        text(BX + 34, cy + 5, st_, size=15, fill=GREY if state == "done" else INK)
    if tgt:
        filled = state == "stall"
        rect(BX + BW - 72, cy - 9.5, 62, 19, r=9.5, fill=col if filled else "white", stroke=col, sw=1.3)
        text(BX + BW - 41, cy + 4, tgt, size=12, anchor="middle", fill="white" if filled else col, weight="bold")

# the active step, with its target id resolved to a robot-relative pose in the map
rect(BX + 6, QY, BW - 12, QH, r=8, fill="#FFF3D1", stroke="#d9b54a", sw=1.4)
text(BX + 16, QY + 21.5, f"<tspan fill='{C_DRAWER}' font-weight='bold'>#734</tspan> ↦ "
     f"{it('p' + sub('k', 11))} = <tspan font-weight='bold'>{{0.42 0.19 0.56}}</tspan>", size=15)

# planner -> plan harness
step(PX + PW / 2, (50 + APH + BY) / 2)
text(PX + PW / 2 + 28, (50 + APH + BY) / 2 + 5, f"{it('𝒫')} = {{({it('s' + sub('k'))}, id{sub(it('k'))})}}",
     size=15)
end()

# ================================================================ ACT
layer("Act")
X = COLX["act"]
panel("act", X, "Act")
AX, AW = X + 12, COLW["act"] - 24

# predicted action on the head image (the chunk dots are hand-placed toward the T; see the module docstring)
# episode timeline: the real executions up to o_t (sequencer.jsonl), coloured by skill; grey = recovery primitives
EY0, TLH = 50, 44
rect(AX, EY0, AW, TLH, r=9, fill="white", sw=1.6)
text(AX + 10, EY0 + 17, "episode", size=12, weight="bold")
EPI = [(0, 16.8, "pick up"), (16.8, 67.2, "go to"), (67.2, 122.9, "place"), (122.9, 192.4, "open"),
       (192.4, 206.7, "pick up"), (206.7, 208.8, "place"), (208.8, 236.3, "close"), (236.3, 247.7, None),
       (247.7, 291.2, "place"), (291.2, 322.6, "close"), (322.6, 331.6, None), (331.6, 365.3, "close"),
       (365.3, 387.3, None), (387.3, 444.3, "close"), (444.3, 450.7, "close")]
STALLS = [236.3, 291.2, 322.6, 365.3, 444.3]
T_NOW = 450.7
LX0, LX1, LY = AX + 62, AX + AW - 30, EY0 + 9
lx = lambda t: LX0 + (LX1 - LX0) * t / T_NOW
for t0_, t1_, sk in EPI:
    rect(lx(t0_), LY, lx(t1_) - lx(t0_), 10, r=0, fill=SKILL_COL[sk] if sk else "#cfd4d8", stroke="white", sw=0.5)
for ts in STALLS:
    add(f'<path d="M{lx(ts) - 4:.1f},{LY - 5} L{lx(ts) + 4:.1f},{LY - 5} L{lx(ts):.1f},{LY + 1} z" fill="{C_STALL}" '
        f'stroke="white" stroke-width="0.6"/>')
line(lx(T_NOW), LY - 4, lx(T_NOW), LY + 14, stroke=INK, sw=1.6)
text(lx(T_NOW) + 4, LY + 9, it("t"), size=12)
for tm in (0, 2, 4, 6):
    text(lx(tm * 60), LY + 24, f"{tm} min" if tm else "0", size=11, anchor="middle", fill=GREY)
add(f'<path d="M{AX + 12:.1f},{LY + 15} L{AX + 20:.1f},{LY + 15} L{AX + 16:.1f},{LY + 21} z" fill="{C_STALL}"/>')
text(AX + 23, LY + 21, "stall", size=11, fill=C_STALL, style="italic")

AIH = AW * 360 / 640
AIY = EY0 + TLH + 8  # head image below the episode timeline
image(AX, AIY, AW, AIH, "assets/act_head.jpg", r=6, clip_id="acthead")


def act_px(px, py):
    return AX + px * AW / 640, AIY + py * AIH / 360


# predicted motion toward the drawer front (hand-drawn from the gripper; see the module docstring)
mpts = [act_px(px, py) for px, py in ((204, 238), (214, 226), (228, 214), (244, 205))]
md = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in mpts)
path(md, stroke="white", sw=6, extra='stroke-linecap="round" stroke-linejoin="round"')
path(md, stroke=C_ACT_LINE, sw=3.2, extra='stroke-linecap="round" stroke-linejoin="round"')
# the spatial target p_k (drawer#734's front, hand-placed on the image)
target(*act_px(250, 202))

# pi-Atlas: one VLA, VICTR-style
VX, VY = AX, AIY + AIH + CHEV_GAP
VW, VH = AW, QY - CHEV_GAP - VY
rect(VX, VY, VW, VH, r=12, fill=YELLOW, sw=1.6)
text(VX + 14, VY + 29, f"{it('π')}-Atlas", size=22, weight="bold")
OCW = 72
rect(VX + VW - OCW - 12, VY + 9, OCW, 28, r=6, fill=C_ACT, sw=1.2)
text(VX + VW - OCW / 2 - 12, VY + 28, it("a" + sub("t:t+H")), size=16, anchor="middle")
step(VX + VW - OCW / 2 - 12, (AIY + AIH + VY + 9) / 2, "up")
# input tokens coloured by what they encode, matching the chips below; output tokens are the action chunk
C_CAM, C_LANG, C_STATE, C_NOISE = BLUE, "#FFF3D1", GREEN, "#E2E2E2"
GROUPS = [("cams", 3), ("lang", 3), ("xyz", 2), ("state", 2), ("noise", 3)]
GFILL = {"cams": C_CAM, "lang": C_LANG, "xyz": C_XYZ, "state": C_STATE, "noise": C_NOISE}
NTOK = sum(n for _, n in GROUPS)
bottom = [GFILL[g] for g, n in GROUPS for _ in range(n)]
fx, fy, fw, fh = transformer(VX + 12, VY + 46, VW - 24, VH - 46 - 42, peek=18, inset=14, n=NTOK, bar_fill="#FFF6CC",
                             tok_h=8, top=[C_ACT] * NTOK, bottom=bottom)
text(fx + fw / 2, fy + fh / 2 + 6, "Spatially Grounded VLA", size=18, anchor="middle", weight="bold")
# inputs
# chips span their token groups (outer chips run to the block's edges)
iy = VY + VH - 34
t0, gap = VX + 12 + 14 + 6, (VW - 24 - 28 - 12) / NTOK
spans, k = {}, 0
for g, n in GROUPS:
    spans[g] = (t0 + gap * k, t0 + gap * (k + n))
    k += n
cx0, cx1 = VX + 12, VX + VW - 12
chip(cx0, iy, spans["cams"][1] - 2 - cx0, 24, "3 cams", size=12.5, fill=C_CAM)
lx0, lx1 = spans["lang"][0] + 2, spans["xyz"][1] - 2
rect(lx0, iy, lx1 - lx0, 24, r=5, fill=C_LANG, stroke=INK, sw=1.0)
rect(spans["xyz"][0] + 1, iy + 3, spans["xyz"][1] - spans["xyz"][0] - 4, 18, r=4, fill=C_XYZ, stroke="none", sw=0)
text((lx0 + spans["xyz"][0]) / 2, iy + 16.5, it("ℓ" + sub("k", 11)), size=13, anchor="middle")
text((spans["xyz"][0] + lx1) / 2 - 1, iy + 16.5, it("p" + sub("k", 11)), size=13, anchor="middle")
chip(spans["state"][0] + 2, iy, spans["state"][1] - spans["state"][0] - 4, 24, it("q" + sub("t", 11)), size=13,
     fill=C_STATE)
chip(spans["noise"][0] + 2, iy, cx1 - spans["noise"][0] - 2, 24, "noise", size=12.5, style="italic", fill=C_NOISE)

# query with the spatial target (from the plan module)
rect(AX, QY, AW, QH, r=8, fill="#FFF3D1", stroke="#d9b54a", sw=1.4)
text(AX + 10, QY + 21.5, "“close the drawer <tspan font-weight='bold'>{0.42 0.19 0.56}</tspan>”", size=16,
     style="italic")
step(AX + AW / 2, (VY + VH + QY) / 2, "up")
end()

# ================================================================ REFLECT
layer("Reflect")
X = COLX["reflect"]
panel("reflect", X, "Reflect")
RX, RW = X + 12, COLW["reflect"] - 24

# value function transformer (spatial Bellman history VFE)
FY, FH = 50, 200
rect(RX, FY, RW, FH, r=12, fill=MINT, sw=1.6)
text(RX + 12, FY + 24, "Value function", size=19, weight="bold")
text(RX + 12, FY + 43, "spatial, Bellman · PaliGemma 3B", size=13, style="italic")
# output: a chunk of values v_{t:t+30}, drawn as a label and a short run of bars
VCW = 108
vx0 = RX + RW - VCW - 10
rect(vx0, FY + 6, VCW, 26, r=6, fill=C_VAL, sw=1.1)
text(vx0 + 8, FY + 24, it("v" + sub("t:t+30", 11)), size=15)
for i, hv in enumerate([5, 7, 8, 10, 12, 13, 15, 16]):
    rect(vx0 + 58 + i * 5.6, FY + 28 - hv, 3.8, hv, r=0.8, fill=C_VALUE, stroke="none", sw=0)
fx, fy, fw, fh = transformer(RX + 10, FY + 50, RW - 20, 94, peek=13, inset=14, n=13, bar_fill="#E3F7EF", tok_h=6,
                             top=[C_VAL] * 13)
text(fx + fw / 2, fy + fh / 2 - 3, "VLM backbone", size=16, anchor="middle", weight="bold")
text(fx + fw / 2, fy + fh / 2 + 16, "+ value-chunk tokens", size=13, anchor="middle",
     fill=GREY)
# inputs: history strip + current obs, prompt, state
for i in range(5):
    image(RX + 10 + i * 24, FY + 152, 22, 13, f"assets/hist_{i + 2}.jpg", r=1.5, clip_id=f"hist{i}", stroke=GREY)
text(RX + 10, FY + 188, "history, 16 × 0.5 s", size=12.5, fill=GREY)
image(RX + 134, FY + 148, 38, 21, "assets/obs_head.jpg", r=2, clip_id="vfe_obs")
text(RX + 153, FY + 188, it("o" + sub("t", 9)), size=13, anchor="middle")
chip(RX + 176, FY + 148, 76, 22, f"{it('ℓ' + sub('k', 11))} ⊕ {{xyz}}", size=12.5, fill="#FFF3D1")
chip(RX + 256, FY + 148, 30, 22, it("q" + sub("t", 9)), size=12)
text(RX + 226, FY + 188, "subtask + target", size=12.5, anchor="middle", fill=GREY)


def plot(px, py, pw, ph, title, series, tmax=45.0, threshold=None, shade=None, marks=()):
    """series: (t, v, colour, width, opacity). Axes in [0, tmax] x [0, 1]."""
    rect(px, py, pw, ph, r=8, fill="white", sw=1.2)
    text(px + 10, py + 19, title, size=15, weight="bold")
    ox, oy, aw, ah = px + 30, py + ph - 22, pw - 42, ph - 50

    def xy(t, v):
        return ox + t / tmax * aw, oy - v * ah

    if shade:
        (sx0, _), (sx1, _) = xy(shade[0], 0), xy(shade[1], 0)
        rect(sx0, oy - ah, sx1 - sx0, ah, r=0, fill=C_STALL, stroke="none", sw=0, extra='fill-opacity="0.14"')
    line(ox, oy, ox + aw, oy, sw=1.0)
    line(ox, oy, ox, oy - ah, sw=1.0)
    for v in (0, 1):
        text(ox - 5, oy - v * ah + 4, str(v), size=12, anchor="end", fill=GREY)
    for t in (0, 15, 30, 45):
        text(ox + t / tmax * aw, oy + 14, f"{t}", size=12, anchor="middle", fill=GREY)
    text(ox + aw, oy + 14, "s", size=12, anchor="start", fill=GREY, extra='dx="6"')
    if threshold is not None:
        (_, ty), (x1, _) = xy(0, threshold), xy(tmax, 0)
        line(ox, ty, x1, ty, stroke=GREY, sw=1.0, dash="4,3")
        text(x1, ty - 4, f"{threshold:g}", size=12, anchor="end", fill=GREY)
    for t, v, col, sw, op in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{xy(a, b)[0]:.1f},{xy(a, b)[1]:.1f}" for i, (a, b) in enumerate(zip(t, v)))
        path(d, stroke=col, sw=sw, extra=f'stroke-opacity="{op}" stroke-linejoin="round"')
    for t, v, col, label, anchor in marks:
        cx, cy = xy(t, v)
        add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}" stroke="white" stroke-width="1"/>')
        text(cx + (-6 if anchor == "end" else 6), cy - 6, label, size=12.5, anchor=anchor, fill=col, weight="bold")


vs, st = TR["value"], TR["stall"]
t_stall = st["t"][-1]
win = 20.0  # stall window for "close the drawer" (pi_atlas.sequencer.gate defaults)
t_hit = next(t for t, e in zip(vs["t"], vs["ema"]) if e >= TR["ema_threshold"])
EY, EH = FY + FH + 8, 106
plot(RX, EY, RW, EH, f"EMA (τ = {TR['tau_s']:g} s)",
     [(vs["t"], vs["v"], C_SUCCESS, 1.0, 0.3), (st["t"], st["v"], C_STALL, 1.0, 0.3),
      (vs["t"], vs["ema"], C_SUCCESS, 2.2, 1), (st["t"], st["ema"], C_STALL, 2.2, 1)],
     threshold=TR["ema_threshold"], shade=(t_stall - win, t_stall),
     marks=[(t_hit, TR["ema_threshold"], C_SUCCESS, "success", "start"),
            (t_stall, st["ema"][-1], C_STALL, "stall", "end")])
# legend, along the bottom of the title row
lx, ly = RX + 132, EY + 15
line(lx, ly, lx + 14, ly, stroke=C_SUCCESS, sw=2)
text(lx + 17, ly + 4, "pick up T", size=12)
line(lx + 66, ly, lx + 80, ly, stroke=C_STALL, sw=2)
text(lx + 83, ly + 4, "close drawer", size=12)

# outcomes
OY = EY + EH + 8
text(RX, OY + 17, "Outcome", size=15, weight="bold")
OC = {}
for i, (lab, col, on) in enumerate((("success", C_SUCCESS, True), ("fail", C_FAIL, False),
                                    ("stall", C_STALL, True), ("none", C_NONE, False))):
    x0 = RX + 66 + i * 56
    rect(x0, OY, 52, 24, r=12, fill=col if on else "white", stroke=col, sw=1.4)
    text(x0 + 26, OY + 17, lab, size=13, anchor="middle", fill="white" if on else col, weight="bold")
    OC[lab] = x0 + 26

# short-term memory: the rollout report, kept on a fail or stall
SY, SH = OY + 31 + CHEV_GAP, 94
xm = (OC["fail"] + OC["stall"]) / 2
path(f"M{OC['fail']},{OY + 24} L{OC['fail']},{OY + 31} L{OC['stall']},{OY + 31} L{OC['stall']},{OY + 24}",
     stroke=C_FAIL, sw=1.4)
step(xm, (OY + 31 + SY) / 2, col=C_FAIL)
rect(RX, SY, RW, SH, r=8, fill="white", sw=1.2)
text(RX + 10, SY + 19, f"Short-term memory {it('ℛ' + sub('k', 11))}", size=15, weight="bold")
text(RX + RW - 10, SY + 19, "close drawer", size=12.5, anchor="end", fill=C_STALL, style="italic")
LX = RX + 44  # strips start here; their labels sit to the left
text(RX + 12, SY + 43, it("o" + sub("1:t", 9)), size=13)
for i in range(7):
    image(LX + i * 34, SY + 29, 32, 18, f"assets/mem_{i}.jpg", r=1.5, clip_id=f"mem{i}", stroke=GREY)
text(RX + 12, SY + SH - 12, it("v" + sub("1:t", 9)), size=13)
sx0, sx1, sy0, sy1 = LX, LX + 6 * 34 + 32, SY + SH - 8, SY + 52
line(sx0, sy0, sx1, sy0, stroke=FAINT, sw=0.9)
d = " ".join(f"{'M' if i == 0 else 'L'}{sx0 + t / t_stall * (sx1 - sx0):.1f},{sy0 - v * (sy0 - sy1):.1f}"
             for i, (t, v) in enumerate(zip(st["t"], st["v"])))
path(d, stroke=C_STALL, sw=1.4, extra='stroke-linejoin="round"')

# back to planning
PY = SY + SH + CHEV_GAP
step(RX + RW / 2, SY + SH + CHEV_GAP / 2)
rect(RX, PY, RW, H - 16 - PY, r=8, fill=RED, sw=1.4)
text(RX + RW / 2, PY + (H - 16 - PY) / 2 + 6.5, "Plan", size=18, anchor="middle", weight="bold")
end()

# ================================================================ interfaces
layer("Interfaces")


def chevron(a, b, yc, fill):
    """What crosses between columns: the same chevron as inside the columns, centred in the column gap."""
    xm = (COLX[a] + COLW[a] + COLX[b]) / 2
    x0, x1 = xm - (CHEV_P + CHEV_T) / 2, xm + (CHEV_P + CHEV_T) / 2
    y0, y1 = yc - CHEV_ACROSS / 2, yc + CHEV_ACROSS / 2
    p = CHEV_P
    path(f"M{x0},{y0} L{x1 - p},{y0} L{x1},{yc} L{x1 - p},{y1} L{x0},{y1} L{x0 + p},{yc} Z", stroke=INK, sw=1.1,
         fill=fill, extra='stroke-linejoin="round"')


chevron("perceive", "plan", 89, "white")  # query, observations and map -> Agentic Planner
chevron("plan", "act", QY + QH / 2, "white")  # the query with its spatial target
chevron("act", "reflect", AIY + AIH / 2, "white")  # the action chunk -> value function
end()

# ================================================================ reading order
layer("Order")


def badge(x, y, n):
    add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10.5" fill="{INK}" stroke="white" stroke-width="1.5"/>')
    text(x, y + 5, str(n), size=14, anchor="middle", weight="bold", fill="white")


for n, (bx_, by_) in enumerate([
        (COLX["perceive"] + 12, 50),  # query and observations
        (MX, MY),  # dynamic spatial map
        (PX, 50),  # agentic planner
        (BX, BY),  # plan harness
        (VX, VY),  # pi-Atlas
        (RX, FY),  # value function
        (RX, EY),  # EMA -> outcome
        (RX, SY),  # short-term memory -> plan
], start=1):
    badge(bx_ + 1, by_ + 1, n)
end()

add("</svg>")


MIN_FONT = 11  # user units


def write():
    svg = "\n".join(parts)
    svg = re.sub(r"font-size=(['\"])([\d.]+)\1", lambda m: f"font-size={m[1]}{max(float(m[2]), MIN_FONT):g}{m[1]}", svg)
    SVG_OUT.write_text(svg)
    print(f"wrote {SVG_OUT.relative_to(REPO)}")


def render():
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no Chrome found: SVG only")
        return
    h_in = WIDTH_IN * H / W
    html = HERE / "_render.html"
    html.write_text(f"<!DOCTYPE html><html><head><style>@page{{size:{WIDTH_IN}in {h_in:.3f}in;margin:0}}"
                    f"html,body{{margin:0;padding:0;overflow:hidden}}svg{{display:block;width:100vw;height:auto}}</style></head><body>"
                    f"{SVG_OUT.read_text()}</body></html>")
    with tempfile.TemporaryDirectory() as prof:
        common = [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}",
                  "--allow-file-access-from-files"]
        subprocess.run(common + [f"--print-to-pdf={PDF_OUT}", "--no-pdf-header-footer", html.as_uri()],
                       check=True, capture_output=True)
        PNG_OUT.parent.mkdir(exist_ok=True)
        px_w = int(WIDTH_IN * 96)
        subprocess.run(common + [f"--screenshot={PNG_OUT}", f"--window-size={px_w},{int(px_w * H / W)}",
                                 "--force-device-scale-factor=3", html.as_uri()], check=True, capture_output=True)
    html.unlink()
    print(f"wrote {PDF_OUT.relative_to(REPO)} and {PNG_OUT.relative_to(REPO)}")


if __name__ == "__main__":
    write()
    render()
