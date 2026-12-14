"""Restyle the co-author's pull figure (pull_final.pptx) into the paper's colour scheme.

- Perceive / Plan / Act / Reflect boxes take the VICTR stage colours used by the method figure
  (figures/src/method/make_method_svg.py): blue, red, yellow, mint, with dark ink borders.
- The two targets take the method figure's object colours: fridge purple, table blue
  (steps, chips, paths, 3D boxes, map entries and the table highlight overlay).
- Removes the stage subtitles, the "kitchen" map label and the bottom caption, then trims the slide.
- Additions: non-target 3D boxes greyed; the spatial cue given to pi-Atlas at step 2 (prompt + target pose p);
  the stage row raised so the replan loop is not clipped; Reflect outcomes on the step line (step 2: a retry, then success);
  the food moving from fridge to table in the spatial memory; two head-camera thumbnails from real
  pi-Atlas rollouts (see THUMBS) with the target boxed.

Usage: python figures/src/pull/restyle_pull.py   ->  figures/src/pull/pull_v2.pptx
"""
import io
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Pt
from lxml import etree

from thumbs import make_thumbs

HERE = Path(__file__).parent
SRC, OUT = HERE / "pull_final.pptx", HERE / "pull_v2.pptx"

INK = "222222"
FRIDGE, FRIDGE_D, FRIDGE_T, FRIDGE_TXT = "A66CC1", "7A4594", "EFE4F5", "5E3473"
TABLE, TABLE_D, TABLE_T, TABLE_TXT = "4F86C6", "2F5E9A", "E1ECF7", "284F80"

RECOLOUR = {
    # fridge: go to (light) / get (dark), chip, 3D box
    "A792EC": FRIDGE, "5B3FC4": FRIDGE_D, "E6E0F8": FRIDGE_T, "4A379C": FRIDGE_TXT, "7C5CE6": FRIDGE,
    # table: go to (light) / place (dark), chip, 3D box (workbench)
    "F2B25E": TABLE, "B85F00": TABLE_D, "FBE6CB": TABLE_T, "8A4E0A": TABLE_TXT, "D97706": TABLE,
}
STAGES = {  # name: (old fill, old border, new fill)
    "Stage Perceive": ("FBF0E3", "D9893B", "C0E5EF"),
    "Stage Plan": ("F7E4E1", "B8433A", "FFC5C5"),
    "Stage Act": ("FAF2CC", "B8962A", "FFE89F"),
    "Stage Reflect": ("DCE9F6", "3E7CC0", "C7EFE0"),
}
DELETE = {"Map label kitchen", "Caption"}


def leaves(shapes):
    for sh in shapes:
        yield sh
        if sh.shape_type == 6:
            yield from leaves(sh.shapes)


def recolour(el, table):
    for node in el.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr"):
        v = node.get("val").upper()
        if v in table:
            node.set("val", table[v])


EMU = 12700  # per point
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS = f'xmlns:a="{A}" xmlns:p="{P}"'
SUCCESS, FAIL, XYZ, XYZ_EDGE, XYZ_FILL, FAINT = "3E9B4F", "D0473F", "F2C94C", "C9A227", "FFF3D1", "B5B5B5"
_ids = iter(range(900, 2000))
RAISE = 2.5  # pt
DROP = 3.5  # pt: stage row (and replan loop) moved down, memory-bus drops lengthened, so the arrowheads clear the bus


def _e(v):
    return int(round(v * EMU))


def _fill(c, alpha=None):
    if c is None:
        return "<a:noFill/>"
    a = f'<a:alpha val="{int(alpha * 1000)}"/>' if alpha is not None else ""
    return f'<a:solidFill><a:srgbClr val="{c}">{a}</a:srgbClr></a:solidFill>'


def _ln(c, w, dash=None, tail=False):
    if c is None:
        return "<a:ln><a:noFill/></a:ln>"
    d = f'<a:prstDash val="{dash}"/>' if dash else ""
    t = '<a:tailEnd type="triangle" w="sm" len="sm"/>' if tail else ""
    return f'<a:ln w="{_e(w)}" cap="rnd">{_fill(c)}{d}<a:round/>{t}</a:ln>'


def _runs(paras, font="Times New Roman"):
    """paras: list of lists of (text, size pt, bold, italic, colour)."""
    out = ""
    for runs in paras:
        rr = "".join(
            f'<a:r><a:rPr lang="en-US" sz="{int(sz * 100)}" b="{int(b)}" i="{int(i)}" dirty="0">{_fill(c)}'
            f'<a:latin typeface="{font}"/><a:sym typeface="{font}"/></a:rPr><a:t>{t}</a:t></a:r>'
            for t, sz, b, i, c in runs)
        out += f'<a:p><a:pPr algn="ctr"/>{rr}</a:p>'
    return out


def add_sp(tree, name, x, y, w, h, geom="rect", fill=None, line=None, lw=0.5, dash=None, paras=None,
           adj=None, alpha=None, font="Times New Roman"):
    av = f'<a:gd name="adj" fmla="val {adj}"/>' if adj is not None else ""
    body = _runs(paras, font) if paras else '<a:p><a:endParaRPr lang="en-US"/></a:p>'
    xml = (f'<p:sp {NS}><p:nvSpPr><p:cNvPr id="{next(_ids)}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
           f'<p:spPr><a:xfrm><a:off x="{_e(x)}" y="{_e(y)}"/><a:ext cx="{_e(w)}" cy="{_e(h)}"/></a:xfrm>'
           f'<a:prstGeom prst="{geom}"><a:avLst>{av}</a:avLst></a:prstGeom>{_fill(fill, alpha)}{_ln(line, lw, dash)}</p:spPr>'
           f'<p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"/><a:lstStyle/>{body}'
           f'</p:txBody></p:sp>')
    tree.append(etree.fromstring(xml))


def add_line(tree, name, x1, y1, x2, y2, c, lw, dash=None, tail=False):
    flip = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
    xml = (f'<p:cxnSp {NS}><p:nvCxnSpPr><p:cNvPr id="{next(_ids)}" name="{name}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
           f'<p:spPr><a:xfrm{flip}><a:off x="{_e(min(x1, x2))}" y="{_e(min(y1, y2))}"/>'
           f'<a:ext cx="{_e(abs(x2 - x1))}" cy="{_e(abs(y2 - y1))}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
           f'{_ln(c, lw, dash, tail)}</p:spPr></p:cxnSp>')
    tree.append(etree.fromstring(xml))


def badge(tree, name, x, y, d, fill, text, size, font="Times New Roman"):
    add_sp(tree, name, x, y, d, d, "ellipse", fill=fill, line="FFFFFF", lw=0.5,
           paras=[[(text, size, True, False, "FFFFFF")]], font=font)


def add_extras(prs, slide):
    tree = slide.shapes._spTree
    shapes = {sh.name: sh for sh in leaves(slide.shapes)}

    # 1. only the two targets keep a colour in the 3D view
    for sh in leaves(slide.shapes):
        if sh.shape_type == 6 and sh.name.startswith("Box ") and sh.name not in ("Box Fridge", "Box Workbench"):
            for node in sh._element.iter(f"{{{A}}}srgbClr"):
                node.set("val", FAINT)

    # 2. the spatial cue pi-Atlas gets at step 2: the subtask plus the robot-relative target pose p
    # chip beside the fridge; the cued point p is marked on the fridge door with the method figure's reticle
    tx, ty = 130.2, 74.8  # target centre, on the fridge door below marker 2
    add_sp(tree, "Cue chip", 85.0, 55.5, 36, 12.5, "roundRect", fill=XYZ_FILL, line=XYZ_EDGE, lw=0.6, adj=30000,
           paras=[[("π-Atlas", 5.2, True, True, INK)],
                  [("\u201cget food\u201d + ", 5.2, False, True, INK), ("p", 5.2, True, True, XYZ_EDGE)]])
    # the method figure's target reticle (make_method_svg.py, "the spatial target p_k"): a ring r=10 with four ticks
    # from 6 to 15, ink under yellow; its units scaled so both print the same size (method: 7.16 in over 1428 units;
    # this figure: 216 pt printed at the ~3.5 in column width)
    u = (7.16 * 72 / 1428) / (3.5 * 72 / 216)
    for j, (col, w_) in enumerate(((INK, 4.4), (XYZ, 2.4))):
        r = 10 * u
        add_sp(tree, f"Cue target ring {j}", tx - r, ty - r, 2 * r, 2 * r, "ellipse", fill=None, line=col, lw=w_ * u)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            add_line(tree, f"Cue target tick {j}", tx + 6 * u * dx, ty + 6 * u * dy, tx + 15 * u * dx, ty + 15 * u * dy,
                     col, w_ * u)

    # 3. raise the stage row so the replan loop and its label clear the bottom edge; shorten the bus drops to match
    for sh in leaves(slide.shapes):
        if sh.name.startswith(("Stage ", "Arrow after ")) or sh.name in ("Replan loop", "Label replan"):
            sh.top += Pt(DROP - RAISE)
        elif sh.name.startswith("Memory to "):
            sh.height += Pt(DROP - RAISE)
    # the replan loop's legs as long as the bus drops, so its arrowhead into Plan has a shaft too
    loop, drop = shapes["Replan loop"], shapes["Memory to Plan"]
    global LOOP_EXTRA
    LOOP_EXTRA = (drop.height - loop.height) / EMU
    shapes["Label replan"].top += drop.height - loop.height
    loop.height = drop.height

    # 4. Reflect outcomes on the step line: every step confirmed, step 2 after one retry
    for k, sx in enumerate((36, 87, 138, 189), 1):
        st = shapes[f"Station {k}"]
        sx, sy = st.left / EMU, st.top / EMU
        badge(tree, f"Done {k}", sx + 5.4, sy - 1.6, 4.4, SUCCESS, "✓", 3.6, font="DejaVu Sans")
        if k == 2:
            badge(tree, "Retry 2", sx - 2.8, sy - 1.6, 4.4, FAIL, "↻", 3.6, font="DejaVu Sans")

    # 5. the map changes: the food leaves the fridge (ghost) and is now on the table
    fr, tb = shapes["Map Fridge"], shapes["Map Workbench"]
    fx, fy = fr.left / EMU + fr.width / EMU / 2, fr.top / EMU + fr.height / EMU / 2
    add_sp(tree, "Map food (was)", fx - 1.4, fy - 1.4, 2.8, 2.8, "roundRect", fill=None, line="4A4A4A", lw=0.4,
           dash="sysDot", adj=25000)
    tx, ty = tb.left / EMU + tb.width / EMU - 4.2, tb.top / EMU + tb.height / EMU / 2
    add_sp(tree, "Map food (now)", tx - 1.4, ty - 1.4, 2.8, 2.8, "roundRect", fill="4A4A4A", line="FFFFFF", lw=0.3,
           adj=25000)
    add_sp(tree, "Map label food", tx - 6, ty - 7.4, 12, 4, paras=[[("food", 4.6, False, True, "4A4A4A")]])

    # 6. head-camera views at steps 2 and 4, with the target boxed and the cued point in yellow
    th = make_thumbs(HERE / "assets")
    W, H = 44.0, 24.75
    for name, x, y, col, dark, k, (lx, ly, mx, my) in (
        ("fridge", 169.5, 36.5, FRIDGE, FRIDGE_D, 2, (169.5, 52.0, 133.4, 64.0)),
        ("table", 2.0, 36.5, TABLE, TABLE_D, 4, (38.0, 61.25, 47.8, 86.0)),
    ):
        add_line(tree, f"Leader {name}", lx, ly, mx, my, dark, 0.6, dash="sysDash")
        pic = slide.shapes.add_picture(str(th[name]), Pt(x), Pt(y), Pt(W), Pt(H))
        pic.name = f"Head camera {name}"
        pic.line.color.rgb = __import__("pptx").dml.color.RGBColor.from_string(col)
        pic.line.width = Pt(1.0)
        badge(tree, f"Thumb badge {k}", x - 2.2, y - 2.2, 6.4, dark, str(k), 5.2)


prs = Presentation(SRC)
slide = prs.slides[0]
recolour(slide.shapes._spTree, RECOLOUR)

for sh in list(leaves(slide.shapes)):
    if sh.name in STAGES:
        fill_old, line_old, fill_new = STAGES[sh.name]
        recolour(sh._element, {fill_old: fill_new, line_old: INK})
        tf = sh.text_frame
        for para in tf.paragraphs[1:]:  # drop the small subtitle line
            para._p.getparent().remove(para._p)
    if sh.name in DELETE:
        sh._element.getparent().remove(sh._element)
    if sh.name.startswith("Table highlight"):  # flat-colour overlay: keep alpha, swap rgb
        img = sh._element.xpath(".//a:blip/@r:embed")[0]
        part = slide.part.related_part(img)
        im = Image.open(io.BytesIO(part.blob)).convert("RGBA")
        a = im.getchannel("A")
        im = Image.new("RGBA", im.size, tuple(int(TABLE[i : i + 2], 16) for i in (0, 2, 4)) + (0,))
        im.putalpha(a)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        part._blob = buf.getvalue()

add_extras(prs, slide)
prs.slide_height = Pt(200 + DROP + LOOP_EXTRA)  # caption gone: trim the empty band at the bottom
prs.save(OUT)
print("wrote", OUT)
