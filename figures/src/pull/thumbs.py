"""Head-camera thumbnails for the pull figure, from real pi_atlas_full_j22-step49999 evaluation rollouts.

The pull figure's task (food from the fridge to the table) was not itself run, so each thumbnail is the closest
real view: at the open fridge with the robot grasping an item (C3, soda out of the fridge) and over the workshop
table at a placement target (C1, chili task, first frame). Boxes are drawn by hand in the 640x360 frame;
the yellow dot marks the target the spatial cue points at.
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

RF = Path("/media/lairlab/exos/pi-atlas/rollout_frames/pi_atlas_full_j22-step49999")
# name: (rollout dir, seek s, box (x0, y0, x1, y1), box colour, target dot (x, y))
THUMBS = {
    "fridge": ("c3__fridge__soda_out__then_back_in/2026-12-02_204918", 256.0, (4, 40, 476, 330), "#A66CC1", (186, 205)),
    "table": ("c1__chili__workshop_table_to_the_living_room_plate/2026-12-02_190942", 0.0, (296, 160, 420, 262),
              "#4F86C6", (357, 210)),
}
YELLOW, YELLOW_EDGE = "#F2C94C", "#8a6d12"


def make_thumbs(outdir: Path) -> dict:
    outdir.mkdir(exist_ok=True)
    out = {}
    for name, (run, seek, box, col, dot) in THUMBS.items():
        raw = outdir / f"{name}_raw.png"
        if not raw.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(seek), "-i",
                            str(RF / run / "cameras" / "zed_left_color.mp4"), "-frames:v", "1", str(raw)], check=True)
        im = Image.open(raw).convert("RGB").resize((1280, 720), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([2 * v for v in box], radius=14, outline=col, width=9)
        x, y, r = 2 * dot[0], 2 * dot[1], 17
        d.ellipse([x - r, y - r, x + r, y + r], fill=YELLOW, outline=YELLOW_EDGE, width=5)
        out[name] = outdir / f"{name}.png"
        im.save(out[name])
    return out
