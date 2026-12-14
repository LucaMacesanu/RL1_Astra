"""Extract the real data behind the method figure into figures/src/method/assets/.

Run once (or when changing the source session); make_method_svg.py only reads assets/.

  uv run --with pillow --with numpy python figures/src/method/build_assets.py

Sources:
- Kitchen view: the C003 kitchen Gaussian splat with the YOR model composited at its step-17 pose and joints
  (scripts and notes in splat/).
- Rollout: the deployed Cartographer system on task C5 ("T block: drawer unit top into the kitchen drawer"),
  session seq-20261204-073434-a50798 in pi-atlas-inference-system/outputs/sequencer. Frames are the head
  camera (zed_left). Progress is the supervisor's spatial Bellman history VFE (bellman_hist_vfe_spatial), as
  scored by the sequencer at ~1 Hz. That run completed on the VFE's EMA (vfe_mode "ema", ema_strength 0.85,
  i.e. tau = 4.25 s, threshold 0.7; outputs/system/20261204-064149/supervisor.log); the EMA here is recomputed
  from the logged scores with the same tau.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "assets"
SESSION = Path.home() / "projects/pi-atlas-inference-system/outputs/sequencer/seq-20261204-073434-a50798"

TAU_S = 0.85 * 5.0  # deployed EMA time constant
EMA_THRESHOLD = 0.7  # deployed completion threshold on the EMA
VALUE_STEP = 0  # "pick up the T": completed (EMA crossed 0.7 at t = 15.5 s)
STALL_STEP = 16  # "close the drawer": stalled, then replanned by the planner


def kitchen_view() -> None:
    """Third-person view of the kitchen splat with YOR posed as in o_t (splat/README.md): crop of the full render."""
    im = Image.open(HERE / "splat/kitchen_yor_step17.png").convert("RGB")  # 1500 x 900
    im.crop((0, 0, 1500, 893)).resize((1350, 804), Image.LANCZOS).save(OUT / "kitchen_view.jpg", quality=92)


CUR_STEP, CUR_FRAME = 17, "00006.43.jpg"  # the active step: "close the drawer", re-grounded to drawer#734


def frames() -> None:
    """The figure's "now": the first attempt at "close the drawer | drawer#734" after the planner's replan."""
    cur = SESSION / f"rollout/step{CUR_STEP:03d}/zed_left_color"
    shutil.copy(cur / CUR_FRAME, OUT / "obs_head.jpg")  # observation o_t
    shutil.copy(cur / CUR_FRAME, OUT / "act_head.jpg")  # same frame, target and predicted motion drawn in the SVG
    hist = [f for f in sorted(cur.iterdir()) if f.name < CUR_FRAME][-8:]
    for i, f in enumerate(hist):  # VFE history thumbnails, the frames just before o_t
        Image.open(f).resize((160, 90), Image.LANCZOS).save(OUT / f"hist_{i}.jpg", quality=90)


def memory_frames(n: int = 7) -> None:
    """Short-term memory thumbnails: head-camera frames from the stalled step, evenly spaced over the rollout."""
    files = sorted((SESSION / f"rollout/step{STALL_STEP:03d}/zed_left_color").iterdir())
    for i in range(n):
        f = files[round(i * (len(files) - 1) / (n - 1))]
        Image.open(f).resize((160, 90), Image.LANCZOS).save(OUT / f"mem_{i}.jpg", quality=90)


def object_view() -> None:
    """The planner's object(drawer#734, view=best) result, checked before re-grounding "close the drawer"."""
    shutil.copy(SESSION / "objects/drawer_734_best_074154.jpg", OUT / "obj_drawer734.jpg")


def traces() -> None:
    rows = [json.loads(line) for line in open(SESSION / "sequencer.jsonl")]
    steps, cur = {}, None
    for r in rows:
        if r.get("type") == "subtask_start":
            cur = {"subtask": r["subtask"], "t0": r["time"], "t": [], "v": []}
            steps[r["step"]] = cur
        elif r.get("type") == "score" and cur is not None:
            cur["t"].append(round(r["time"] - cur["t0"], 2))
            cur["v"].append(round(r["progress"], 4))
        elif r.get("type") == "subtask_end" and cur is not None:
            cur["outcome"] = r.get("outcome")

    def ema(t, v):
        out, e, tp = [], None, None
        for ti, vi in zip(t, v):
            e = vi if e is None else e + (1 - math.exp(-(ti - tp) / TAU_S)) * (vi - e)
            tp = ti
            out.append(round(e, 4))
        return out

    data = {"tau_s": TAU_S, "ema_threshold": EMA_THRESHOLD, "session": SESSION.name}
    for key, k in (("value", VALUE_STEP), ("stall", STALL_STEP)):
        s = steps[k]
        t, v = s["t"], s["v"]
        if v and v[-1] == 1.0 and len(v) > 1:  # the sequencer reports 1.0 once completion fired: not a VFE value
            t, v = t[:-1], v[:-1]
        data[key] = {"step": k, "subtask": s["subtask"], "outcome": s.get("outcome"), "t": t, "v": v,
                     "ema": ema(t, v)}
    (OUT / "traces.json").write_text(json.dumps(data, indent=1))
    for key in ("value", "stall"):
        d = data[key]
        print(f"{key}: step {d['step']} '{d['subtask']}' ({d['outcome']}), n={len(d['v'])}, "
              f"raw max {max(d['v']):.2f}, EMA max {max(d['ema']):.2f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    kitchen_view()
    frames()
    memory_frames()
    object_view()
    traces()
