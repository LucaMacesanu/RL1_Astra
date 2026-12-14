"""Crop list for the setup figure.

(row, label, task-dir prefix, session, (seek s, offset s), box x0 y0 x1 y1 in the 640x360 head-camera frame).
Frames come from pi_atlas_full_j22-step49999 evaluation rollouts (head camera, zed_left_color.mp4). A frame is
taken with ffmpeg as -ss <seek> -i video -ss <offset>, i.e. input seek then exact decode forward.
"""

RF = "/media/lairlab/exos/pi-atlas/rollout_frames/pi_atlas_full_j22-step49999"
C1, C2, C3, C4, C5 = ("c1", "2026-12-02_190942"), ("c2", "2026-12-02_203159"), ("c3", "2026-12-02_204918"), \
    ("c4", "2026-12-02_211204"), ("c5__i", "2026-12-02_212236")
T3 = ("t3", "2026-12-02_131400")

CROPS = [
    ("pnp", "chili", *T3, (0.0, 94.0), (390, 185, 520, 315)),
    ("pnp", "eggplant", *C2, (32.0, 0.0), (405, 140, 525, 260)),
    ("pnp", "T block", *C5, (287.4, 0.0), (165, 135, 300, 270)),
    ("pnp", "soda", *C3, (255.0, 25.0), (115, 145, 255, 285)),
    ("pnp", "food", *C4, (0.0, 0.0), (245, 90, 380, 225)),
    ("pnp", "plate", *C2, (32.0, 0.0), (285, 135, 420, 270)),
    ("pnp", "basket", *C1, (0.0, 0.0), (275, 135, 415, 275)),
    ("loco", "drawer", *C5, (50.0, 11.0), (288, 100, 442, 266)),  # closed, from ~2 m
    ("loco", "fridge", *C3, (95.0, 37.5), (0, 0, 520, 270)),
    ("loco", "microwave", *C4, (300.0, 16.5), (382, 108, 552, 196)),  # whole, door open, from afar
]
