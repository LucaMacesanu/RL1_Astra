# Kitchen view with YOR at o_t (step 17, "close the drawer | drawer#734", t = 6.43 s)

Splat: `~/projects/baselines_pi_atlas/data/splats/c003_v3` (metric, wall-aligned frame: yaw 20.95 deg,
u along the kitchen wall, v towards it), cut with `figure_kitchen_splat.py --out <dir> --orange --u -4.2 -0.2 --v 1.4 5.6 --remove 178 226 227 224 225 228 182 183 184 185 53 170 171 192 222 223` (far side of the room from the kitchen counter: white cupboard and bag kept).

1. `state22.py <prefix>`: the step-17 tick state (22-D) -> 37-D pi-atlas state (`s17_state37.npy`).
2. Pose: `headcam.py u v yaw_rel state37 cam.json` gives the head_zed_left camera; `splatview.py` renders the splat
   from it beside the real frame. Matched by eye (bag and white cupboard): robot (u, v) = (-2.3, 4.4), facing away from the kitchen wall (yaw_rel 270).
3. Render (envs/splat, calls `robot_render.py` in envs/sophia):

       MUJOCO_GL=egl envs/splat/bin/python compose.py --run <cut> --out kitchen_yor_step17.png --size 1500 900 \
         --ss 2 --fit 0 --focal 1.2 --eye -0.9 5.4 2.6 --target -2.25 3.85 0.7 --robot -2.3 4.4 270 \
         --unit -2.22 3.72 0.22 \
         --lift 0.40 --no-proxy --tint --clean-base --erase-wall

Caveats: the drawer unit is not in the scan: it is a low-poly proxy (robot_render.py drawer_unit()), placed from the
step-17 target (0.415 m ahead, 0.187 m left of the base), top drawer open 0.22 m with the T block inside; the Sophia model's lift is capped at
0.40 m (the run used 0.459 m).
