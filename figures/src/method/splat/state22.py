"""Step-17 ("close the drawer | drawer#734") robot state from the tick log -> 37-dim pi-atlas layout + the action chunk."""
import json, sys, numpy as np
S = "/home/lairlab/projects/pi-atlas-inference-system/outputs/sequencer/seq-20261204-073434-a50798/ticks.jsonl"
t0 = None
for line in open(S):
    r = json.loads(line)
    if r.get("step") != 17: continue
    if r.get("kind") == "subtask_start": t0 = r["time"]
    if r.get("type") == "chunk" and t0 and r["time"] - t0 >= 6.3: break
s = np.array(r["state"], float)  # 22: L arm 7, R arm 7, grips 2, neck pan/tilt deg 2, base vel 3, lift 1
st = np.zeros(37); st[0:14] = s[0:14]; st[14] = s[14]; st[30] = s[21]; st[31] = s[16]; st[32] = s[17]
np.save(sys.argv[1] + "_state37.npy", st)
np.save(sys.argv[1] + "_chunk.npy", np.array(r["chunk"], float))
json.dump({"t_rel": r["time"] - t0, "prompt": r["prompt"], "target": r["target"], "right_grip": s[15], "state22": s.tolist()},
          open(sys.argv[1] + "_meta.json", "w"), indent=1)
print(r["prompt"], "lift", s[21], "neck", s[16], s[17], "chunk", np.array(r["chunk"]).shape)
