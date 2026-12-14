"""Rollout data and metrics for the Q1 (system level) and Q3 (policy level) result figures.

Reads eval_rollouts.csv, one row per rollout:
    level   system | policy
    method  Dynamem, Bumble, Cartographer, pi0.5, SERF, pi-Atlas
    task    C1 chili, C2 eggplant, C5 T block
    steps   one digit per subtask in order, 1 = success, 0 = failure (e.g. 1101)

Metrics, per method, pooled over every rollout of the tasks shown:
    success   all subtasks succeeded
    progress  (Q1) fraction of subtasks done in order before the first failure
    subtask   (Q3) fraction of subtasks that succeeded; the policy evals keep going after a failed
              subtask, so "before the first failure" would throw away most of their data

Plots: make_results_figs.py. Print the numbers: python figures/src/results_data.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent

TASKS = {"C1": "Chili", "C2": "Eggplant", "C5": "T block"}

def load() -> dict:
    data = defaultdict(list)  # (level, method, task) -> [steps]
    with open(HERE / "eval_rollouts.csv") as f:
        for r in csv.DictReader(f):
            if r["steps"].strip():
                data[r["level"], r["method"], r["task"]].append([int(c) for c in r["steps"].strip()])
    return data


def in_order(s: list[int]) -> float:
    n = next((i for i, x in enumerate(s) if not x), len(s))
    return n / len(s)


def metrics(eps: list[list[int]]) -> dict | None:
    if not eps:
        return None
    return {
        "n": len(eps),
        "success": sum(all(s) for s in eps) / len(eps),
        "progress": sum(in_order(s) for s in eps) / len(eps),
        "subtask": sum(sum(s) for s in eps) / sum(len(s) for s in eps),
    }


def report(data):
    for level, meths in (("system", ["Dynamem", "Bumble", "Cartographer"]), ("policy", ["pi0.5", "SERF", "pi-Atlas"])):
        for meth in meths:
            for t in [*TASKS, None]:
                eps = data[level, meth, t] if t else [s for tt in TASKS for s in data[level, meth, tt]]
                m = metrics(eps)
                if m:
                    print(f"{level:6} {meth:12} {t or 'all':4} n={m['n']:2}  success {m['success']:.0%}"
                          f"  progress {m['progress']:.0%}  subtask {m['subtask']:.0%}")  # fmt: skip


if __name__ == "__main__":
    report(load())
