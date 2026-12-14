"""Rebuild eval_rollouts.csv from the shared eval spreadsheet (standard library only).

Sheet "Evals" holds the system-level trials, sheet "Evals 10 Trials" the policy-level ones. In each,
a block starts with the method name in column A; its rows are the numbered subtasks (column B) with
one 1/0 cell per trial, then a "Full Task Success" row, which is ignored: success is recomputed from
the subtasks. Trials with no cells at all (e.g. SERF on the T block) are left out. A blank cell inside
a trial that was run is a subtask that was never attempted and is scored as a failure (noted in the CSV).

Usage: python figures/src/import_evals.py figures/src/Pi-Atlas_Evals3.xlsx
"""

from __future__ import annotations

import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}  # fmt: skip
SHEETS = {"Evals": "system", "Evals 10 Trials": "policy"}
METHODS = {"Dynamem": "Dynamem", "Bumble": "Bumble", "Pi-Atlas Full System": "Cartographer",
           "Pi-Atlas": "pi-Atlas", "pi05": "pi0.5", "SERF": "SERF"}  # fmt: skip
TASKS = {"Chili": "C1", "Eggplant": "C2", "Drawer to Drawer": "C5"}


def read_sheets(path: Path) -> dict[str, dict[tuple[int, str], str]]:
    """{sheet name: {(row, column letter): value}}"""
    z = zipfile.ZipFile(path)
    shared = [
        "".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)
    ]
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for sh in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS):
        target = rels[sh.get(f"{{{NS['r']}}}id")].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        cells = {}
        for c in ET.fromstring(z.read(target)).iter(f"{{{NS['m']}}}c"):
            v = c.find("m:v", NS)
            if v is None or v.text is None:
                continue
            col, row = re.fullmatch(r"([A-Z]+)(\d+)", c.get("r")).groups()
            cells[int(row), col] = shared[int(v.text)] if c.get("t") == "s" else v.text
        out[sh.get("name")] = cells
    return out


def rollouts(cells: dict, level: str, source: str):
    rows = sorted({r for r, _ in cells})
    trial_cols = []  # columns headed "Trial n", from the first task header row
    task = method = None
    steps: dict[str, list[str]] = {}

    def flush():
        if method and steps:
            for k, col in enumerate(trial_cols, 1):
                vals = [s[k - 1] for s in steps.values()]
                if all(v == "" for v in vals):
                    continue  # trial not run
                note = "blank subtask cell scored as failure (not attempted)" if "" in vals else ""
                yield [level, METHODS[method], task, k, "".join(v or "0" for v in vals), source, note]

    for r in rows:
        a, b = cells.get((r, "A"), ""), cells.get((r, "B"), "")
        if m := re.match(r"T\d+: (.+?) \(", a):
            yield from flush()
            task, method, steps = TASKS[m.group(1)], None, {}
        elif a == "Method" and b == "Step / Metric":
            trial_cols = [c for (rr, c), v in sorted(cells.items()) if rr == r and v.startswith("Trial ")]
        elif task and a in METHODS:
            yield from flush()
            method, steps = a, {}
        if task and method and re.match(r"\d+\. ", b):
            vals = []
            for col in trial_cols:
                v = cells.get((r, col), "")
                vals.append(str(int(float(v))) if v not in ("", "-", "None") else "")
            steps[b] = vals
    yield from flush()


def main(xlsx: Path):
    sheets = read_sheets(xlsx)
    out = [["level", "method", "task", "trial", "steps", "source", "note"]]
    for name, level in SHEETS.items():
        out += rollouts(sheets[name], level, xlsx.name)
    with open(HERE / "eval_rollouts.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    print(f"wrote {len(out) - 1} rollouts to {HERE / 'eval_rollouts.csv'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
