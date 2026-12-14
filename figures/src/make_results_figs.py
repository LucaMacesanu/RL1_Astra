"""Q1 (system level) and Q3 (policy level) result figures, in the VICTR paper's bar-chart style.

Default: writes the paper figures figures/fig_q1.pdf and figures/fig_q3.pdf (layout "B": one group
per task, one bar per method) from eval_rollouts.csv only. A cell with no rollouts yet is a dashed
"pending" outline; a cell with fewer than 5 rollouts is marked with its n.

--drafts: writes all four layout variants to output_figures/drafts/ (git-ignored), filling empty
cells from PLACEHOLDER, hatched and labelled "placeholder". Those numbers are made up for layout
only and never reach the paper figures.

Run: uv run --with matplotlib python figures/src/make_results_figs.py [--drafts]
"""

from __future__ import annotations

import colorsys
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_data import TASKS, load, metrics  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "output_figures" / "drafts"  # git-ignored
FIGS = REPO / "figures"
DRAFTS = "--drafts" in sys.argv

# Layout-only stand-ins, (success, light) in %, for cells with no data yet.
PLACEHOLDER = {
    ("system", "Cartographer", "C1"): (60, 80),
    ("system", "Cartographer", "C2"): (67, 83),
    ("system", "Cartographer", "C5"): (40, 70),
    ("policy", "pi0.5", "C1"): (0, 30),
    ("policy", "pi0.5", "C2"): (60, 65),
    ("policy", "pi0.5", "C5"): (0, 35),
    ("policy", "SERF", "C5"): (0, 30),
}

# VICTR paper colour scheme, copied from icl_ws/promotional_material/icl_paper/scripts/colors.py:
# a base pastel per method, saturated +0.30 for the solid (success) segment, and a tint of that
# blended 45% toward white for the light segment. Grey pairs use #d9d9d9 with dark-grey labels.
VICTR_PALETTE = {"red": "#FFC5C5", "mint": "#C7EFE0", "green": "#B4E5A2", "blue": "#C0E5EF",
                 "yellow": "#FFE89F"}  # fmt: skip
SATURATION_DELTA = 0.30
GREY_FILL, GREY_LABEL = "#d9d9d9", "0.2"


def _hls(hex_color, fn):
    r, g, b = (int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
    r, g, b = colorsys.hls_to_rgb(*fn(*colorsys.rgb_to_hls(r, g, b)))
    return "#{:02x}{:02x}{:02x}".format(round(r * 255), round(g * 255), round(b * 255))


def lighten(c, amount=0.45):
    return _hls(c, lambda h, l, s: (h, l + (1 - l) * amount, s))


def saturate(c, delta=SATURATION_DELTA):
    return _hls(c, lambda h, l, s: (h, l, min(1.0, max(0.0, s + delta))))


def pair(name):
    """(solid, light) colours for a method, as in the VICTR figures."""
    if name == "grey":
        return GREY_FILL, lighten(GREY_FILL)
    solid = saturate(VICTR_PALETTE[name])
    return solid, lighten(solid)


# Ours is yellow in both figures, as VICTR (ours) is in its paper; pi0.5 keeps VICTR's red.
SYSTEMS = {"Dynamem": "mint", "Bumble": "green", "Cartographer": "yellow"}
POLICIES = {"pi0.5": ("$\\pi_{0.5}$", "red"), "SERF": ("SERF", "blue"), "pi-Atlas": ("$\\pi$-Atlas", "yellow")}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "Times"],
    "font.size": 7, "axes.linewidth": 0.8, "pdf.fonttype": 42,
    "mathtext.fontset": "stix", "axes.titlesize": 7.5, "hatch.linewidth": 0.4,
})  # fmt: skip

DATA = load()


def cell(level, meth, tasks, light_key):
    """(success %, light %, n, placeholder?) pooled over tasks, or None if nothing at all."""
    eps = [s for t in tasks for s in DATA[level, meth, t]]
    if eps and all(DATA[level, meth, t] for t in tasks):
        m = metrics(eps)
        return 100 * m["success"], 100 * m[light_key], m["n"], False
    ph = [PLACEHOLDER.get((level, meth, t)) if DRAFTS else None for t in tasks]
    if any(p is None for p in ph):
        return None
    return sum(p[0] for p in ph) / len(ph), sum(p[1] for p in ph) / len(ph), 0, True


def stacked(ax, x, w, c, colors, bold=False):
    tc = GREY_LABEL if colors[0] == GREY_FILL else "black"
    if c is None:
        ax.bar(x, 30, w, fill=False, ec="#b0b0b0", ls="--", lw=0.6, zorder=2)
        ax.text(x, 15, "pending", ha="center", va="center", rotation=90, fontsize=5, color="#999")
        return
    lo, hi, n, ph = c
    hatch = "////" if ph else None
    ax.bar(x, hi, w, color=colors[1], ec="black", lw=0.5, hatch=hatch, zorder=2)
    ax.bar(x, lo, w, color=colors[0], ec="black", lw=0.5, hatch=hatch, zorder=2)
    ax.text(x, hi + 1.5, f"{hi:.1f}", ha="center", va="bottom", fontsize=6,
            weight="bold" if bold else "normal", color=tc)  # fmt: skip
    if hi - lo >= 12 and lo >= 9:
        ax.text(x, lo + 1.5, f"{lo:.1f}", ha="center", va="bottom", fontsize=6, color=tc)
    elif lo >= 9:
        ax.text(x, lo - 1.5, f"{lo:.1f}", ha="center", va="top", fontsize=6, color=tc)
    if 0 < n < 5:
        ax.text(x, 3, f"n={n}", ha="center", va="bottom", rotation=90, fontsize=5, color="0.35")
    if ph:
        ax.text(x, 3, "placeholder", ha="center", va="bottom", rotation=90, fontsize=5, color="#c03030")


def frame(ax, ylabel, title):
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", alpha=0.3, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, pad=4)


def two_level_xticks(ax, groups, inner, w):
    """Inner labels (small) under each bar, group labels below them, as in the screenshot."""
    ax.set_xticks(range(len(groups)), [""] * len(groups))
    ax.tick_params(axis="x", length=3)
    k = len(inner)
    for g, name in enumerate(groups):
        for j, lab in enumerate(inner):
            ax.text(g + (j - (k - 1) / 2) * w, -6, lab, ha="center", va="top", fontsize=5.5,
                    transform=ax.transData)  # fmt: skip
        ax.text(g, -15, name, ha="center", va="top", fontsize=7, transform=ax.transData)


def legend_success(ax, light, loc="upper left"):
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, fc="#bdbdbd", ec="k", lw=0.5),
                 plt.Rectangle((0, 0), 1, 1, fc="#e6e6e6", ec="k", lw=0.5)],
        labels=["Success", light], fontsize=5.5, frameon=False, loc=loc, ncol=2,
        handlelength=1.2, columnspacing=0.8, borderaxespad=0.2,
    )  # fmt: skip


def save(fig, name, paper_name=None):
    """Drafts go to output_figures/drafts; otherwise only the paper layouts are kept, in figures/."""
    if DRAFTS:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=250)
    elif paper_name:
        fig.savefig(FIGS / f"{paper_name}.pdf")
        fig.savefig(REPO / "output_figures" / f"{paper_name}_preview.png", dpi=250)
    plt.close(fig)


# Q1-A: one stacked bar per system, all three tasks pooled.
def q1_overall():
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    for i, (m, col) in enumerate(SYSTEMS.items()):
        stacked(ax, i, 0.5, cell("system", m, TASKS, "progress"), pair(col), bold=m == "Cartographer")
    ax.set_xticks(range(3), list(SYSTEMS), fontsize=7)
    frame(ax, "Rate (%)", "System comparison, 3 long-horizon tasks")
    legend_success(ax, "Progress")
    fig.tight_layout(pad=0.3)
    save(fig, "q1_A_overall")


# Q1-B: screenshot layout, one group per task, one coloured bar per system.
def q1_per_task():
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    w = 0.27
    for g, t in enumerate(TASKS):
        for j, (m, col) in enumerate(SYSTEMS.items()):
            stacked(ax, g + (j - 1) * w, w, cell("system", m, [t], "progress"), pair(col),
                    bold=m == "Cartographer")  # fmt: skip
    frame(ax, "Rate (%)", None)
    two_level_xticks(ax, list(TASKS.values()), ["DM", "BB", "Ours"], w)
    legend_success(ax, "Progress", loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "q1_B_per_task", "fig_q1")


# Q3-A: screenshot layout exactly: per policy, coloured = Chili (needs navigation), grey = Eggplant.
def q3_pairs():
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    w = 0.36
    for g, (m, (_, col)) in enumerate(POLICIES.items()):
        stacked(ax, g - w / 2, w, cell("policy", m, ["C1"], "subtask"), pair(col), bold=True)
        stacked(ax, g + w / 2, w, cell("policy", m, ["C2"], "subtask"), pair("grey"))
    frame(ax, "Rate (%)", None)
    two_level_xticks(ax, [lab for lab, _ in POLICIES.values()], ["Chili", "Eggplant"], w)
    legend_success(ax, "Subtask success")
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "q3_A_pairs")


# Q3-B: one group per task, one bar per policy (same grammar as Q1-B, so the two read together).
def q3_per_task():
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    w = 0.27
    for g, t in enumerate(TASKS):
        for j, (m, (_, col)) in enumerate(POLICIES.items()):
            stacked(ax, g + (j - 1) * w, w, cell("policy", m, [t], "subtask"), pair(col),
                    bold=m == "pi-Atlas")  # fmt: skip
    frame(ax, "Rate (%)", None)
    two_level_xticks(ax, list(TASKS.values()), ["$\\pi_{0.5}$", "SERF", "Ours"], w)
    legend_success(ax, "Subtask success")
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "q3_B_per_task", "fig_q3")


if __name__ == "__main__":
    (REPO / "output_figures").mkdir(exist_ok=True)
    q1_per_task()
    q3_per_task()
    if DRAFTS:
        q1_overall()
        q3_pairs()
    print(OUT if DRAFTS else f"{FIGS}/fig_q1.pdf, fig_q3.pdf")
