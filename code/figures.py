"""Makes the two figures in the report: the pipeline (fig_pipeline.pdf) and F1 with 95% CIs (fig_f1.pdf)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import PROJECT, RESULTS, bootstrap_ci, prf

OUT = os.path.join(PROJECT, "report")
INK = "#2b3440"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)


# ---------------- Figure 1: the pipeline ----------------

def box(ax, x, y, width, height, text, fill):
    shape = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fill, ec=INK, lw=1)
    ax.add_patch(shape)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=6.6, color=INK)


def arrow(ax, x1, y1, x2, y2):
    style = dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0)
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=style)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 2.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.00, 0.30, 0.12, 0.40, "Agent PR\n\ntitle,\ndescription,\nfiles, diff", "#e8eef6")
    box(ax, 0.15, 0.30, 0.14, 0.40, "Prompt builder\n\nno labels or\nagent name;\nlong diffs cut\nand marked", "#eef2e8")
    box(ax, 0.34, 0.80, 0.31, 0.17, "Zero-shot (1 call)", "#fdf2e0")
    box(ax, 0.34, 0.58, 0.31, 0.17, "Few-shot: 4 labeled dev PRs (1 call)", "#fdf2e0")
    cove_text = "Chain-of-Verification (3 calls)\n\n1. extract claims from the\n    description only\n2. check each claim against\n    the diff; list uncovered changes\n3. verdict from the checks"
    box(ax, 0.34, 0.02, 0.31, 0.51, cove_text, "#fdf2e0")
    box(ax, 0.70, 0.22, 0.155, 0.56, "Structured\nanswer (JSON)\n\nunsupported\nclaims, omitted\nchanges,\nexplanation\nverdict + type", "#e4f1ef")
    box(ax, 0.885, 0.30, 0.115, 0.40, "Flag if\nverdict is\npartial or\nmisaligned", "#f1f1f1")

    arrow(ax, 0.12, 0.50, 0.15, 0.50)
    for strategy_y in (0.885, 0.665, 0.275):  # the middle of each strategy box
        arrow(ax, 0.29, 0.50, 0.34, strategy_y)
        arrow(ax, 0.65, strategy_y, 0.70, 0.50)
    arrow(ax, 0.855, 0.50, 0.885, 0.50)
    save(fig, "fig_pipeline")


# ---------------- Figure 2: F1 with confidence intervals ----------------

def load(name, val_only=True):
    path = os.path.join(RESULTS, "predictions", name + ".jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    if val_only:
        records = [r for r in records if r["in_validation_sample"]]
    return records


def f1_chart():
    # listed from the bottom of the chart to the top
    configs = [
        ("Heuristic (Gong et al.)", "heuristic_none_all_run0"),
        ("Qwen2.5-Coder 3B, zero-shot*", "qwen_zero_val150_run0"),
        ("Haiku 5.5, CoVe", "haiku_cove_all_run0"),
        ("Haiku 5.5, zero-shot", "haiku_zero_all_run0"),
        ("Sonnet 5.5, few-shot", "sonnet_few_val_run0"),
        ("Haiku 5.5, few-shot", "haiku_few_all_run0"),
    ]
    rows = []
    for label, file_name in configs:
        records = load(file_name)
        if not records:
            continue
        y = [r["binary"] for r in records]
        p = [r["pred_binary"] for r in records]
        low, high = bootstrap_ci(y, p)
        rows.append((label, prf(y, p)["f1"], low, high))

    fig, ax = plt.subplots(figsize=(3.4, 0.36 * len(rows) + 0.5))
    for i, (label, f1, low, high) in enumerate(rows):
        color = "#8a8f98" if label.startswith("Heuristic") else "#2a5c9a"  # the baseline is grey
        ax.plot([low, high], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot([f1], [i], "o", ms=7, color=color, mec="white", mew=1.5)
        ax.text(high + 0.02, i, f"{f1:.2f}", va="center", fontsize=7.5, color=INK)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 with 95% bootstrap CI  (*150-PR sample)")
    ax.grid(axis="x", color="#e3e5e8", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_f1")


if __name__ == "__main__":
    pipeline()
    f1_chart()
