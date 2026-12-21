"""
Scores every predictions file and writes the result tables for the report.

  python evaluate.py              # the "all" split
  python evaluate.py --split val  # my main test set

Main setting: a PR counts as inconsistent (positive) when its label is partial or misaligned.
Strict setting (the paper's definition): only misaligned is positive, and partial counts as aligned.
In the strict setting, an LLM only counts as flagging a PR when its verdict is "misaligned".
"""
import argparse
import glob
import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np

from common import RESULTS, TYPES, bootstrap_ci, holm, load_jsonl, mcnemar, mcnemar_by_class, paired_bootstrap_f1, prf

PRED = os.path.join(RESULTS, "predictions")
TABLES = os.path.join(RESULTS, "tables")


# ---------------- loading ----------------

def load_runs(split):
    """
    Returns {(model, strategy): {run number: [records]}}.
    I ran the models once on "all" (620 PRs). "val" is the part of it that comes from the paper's validation sample.
    """
    runs = defaultdict(dict)
    source = "all" if split == "val" else split
    paths = glob.glob(os.path.join(PRED, f"*_{source}_run*.jsonl"))
    if split == "val":
        # Sonnet was only run on the val PRs and Qwen on the 150 PR sample. These files are added last, so they win.
        paths += glob.glob(os.path.join(PRED, "*_val_run*.jsonl"))
        paths += glob.glob(os.path.join(PRED, "*_val150_run*.jsonl"))

    for path in paths:
        name = os.path.basename(path)[:-len(".jsonl")]
        if "_limit" in name:
            continue  # short test runs
        model, strategy, _, run = name.rsplit("_", 3)
        records = sorted(load_jsonl(path), key=lambda r: r["pr_id"])
        if split == "val":
            records = [r for r in records if r["in_validation_sample"]]
        run_number = int(run[len("run"):])
        runs[(model, strategy)][run_number] = records
    return runs


def first_run(by_run):
    """Most tables use the first run (run 0) of each configuration."""
    return by_run[min(by_run)]


def gold(records):
    return [r["binary"] for r in records]


def flags(records):
    return [r["pred_binary"] for r in records]


def matched_by_pr(records_a, records_b):
    """Keeps only the PRs that both configurations have, in the same order (Sonnet and Qwen don't have every PR)."""
    b_by_id = {r["pr_id"]: r for r in records_b}
    a_kept = [r for r in records_a if r["pr_id"] in b_by_id]
    b_kept = [b_by_id[r["pr_id"]] for r in a_kept]
    return a_kept, b_kept


def strict_view(records):
    """The paper's setting: partial PRs are left out, and only "misaligned" counts on both sides."""
    kept = [r for r in records if r["label"] != "partial"]
    y = [int(r["label"] == "misaligned") for r in kept]
    p = [int(r["pred_verdict"] == "misaligned") for r in kept]
    return y, p


def type_scores(records):
    """RQ3: for the inconsistent PRs the model flagged, does it name the right inconsistency type?"""
    hits = [r for r in records if r["binary"] == 1 and r.get("pred_binary") == 1 and r.get("pred_type")]
    if not hits:
        return None

    gold_types = [r["failure_type"] for r in hits]
    predicted_types = [r["pred_type"] for r in hits]

    f1_per_type = []
    for t in sorted(set(gold_types)):
        scores = prf([g == t for g in gold_types], [p == t for p in predicted_types])
        f1_per_type.append(scores["f1"])

    correct = [g == p for g, p in zip(gold_types, predicted_types)]
    return {
        "n": len(hits),
        "accuracy": float(np.mean(correct)),
        "macro_f1": float(np.mean(f1_per_type)),
        "confusion": Counter(zip(gold_types, predicted_types)),
    }


# ---------------- the tables ----------------

def detection_table(runs, split, lines):
    rows = []
    for (model, strategy), by_run in sorted(runs.items()):
        records = first_run(by_run)
        y = gold(records)
        p = flags(records)
        scores = prf(y, p)
        low, high = bootstrap_ci(y, p)

        f1_each_run = []
        for run_records in by_run.values():
            f1_each_run.append(prf(gold(run_records), flags(run_records))["f1"])

        strict_y, strict_p = strict_view(records)
        strict = prf(strict_y, strict_p)

        rows.append({
            "config": f"{model}/{strategy}",
            "n": len(records),
            "pos": sum(y),
            "P": scores["precision"],
            "R": scores["recall"],
            "F1": scores["f1"],
            "CI": f"[{low:.2f}, {high:.2f}]",
            "F1_runs": " / ".join(f"{v:.3f}" for v in f1_each_run),
            "strict_F1": strict["f1"],
            "strict_R": strict["recall"],
            "failed": sum(1 for r in records if r["pred_verdict"] is None),
            "truncated": sum(1 for r in records if r.get("truncated")),
            "cost": sum(r.get("cost", 0) for r in records),
        })

    columns = ["config", "n", "pos", "P", "R", "F1", "CI", "F1_runs", "strict_F1", "strict_R", "failed", "truncated", "cost"]
    lines.append("## Detection (positive = partial or misaligned)\n")
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * len(columns))
    for row in rows:
        cells = []
        for column in columns:
            value = row[column]
            cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")

    with open(os.path.join(TABLES, f"detection_{split}.json"), "w") as f:
        json.dump(rows, f, indent=1)


def rq1_table(runs, lines):
    """RQ1: every LLM configuration compared with the heuristic, on the same PRs."""
    heuristic = runs[("heuristic", "none")][0]
    lines.append("\n## RQ1: each LLM config vs heuristic (run 0)\n")
    lines.append("McNemar = accuracy (as in the proposal); by class: inconsistent PRs caught / aligned PRs falsely flagged; bootstrap = paired 95% CI of the F1 difference.\n")
    lines.append("| config | McNemar: LLM only right | heuristic only right | p | caught: LLM only / heur only | p | false alarms avoided: LLM only / heur only | p | dF1 [95% CI] | p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    for (model, strategy), by_run in sorted(runs.items()):
        if model == "heuristic":
            continue
        records = first_run(by_run)
        # Qwen only has the 150 PR sample, so I take the heuristic's answers for the same PRs
        heuristic_by_id = {r["pr_id"]: r for r in heuristic}
        heuristic_same_prs = [heuristic_by_id[r["pr_id"]] for r in records]

        y = gold(records)
        llm_flags = flags(records)
        heuristic_flags = flags(heuristic_same_prs)

        overall = mcnemar(y, llm_flags, heuristic_flags)
        by_class = mcnemar_by_class(y, llm_flags, heuristic_flags)
        f1_difference = paired_bootstrap_f1(y, llm_flags, heuristic_flags)
        caught = by_class["positives"]
        alarms = by_class["negatives"]
        d = f1_difference

        lines.append(
            f"| {model}/{strategy} | {overall['a_only']} | {overall['b_only']} | {overall['p']:.3g} "
            f"| {caught['a_only']} / {caught['b_only']} | {caught['p']:.3g} "
            f"| {alarms['a_only']} / {alarms['b_only']} | {alarms['p']:.3g} "
            f"| {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {d['p']:.3g} |"
        )


def rq2_table(runs, llm_configs, lines):
    """RQ2: pairs that share either the model or the strategy, with Holm-adjusted p-values."""
    pairs = []
    for a, b in itertools.combinations(llm_configs, 2):
        same_model = a[0] == b[0]
        same_strategy = a[1] == b[1]
        if same_model or same_strategy:
            pairs.append((a, b))
    if not pairs:
        return

    # Qwen was only run on a 150 PR sample, so its comparisons are not on the same PRs as the others.
    # The Holm correction is only applied to the pairs that were both run on the whole split.
    full_size = max(len(first_run(runs[config])) for config in llm_configs)
    full_pairs = []
    sample_pairs = []
    for a, b in pairs:
        if len(first_run(runs[a])) == full_size and len(first_run(runs[b])) == full_size:
            full_pairs.append((a, b))
        else:
            sample_pairs.append((a, b))

    def run_tests(pair_list):
        mcnemar_tests = []
        f1_differences = []
        for a, b in pair_list:
            records_a, records_b = matched_by_pr(first_run(runs[a]), first_run(runs[b]))
            y = gold(records_a)
            mcnemar_tests.append(mcnemar(y, flags(records_a), flags(records_b)))
            f1_differences.append(paired_bootstrap_f1(y, flags(records_a), flags(records_b)))
        return mcnemar_tests, f1_differences

    def add_rows(pair_list, mcnemar_tests, f1_differences, mcnemar_p, f1_p):
        for i, (a, b) in enumerate(pair_list):
            t = mcnemar_tests[i]
            d = f1_differences[i]
            lines.append(
                f"| {'/'.join(a)} | {'/'.join(b)} | {t['a_only']} / {t['b_only']} | {mcnemar_p[i]:.3g} "
                f"| {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {f1_p[i]:.3g} |"
            )

    lines.append("\n## RQ2: pairwise comparisons (same model or same strategy), Holm-adjusted\n")
    lines.append("| A | B | McNemar A only right / B only right | p (Holm) | dF1 = F1(A)-F1(B) [95% CI] | p (Holm) |")
    lines.append("|---|---|---|---|---|---|")
    mcnemar_tests, f1_differences = run_tests(full_pairs)
    add_rows(full_pairs, mcnemar_tests, f1_differences, holm([t["p"] for t in mcnemar_tests]), holm([t["p"] for t in f1_differences]))

    if sample_pairs:
        lines.append("\nOn the smaller sample only (not Holm-adjusted):\n")
        lines.append("| A | B | McNemar A only right / B only right | p | dF1 = F1(A)-F1(B) [95% CI] | p |")
        lines.append("|---|---|---|---|---|---|")
        mcnemar_tests, f1_differences = run_tests(sample_pairs)
        add_rows(sample_pairs, mcnemar_tests, f1_differences, [t["p"] for t in mcnemar_tests], [d["p"] for d in f1_differences])


def rq3_table(runs, llm_configs, lines):
    lines.append("\n## RQ3: inconsistency type on correctly flagged PRs\n")
    lines.append("| config | n | accuracy | macro-F1 |")
    lines.append("|---|---|---|---|")
    for config in llm_configs:
        scores = type_scores(first_run(runs[config]))
        if scores:
            lines.append(f"| {'/'.join(config)} | {scores['n']} | {scores['accuracy']:.3f} | {scores['macro_f1']:.3f} |")


def recall_per_type_table(runs, lines):
    lines.append("\n## Recall per gold inconsistency type (run 0)\n")
    types_present = []
    for t in TYPES:
        if any(r["failure_type"] == t for by_run in runs.values() for r in first_run(by_run)):
            types_present.append(t)

    lines.append("| config | " + " | ".join(types_present) + " |")
    lines.append("|---|" + "---|" * len(types_present))
    for config, by_run in sorted(runs.items()):
        records = first_run(by_run)
        cells = []
        for t in types_present:
            of_type = [r for r in records if r["failure_type"] == t]
            caught = sum(r["pred_binary"] for r in of_type)
            cells.append(f"{caught}/{len(of_type)}")
        lines.append(f"| {'/'.join(config)} | " + " | ".join(cells) + " |")


def f1_per_agent_table(runs, lines):
    lines.append("\n## F1 per agent (run 0)\n")
    agents = sorted({r["agent"] for by_run in runs.values() for r in first_run(by_run)})
    lines.append("| config | " + " | ".join(agents) + " |")
    lines.append("|---|" + "---|" * len(agents))
    for config, by_run in sorted(runs.items()):
        records = first_run(by_run)
        cells = []
        for agent in agents:
            of_agent = [r for r in records if r["agent"] == agent]
            f1 = prf(gold(of_agent), flags(of_agent))["f1"]
            cells.append(f"{f1:.2f}")
        lines.append(f"| {'/'.join(config)} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", choices=["dev", "val", "all", "empty"])
    args = parser.parse_args()
    os.makedirs(TABLES, exist_ok=True)

    runs = load_runs(args.split)
    if not runs:
        print("no predictions for", args.split)
        return

    lines = [f"# Results on split `{args.split}`\n"]
    detection_table(runs, args.split, lines)
    if ("heuristic", "none") in runs:
        rq1_table(runs, lines)

    llm_configs = sorted(config for config in runs if config[0] != "heuristic")
    rq2_table(runs, llm_configs, lines)
    rq3_table(runs, llm_configs, lines)
    recall_per_type_table(runs, lines)
    f1_per_agent_table(runs, lines)

    text = "\n".join(lines) + "\n"
    with open(os.path.join(TABLES, f"results_{args.split}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
