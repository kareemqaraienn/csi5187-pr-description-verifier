"""Code that the other scripts share: loading the data, turning a PR into prompt text, and the metrics."""
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATA = os.path.join(PROJECT, "data")
RESULTS = os.path.join(PROJECT, "results")

LABELS = ["aligned", "partial", "misaligned"]
TYPES = [
    "phantom_changes",
    "understated_scope",
    "placeholder_or_incomplete_description",
    "misleading_specifics",
    "overstated_scope",
    "vague_or_generic_claim",
    "intent_or_change_type_mismatch",
    "other_mixed",
]

# How many characters of the PR go into the prompt (roughly 4 characters per token).
# For Claude, about 40K tokens of diff keeps every prompt under the 100K token point where Haiku gets more expensive.
# Qwen 3B runs on my laptop GPU with 4 GB of memory, so it gets a much smaller budget.
BUDGETS = {
    "claude": {"body": 20000, "diff": 160000},
    "qwen": {"body": 4000, "diff": 20000},
    "example": {"body": 3000, "diff": 4000},  # the few-shot examples are kept short on purpose
}


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def load_split(name):
    """
    dev    = 50 PRs I used to write and tune the prompts (they are never in the reported numbers)
    val    = PRs from the paper's 600 PR validation sample that have a diff, minus dev (my main test set)
    all    = all 670 PRs that have a diff, minus dev (this adds the inconsistent PRs that the heuristic picked)
    val150 = a fixed sample of 150 PRs from val, for Qwen
    empty  = PRs with no diff (I report these separately)
    """
    if name == "empty":
        return load_jsonl(os.path.join(DATA, "empty_diff_set.jsonl"))

    items = load_jsonl(os.path.join(DATA, "eval_set.jsonl"))
    with open(os.path.join(DATA, "dev_ids.txt")) as f:
        dev_ids = {int(x) for x in f.read().split()}

    if name == "dev":
        return [x for x in items if x["pr_id"] in dev_ids]

    items = [x for x in items if x["pr_id"] not in dev_ids]
    if name == "val":
        return [x for x in items if x["in_validation_sample"]]
    if name == "all":
        return items
    if name == "val150":
        return sample_val150(items)
    raise ValueError(name)


def sample_val150(items):
    """
    Qwen on my laptop is too slow for all 532 test PRs, so it gets a fixed random sample of 150.
    The sample keeps the same share of inconsistent PRs as the full test set.
    """
    val = [x for x in items if x["in_validation_sample"]]
    rnd = random.Random(150)

    inconsistent = [x for x in val if x["binary"]]
    aligned = [x for x in val if not x["binary"]]
    inconsistent.sort(key=lambda x: x["pr_id"])
    aligned.sort(key=lambda x: x["pr_id"])
    rnd.shuffle(inconsistent)
    rnd.shuffle(aligned)

    n_inconsistent = round(150 * len(inconsistent) / len(val))
    chosen = inconsistent[:n_inconsistent] + aligned[:150 - n_inconsistent]
    chosen.sort(key=lambda x: x["pr_id"])
    return chosen


def cut(text, limit, what):
    """Cuts text to the limit and adds a note saying how much was left out. Also returns whether it was cut."""
    if len(text) <= limit:
        return text, False
    note = f"\n[... {what} truncated: {len(text) - limit} more characters not shown ...]"
    return text[:limit] + note, True


def render_pr(pr, budget="claude", with_diff=True):
    """The PR as the model sees it. There are no labels, no agent name and no heuristic score in here."""
    limits = BUDGETS[budget]
    body, _ = cut(pr["body"] or "(empty description)", limits["body"], "description")

    parts = []
    parts.append("<pr_title>\n" + pr["title"] + "\n</pr_title>")
    parts.append("<pr_description>\n" + body + "\n</pr_description>")

    if with_diff:
        diff, _ = cut(pr["diff"], limits["diff"], "diff")
        stats = f"{pr['n_files']} files changed, +{pr['additions']} / -{pr['deletions']} lines"
        parts.append("<changed_files>\n" + stats + "\n" + pr["files"] + "\n</changed_files>")
        parts.append("<diff>\n" + diff + "\n</diff>")

    return "\n\n".join(parts)


def was_truncated(pr, budget):
    limits = BUDGETS[budget]
    diff_too_long = len(pr["diff"]) > limits["diff"]
    body_too_long = len(pr["body"] or "") > limits["body"]
    return diff_too_long or body_too_long


# ---------------- metrics ----------------

def prf(y_true, y_pred):
    """Precision, recall and F1, with the inconsistent PRs as the positive class."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)

    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    tn = int((~y & ~p).sum())

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def bootstrap_ci(y_true, y_pred, metric="f1", n=2000, seed=0):
    """95% percentile bootstrap interval. Each round resamples the PRs with replacement."""
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    rng = np.random.default_rng(seed)

    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        values.append(prf(y[idx], p[idx])[metric])

    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test. It only looks at the PRs where one method is right and the other is wrong."""
    from scipy.stats import binomtest

    y = np.asarray(y_true).astype(bool)
    a_right = np.asarray(pred_a).astype(bool) == y
    b_right = np.asarray(pred_b).astype(bool) == y

    only_a_right = int((a_right & ~b_right).sum())
    only_b_right = int((~a_right & b_right).sum())

    if only_a_right + only_b_right == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(only_a_right, only_a_right + only_b_right, 0.5).pvalue)

    return {"a_only": only_a_right, "b_only": only_b_right, "p": p_value}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, returned in the same order as the input."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = [0.0] * m

    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running_max

    return adjusted


def paired_bootstrap_f1(y_true, pred_a, pred_b, n=5000, seed=0):
    """F1(A) minus F1(B), computed on the same resampled PRs each round. Returns the 95% CI and a two-sided p-value."""
    y = np.asarray(y_true)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    rng = np.random.default_rng(seed)

    differences = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        f1_a = prf(y[idx], a[idx])["f1"]
        f1_b = prf(y[idx], b[idx])["f1"]
        differences.append(f1_a - f1_b)
    differences = np.array(differences)

    observed = prf(y, a)["f1"] - prf(y, b)["f1"]

    share_at_or_below_zero = (differences <= 0).mean()
    share_at_or_above_zero = (differences >= 0).mean()
    p_value = 2 * min(share_at_or_below_zero, share_at_or_above_zero)
    p_value = min(1.0, max(p_value, 1 / n))  # with n rounds the smallest p-value I can report is 1/n

    return {
        "diff": float(observed),
        "lo": float(np.percentile(differences, 2.5)),
        "hi": float(np.percentile(differences, 97.5)),
        "p": float(p_value),
    }


def mcnemar_by_class(y_true, pred_a, pred_b):
    """McNemar on the inconsistent PRs only (this compares recall) and on the aligned PRs only (this compares false alarms)."""
    y = np.asarray(y_true).astype(bool)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)

    on_inconsistent = mcnemar(y[y], a[y], b[y])
    on_aligned = mcnemar(y[~y], a[~y], b[~y])
    return {"positives": on_inconsistent, "negatives": on_aligned}
