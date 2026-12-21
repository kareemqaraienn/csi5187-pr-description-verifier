"""
Builds my evaluation set from the PR-MCI replication package (Gong et al., MSR 2026).

Where the labels come from:
  - aligned PRs come from the 600 PR validation sample (where the consensus label is aligned)
  - partial and misaligned PRs come from the RQ2 taxonomy file (432 PRs), which also has the inconsistency type.
    The inconsistent PRs from the validation sample are all in this file too.

The full PR text and the diffs are in the annotation markdown files, so I parse those.
PRs with no diff (0 files changed) go into a separate file, because you can't check a description against
code that isn't there (most of them are Copilot PRs).

Known issue: the markdown files have no "---" line between the title and the description, so section()
returns the title together with the description. Every experiment was run with this data, so I left it as it is.
It is described in the README and in the report.

Output: data/eval_set.jsonl, data/empty_diff_set.jsonl, data/dev_ids.txt
"""
import glob
import json
import os
import random
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
REPO = os.path.join(PROJECT, "data", "PR-MCI")
OUT = os.path.join(PROJECT, "data")

DEV_SIZE = 50
SEED = 5187


def section(text, title):
    """Returns the text under the '## ... title' heading, up to the next '---' line."""
    pattern = r"^## [^\n]*" + re.escape(title) + r"[^\n]*\n(.*?)(?=^---\s*$)"
    match = re.search(pattern, text, re.S | re.M)
    if match:
        return match.group(1).strip()
    return ""


def strip_fence(s):
    """Removes the ``` lines around a code block."""
    s = s.strip()
    if s.startswith("```"):
        if "\n" in s:
            s = s.split("\n", 1)[1]
        else:
            s = ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


def parse_md(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # cut off the annotation part, so the model never sees the human labels
    text = text.split("## 🔖 ANNOTATION SECTION")[0]

    def meta(name):
        match = re.search(r"\*\*" + re.escape(name) + r":\*\*\s*(.+)", text)
        if match:
            return match.group(1).strip()
        return ""

    files_changed = meta("Files Changed")
    lines = re.search(r"\*\*Lines:\*\*\s*\+(\d+)\s*/\s*-(\d+)", text)
    return {
        "pr_id": int(meta("PR ID")),
        "agent": meta("Agent"),
        "task_type": meta("Task Type"),
        "url": meta("GitHub URL"),
        "n_files": int(files_changed) if files_changed.isdigit() else 0,
        "additions": int(lines.group(1)) if lines else 0,
        "deletions": int(lines.group(2)) if lines else 0,
        "title": strip_fence(section(text, "PR Title")),
        "body": strip_fence(section(text, "PR Description")),
        "files": section(text, "Files Changed").strip(),
        "diff": section(text, "Code Patches").strip(),
    }


def load_all_prs():
    # The same PR can be in both folders. The files are the same apart from the labels, so I keep the one with the longer diff.
    paths = glob.glob(os.path.join(REPO, "validation", "annotated", "pr_*.md"))
    paths += glob.glob(os.path.join(REPO, "data", "manual_annotations", "pr_*.md"))
    prs = {}
    for path in paths:
        pr = parse_md(path)
        already_have = prs.get(pr["pr_id"])
        if already_have is None or len(pr["diff"]) > len(already_have["diff"]):
            prs[pr["pr_id"]] = pr
    print("parsed PR files:", len(prs))
    return prs


def label_counts(items):
    table = pd.DataFrame(items)
    return table.label.value_counts().to_dict(), table.agent.value_counts().to_dict()


def make_dev_split(eval_set):
    """50 PRs for writing and tuning the prompts, with the same mix of labels as the whole set. Never used in the final numbers."""
    rnd = random.Random(SEED)
    ids_by_label = {}
    for item in eval_set:
        ids_by_label.setdefault(item["label"], []).append(item["pr_id"])

    dev = []
    for label, ids in sorted(ids_by_label.items()):
        ids = sorted(ids)
        rnd.shuffle(ids)
        how_many = round(DEV_SIZE * len(ids) / len(eval_set))
        dev += ids[:how_many]
    print("dev ids:", len(dev))
    return dev


def write_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    prs = load_all_prs()

    data_folder = os.path.join(REPO, "data")
    validation = pd.read_csv(os.path.join(data_folder, "manual_annotations_validation.csv"))
    taxonomy = pd.read_csv(os.path.join(data_folder, "manual_annotations_rq2_taxonomy.csv"), encoding="utf-8-sig")
    heuristic = pd.read_csv(os.path.join(data_folder, "mci_scores_heuristic.csv")).set_index("id")

    labels = []
    for _, row in validation[validation.consensus_label == "aligned"].iterrows():
        labels.append({"pr_id": int(row.pr_id), "label": "aligned", "failure_type": "none"})
    taxonomy_ids = set()
    for _, row in taxonomy.iterrows():
        labels.append({"pr_id": int(row.pr_id), "label": row.manual_label, "failure_type": row.failure_type})
        taxonomy_ids.add(int(row.pr_id))

    # Check: every partial or misaligned PR in the validation file should also be in the taxonomy file.
    # (astype("int64") matters on Windows, where a plain int is 32 bits and the PR ids overflow.)
    validation_ids = set(validation.pr_id.astype("int64").tolist())
    validation_inconsistent = set(validation[validation.consensus_label != "aligned"].pr_id.astype("int64").tolist())
    print("validation positives missing from taxonomy:", len(validation_inconsistent - taxonomy_ids))
    disagreements = sum(1 for _, row in validation.iterrows() if int(row.pr_id) in taxonomy_ids and row.consensus_label == "aligned")
    print("validation labels that disagree with taxonomy:", disagreements)

    eval_set = []
    empty = []
    missing = 0
    for label in labels:
        pr = prs.get(label["pr_id"])
        if pr is None:
            missing += 1
            continue

        item = {**pr, **label}
        item["binary"] = 0 if label["label"] == "aligned" else 1
        if label["pr_id"] in heuristic.index:
            item["heuristic_similarity"] = float(heuristic.loc[label["pr_id"]].similarity_heuristic)
        else:
            item["heuristic_similarity"] = None
        item["in_validation_sample"] = label["pr_id"] in validation_ids

        if pr["n_files"] == 0 or not pr["diff"]:
            empty.append(item)
        else:
            eval_set.append(item)
    print("rows without a PR file:", missing)
    print("eval set:", len(eval_set), label_counts(eval_set))
    print("empty-diff set:", len(empty), label_counts(empty))

    dev = make_dev_split(eval_set)

    write_jsonl(os.path.join(OUT, "eval_set.jsonl"), eval_set)
    write_jsonl(os.path.join(OUT, "empty_diff_set.jsonl"), empty)
    with open(os.path.join(OUT, "dev_ids.txt"), "w") as f:
        f.write("\n".join(str(i) for i in sorted(dev)) + "\n")


if __name__ == "__main__":
    main()
