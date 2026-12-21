"""
The heuristic baseline from Gong et al., using the similarity scores from their replication package.
A PR is flagged when its similarity is below 0.61 (the threshold from the paper).

It also prints the check I did: on their 600 PR validation sample the heuristic gets F1 of about 0.62,
but almost all of its correct hits are PRs with an empty diff.
"""
import json
import os

from common import RESULTS, load_split, prf

THRESHOLD = 0.61


def predict(pr):
    return int(pr["heuristic_similarity"] < THRESHOLD)


def write_predictions():
    out_dir = os.path.join(RESULTS, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    for split in ["dev", "all", "empty"]:
        path = os.path.join(out_dir, f"heuristic_none_{split}_run0.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for pr in load_split(split):
                flagged = predict(pr)
                line = {
                    "pr_id": pr["pr_id"],
                    "label": pr["label"],
                    "binary": pr["binary"],
                    "failure_type": pr["failure_type"],
                    "agent": pr["agent"],
                    "in_validation_sample": pr["in_validation_sample"],
                    "pred_binary": flagged,
                    "pred_verdict": "misaligned" if flagged else "aligned",
                    "pred_type": None,
                    "cost": 0.0,
                    "error": None,
                }
                f.write(json.dumps(line) + "\n")


def check_paper_number():
    """Reproduces the paper's number: all 600 validation PRs, and only "misaligned" counts as positive."""
    every_pr = load_split("dev") + load_split("all") + load_split("empty")
    validation = [pr for pr in every_pr if pr["in_validation_sample"]]

    scores = prf([pr["label"] == "misaligned" for pr in validation], [predict(pr) for pr in validation])
    print(f"paper setting (600 PRs, misaligned only): P={scores['precision']:.3f} R={scores['recall']:.3f} F1={scores['f1']:.3f}")

    hits = [pr for pr in validation if pr["label"] == "misaligned" and predict(pr)]
    hits_with_empty_diff = sum(1 for pr in hits if pr["n_files"] == 0)
    print(f"  correct hits: {len(hits)}, of which empty diff: {hits_with_empty_diff}")

    with_diff = [pr for pr in validation if pr["n_files"] > 0]
    scores = prf([pr["label"] == "misaligned" for pr in with_diff], [predict(pr) for pr in with_diff])
    print(f"same, PRs with a diff only ({len(with_diff)}): P={scores['precision']:.3f} R={scores['recall']:.3f} F1={scores['f1']:.3f}")


if __name__ == "__main__":
    write_predictions()
    check_paper_number()
