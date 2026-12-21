"""
RQ3: an LLM judge (Claude Opus 5.5) rates the 50 sampled explanations from Haiku few-shot.
It answers the same two questions I answered by hand for the first 10:
  Q1 are the claims factually correct about the PR?   Q2 would it help a reviewer?
The judge sees the PR and the explanation, but never the human label.

  python judge.py          # runs the judge (Batch API) and prints the results
"""
import json
import os
from collections import Counter

from openpyxl import load_workbook

import llm
from common import PROJECT, RESULTS, load_jsonl, load_split, render_pr

SHEET = os.path.join(PROJECT, "RQ3_explanation_rating.xlsx")
MY10 = os.path.join(PROJECT, "RQ3_rate_10.xlsx")

# the prompt text is exactly what the judge received
SYSTEM = """You are checking explanations that an automated tool wrote about GitHub pull requests (PRs). The tool read the PR title, description and diff, and wrote what it thinks is wrong (or right) about the description. Your job is to check the tool's explanation against the actual PR, like a careful human fact-checker.

Q1: Are the tool's statements factually correct about this PR?
- yes: everything it states about the PR is true
- partly: some statements are true and some are wrong, exaggerated or made up
- no: it is mostly wrong
- cannot_tell: the PR shown is not enough to check it (e.g. the relevant part of the diff was truncated)
Only check facts (what the description says, what the diff changes). Do not judge whether you agree with the tool's verdict.

Q2: If you were the human reviewer of this PR, how useful would the explanation be?
- 1: not useful (wrong, trivial or confusing)
- 2: somewhat useful
- 3: very useful (points at something a reviewer would want to know, or clearly confirms the description)"""

SCHEMA = {
    "type": "object",
    "properties": {
        "checked_statements": {"type": "string", "description": "short check of each main statement: true / false and why"},
        "q1": {"type": "string", "enum": ["yes", "partly", "no", "cannot_tell"]},
        "q2": {"type": "string", "enum": ["1", "2", "3"]},
    },
    "required": ["checked_statements", "q1", "q2"],
    "additionalProperties": False,
}


def sample():
    """The 50 rows of the rating sheet, in the same order."""
    ws = load_workbook(SHEET)["rate"]
    prs_by_url = {pr["url"]: pr for pr in load_split("val")}
    predictions_file = os.path.join(RESULTS, "predictions", "haiku_few_all_run0.jsonl")
    predictions = {r["pr_id"]: r for r in load_jsonl(predictions_file)}

    rows = []
    for row in range(2, ws.max_row + 1):
        url = ws.cell(row, 2).value[:-len("/files")]
        pr = prs_by_url[url]
        rows.append({"n": ws.cell(row, 1).value, "group": ws.cell(row, 13).value, "pr": pr, "pred": predictions[pr["pr_id"]]})
    return rows


def bullet_list(items):
    return "\n".join("- " + item for item in items or []) or "- (none)"


def messages(row):
    pr = dict(row["pr"])
    pr["title"] = pr["title"].split("```")[0].strip()  # the title field also has the description in it (parsing issue)
    prediction = row["pred"]

    tool = f"Verdict: {prediction['pred_verdict']} (type: {prediction['pred_type']})\n\nExplanation: {prediction['explanation']}\n\n"
    tool += "Claims in the description the tool says are not supported by the diff:\n" + bullet_list(prediction.get("unsupported_claims"))
    tool += "\n\nChanges the tool says the description leaves out:\n" + bullet_list(prediction.get("omitted_changes"))

    content = render_pr(pr, "claude") + "\n\n<tool_explanation>\n" + tool + "\n</tool_explanation>\n\nCheck the tool's explanation against the PR and answer Q1 and Q2 in JSON."
    return [{"role": "user", "content": content}]


def my_ratings():
    """My own ratings of the first 10 rows, from RQ3_rate_10.xlsx."""
    if not os.path.exists(MY10):
        return {}
    ws = load_workbook(MY10)["rate these 10"]
    ratings = {}
    for row in range(2, 12):
        q1 = ws.cell(row, 4).value
        q2 = ws.cell(row, 5).value
        if q1:
            # the dropdown says "cannot tell" and "3 - very useful", the judge says "cannot_tell" and "3"
            ratings[ws.cell(row, 1).value] = {"q1": q1.replace("cannot tell", "cannot_tell"), "q2": str(q2)[0] if q2 else None}
    return ratings


def print_summary(judged):
    print("Q1 overall:", Counter(o["judge"]["q1"] for o in judged))
    mean_q2 = round(sum(int(o["judge"]["q2"]) for o in judged) / len(judged), 2)
    print("Q2 overall:", Counter(o["judge"]["q2"] for o in judged), "mean", mean_q2)
    for group in ["TP", "FP", "FN", "TN"]:
        in_group = [o for o in judged if o["group"] == group]
        if in_group:
            q1_counts = dict(Counter(o["judge"]["q1"] for o in in_group))
            group_mean_q2 = sum(int(o["judge"]["q2"]) for o in in_group) / len(in_group)
            print(f"  {group} ({len(in_group)}): Q1 {q1_counts}  Q2 mean {group_mean_q2:.2f}")


def print_agreement(judged, mine):
    rated_by_both = [o for o in judged if o["n"] in mine]
    pairs = [(mine[o["n"]], o["judge"]) for o in rated_by_both]

    q1_same = sum(1 for me, judge in pairs if me["q1"] == judge["q1"])
    q2_same = sum(1 for me, judge in pairs if me["q2"] and me["q2"] == judge["q2"])
    q2_within_one = sum(1 for me, judge in pairs if me["q2"] and abs(int(me["q2"]) - int(judge["q2"])) <= 1)
    print(f"agreement with my {len(pairs)} ratings: Q1 {q1_same}/{len(pairs)}, Q2 exact {q2_same}, within 1: {q2_within_one}")
    for (me, judge), o in zip(pairs, rated_by_both):
        print(f"  row {o['n']}: me {me}  judge q1={judge['q1']} q2={judge['q2']}")


def main():
    rows = sample()
    jobs = [(f"row{r['n']}", SYSTEM, messages(r), SCHEMA) for r in rows]
    results = llm.ask_batch("opus", jobs)

    out = []
    for r in rows:
        parsed, record = results[f"row{r['n']}"]
        out.append({
            "n": r["n"],
            "group": r["group"],
            "pr_id": r["pr"]["pr_id"],
            "label": r["pr"]["label"],
            "pred_verdict": r["pred"]["pred_verdict"],
            "judge": parsed,
            "error": record.get("error"),
            "cost": llm.cost("opus", [record]),
        })
    with open(os.path.join(RESULTS, "tables", "judge_50.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    judged = [o for o in out if o["judge"]]
    total_cost = sum(o["cost"] for o in out)
    print(f"judged {len(judged)}/{len(out)}, cost ${total_cost:.2f}, total spent ${llm.spent():.2f}")
    print_summary(judged)

    mine = my_ratings()
    if mine:
        print_agreement(judged, mine)


if __name__ == "__main__":
    main()
