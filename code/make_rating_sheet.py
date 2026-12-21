"""
RQ3: picks 50 explanations from the best configuration (Haiku few-shot, run 0, val split)
and writes them to an Excel sheet. The LLM judge (judge.py) rates all 50, and I rated the first 10 myself
(make_rating_sheet_10.py makes the shorter sheet I used).

The sample uses a fixed seed: 25 correct flags, 15 false alarms, 5 misses and 5 correct "aligned" answers.
I only took PRs with a diff under 30K characters, so each one can be checked by reading it on GitHub.
"""
import os
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import RESULTS, load_jsonl, load_split

SEED = 5187
PLAN = {"TP": 25, "FP": 15, "FN": 5, "TN": 5}


def pick_sample():
    predictions_file = os.path.join(RESULTS, "predictions", "haiku_few_all_run0.jsonl")
    predictions = {r["pr_id"]: r for r in load_jsonl(predictions_file)}
    prs = [pr for pr in load_split("val") if len(pr["diff"]) < 30000]

    # put each PR in its group: TP, FP, FN or TN
    groups = {"TP": [], "FP": [], "FN": [], "TN": []}
    for pr in prs:
        prediction = predictions[pr["pr_id"]]
        right_or_wrong = "T" if prediction["pred_binary"] == pr["binary"] else "F"
        flagged_or_not = "P" if prediction["pred_binary"] else "N"
        groups[right_or_wrong + flagged_or_not].append((pr, prediction))

    rnd = random.Random(SEED)
    sample = []
    for group, how_many in PLAN.items():
        items = sorted(groups[group], key=lambda item: item[0]["pr_id"])
        rnd.shuffle(items)
        for pr, prediction in items[:how_many]:
            sample.append((group, pr, prediction))
    rnd.shuffle(sample)  # so the false alarms are not all in a row
    return sample, groups


def as_bullets(items):
    return "\n".join("- " + item for item in items or [])


def main():
    sample, groups = pick_sample()

    wb = Workbook()
    ws = wb.active
    ws.title = "rate"
    header = [
        "#", "PR link (open, then 'Files changed')", "title", "model verdict", "model type",
        "model explanation", "unsupported claims (model)", "omitted changes (model)",
        "Q1 explanation correct? (yes / partly / no)", "Q2 useful to a reviewer? (1 not / 2 somewhat / 3 very)",
        "notes", "gold label (look after rating)", "group",
    ]
    ws.append(header)

    for i, (group, pr, prediction) in enumerate(sample, 1):
        title = pr["title"].split("```")[0].strip()  # the title field also has the description in it (parsing issue)
        gold = pr["label"] + (f" ({pr['failure_type']})" if pr["binary"] else "")
        ws.append([
            i,
            pr["url"] + "/files",
            title,
            prediction["pred_verdict"],
            prediction["pred_type"],
            prediction["explanation"],
            as_bullets(prediction.get("unsupported_claims")),
            as_bullets(prediction.get("omitted_changes")),
            "", "", "",
            gold,
            group,
        ])

    widths = [4, 40, 35, 12, 18, 70, 45, 45, 18, 18, 30, 22, 6]
    for column, width in zip("ABCDEFGHIJKLM", widths):
        ws.column_dimensions[column].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    # yellow cells and dropdowns for the two questions
    last_row = len(sample) + 1
    for column in "IJ":
        for row in range(2, last_row + 1):
            ws[f"{column}{row}"].fill = PatternFill("solid", fgColor="FFF2CC")
    q1 = DataValidation(type="list", formula1='"yes,partly,no"', allow_blank=True)
    q2 = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True)
    ws.add_data_validation(q1)
    ws.add_data_validation(q2)
    q1.add(f"I2:I{last_row}")
    q2.add(f"J2:J{last_row}")
    ws.freeze_panes = "C2"
    ws.column_dimensions["M"].hidden = True

    info = wb.create_sheet("how to rate")
    instructions = [
        "For each row: open the PR link (it goes to the 'Files changed' tab), read the title, description and diff.",
        "Q1 - Is the model's explanation factually correct about the PR?",
        "     yes = everything it says is true;  partly = some of it is wrong or made up;  no = mostly wrong.",
        "Q2 - Would the explanation help a human reviewer decide whether to trust the PR description?",
        "     1 = not useful;  2 = somewhat;  3 = very useful.",
        "Rate before you look at the 'gold label' column, so it doesn't influence you.",
        "Use 'notes' for anything interesting (e.g. the model is right but the human label looks wrong).",
    ]
    for line in instructions:
        info.append([line])
    info.column_dimensions["A"].width = 120

    out = os.path.join(os.path.dirname(RESULTS), "RQ3_explanation_rating.xlsx")
    wb.save(out)
    print("saved", out, {group: len(items) for group, items in groups.items()})


if __name__ == "__main__":
    main()
