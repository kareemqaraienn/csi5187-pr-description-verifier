"""
The shorter sheet I used for my own ratings: the first 10 PRs of the 50 PR sample, with only the columns
I need to answer the two questions. The LLM judge (judge.py) rates all 50, and I use these 10 to check
how often the judge agrees with me.
"""
import os

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import PROJECT

FULL = os.path.join(PROJECT, "RQ3_explanation_rating.xlsx")
OUT = os.path.join(PROJECT, "RQ3_rate_10.xlsx")


def model_text(src, row):
    """Puts the model's verdict, explanation and lists into one cell, so each PR fits on one row."""
    verdict = src.cell(row, 4).value
    explanation = src.cell(row, 6).value or ""
    unsupported = src.cell(row, 7).value
    omitted = src.cell(row, 8).value

    parts = [explanation]
    if unsupported:
        parts.append("Claims in the description it thinks are NOT in the code:\n" + unsupported)
    if omitted:
        parts.append("Changes it thinks the description LEFT OUT:\n" + omitted)
    return f"Model's verdict: {verdict}\n\n" + "\n\n".join(parts)


def main():
    if os.path.exists(OUT):
        # this file has my ratings in it, so I never want to overwrite it by accident
        raise SystemExit(f"{OUT} already exists. Move it away first if you really want to make a new one.")

    src = load_workbook(FULL)["rate"]
    wb = Workbook()
    ws = wb.active
    ws.title = "rate these 10"
    ws.append(["#", "1. Open this PR (shows the changed files)", "2. What the model claims about the PR", "Q1: Are the claims true?", "Q2: Would this help a reviewer?", "notes (optional)"])
    for row in range(2, 12):
        ws.append([src.cell(row, 1).value, src.cell(row, 2).value, model_text(src, row), "", "", ""])

    for column, width in zip("ABCDEF", [4, 38, 95, 16, 16, 30]):
        ws.column_dimensions[column].width = width
    for sheet_row in ws.iter_rows():
        for cell in sheet_row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)

    # yellow cells and dropdowns for the two questions
    for row in range(2, 12):
        ws.row_dimensions[row].height = 260
        for column in "DE":
            ws[f"{column}{row}"].fill = PatternFill("solid", fgColor="FFF2CC")
    q1 = DataValidation(type="list", formula1='"yes,partly,no,cannot tell"', allow_blank=True)
    q2 = DataValidation(type="list", formula1='"1 - not useful,2 - somewhat,3 - very useful"', allow_blank=True)
    ws.add_data_validation(q1)
    ws.add_data_validation(q2)
    q1.add("D2:D11")
    q2.add("E2:E11")
    ws.freeze_panes = "B2"

    info = wb.create_sheet("instructions")
    instructions = [
        "For each of the 10 rows:",
        "1. Click the link in column B. It opens the PR on GitHub on the 'Files changed' tab.",
        "   Look at the list of changed files (left side / top) and skim what changed. You don't need to understand the code.",
        "   The PR's own title and description are on the 'Conversation' tab if you need them.",
        "2. Read column C: what the model says about the PR.",
        "3. Q1 - Are the model's claims true when you look at the PR?",
        "      yes = all true   |   partly = some true, some wrong   |   no = mostly wrong   |   cannot tell = you can't check it",
        "4. Q2 - If you were reviewing this PR, would the model's text help you?   1 not useful / 2 somewhat / 3 very useful",
        "Example: the model says 'the PR also adds a logo file'. If you see a new .svg/.png file in the changed files -> that claim is true.",
    ]
    for line in instructions:
        info.append([line])
    info.column_dimensions["A"].width = 130

    wb.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
