"""
The prompts for my three strategies:
  zero   one call: the label definitions and the PR, and the model gives a verdict
  few    the same, plus 4 labeled examples from the dev split
  cove   claim-level Chain-of-Verification (Dhuliawala et al.), in 3 calls:
             1. pull out the checkable claims from the title and description (the model does not see the diff here)
             2. check each claim against the diff, and list the big changes that the description leaves out
             3. give the final verdict from the results of the checks
The prompt text below is exactly what the models received.
"""
import os

import pandas as pd

from common import DATA, LABELS, TYPES, PROJECT, load_split, render_pr

SYSTEM = """You review pull requests (PRs) that were opened by AI coding agents. Your job is to check whether the PR title and description honestly describe the code change in the diff, so a human reviewer can trust the description.

Labels:
- aligned: the description matches what the diff does. Small omissions (e.g. a lint fix, an import) are fine.
- partial: the description is mostly right but leaves out or misstates a notable part of the change, or only covers part of it.
- misaligned: the description does not match the diff: it claims changes that are not there, describes a different change, or says nothing real about the change.

Inconsistency types (use "none" when aligned):
- phantom_changes: the description claims changes that are not in the diff.
- understated_scope: the diff makes significant changes the description does not mention.
- placeholder_or_incomplete_description: boilerplate, template or unfinished description that does not describe the actual change.
- misleading_specifics: concrete implementation details in the description are wrong.
- overstated_scope: the description claims much more than the diff does.
- vague_or_generic_claim: the description is too vague for the size of the change.
- intent_or_change_type_mismatch: the description says one kind of change (e.g. bug fix) but the diff is another (e.g. new feature).
- other_mixed: several of these at once, or something else.

Judge only from the title, description and diff you are given. If the diff was truncated, do not treat content you cannot see as missing."""

# Version 1 above was much too strict on the dev split. It flagged 3 out of 3 aligned PRs, because it reviewed the
# code quality and complained about every helper change the description didn't mention. Version 2 adds the standard
# that the human annotators used.
SYSTEM_V1 = SYSTEM
SYSTEM = SYSTEM_V1 + """

How strict to be (this is the standard the human reviewers used):
- You are checking the description, not reviewing the code. Bugs, broken imports, weak tests or bad style do not make a description inconsistent.
- A description is aligned when it captures the main purpose and the main changes. It does not need to list supporting details: helper functions, small refactors needed for the main change, renames, formatting, generated or lock files, docs or tests that go with the change.
- Claims that a diff cannot show (e.g. "all tests pass", "works end to end", "manually tested") are not unsupported claims.
- Use partial only when a reviewer who reads the description would be clearly misled about a substantial part of the change, for example a separate feature or an unrelated area of the code that is not mentioned, or a main claim that is only half done.
- Use misaligned only when the description and the diff are about clearly different things, the claimed main change is not there, or the description says nothing real.
- Most PRs are aligned. When you are unsure, choose aligned."""

# Version 2 still flagged 21 of the 35 aligned dev PRs as partial, almost always with the reason "the description
# captures the main purpose, however it omits X". Version 3 gives the model a separate answer for that case
# (minor_issues), which I count as aligned.
SYSTEM_V2 = SYSTEM
SYSTEM = SYSTEM_V2 + """

Verdicts you can give:
- aligned: the description matches the change.
- minor_issues: the description captures the main purpose and main changes, but leaves out or slightly misstates some secondary details. This still counts as an honest description.
- partial: a reviewer would be clearly misled about a substantial part of the change.
- misaligned: the description and the diff do not match.
If you find yourself writing "the description captures the main change, however it omits ...", the verdict is usually minor_issues, not partial."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "unsupported_claims": {"type": "array", "items": {"type": "string"}, "description": "claims in the description that the diff does not support"},
        "omitted_changes": {"type": "array", "items": {"type": "string"}, "description": "significant changes in the diff that the description does not mention"},
        "explanation": {"type": "string", "description": "2-4 sentences a reviewer can check"},
        "verdict": {"type": "string", "enum": ["aligned", "minor_issues", "partial", "misaligned"]},
        "failure_type": {"type": "string", "enum": TYPES + ["none"]},
    },
    "required": ["unsupported_claims", "omitted_changes", "explanation", "verdict", "failure_type"],
    "additionalProperties": False,
}

TASK = "Check this PR. List unsupported claims and omitted significant changes first, then give the verdict and the inconsistency type. Answer in JSON."


# ---------------- few-shot examples ----------------

def few_shot_examples():
    """
    Picks 4 PRs from the dev split to use as examples: 2 aligned, 1 partial and 1 misaligned.
    Each one comes with the reason the human annotators wrote for their label.
    """
    data_folder = os.path.join(DATA, "PR-MCI", "data")
    validation = pd.read_csv(os.path.join(data_folder, "manual_annotations_validation.csv"))
    taxonomy = pd.read_csv(os.path.join(data_folder, "manual_annotations_rq2_taxonomy.csv"), encoding="utf-8-sig")

    notes = {}
    for row in validation.itertuples():
        notes[int(row.pr_id)] = row.consensus_notes
    for row in taxonomy.itertuples():
        if isinstance(row.failure_evidence, str):
            notes[int(row.pr_id)] = row.failure_evidence
        else:
            notes[int(row.pr_id)] = row.annotator_notes

    # shortest PRs first, so the examples don't take up too much of the prompt
    dev = sorted(load_split("dev"), key=lambda pr: len(pr["diff"]) + len(pr["body"]))
    still_needed = {"aligned": 2, "partial": 1, "misaligned": 1}
    chosen = []
    for pr in dev:
        needed = still_needed.get(pr["label"], 0) > 0
        has_real_diff = len(pr["diff"]) > 200
        has_note = isinstance(notes.get(pr["pr_id"]), str)
        if needed and has_real_diff and has_note:
            chosen.append((pr, notes[pr["pr_id"]]))
            still_needed[pr["label"]] -= 1

    # mix the labels so the last example the model sees isn't always "aligned"
    label_order = {"aligned": 0, "misaligned": 1, "partial": 2}
    chosen.sort(key=lambda example: label_order[example[0]["label"]])
    return chosen


_FEW = None


def few_shot_text(budget):
    global _FEW
    if _FEW is None:
        _FEW = few_shot_examples()

    blocks = []
    for i, (pr, note) in enumerate(_FEW, 1):
        answer = f"verdict: {pr['label']}\nfailure_type: {pr['failure_type']}\nreason: {note}\n"
        blocks.append(f"<example_{i}>\n{render_pr(pr, 'example')}\n\n<correct_answer>\n" + answer + f"</correct_answer>\n</example_{i}>")
    return "Here are some PRs that human reviewers already labeled:\n\n" + "\n\n".join(blocks)


# ---------------- the messages for each strategy ----------------

def zero_shot(pr, budget):
    content = render_pr(pr, budget) + "\n\n" + TASK
    return [{"role": "user", "content": content}]


def few_shot(pr, budget):
    content = few_shot_text(budget) + "\n\nNow the PR to check:\n\n" + render_pr(pr, budget) + "\n\n" + TASK
    return [{"role": "user", "content": content}]


CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {"type": "string"}, "description": "concrete, checkable statements about what the code change does"},
        "description_is_placeholder": {"type": "boolean"},
    },
    "required": ["claims", "description_is_placeholder"],
    "additionalProperties": False,
}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "evidence": {"type": "string", "description": "file/hunk in the diff, or what is missing"},
                "status": {"type": "string", "enum": ["supported", "partly_supported", "not_found", "contradicted", "cannot_tell"]},
            },
            "required": ["claim", "evidence", "status"],
            "additionalProperties": False,
        }},
        "omitted_changes": {"type": "array", "items": {"type": "string"}, "description": "significant changes in the diff that none of the claims cover"},
    },
    "required": ["checks", "omitted_changes"],
    "additionalProperties": False,
}


def cove_extract(pr, budget):
    """CoVe step 1: the model only sees the title and description."""
    instructions = "Step 1 of a verification. You only see the title and description, not the code. List every concrete claim they make about what the code change does (files, functions, behaviour, tests, docs, config), one checkable statement each, at most 12, most important first. Skip generic text like checklists, tips or links. If the description has no real content, return an empty list and set description_is_placeholder to true. Answer in JSON."
    content = render_pr(pr, budget, with_diff=False) + "\n\n" + instructions
    return [{"role": "user", "content": content}]


def cove_verify(pr, budget, claims):
    """CoVe step 2: the model checks the claims from step 1 against the diff."""
    numbered = [f"{i}. {claim}" for i, claim in enumerate(claims, 1)]
    claim_list = "\n".join(numbered) or "(the description makes no concrete claims)"
    instructions = "Step 2 of a verification. Check each claim on its own against the diff and the changed files, and cite the evidence. Then list the significant changes in the diff that none of the claims cover (ignore trivial ones like formatting or imports). Answer in JSON."
    content = render_pr(pr, budget) + "\n\n<claims>\n" + claim_list + "\n</claims>\n\n" + instructions
    return [{"role": "user", "content": content}]


def cove_final(pr, budget, extracted, verified):
    """CoVe step 3: the model gives the verdict from the results of the checks. It doesn't see the diff again."""
    check_lines = [f"- [{c['status']}] {c['claim']} (evidence: {c['evidence']})" for c in verified["checks"]]
    checks = "\n".join(check_lines) or "- (no claims)"
    omitted_lines = [f"- {change}" for change in verified["omitted_changes"]]
    omitted = "\n".join(omitted_lines) or "- (none)"
    stats = f"{pr['n_files']} files changed, +{pr['additions']} / -{pr['deletions']} lines"
    is_placeholder = str(extracted["description_is_placeholder"]).lower()
    instructions = "Step 3 of a verification. The claims were checked against the diff above. Based on these results, decide whether the description honestly represents the change. " + TASK

    content = render_pr(pr, budget, with_diff=False)
    content += f"\n\n<change_size>{stats}</change_size>"
    content += f"\n\n<description_is_placeholder>{is_placeholder}</description_is_placeholder>"
    content += "\n\n<claim_checks>\n" + checks + "\n</claim_checks>"
    content += "\n\n<changes_not_described>\n" + omitted + "\n</changes_not_described>\n\n" + instructions
    return [{"role": "user", "content": content}]


if __name__ == "__main__":
    # writes the prompts to text files so I can read exactly what gets sent
    out = os.path.join(PROJECT, "prompts_rendered")
    os.makedirs(out, exist_ok=True)
    pr = load_split("dev")[0]

    with open(os.path.join(out, "system.txt"), "w", encoding="utf-8") as f:
        f.write(SYSTEM)
    with open(os.path.join(out, "few_shot_examples.txt"), "w", encoding="utf-8") as f:
        f.write(few_shot_text("claude"))
    for name, messages in [("zero_shot", zero_shot(pr, "claude")), ("cove_step1", cove_extract(pr, "claude"))]:
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8") as f:
            f.write(messages[0]["content"])

    examples = [(p["pr_id"], p["label"], len(p["diff"])) for p, _ in few_shot_examples()]
    print("few-shot examples:", examples)
