# Results on split `all`

## Detection (positive = partial or misaligned)

| config | n | pos | P | R | F1 | CI | F1_runs | strict_F1 | strict_R | failed | truncated | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 620 | 192 | 0.584 | 0.854 | 0.693 | [0.64, 0.74] | 0.693 / 0.702 / 0.695 | 0.650 | 0.684 | 0 | 78 | 1.113 |
| haiku/few | 620 | 192 | 0.664 | 0.854 | 0.747 | [0.70, 0.79] | 0.747 / 0.735 / 0.749 | 0.651 | 0.711 | 0 | 78 | 0.858 |
| haiku/zero | 620 | 192 | 0.621 | 0.844 | 0.715 | [0.67, 0.76] | 0.715 / 0.720 / 0.717 | 0.741 | 0.789 | 0 | 78 | 0.725 |
| heuristic/none | 620 | 192 | 0.969 | 0.490 | 0.651 | [0.58, 0.71] | 0.651 | 0.677 | 0.553 | 0 | 0 | 0.000 |

## RQ1: each LLM config vs heuristic (run 0)

McNemar = accuracy (as in the proposal); by class: inconsistent PRs caught / aligned PRs falsely flagged; bootstrap = paired 95% CI of the F1 difference.

| config | McNemar: LLM only right | heuristic only right | p | caught: LLM only / heur only | p | false alarms avoided: LLM only / heur only | p | dF1 [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 77 | 121 | 0.00216 | 76 / 6 | 1.57e-16 | 1 / 115 | 2.82e-33 | +0.043 [-0.033, +0.118] | 0.261 |
| haiku/few | 76 | 86 | 0.48 | 74 / 4 | 9.96e-18 | 2 / 82 | 3.69e-22 | +0.097 [+0.025, +0.169] | 0.0072 |
| haiku/zero | 75 | 103 | 0.0427 | 74 / 6 | 5.4e-16 | 1 / 97 | 6.25e-28 | +0.065 [-0.009, +0.141] | 0.0824 |

## RQ2: pairwise comparisons (same model or same strategy), Holm-adjusted

| A | B | McNemar A only right / B only right | p (Holm) | dF1 = F1(A)-F1(B) [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| haiku/cove | haiku/few | 22 / 56 | 0.000448 | -0.054 [-0.088, -0.020] | 0.0048 |
| haiku/cove | haiku/zero | 24 / 40 | 0.0599 | -0.022 [-0.052, +0.008] | 0.147 |
| haiku/few | haiku/zero | 39 / 21 | 0.0547 | +0.032 [+0.002, +0.064] | 0.076 |

## RQ3: inconsistency type on correctly flagged PRs

| config | n | accuracy | macro-F1 |
|---|---|---|---|
| haiku/cove | 164 | 0.543 | 0.281 |
| haiku/few | 164 | 0.585 | 0.228 |
| haiku/zero | 162 | 0.599 | 0.351 |

## Recall per gold inconsistency type (run 0)

| config | phantom_changes | understated_scope | placeholder_or_incomplete_description | misleading_specifics | overstated_scope | vague_or_generic_claim | intent_or_change_type_mismatch | other_mixed |
|---|---|---|---|---|---|---|---|---|
| haiku/cove | 2/2 | 74/84 | 46/53 | 9/12 | 5/7 | 4/4 | 1/2 | 23/28 |
| haiku/few | 2/2 | 74/84 | 50/53 | 7/12 | 3/7 | 4/4 | 1/2 | 23/28 |
| haiku/zero | 2/2 | 75/84 | 47/53 | 8/12 | 3/7 | 4/4 | 1/2 | 22/28 |
| heuristic/none | 0/2 | 37/84 | 48/53 | 1/12 | 0/7 | 2/4 | 0/2 | 6/28 |

## F1 per agent (run 0)

| config | Claude Code | Cursor | Devin | GitHub Copilot | OpenAI Codex |
|---|---|---|---|---|---|
| haiku/cove | 0.39 | 0.75 | 0.68 | 0.70 | 0.75 |
| haiku/few | 0.44 | 0.76 | 0.73 | 0.76 | 0.83 |
| haiku/zero | 0.42 | 0.70 | 0.73 | 0.72 | 0.80 |
| heuristic/none | 0.14 | 0.69 | 0.22 | 0.22 | 0.89 |
