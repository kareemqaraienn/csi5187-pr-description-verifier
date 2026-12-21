# Results on split `val`

## Detection (positive = partial or misaligned)

| config | n | pos | P | R | F1 | CI | F1_runs | strict_F1 | strict_R | failed | truncated | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 532 | 104 | 0.412 | 0.788 | 0.541 | [0.47, 0.60] | 0.541 / 0.551 / 0.549 | 0.419 | 0.500 | 0 | 47 | 0.878 |
| haiku/few | 532 | 104 | 0.491 | 0.769 | 0.599 | [0.53, 0.67] | 0.599 / 0.585 / 0.601 | 0.326 | 0.389 | 0 | 47 | 0.646 |
| haiku/zero | 532 | 104 | 0.447 | 0.769 | 0.565 | [0.49, 0.63] | 0.565 / 0.567 / 0.562 | 0.558 | 0.667 | 0 | 47 | 0.533 |
| heuristic/none | 532 | 104 | 0.667 | 0.058 | 0.106 | [0.03, 0.18] | 0.106 | 0.091 | 0.056 | 0 | 0 | 0.000 |
| qwen/zero | 150 | 29 | 0.200 | 0.172 | 0.185 | [0.04, 0.33] | 0.185 | 0.000 | 0.000 | 0 | 48 | 0.000 |
| sonnet/few | 532 | 104 | 0.590 | 0.596 | 0.593 | [0.52, 0.67] | 0.593 | 0.579 | 0.611 | 0 | 47 | 11.894 |

## RQ1: each LLM config vs heuristic (run 0)

McNemar = accuracy (as in the proposal); by class: inconsistent PRs caught / aligned PRs falsely flagged; bootstrap = paired 95% CI of the F1 difference.

| config | McNemar: LLM only right | heuristic only right | p | caught: LLM only / heur only | p | false alarms avoided: LLM only / heur only | p | dF1 [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 77 | 115 | 0.00742 | 76 / 0 | 2.65e-23 | 1 / 115 | 2.82e-33 | +0.435 [+0.332, +0.531] | 0.0002 |
| haiku/few | 76 | 82 | 0.691 | 74 / 0 | 1.06e-22 | 2 / 82 | 3.69e-22 | +0.493 [+0.388, +0.591] | 0.0002 |
| haiku/zero | 75 | 97 | 0.109 | 74 / 0 | 1.06e-22 | 1 / 97 | 6.25e-28 | +0.459 [+0.355, +0.554] | 0.0002 |
| qwen/zero | 4 | 19 | 0.0026 | 4 / 0 | 0.125 | 0 / 19 | 3.81e-06 | +0.121 [-0.012, +0.271] | 0.0908 |
| sonnet/few | 58 | 42 | 0.133 | 56 / 0 | 2.78e-17 | 2 / 42 | 1.13e-10 | +0.487 [+0.380, +0.587] | 0.0002 |

## RQ2: pairwise comparisons (same model or same strategy), Holm-adjusted

| A | B | McNemar A only right / B only right | p (Holm) | dF1 = F1(A)-F1(B) [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| haiku/cove | haiku/few | 21 / 53 | 0.00103 | -0.058 [-0.104, -0.012] | 0.0672 |
| haiku/cove | haiku/zero | 22 / 38 | 0.0804 | -0.024 [-0.066, +0.019] | 0.545 |
| haiku/few | haiku/zero | 35 / 19 | 0.0804 | +0.034 [-0.009, +0.077] | 0.346 |
| haiku/few | sonnet/few | 23 / 45 | 0.031 | +0.006 [-0.054, +0.068] | 0.855 |

On the smaller sample only (not Holm-adjusted):

| A | B | McNemar A only right / B only right | p | dF1 = F1(A)-F1(B) [95% CI] | p |
|---|---|---|---|---|---|
| haiku/zero | qwen/zero | 29 / 21 | 0.322 | +0.328 [+0.166, +0.481] | 0.0002 |

## RQ3: inconsistency type on correctly flagged PRs

| config | n | accuracy | macro-F1 |
|---|---|---|---|
| haiku/cove | 82 | 0.488 | 0.282 |
| haiku/few | 80 | 0.537 | 0.244 |
| haiku/zero | 80 | 0.550 | 0.366 |
| qwen/zero | 5 | 0.000 | 0.000 |
| sonnet/few | 62 | 0.500 | 0.300 |

## Recall per gold inconsistency type (run 0)

| config | phantom_changes | understated_scope | placeholder_or_incomplete_description | misleading_specifics | overstated_scope | vague_or_generic_claim | intent_or_change_type_mismatch | other_mixed |
|---|---|---|---|---|---|---|---|---|
| haiku/cove | 2/2 | 38/48 | 6/7 | 8/11 | 5/7 | 4/4 | 1/2 | 18/23 |
| haiku/few | 2/2 | 39/48 | 7/7 | 6/11 | 3/7 | 4/4 | 1/2 | 18/23 |
| haiku/zero | 2/2 | 39/48 | 7/7 | 7/11 | 3/7 | 4/4 | 1/2 | 17/23 |
| heuristic/none | 0/2 | 1/48 | 2/7 | 0/11 | 0/7 | 2/4 | 0/2 | 1/23 |
| qwen/zero | 0/1 | 5/17 | 0/1 | 0/2 | 0/1 | 0/1 | 0/1 | 0/5 |
| sonnet/few | 2/2 | 30/48 | 5/7 | 4/11 | 1/7 | 3/4 | 1/2 | 16/23 |

## F1 per agent (run 0)

| config | Claude Code | Cursor | Devin | GitHub Copilot | OpenAI Codex |
|---|---|---|---|---|---|
| haiku/cove | 0.37 | 0.65 | 0.67 | 0.67 | 0.28 |
| haiku/few | 0.42 | 0.64 | 0.71 | 0.74 | 0.24 |
| haiku/zero | 0.39 | 0.58 | 0.71 | 0.69 | 0.29 |
| heuristic/none | 0.00 | 0.38 | 0.00 | 0.00 | 0.11 |
| qwen/zero | 0.00 | 0.46 | 0.00 | 0.18 | 0.11 |
| sonnet/few | 0.44 | 0.70 | 0.70 | 0.59 | 0.35 |
