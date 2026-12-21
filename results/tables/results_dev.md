# Results on split `dev`

## Detection (positive = partial or misaligned)

| config | n | pos | P | R | F1 | CI | F1_runs | strict_F1 | strict_R | failed | truncated | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 50 | 15 | 0.448 | 0.867 | 0.591 | [0.40, 0.75] | 0.591 | 0.667 | 0.667 | 0 | 3 | 0.180 |
| haiku/few | 50 | 15 | 0.519 | 0.933 | 0.667 | [0.48, 0.81] | 0.667 | 1.000 | 1.000 | 0 | 3 | 0.136 |
| haiku/zero | 50 | 15 | 0.462 | 0.800 | 0.585 | [0.38, 0.74] | 0.585 | 0.571 | 0.667 | 0 | 3 | 0.114 |
| heuristic/none | 50 | 15 | 1.000 | 0.667 | 0.800 | [0.58, 0.95] | 0.800 | 1.000 | 1.000 | 0 | 0 | 0.000 |
| qwen/cove | 50 | 15 | 0.389 | 0.467 | 0.424 | [0.19, 0.63] | 0.424 | 0.167 | 0.333 | 1 | 20 | 0.000 |
| qwen/few | 50 | 15 | 0.325 | 0.867 | 0.473 | [0.30, 0.63] | 0.473 | 0.154 | 0.667 | 0 | 20 | 0.000 |
| qwen/zero | 50 | 15 | 0.667 | 0.533 | 0.593 | [0.33, 0.78] | 0.593 | 0.667 | 1.000 | 0 | 20 | 0.000 |

## RQ1: each LLM config vs heuristic (run 0)

McNemar = accuracy (as in the proposal); by class: inconsistent PRs caught / aligned PRs falsely flagged; bootstrap = paired 95% CI of the F1 difference.

| config | McNemar: LLM only right | heuristic only right | p | caught: LLM only / heur only | p | false alarms avoided: LLM only / heur only | p | dF1 [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| haiku/cove | 3 | 16 | 0.00443 | 3 / 0 | 0.25 | 0 / 16 | 3.05e-05 | -0.209 [-0.431, +0.004] | 0.0556 |
| haiku/few | 5 | 14 | 0.0636 | 5 / 1 | 0.219 | 0 / 13 | 0.000244 | -0.133 [-0.392, +0.119] | 0.328 |
| haiku/zero | 3 | 15 | 0.00754 | 3 / 1 | 0.625 | 0 / 14 | 0.000122 | -0.215 [-0.445, +0.009] | 0.0612 |
| qwen/cove | 1 | 15 | 0.000519 | 1 / 4 | 0.375 | 0 / 11 | 0.000977 | -0.376 [-0.615, -0.154] | 0.0008 |
| qwen/few | 3 | 27 | 8.43e-06 | 3 / 0 | 0.25 | 0 / 27 | 1.49e-08 | -0.327 [-0.541, -0.117] | 0.0048 |
| qwen/zero | 1 | 7 | 0.0703 | 1 / 3 | 0.625 | 0 / 4 | 0.125 | -0.207 [-0.442, +0.000] | 0.0524 |

## RQ2: pairwise comparisons (same model or same strategy), Holm-adjusted

| A | B | McNemar A only right / B only right | p (Holm) | dF1 = F1(A)-F1(B) [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| haiku/cove | haiku/few | 1 / 5 | 1 | -0.076 [-0.210, +0.041] | 1 |
| haiku/cove | haiku/zero | 1 / 2 | 1 | +0.006 [-0.061, +0.090] | 1 |
| haiku/cove | qwen/cove | 12 / 11 | 1 | +0.167 [-0.031, +0.373] | 0.723 |
| haiku/few | haiku/zero | 3 / 0 | 1 | +0.081 [+0.000, +0.195] | 0.723 |
| haiku/few | qwen/few | 17 / 2 | 0.00656 | +0.194 [+0.065, +0.334] | 0.0288 |
| haiku/zero | qwen/zero | 7 / 13 | 1 | -0.007 [-0.222, +0.230] | 1 |
| qwen/cove | qwen/few | 20 / 10 | 0.674 | -0.048 [-0.251, +0.144] | 1 |
| qwen/cove | qwen/zero | 5 / 13 | 0.674 | -0.168 [-0.444, +0.124] | 1 |
| qwen/few | qwen/zero | 5 / 23 | 0.0073 | -0.120 [-0.335, +0.116] | 1 |

## RQ3: inconsistency type on correctly flagged PRs

| config | n | accuracy | macro-F1 |
|---|---|---|---|
| haiku/cove | 13 | 0.154 | 0.081 |
| haiku/few | 14 | 0.357 | 0.270 |
| haiku/zero | 12 | 0.167 | 0.183 |
| qwen/cove | 7 | 0.143 | 0.143 |
| qwen/few | 13 | 0.077 | 0.057 |
| qwen/zero | 8 | 0.000 | 0.000 |

## Recall per gold inconsistency type (run 0)

| config | understated_scope | placeholder_or_incomplete_description | misleading_specifics | overstated_scope | intent_or_change_type_mismatch |
|---|---|---|---|---|---|
| haiku/cove | 8/10 | 1/1 | 1/1 | 2/2 | 1/1 |
| haiku/few | 10/10 | 1/1 | 1/1 | 1/2 | 1/1 |
| haiku/zero | 8/10 | 1/1 | 1/1 | 1/2 | 1/1 |
| heuristic/none | 7/10 | 1/1 | 0/1 | 1/2 | 1/1 |
| qwen/cove | 6/10 | 1/1 | 0/1 | 0/2 | 0/1 |
| qwen/few | 8/10 | 1/1 | 1/1 | 2/2 | 1/1 |
| qwen/zero | 5/10 | 1/1 | 0/1 | 1/2 | 1/1 |

## F1 per agent (run 0)

| config | Claude Code | Cursor | Devin | GitHub Copilot | OpenAI Codex |
|---|---|---|---|---|---|
| haiku/cove | 0.00 | 0.50 | 0.40 | 0.75 | 0.74 |
| haiku/few | 0.00 | 0.67 | 0.50 | 0.57 | 0.84 |
| haiku/zero | 0.00 | 0.50 | 0.50 | 0.57 | 0.78 |
| heuristic/none | 0.00 | 0.80 | 0.00 | 0.50 | 0.93 |
| qwen/cove | 0.00 | 0.50 | 0.00 | 0.40 | 0.50 |
| qwen/few | 0.00 | 0.50 | 0.40 | 0.67 | 0.47 |
| qwen/zero | 0.00 | 0.50 | 0.00 | 0.50 | 0.67 |
