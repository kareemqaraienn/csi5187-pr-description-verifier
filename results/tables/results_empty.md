# Results on split `empty`

## Detection (positive = partial or misaligned)

| config | n | pos | P | R | F1 | CI | F1_runs | strict_F1 | strict_R | failed | truncated | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku/few | 228 | 225 | 1.000 | 0.916 | 0.956 | [0.93, 0.97] | 0.956 | 0.948 | 0.902 | 0 | 17 | 0.132 |
| heuristic/none | 228 | 225 | 0.996 | 0.987 | 0.991 | [0.98, 1.00] | 0.991 | 0.993 | 0.991 | 0 | 0 | 0.000 |

## RQ1: each LLM config vs heuristic (run 0)

McNemar = accuracy (as in the proposal); by class: inconsistent PRs caught / aligned PRs falsely flagged; bootstrap = paired 95% CI of the F1 difference.

| config | McNemar: LLM only right | heuristic only right | p | caught: LLM only / heur only | p | false alarms avoided: LLM only / heur only | p | dF1 [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| haiku/few | 3 | 18 | 0.00149 | 2 / 18 | 0.000402 | 1 / 0 | 1 | -0.035 [-0.057, -0.014] | 0.0004 |

## RQ3: inconsistency type on correctly flagged PRs

| config | n | accuracy | macro-F1 |
|---|---|---|---|
| haiku/few | 206 | 0.398 | 0.157 |

## Recall per gold inconsistency type (run 0)

| config | phantom_changes | understated_scope | placeholder_or_incomplete_description | vague_or_generic_claim | intent_or_change_type_mismatch | other_mixed |
|---|---|---|---|---|---|---|
| haiku/few | 176/194 | 1/1 | 27/27 | 1/1 | 0/1 | 1/1 |
| heuristic/none | 192/194 | 1/1 | 27/27 | 1/1 | 0/1 | 1/1 |

## F1 per agent (run 0)

| config | Claude Code | Devin | GitHub Copilot | OpenAI Codex |
|---|---|---|---|---|
| haiku/few | 1.00 | 0.57 | 0.96 | 1.00 |
| heuristic/none | 1.00 | 0.75 | 1.00 | 0.86 |
