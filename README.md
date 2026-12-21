# CSI5187 Project: LLM-Based Verification of AI Coding Agent PR Descriptions

Kareem Qaraien

This project uses LLMs to check whether the title and description of a pull request opened by an AI coding agent (Copilot, Codex, Devin, Cursor, Claude Code) actually match the code change. It builds on the PR-MCI dataset from Gong et al., "Analyzing Message-Code Inconsistency in AI Coding Agent-Authored Pull Requests" (MSR 2026), https://github.com/gjz78910/PR-MCI

## Folders

- `code/` my implementation
  - `prepare_data.py` builds the evaluation set from the PR-MCI files (the labels and the full diffs)
  - `common.py` loads the data, turns a PR into prompt text, and has the metrics and statistical tests
  - `prompts.py` the three strategies: zero-shot, few-shot, and claim-level Chain-of-Verification (CoVe). The earlier prompt versions are still in the file (`SYSTEM_V1`, `SYSTEM_V2`)
  - `llm.py` calls Claude (the Anthropic API and the Batch API) and Qwen (locally through Ollama). Every answer is saved in `results/cache` so a run can be resumed, and there is a limit on spending
  - `run.py` runs one model with one strategy on one split
  - `baseline.py` the heuristic baseline from Gong et al. (similarity < 0.61), using their released scores
  - `evaluate.py` precision, recall and F1, bootstrap CIs, McNemar tests (overall and per class), the paired bootstrap test of the F1 difference, Holm correction, and the tables per type and per agent
  - `figures.py` the figures in the report
  - `make_rating_sheet.py` picks the 50 explanations for RQ3, and `make_rating_sheet_10.py` makes the 10 PR sheet I rated myself
  - `judge.py` the LLM judge (Claude Opus 5.5) for the 50 explanations, and how often it agrees with my 10 ratings
- `data/dev_ids.txt` the 50 PRs in my dev split
- `prompts_rendered/` the exact prompt text that the models received, for one dev PR
- `results/predictions/` one file per model, strategy, split and run. `results/tables/` has the result tables and the judge's answers
- `RQ3_explanation_rating.xlsx` the 50 sampled explanations, and `RQ3_rate_10.xlsx` my own ratings of the first 10
- `report/` the LaTeX source of the report (IEEE conference template) and the figures

## Splits

| split | PRs | inconsistent | use |
|---|---|---|---|
| dev | 50 | 15 | only for writing and tuning the prompts |
| val | 532 | 104 | my main test set (the PRs from the paper's random validation sample that have a diff) |
| all | 620 | 192 | val plus 88 extra inconsistent PRs that the paper picked with its heuristic |
| val150 | 150 | 29 | a fixed random sample of val for Qwen, which was too slow on my laptop for all of val |
| empty | 228 | 225 | PRs with no diff, reported separately |

## How to run

Python 3.11 with `anthropic`, `pandas`, `numpy`, `scipy`, `requests`, `python-dotenv`, `matplotlib` and `openpyxl`.

This repository has all the predictions, so these steps work without any API key and cost nothing:

```
cd code
python evaluate.py --split val     # the result tables (also --split all, dev, empty)
python figures.py                  # the figures in the report
```

To rebuild everything from the start, first get the dataset (it is not in this repository because of its size):

```
git clone https://github.com/gjz78910/PR-MCI data/PR-MCI
cd code
python prepare_data.py
python baseline.py
```

Running the models again calls the API and costs money, because the answer cache (`results/cache`, 55 MB) is not in this repository either. For Claude, sign in with `ant auth login` (or put `ANTHROPIC_API_KEY=...` in a `.env` file in this folder). For Qwen, install Ollama, run `ollama pull qwen2.5-coder:3b`, and start a server with flash attention and an 8-bit KV cache so the model fits on a 4 GB GPU:

```
set OLLAMA_HOST=127.0.0.1:11435
set OLLAMA_FLASH_ATTENTION=1
set OLLAMA_KV_CACHE_TYPE=q8_0
ollama serve
```

Then, for example:

```
python run.py --model haiku  --strategy few  --split all --batch     # add --run 1 or --run 2 for the repeats
python run.py --model sonnet --strategy few  --split val --batch
python run.py --model qwen   --strategy zero --split val150          # and --split dev for all 3 strategies
python judge.py
```

When the cache is there, running a command again reads the saved answers and costs nothing.

## Known issue

The parser in `prepare_data.py` reads the PR title together with the description, because the annotation files have no separator between those two sections. So every prompt has the description in it twice. All the experiments were run this way, and the report describes it.
