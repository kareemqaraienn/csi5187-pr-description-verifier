"""
Runs one model with one strategy on one split, and saves the predictions.

  python run.py --model qwen  --strategy zero --split dev
  python run.py --model haiku --strategy cove --split all --batch
  python run.py --model haiku --strategy few  --split all --run 1     # a repeat run

The predictions go to results/predictions/<model>_<strategy>_<split>_run<r>.jsonl
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import llm
import prompts
from common import RESULTS, load_split, prf, was_truncated


def final_record(pr, model, answer, records, error=None):
    """One line of the predictions file: the gold label, what the model said, and what it cost."""
    line = {
        "pr_id": pr["pr_id"],
        "label": pr["label"],
        "binary": pr["binary"],
        "failure_type": pr["failure_type"],
        "agent": pr["agent"],
        "in_validation_sample": pr["in_validation_sample"],
        "truncated": was_truncated(pr, llm.MODELS[model]["budget"]),
        "input_tokens": sum(r["usage"]["input"] for r in records),
        "output_tokens": sum(r["usage"]["output"] for r in records),
        "cost": llm.cost(model, records),
        "error": error,
    }
    if answer:
        flagged = answer["verdict"] in ("partial", "misaligned")
        line["pred_verdict"] = answer["verdict"]
        line["pred_binary"] = int(flagged)
        line["pred_type"] = answer["failure_type"]
        line["explanation"] = answer["explanation"]
        line["unsupported_claims"] = answer["unsupported_claims"]
        line["omitted_changes"] = answer["omitted_changes"]
    else:
        # the model gave no usable answer: I count it as "not flagged" and report these separately
        line["pred_verdict"] = None
        line["pred_binary"] = 0
        line["pred_type"] = None
        line["explanation"] = None
    return line


def one_pr(pr, model, strategy, run):
    """The whole pipeline for one PR, with normal (not batch) calls."""
    budget = llm.MODELS[model]["budget"]

    if strategy in ("zero", "few"):
        if strategy == "zero":
            messages = prompts.zero_shot(pr, budget)
        else:
            messages = prompts.few_shot(pr, budget)
        answer, record = llm.ask(model, prompts.SYSTEM, messages, prompts.VERDICT_SCHEMA, run)
        return final_record(pr, model, answer, [record], record["error"])

    # CoVe: three calls, and each one needs the answer of the one before
    records = []

    extracted, record1 = llm.ask(model, prompts.SYSTEM, prompts.cove_extract(pr, budget), prompts.CLAIM_SCHEMA, run)
    records.append(record1)
    if extracted is None:
        return final_record(pr, model, None, records, "step1:" + str(record1["error"]))

    verified, record2 = llm.ask(model, prompts.SYSTEM, prompts.cove_verify(pr, budget, extracted["claims"]), prompts.VERIFY_SCHEMA, run)
    records.append(record2)
    if verified is None:
        return final_record(pr, model, None, records, "step2:" + str(record2["error"]))

    answer, record3 = llm.ask(model, prompts.SYSTEM, prompts.cove_final(pr, budget, extracted, verified), prompts.VERDICT_SCHEMA, run)
    records.append(record3)

    line = final_record(pr, model, answer, records, record3["error"])
    line["claims"] = verified["checks"]
    line["cove_omitted"] = verified["omitted_changes"]
    return line


def job_id(pr):
    return f"pr{pr['pr_id']}"


def batched(prs, model, strategy, run):
    """The same pipeline, but each step goes through the Batch API for all the PRs at once."""
    budget = llm.MODELS[model]["budget"]
    system = prompts.SYSTEM

    if strategy in ("zero", "few"):
        build = prompts.zero_shot if strategy == "zero" else prompts.few_shot
        jobs = [(job_id(pr), system, build(pr, budget), prompts.VERDICT_SCHEMA) for pr in prs]
        results = llm.ask_batch(model, jobs, run)

        lines = []
        for pr in prs:
            answer, record = results[job_id(pr)]
            lines.append(final_record(pr, model, answer, [record], record["error"]))
        return lines

    # CoVe step 1, for every PR
    jobs = [(job_id(pr), system, prompts.cove_extract(pr, budget), prompts.CLAIM_SCHEMA) for pr in prs]
    step1 = llm.ask_batch(model, jobs, run)

    # step 2, only for the PRs where step 1 worked
    passed_step1 = [pr for pr in prs if step1[job_id(pr)][0] is not None]
    jobs = []
    for pr in passed_step1:
        claims = step1[job_id(pr)][0]["claims"]
        jobs.append((job_id(pr), system, prompts.cove_verify(pr, budget, claims), prompts.VERIFY_SCHEMA))
    step2 = llm.ask_batch(model, jobs, run)

    # step 3, only for the PRs where step 2 worked
    passed_step2 = [pr for pr in passed_step1 if step2[job_id(pr)][0] is not None]
    jobs = []
    for pr in passed_step2:
        extracted = step1[job_id(pr)][0]
        verified = step2[job_id(pr)][0]
        jobs.append((job_id(pr), system, prompts.cove_final(pr, budget, extracted, verified), prompts.VERDICT_SCHEMA))
    step3 = llm.ask_batch(model, jobs, run)

    lines = []
    for pr in prs:
        key = job_id(pr)
        records = [step1[key][1]]
        if key in step2:
            records.append(step2[key][1])
        if key in step3:
            records.append(step3[key][1])

        if key not in step2:
            lines.append(final_record(pr, model, None, records, "step1:" + str(step1[key][1]["error"])))
        elif key not in step3:
            lines.append(final_record(pr, model, None, records, "step2:" + str(step2[key][1]["error"])))
        else:
            line = final_record(pr, model, step3[key][0], records, step3[key][1]["error"])
            line["claims"] = step2[key][0]["checks"]
            line["cove_omitted"] = step2[key][0]["omitted_changes"]
            lines.append(line)
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(llm.MODELS), required=True)
    parser.add_argument("--strategy", choices=["zero", "few", "cove"], required=True)
    parser.add_argument("--split", choices=["dev", "val", "val150", "all", "empty"], required=True)
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--batch", action="store_true", help="use the Batch API (Claude only)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N PRs (for testing)")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    prs = load_split(args.split)
    if args.limit:
        prs = prs[:args.limit]
    print(f"{args.model} / {args.strategy} / {args.split} / run {args.run}: {len(prs)} PRs")

    if args.batch:
        lines = batched(prs, args.model, args.strategy, args.run)
    else:
        # Qwen runs on my one GPU, so it gets one request at a time. Claude gets 8 in parallel.
        if args.workers:
            workers = args.workers
        elif llm.MODELS[args.model]["provider"] == "ollama":
            workers = 1
        else:
            workers = 8

        lines = []
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(one_pr, pr, args.model, args.strategy, args.run) for pr in prs]
            for i, future in enumerate(futures, 1):
                lines.append(future.result())
                if i % 10 == 0 or i == len(prs):
                    cost_so_far = sum(line["cost"] for line in lines)
                    print(f"  {i}/{len(prs)}  cost so far ${cost_so_far:.3f}", flush=True)

    out_dir = os.path.join(RESULTS, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    name = f"{args.model}_{args.strategy}_{args.split}_run{args.run}"
    if args.limit:
        name += f"_limit{args.limit}"
    with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    scores = prf([line["binary"] for line in lines], [line["pred_binary"] for line in lines])
    failed = sum(1 for line in lines if line["pred_verdict"] is None)
    total_cost = sum(line["cost"] for line in lines)
    print(f"P={scores['precision']:.3f} R={scores['recall']:.3f} F1={scores['f1']:.3f} (tp {scores['tp']} fp {scores['fp']} fn {scores['fn']}) failed={failed} cost=${total_cost:.3f}")


if __name__ == "__main__":
    main()
