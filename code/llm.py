"""
Sends the requests to the models and saves every answer to disk. If a run stops halfway,
I can start it again and the answers I already have are read from disk instead of paid for again.

- Claude (Haiku 5.5, Sonnet 5.5, and Opus 5.5 as the RQ3 judge) through the official anthropic SDK.
  To sign in, run `ant auth login`, or put ANTHROPIC_API_KEY in Project/.env
- Qwen2.5-Coder 3B running locally in Ollama
"""
import hashlib
import json
import os
import threading
import time

import requests
from dotenv import load_dotenv

from common import PROJECT, RESULTS

load_dotenv(os.path.join(PROJECT, ".env"))

MODELS = {
    "haiku": {"provider": "claude", "id": "claude-haiku-5-5", "budget": "claude", "price_in": 0.10, "price_out": 0.50},
    "sonnet": {"provider": "claude", "id": "claude-sonnet-5-5", "budget": "claude", "price_in": 2.00, "price_out": 10.00},
    # Opus is only used as the judge of the explanations in RQ3
    "opus": {"provider": "claude", "id": "claude-opus-5-5", "budget": "claude", "price_in": 4.00, "price_out": 20.00},
    "qwen": {"provider": "ollama", "id": "qwen2.5-coder:3b", "budget": "qwen", "price_in": 0.0, "price_out": 0.0},
}

# The current Claude models don't accept a temperature setting, so I fix the effort level instead and repeat the runs
EFFORT = "medium"

# My own Ollama server, started with flash attention and an 8-bit KV cache (see the README)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11435/api/chat")

# With a bigger context than this, the model no longer fits on my 4 GB GPU, part of it runs on the CPU and it gets about 5 times slower
OLLAMA_CTX = 12288

CACHE = os.path.join(RESULTS, "cache")

# Hard limit on what I can spend on the API (the account had $30 of credit)
SPEND_CAP = 27.0

_spent = None
_lock = threading.Lock()
_client = None


class SpendCapReached(Exception):
    pass


# ---------------- spending ----------------

def spent():
    """Total dollars spent on Claude so far, added up from every answer saved in the cache."""
    global _spent
    if _spent is None:
        total = 0.0
        for model in ("haiku", "sonnet", "opus"):
            folder = os.path.join(CACHE, model)
            if not os.path.isdir(folder):
                continue
            records = []
            for name in os.listdir(folder):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    records.append(json.load(f))
            total += cost(model, records)
        _spent = total
    return _spent


def _add_spend(model, record):
    global _spent
    with _lock:
        _spent = spent() + cost(model, [record])


def _check_cap(extra=0.0):
    if spent() + extra > SPEND_CAP:
        raise SpendCapReached(f"spent ${spent():.2f}, cap is ${SPEND_CAP:.2f}")


def cost(model, records):
    """Dollar cost of a list of answers. Batch API answers cost half."""
    prices = MODELS[model]
    total = 0.0
    for record in records:
        share = 0.5 if record.get("batch") else 1.0
        dollars_in = record["usage"]["input"] * prices["price_in"]
        dollars_out = record["usage"]["output"] * prices["price_out"]
        total += share * (dollars_in + dollars_out) / 1e6
    return total


# ---------------- cache ----------------

def _cache_path(model, system, messages, schema, run):
    """The file name is a hash of everything that goes into the request, so a changed prompt never reuses an old answer."""
    key = json.dumps([MODELS[model]["id"], EFFORT, system, messages, schema, run], sort_keys=True)
    file_name = hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json"
    return os.path.join(CACHE, model, file_name)


def _read_cache(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_cache(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)


# ---------------- Claude ----------------

def _claude():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=6)
    return _client


def claude_params(model, system, messages, schema):
    return {
        "model": MODELS[model]["id"],
        "max_tokens": 16000,
        "system": system,
        "messages": messages,
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
    }


def _answer_text(message):
    for block in message.content:
        if block.type == "text":
            return block.text
    return ""


def _parse_claude(message):
    """Returns (parsed JSON or None, error or None)."""
    if message.stop_reason == "refusal":
        return None, "refusal"
    if message.stop_reason == "max_tokens":
        return None, "max_tokens"
    try:
        return json.loads(_answer_text(message)), None
    except json.JSONDecodeError:
        return None, "bad_json"


def _claude_record(message):
    parsed, error = _parse_claude(message)
    return {
        "parsed": parsed,
        "error": error,
        "stop_reason": message.stop_reason,
        "usage": {"input": message.usage.input_tokens, "output": message.usage.output_tokens},
        "text": _answer_text(message),
    }


def ask(model, system, messages, schema, run=0):
    """One request. Returns (parsed JSON or None, record). The record has the token usage, the error and the raw text."""
    path = _cache_path(model, system, messages, schema, run)
    if os.path.exists(path):
        record = _read_cache(path)
        return record["parsed"], record

    start_time = time.time()
    if MODELS[model]["provider"] == "claude":
        _check_cap()
        message = _claude().messages.create(**claude_params(model, system, messages, schema))
        record = _claude_record(message)
        record["request_id"] = message._request_id
    else:
        record = _ask_ollama(model, system, messages, schema, run)
    record["seconds"] = round(time.time() - start_time, 2)

    if MODELS[model]["provider"] == "claude":
        _add_spend(model, record)

    with _lock:
        _write_cache(path, record)
    return record["parsed"], record


# ---------------- Qwen through Ollama ----------------

def _capped(schema, limit=12):
    """
    The 3B model sometimes gets stuck repeating the same list item until it runs out of tokens,
    so for Qwen I give every list in the answer a maximum length.
    """
    if isinstance(schema, dict):
        capped = {}
        for key, value in schema.items():
            capped[key] = _capped(value, limit)
        if capped.get("type") == "array":
            capped["maxItems"] = limit
        return capped
    if isinstance(schema, list):
        return [_capped(value, limit) for value in schema]
    return schema


def _ask_ollama(model, system, messages, schema, run):
    body = {
        "model": MODELS[model]["id"],
        "messages": [{"role": "system", "content": system}] + messages,
        "format": _capped(schema),
        "stream": False,
        # Qwen is an open-weight model, so here I can fix the temperature and the seed. The run number changes the seed.
        "options": {"num_ctx": OLLAMA_CTX, "temperature": 0, "seed": 5187 + run, "num_predict": 2048},
    }
    response = requests.post(OLLAMA_URL, json=body, timeout=1800)
    response.raise_for_status()
    data = response.json()

    text = data["message"]["content"]
    try:
        parsed = json.loads(text)
        error = None
    except json.JSONDecodeError:
        parsed = None
        error = "bad_json"

    # Ollama quietly drops the start of a prompt that doesn't fit in the context, so I mark those answers
    if data.get("prompt_eval_count", 0) >= OLLAMA_CTX - 64:
        error = error or "context_overflow"

    return {
        "parsed": parsed,
        "error": error,
        "stop_reason": data.get("done_reason"),
        "usage": {"input": data.get("prompt_eval_count", 0), "output": data.get("eval_count", 0)},
        "text": text,
    }


# ---------------- Batch API (half price, used for the big Claude runs) ----------------

def _estimate_batch_cost(model, chunk):
    """A rough upper estimate before I submit: about 3.5 characters per token, 3000 output tokens each, at half price."""
    prices = MODELS[model]
    total = 0.0
    for _, _, system, messages, _ in chunk:
        input_tokens = (len(json.dumps(messages)) + len(system)) / 3.5
        total += 0.5 * (input_tokens * prices["price_in"] + 3000 * prices["price_out"]) / 1e6
    return total


def ask_batch(model, jobs, run=0, poll=30):
    """
    jobs is a list of (custom_id, system, messages, schema). Answers that are already in the cache are not sent again.
    Returns {custom_id: (parsed, record)}.
    """
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    results = {}
    todo = []
    for custom_id, system, messages, schema in jobs:
        path = _cache_path(model, system, messages, schema, run)
        if os.path.exists(path):
            record = _read_cache(path)
            results[custom_id] = (record["parsed"], record)
        else:
            todo.append((custom_id, path, system, messages, schema))
    if not todo:
        return results

    client = _claude()
    for start in range(0, len(todo), 2000):
        chunk = todo[start:start + 2000]
        estimate = _estimate_batch_cost(model, chunk)
        _check_cap(estimate)
        print(f"  submitting {len(chunk)} requests, estimated at most ${estimate:.2f} (spent so far ${spent():.2f})")

        requests_to_send = []
        for custom_id, _, system, messages, schema in chunk:
            params = MessageCreateParamsNonStreaming(**claude_params(model, system, messages, schema))
            requests_to_send.append(Request(custom_id=custom_id, params=params))
        batch = client.messages.batches.create(requests=requests_to_send)
        print(f"  batch {batch.id}: {len(chunk)} requests submitted")

        while True:
            batch = client.messages.batches.retrieve(batch.id)
            if batch.processing_status == "ended":
                break
            counts = batch.request_counts
            print(f"  ... processing {counts.processing}, done {counts.succeeded}, errored {counts.errored}")
            time.sleep(poll)

        cache_paths = {custom_id: path for custom_id, path, *_ in chunk}
        for result in client.messages.batches.results(batch.id):  # the results can come back in any order
            custom_id = result.custom_id
            if result.result.type == "succeeded":
                record = _claude_record(result.result.message)
                record["batch"] = True
                _write_cache(cache_paths[custom_id], record)
                _add_spend(model, record)
            else:
                # errored or expired: I don't save these, so the next run tries them again
                record = {"parsed": None, "error": result.result.type, "usage": {"input": 0, "output": 0}, "batch": True}
            results[custom_id] = (record["parsed"], record)

    return results
