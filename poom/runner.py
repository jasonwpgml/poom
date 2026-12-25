"""Ollama call layer + the shared retry policy.

Single pass per worker: input -> prompt -> call -> parse -> validate.
No loops, no tool calls, no planning. Retries change something each time.
"""

import json
import hashlib
import math
import os
import re
import time

import requests

from poom.errors import OllamaDown, SchemaFail



def _env(name, default):
    """An environment variable that is set but empty counts as unset."""
    return os.environ.get(name) or default


# A trailing slash would produce "//api/generate", which Ollama redirects and
# the redirect turns the POST into a GET.
HOST = _env("POOM_HOST", "http://localhost:11434").rstrip("/")
MODEL = _env("POOM_MODEL", "qwen2.5-coder:14b")
KEEP_ALIVE = _env("POOM_KEEP_ALIVE", "10m")
TIMEOUT = float(_env("POOM_TIMEOUT", "600"))

# qwen2.5-coder:14b trains at 32k. Ollama defaults num_ctx to 4096, which would
# silently truncate a 20KB input — the exact failure this tool must never have.
MAX_CTX = int(_env("POOM_MAX_CTX", "32768"))
MIN_CTX = 4096
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")
_RUNTIME_CACHE = {}


def load_prompt(name, **fields):
    """Prompts live in files, not in python strings."""
    with open(os.path.join(PROMPTS_DIR, name), encoding="utf-8") as fh:
        text = fh.read()
    values = {key.upper(): str(value) for key, value in fields.items()}
    # Substitute the original template in one pass. Inserted source text must
    # never be scanned again as a template (it may itself contain {{TOKENS}}).
    return re.sub(r"\{\{([A-Z_]+)\}\}",
                  lambda match: values.get(match.group(1), match.group(0)), text)


def prompt_fingerprint(*names):
    """Hash static prompt assets without ever hashing user source text."""
    digest = hashlib.sha256()
    for name in names:
        with open(os.path.join(PROMPTS_DIR, name), "rb") as fh:
            data = fh.read()
        # load_prompt() reads with universal newlines, so a CRLF checkout sends
        # the same prompt as an LF one and must hash the same.
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest.update(name.encode("utf-8") + b"\0" + data + b"\0")
    return digest.hexdigest()


def est_tokens(text):
    """Cheap upper-ish estimate. Good enough to size the context window.

    Counted in UTF-8 bytes, not characters: 3.2 bytes/token was measured on
    ASCII, and one Hangul or CJK character is about a token, not a third of one.
    Counting characters would under-size num_ctx and silently truncate.
    """
    return max(1, int(len(text.encode("utf-8", errors="replace")) / 3.2))


def auto_num_ctx(prompt, reserve=768):
    need = est_tokens(prompt) + reserve
    if need > MAX_CTX:
        raise SchemaFail("prompt requires %d tokens; POOM_MAX_CTX is %d" %
                         (need, MAX_CTX))
    ctx = MIN_CTX
    while ctx < need and ctx < MAX_CTX:
        ctx *= 2
    return min(ctx, MAX_CTX)


class Result(object):
    """One Ollama round trip. `raw` is the model's JSON text, never the input."""

    __slots__ = ("raw", "obj", "parse_ok", "wall_ms", "prefill_ms", "gen_ms",
                 "prompt_tokens", "gen_tokens", "num_ctx")

    def __init__(self, **kw):
        for slot in self.__slots__:
            setattr(self, slot, kw.get(slot))


def _reject_constant(name):
    raise ValueError("%s is not valid JSON" % name)


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("number out of range")
    return value


def strict_loads(text):
    """json.loads that refuses NaN/Infinity, which Python would re-emit as
    invalid JSON on stdout."""
    return json.loads(text, parse_constant=_reject_constant,
                      parse_float=_finite_float)


def _metric(data, key):
    """A numeric field of the Ollama reply; anything else counts as 0."""
    value = data.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    return value


def call(prompt, schema, model=None, num_ctx=None, num_predict=256, seed=0):
    """One call. Fails closed on transport/context errors, not bad model JSON."""
    required_ctx = est_tokens(prompt) + 768
    selected_ctx = num_ctx or auto_num_ctx(prompt)
    if selected_ctx < required_ctx:
        raise SchemaFail("num_ctx %d is below estimated requirement %d" %
                         (selected_ctx, required_ctx))
    body = {
        "model": model or MODEL,
        "prompt": prompt,
        "stream": False,
        "format": schema,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": 0,
            "top_p": 1,
            "seed": seed,
            "num_predict": num_predict,
            "num_ctx": selected_ctx,
        },
    }
    started = time.perf_counter()
    try:
        resp = requests.post(HOST + "/api/generate", json=body, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except (requests.exceptions.RequestException, ValueError, TypeError) as exc:
        raise OllamaDown("%s: %s" % (type(exc).__name__, exc))
    if not isinstance(data, dict):
        raise OllamaDown("Ollama returned a non-object response")
    wall_ms = (time.perf_counter() - started) * 1000.0

    raw = data.get("response", "")
    try:
        obj = strict_loads(raw)
        parse_ok = True
    except (ValueError, TypeError, RecursionError):
        obj, parse_ok = None, False

    return Result(
        raw=raw,
        obj=obj,
        parse_ok=parse_ok,
        wall_ms=wall_ms,
        prefill_ms=_metric(data, "prompt_eval_duration") / 1e6,
        gen_ms=_metric(data, "eval_duration") / 1e6,
        prompt_tokens=_metric(data, "prompt_eval_count"),
        gen_tokens=_metric(data, "eval_count"),
        num_ctx=body["options"]["num_ctx"],
    )


def health():
    """Return the list of local model names, or raise OllamaDown."""
    try:
        resp = requests.get(HOST + "/api/tags", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("non-object health response")
        return [m["name"] for m in data.get("models", [])
                if isinstance(m, dict) and isinstance(m.get("name"), str)]
    except (requests.exceptions.RequestException, ValueError, TypeError) as exc:
        raise OllamaDown("%s: %s" % (type(exc).__name__, exc))


def runtime_metadata(model=None):
    """Best-effort, process-cached Ollama/model identity for reproducibility."""
    selected = model or MODEL
    if selected in _RUNTIME_CACHE:
        return dict(_RUNTIME_CACHE[selected])
    metadata = {"model": selected}
    try:
        tags = requests.get(HOST + "/api/tags", timeout=10)
        tags.raise_for_status()
        for item in tags.json().get("models", []):
            if isinstance(item, dict) and item.get("name") == selected:
                if isinstance(item.get("digest"), str):
                    metadata["model_digest"] = item["digest"]
                break
        version = requests.get(HOST + "/api/version", timeout=10)
        version.raise_for_status()
        value = version.json().get("version")
        if isinstance(value, str):
            metadata["ollama_version"] = value
    except (requests.exceptions.RequestException, ValueError, TypeError, AttributeError):
        pass
    _RUNTIME_CACHE[selected] = dict(metadata)
    return metadata


def _observe_result(state, result):
    state["prompt_tokens"] = state.get("prompt_tokens", 0) + int(result.prompt_tokens or 0)
    state["gen_tokens"] = state.get("gen_tokens", 0) + int(result.gen_tokens or 0)
    state["num_ctx"] = max(state.get("num_ctx", 0), int(result.num_ctx or 0))


def _failure(state, mode):
    modes = state.setdefault("failure_modes", [])
    if mode not in modes:
        modes.append(mode)


def halves(text):
    """Split at the nearest line boundary to the midpoint (attempt-3 chunking)."""
    mid = len(text) // 2
    cut = text.rfind("\n", 0, mid)
    if cut <= 0:
        cut = mid
    return text[:cut], text[cut:]


def run_with_retries(build_prompt, schema, validate, source, fewshot,
                     correction, merge=None, validate_chunk=None, model=None,
                     num_predict=256, state=None):
    """The shared retry policy.

      attempt 1: prompt with two few-shot examples
      attempt 2: + a worker-specific corrective instruction
      attempt 3: split the input in half, process each, merge
      then:      give up -> SchemaFail

    Re-sending the identical prompt is forbidden; every attempt changes
    something. `validate(obj)` returns a list of violations.
    Returns (obj, attempts).
    """
    if not fewshot or not correction:
        raise ValueError("fewshot and correction prompts are required")
    validate_chunk = validate_chunk or (lambda obj, _chunk: validate(obj))

    attempts = 0
    last = "no attempt ran"
    state = state if state is not None else {}
    state["attempts"] = 0
    state.update(runtime_metadata(model))
    state.setdefault("failure_modes", [])

    # attempt 1 + 2
    for extra in (fewshot, fewshot + "\n" + correction):
        attempts += 1
        state["attempts"] = attempts
        res = call(build_prompt(source, extra), schema, model=model, num_predict=num_predict)
        _observe_result(state, res)
        if res.parse_ok:
            errs = validate(res.obj)
            if not errs:
                return res.obj, attempts
            _failure(state, "validation_fail")
            last = "; ".join(errs)
        else:
            _failure(state, "parse_fail")
            last = "response was not valid JSON"

    # attempt 3: chunk and merge
    attempts += 1
    state["attempts"] = attempts
    if merge is not None and len(source) > 1:
        parts = []
        for chunk in halves(source):
            res = call(build_prompt(chunk, fewshot + "\n" + correction), schema, model=model,
                       num_predict=num_predict)
            _observe_result(state, res)
            if not res.parse_ok:
                _failure(state, "chunk_parse_fail")
                raise SchemaFail("chunked attempt produced non-JSON")
            errs = validate_chunk(res.obj, chunk)
            if errs:
                _failure(state, "chunk_validation_fail")
                raise SchemaFail("chunked attempt failed validation: " + "; ".join(errs))
            parts.append(res.obj)
        try:
            merged = merge(parts)
        except (TypeError, ValueError) as exc:
            _failure(state, "merge_fail")
            raise SchemaFail("chunk merge failed: %s" % exc)
        errs = validate(merged)
        if not errs:
            return merged, attempts
        last = "; ".join(errs)
    else:
        last = last + " (chunking not applicable)"

    raise SchemaFail(last)
