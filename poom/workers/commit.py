"""Generate, but never execute, a commit message for the staged diff."""

import subprocess

from poom import observability, runner, validators
from poom.errors import Escalate, NoInput


SCHEMA = {
    "type": "object",
    "properties": {
        "message": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["message", "confidence"],
    "additionalProperties": False,
}


def staged_diff(cwd=None):
    try:
        proc = subprocess.run(
            # --no-color: color.ui=always would put ANSI escapes in the prompt.
            ["git", "diff", "--cached", "--no-ext-diff", "--no-color", "--"],
            cwd=cwd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", check=False)
    except (OSError, ValueError):
        raise NoInput("unable to read the staged diff")
    if proc.returncode != 0:
        raise NoInput("unable to read the staged diff")
    if not proc.stdout.strip():
        raise NoInput("no staged changes")
    return proc.stdout


def _prompt(source, extra):
    return runner.load_prompt("commit.txt", fewshot=extra, diff=source)


def _validate(obj):
    errs = validators.schema_errors(obj, SCHEMA)
    if not errs and isinstance(obj, dict):
        errs.extend(validators.commit_errors(obj))
    return errs


def _merge(parts):
    best = max(parts, key=lambda item: item["confidence"])
    messages = {item["message"].strip().casefold() for item in parts}
    if len(messages) == 1:
        return {"message": best["message"].strip(),
                "confidence": min(item["confidence"] for item in parts)}
    # Both messages are structurally valid, but code cannot safely invent a
    # whole-diff summary. A valid low-confidence result becomes ESCALATE.
    return {"message": best["message"].strip(), "confidence": 0.0}


def run(source=None, cwd=None, model=None):
    state = {}

    def operation():
        text = source if source is not None else staged_diff(cwd)
        if not text or not text.strip():
            raise NoInput("no staged changes")
        state["input_size"] = len(text.encode("utf-8", errors="replace"))
        state["prompt_hash"] = runner.prompt_fingerprint(
            "commit.txt", "commit_fewshot.txt", "commit_correction.txt")
        state["schema_hash"] = observability.fingerprint(SCHEMA)
        fewshot = runner.load_prompt("commit_fewshot.txt")
        correction = runner.load_prompt("commit_correction.txt")
        obj, attempts = runner.run_with_retries(
            _prompt, SCHEMA, _validate, text, fewshot, correction,
            merge=_merge, model=model, num_predict=128, state=state)
        obj["message"] = obj["message"].strip()
        state["confidence"] = obj["confidence"]
        if obj["confidence"] < 0.6:
            raise Escalate("commit summary confidence below 0.60")
        return obj, attempts

    return observability.invoke("commit", state, operation)
