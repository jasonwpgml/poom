"""Produce a source-free improvement report for review by a stronger agent."""

import collections
import json

from poom import observability


def _label(value):
    """A log field usable as a counter key; anything malformed is "unknown"."""
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return "unknown"


def _counts(rows, key):
    counts = collections.Counter(_label(row.get(key, "unknown")) for row in rows)
    # Integers first, then strings: mixed keys cannot be compared directly.
    return dict(sorted(counts.items(), key=lambda pair: (
        isinstance(pair[0], str), pair[0] if isinstance(pair[0], int) else 0,
        str(pair[0]))))


def build(days=30, log=None, feedback=None, router_log=None):
    calls = observability.load_recent(days, path=log)
    feedback_rows = observability.load_recent(
        days, path=feedback or observability.feedback_path())
    routes = observability.load_recent(
        days, path=router_log or observability.router_log_path())
    failures = collections.Counter()
    for row in calls:
        modes = row.get("failure_modes")
        for mode in modes if isinstance(modes, list) else []:
            if isinstance(mode, str):
                failures[mode] += 1
    return {
        "schema_version": 1,
        "generated_at": observability.now_iso(),
        "window_days": days,
        "privacy": "source-free; hashes identify configuration, not input",
        "calls": {
            "total": len(calls),
            "by_worker": _counts(calls, "worker"),
            "by_code": _counts(calls, "code"),
            "failure_modes": dict(sorted(failures.items())),
            "attempts": _counts(calls, "attempts"),
            "prompt_hashes": sorted({row["prompt_hash"] for row in calls
                                     if isinstance(row.get("prompt_hash"), str)}),
            "models": sorted({row["model"] for row in calls
                              if isinstance(row.get("model"), str) and row["model"]}),
            "prompt_tokens": sum(int(observability.number(row.get("prompt_tokens")))
                                 for row in calls),
            "gen_tokens": sum(int(observability.number(row.get("gen_tokens")))
                              for row in calls),
        },
        "feedback": {
            "total": len(feedback_rows),
            "by_outcome": _counts(feedback_rows, "outcome"),
            "by_reason": _counts(feedback_rows, "reason"),
        },
        "routing": {
            "total": len(routes),
            "by_mode": _counts(routes, "mode"),
            "recommended": _counts(routes, "recommended"),
            "action": _counts(routes, "action"),
            "reasons": _counts(routes, "reason"),
        },
        "next_step": "Have a strong agent propose a versioned change; promote only after golden and private holdout gates pass.",
    }


def run(days=30, log=None, feedback=None, router_log=None):
    print(json.dumps(build(days, log, feedback, router_log), ensure_ascii=False, indent=2))
    return 0
