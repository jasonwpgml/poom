"""Produce a source-free improvement report for review by a stronger agent."""

import collections

from poom import observability


def _label(value):
    """A countable key: strings and ints as they are, anything else "unknown"."""
    if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    return "unknown"


def _counts(rows, key):
    counter = collections.Counter(_label(row.get(key, "unknown")) for row in rows)
    # ints (attempts) sort numerically ahead of strings such as "unknown"
    return dict(sorted(counter.items(),
                       key=lambda pair: (isinstance(pair[0], str), pair[0])))


def _int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        return int(value)
    except (ValueError, OverflowError):
        return 0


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
            "prompt_tokens": sum(_int(row.get("prompt_tokens", 0)) for row in calls),
            "gen_tokens": sum(_int(row.get("gen_tokens", 0)) for row in calls),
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
    observability.print_json(build(days, log, feedback, router_log), indent=2)
    return 0
