"""Produce a source-free improvement report for review by a stronger agent."""

import collections
import json

from poom import observability


def _counts(rows, key):
    return dict(sorted(collections.Counter(
        row.get(key, "unknown") for row in rows).items()))


def build(days=30, log=None, feedback=None, router_log=None):
    calls = observability.load_recent(days, path=log)
    feedback_rows = observability.load_recent(
        days, path=feedback or observability.feedback_path())
    routes = observability.load_recent(
        days, path=router_log or observability.router_log_path())
    failures = collections.Counter()
    for row in calls:
        for mode in row.get("failure_modes", []):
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
            "models": sorted({row.get("model") for row in calls if row.get("model")}),
            "prompt_tokens": sum(int(row.get("prompt_tokens", 0)) for row in calls),
            "gen_tokens": sum(int(row.get("gen_tokens", 0)) for row in calls),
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
