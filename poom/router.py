"""Deterministic, conservative routing policy. It never invokes a worker."""

import json
import os
import uuid

from poom import observability
from poom.errors import NoInput, SchemaFail
from poom.workers.classify import normalize_labels
from poom.workers.commit import staged_diff


MIN_DELEGATE_BYTES = 20 * 1024
MAX_DELEGATE_BYTES = 50 * 1024
MODES = ("off", "shadow", "auto")


def _file_size(path):
    if not os.path.isfile(path):
        raise NoInput("input document is not a regular file")
    try:
        return os.path.getsize(path)
    except OSError:
        raise NoInput("unable to stat input document")


def decide(task, path=None, schema=None, labels=None, mode=None, cwd=None,
           log_path=None):
    mode = mode or os.environ.get("POOM_ROUTER_MODE") or "shadow"
    if mode not in MODES:
        raise SchemaFail("router mode must be off, shadow, or auto")

    eligible = False
    if task == "commit":
        source = staged_diff(cwd)
        input_size = len(source.encode("utf-8", errors="replace"))
        if input_size > MAX_DELEGATE_BYTES:
            reason = "requires_chunking_review"
        else:
            eligible, reason = True, "staged_diff_structured_task"
    elif task in ("extract", "classify"):
        if not path:
            raise NoInput("input path is required")
        input_size = _file_size(path)
        if task == "extract":
            contract = bool(schema) and os.path.isfile(schema)
        else:
            # Same rules as `poom classify`, so the router never recommends a
            # label set the worker is certain to reject.
            try:
                normalize_labels((labels or "").split(","))
                contract = True
            except SchemaFail:
                contract = False
        if not contract:
            reason = "missing_explicit_contract"
        elif input_size < MIN_DELEGATE_BYTES:
            reason = "below_validated_size_band"
        elif input_size > MAX_DELEGATE_BYTES:
            reason = "requires_chunking_review"
        else:
            eligible, reason = True, "validated_repetitive_size_band"
    else:
        raise SchemaFail("router supports commit, extract, and classify only")

    recommended = "USE_POOM" if eligible else "DIRECT"
    action = recommended if mode == "auto" else "DIRECT"
    if mode == "off":
        recommended = "DIRECT"
        reason = "router_disabled"
    row = {
        "schema_version": 1,
        "timestamp": observability.now_iso(),
        "event_id": str(uuid.uuid4()),
        "task": task,
        "input_size": input_size,
        "mode": mode,
        "recommended": recommended,
        "action": action,
        "reason": reason,
    }
    try:
        observability._append_jsonl(log_path or observability.router_log_path(), row)
    except (OSError, TypeError, ValueError):
        pass
    return row


def print_decision(**kwargs):
    print(json.dumps(decide(**kwargs), ensure_ascii=False, separators=(",", ":")))
    return 0
