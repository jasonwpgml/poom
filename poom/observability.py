"""Source-free JSONL telemetry, explicit feedback, and aggregate statistics."""

import datetime as dt
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
import uuid

from poom import __version__
from poom.errors import OK, PoomError, SCHEMA_FAIL


_LOCK = threading.Lock()
_STATE_FIELDS = (
    "model", "model_digest", "ollama_version", "prompt_hash", "schema_hash",
    "labels_hash", "prompt_tokens", "gen_tokens", "num_ctx", "confidence",
    "failure_modes",
)
FEEDBACK_OUTCOMES = ("accept", "edit", "reject", "correct", "incorrect", "fallback")
FEEDBACK_REASONS = (
    "wrong_label", "missing_field", "wrong_field", "bad_summary",
    "low_confidence", "other",
)


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def fingerprint(value):
    """Stable SHA-256 for configuration only; never pass source text here."""
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def invoke(worker, state, operation):
    """Run a worker operation and record exactly one source-free invocation row."""
    started = time.perf_counter()
    code = OK
    state.setdefault("event_id", str(uuid.uuid4()))
    try:
        return operation()
    except PoomError as exc:
        code = exc.code
        raise
    except Exception:
        code = SCHEMA_FAIL
        raise
    finally:
        record(worker=worker, input_size=state.get("input_size", 0),
               attempts=state.get("attempts", 0), code=code,
               latency_ms=(time.perf_counter() - started) * 1000.0,
               state=state)


def print_json(obj, **kwargs):
    """Print JSON to stdout, escaping non-ASCII only when stdout cannot encode it.

    A piped stdout on Windows uses the ANSI code page, where ensure_ascii=False
    output of a validated result would otherwise die with UnicodeEncodeError.
    """
    text = json.dumps(obj, ensure_ascii=False, **kwargs)
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding:
        try:
            text.encode(encoding)
        except (UnicodeError, LookupError):
            text = json.dumps(obj, ensure_ascii=True, **kwargs)
    print(text)


def _env(name, default):
    """An environment variable that is set but empty counts as unset."""
    return os.environ.get(name) or default


def data_dir():
    return _env("POOM_DATA_DIR", os.path.join(os.path.expanduser("~"), ".poom"))


def log_path():
    return _env("POOM_LOG", os.path.join(data_dir(), "log.jsonl"))


def feedback_path():
    return _env("POOM_FEEDBACK", os.path.join(data_dir(), "feedback.jsonl"))


def router_log_path():
    return _env("POOM_ROUTER_LOG", os.path.join(data_dir(), "router.jsonl"))


def _ends_mid_line(target):
    """True when a non-empty file does not end with a line terminator."""
    try:
        with open(target, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) not in (b"\n", b"\r")
    except OSError:
        return False


def _append_jsonl(target, row):
    parent = os.path.dirname(os.path.abspath(target))
    os.makedirs(parent, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _LOCK:
        # A file whose last line lost its newline (hand edit, interrupted write)
        # would otherwise fuse with this row and make both unreadable.
        if _ends_mid_line(target):
            line = "\n" + line
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line)


def record(worker, input_size, attempts, code, latency_ms, path=None, state=None):
    """Append allow-listed metrics only. Logging failure never fails the worker."""
    if os.environ.get("POOM_DISABLE_LOG") == "1":
        return
    state = state or {}
    row = {
        "schema_version": 2,
        "timestamp": now_iso(),
        "event_id": state.get("event_id", str(uuid.uuid4())),
        "poom_version": __version__,
        "worker": worker,
        "input_size": max(0, int(input_size)),
        "attempts": max(0, int(attempts)),
        "code": code,
        "latency_ms": round(max(0.0, float(latency_ms)), 3),
    }
    for key in _STATE_FIELDS:
        value = state.get(key)
        if value is not None:
            row[key] = value
    try:
        _append_jsonl(path or log_path(), row)
    except (OSError, TypeError, ValueError):
        pass


def _parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        when = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        # Poom only writes UTC; a zone-less stamp cannot be compared otherwise.
        when = when.replace(tzinfo=dt.timezone.utc)
    return when


def load_jsonl(path):
    """Read a JSONL file, skipping any line that is not a JSON object.

    Lines are decoded one by one so a BOM, a stray non-UTF-8 byte, or one
    corrupt line never hides the rest of the file.
    """
    rows = []
    try:
        with open(path, "rb") as fh:
            for index, raw in enumerate(fh):
                if index == 0 and raw.startswith(b"\xef\xbb\xbf"):
                    raw = raw[3:]
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    return rows


def load_recent(days=7, path=None, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        cutoff = now - dt.timedelta(days=days)
    except OverflowError:
        cutoff = None  # window reaches past year 1: no lower bound
    rows = []
    for row in load_jsonl(path or log_path()):
        when = _parse_time(row.get("timestamp"))
        if when is None:
            continue
        try:
            recent = (cutoff is None or cutoff <= when) and when <= now
        except OverflowError:
            continue
        if recent:
            rows.append(row)
    return rows


def latest_event(worker=None, path=None):
    for row in reversed(load_jsonl(path or log_path())):
        if isinstance(row.get("event_id"), str) and (worker is None or row.get("worker") == worker):
            return row
    return None


def find_event(event_id, path=None):
    for row in reversed(load_jsonl(path or log_path())):
        if row.get("event_id") == event_id:
            return row
    return None


def add_feedback(event_id, outcome, reason=None, worker=None, path=None):
    if outcome not in FEEDBACK_OUTCOMES:
        raise ValueError("unsupported feedback outcome")
    if reason is not None and reason not in FEEDBACK_REASONS:
        raise ValueError("unsupported feedback reason")
    row = {"timestamp": now_iso(), "event_id": event_id, "outcome": outcome}
    if worker:
        row["worker"] = worker
    if reason:
        row["reason"] = reason
    _append_jsonl(path or feedback_path(), row)
    return row


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def summarize(rows, feedback_rows=None):
    grouped = {}
    # Log files can be hand-edited: rows with the wrong value types are counted
    # where possible and never crash the report.
    feedback_by_event = {row["event_id"]: row for row in (feedback_rows or [])
                         if isinstance(row.get("event_id"), str)}
    for row in rows:
        worker = row.get("worker")
        if isinstance(worker, str):
            grouped.setdefault(worker, []).append(row)
    out = []
    for worker in sorted(grouped):
        items = grouped[worker]
        latencies = [float(item.get("latency_ms", 0)) for item in items
                     if _finite_number(item.get("latency_ms", 0))]
        attempts = {}
        outcomes = {}
        for item in items:
            key = str(item.get("attempts", 0))
            attempts[key] = attempts.get(key, 0) + 1
            event_id = item.get("event_id")
            feedback = feedback_by_event.get(event_id) if isinstance(event_id, str) else None
            if feedback:
                outcome = feedback.get("outcome", "unknown")
                if not isinstance(outcome, str):
                    outcome = "unknown"
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
        out.append({
            "worker": worker,
            "calls": len(items),
            "success_rate": 100.0 * sum(item.get("code") == OK for item in items) / len(items),
            "latency_mean_ms": statistics.mean(latencies) if latencies else 0.0,
            "attempts": attempts,
            "feedback": outcomes,
        })
    return out


def _table(headers, rows):
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    lines = ["| " + " | ".join(header.ljust(widths[i]) for i, header in enumerate(headers)) + " |",
             "|" + "|".join("-" * (width + 2) for width in widths) + "|"]
    lines.extend("| " + " | ".join(str(cell).ljust(widths[i])
                                     for i, cell in enumerate(row)) + " |"
                 for row in rows)
    return "\n".join(lines)


def stats(days=7, path=None, feedback=None):
    summary = summarize(load_recent(days=days, path=path),
                        load_jsonl(feedback or feedback_path()))
    print("poom stats - last %d days" % days)
    print(_table(["worker", "calls", "success", "avg latency", "attempts", "feedback"],
                 [[item["worker"], item["calls"], "%.1f%%" % item["success_rate"],
                   "%.0f ms" % item["latency_mean_ms"],
                   ", ".join("%s:%s" % pair for pair in sorted(item["attempts"].items())),
                   ", ".join("%s:%s" % pair for pair in sorted(item["feedback"].items())) or "-"]
                  for item in summary]))
    return 0
