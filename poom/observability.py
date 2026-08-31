"""Source-free JSONL call logging and seven-day aggregate statistics."""

import datetime as dt
import json
import os
import statistics
import threading
import time

from poom.errors import OK, PoomError, SCHEMA_FAIL


_LOCK = threading.Lock()


def invoke(worker, state, operation):
    """Run a worker operation and record exactly one source-free invocation row."""
    started = time.perf_counter()
    code = OK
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
               latency_ms=(time.perf_counter() - started) * 1000.0)


def log_path():
    return os.environ.get(
        "POOM_LOG", os.path.join(os.path.expanduser("~"), ".poom", "log.jsonl"))


def record(worker, input_size, attempts, code, latency_ms, path=None):
    """Append metrics only. Logging failure must never fail the worker."""
    if os.environ.get("POOM_DISABLE_LOG") == "1":
        return
    row = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "worker": worker,
        "input_size": max(0, int(input_size)),
        "attempts": max(0, int(attempts)),
        "code": code,
        "latency_ms": round(max(0.0, float(latency_ms)), 3),
    }
    target = path or log_path()
    try:
        parent = os.path.dirname(os.path.abspath(target))
        os.makedirs(parent, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _LOCK:
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(line)
    except (OSError, TypeError, ValueError):
        pass


def _parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def load_recent(days=7, path=None, now=None):
    target = path or log_path()
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=days)
    rows = []
    try:
        with open(target, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                when = _parse_time(row.get("timestamp")) if isinstance(row, dict) else None
                if when is not None and cutoff <= when <= now:
                    rows.append(row)
    except OSError:
        return []
    return rows


def summarize(rows):
    grouped = {}
    for row in rows:
        worker = row.get("worker")
        if not isinstance(worker, str):
            continue
        grouped.setdefault(worker, []).append(row)
    out = []
    for worker in sorted(grouped):
        items = grouped[worker]
        latencies = [float(item.get("latency_ms", 0)) for item in items]
        attempts = {}
        for item in items:
            key = str(item.get("attempts", 0))
            attempts[key] = attempts.get(key, 0) + 1
        out.append({
            "worker": worker,
            "calls": len(items),
            "success_rate": 100.0 * sum(item.get("code") == OK for item in items) / len(items),
            "latency_mean_ms": statistics.mean(latencies) if latencies else 0.0,
            "attempts": attempts,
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


def stats(days=7, path=None):
    summary = summarize(load_recent(days=days, path=path))
    print("poom stats - last %d days" % days)
    print(_table(["worker", "calls", "success", "avg latency", "retries (attempts:count)"],
                 [[item["worker"], item["calls"], "%.1f%%" % item["success_rate"],
                   "%.0f ms" % item["latency_mean_ms"],
                   ", ".join("%s:%s" % pair for pair in sorted(item["attempts"].items()))]
                  for item in summary]))
    return 0
