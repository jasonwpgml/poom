"""Argument parsing and routing. No model logic here."""

import argparse
import json
import sys

from poom import runner
from poom.errors import NoInput, PoomError, SchemaFail


def _add_bench(sub):
    p = sub.add_parser("bench", help="Phase 0: measure schema reliability and prefill cost")
    p.add_argument("-n", "--calls", type=int, default=100,
                   help="number of reliability calls (default 100)")
    p.add_argument("--sizes", default="1,5,20,50",
                   help="prefill sizes in KB (default 1,5,20,50)")
    p.add_argument("--model", default=None, help="override POOM_MODEL")
    p.add_argument("--gate", type=float, default=90.0,
                   help="required schema pass rate %% (default 90)")
    p.add_argument("--out", default=None, help="where to write the raw json result")
    p.add_argument("--fewshot", action="store_true",
                   help="measure the few-shot prompt variant")


def _add_commit(sub):
    p = sub.add_parser("commit", help="generate a message for the staged diff")
    p.add_argument("--json", action="store_true", help="print the complete result object")
    p.add_argument("--model", default=None, help="override POOM_MODEL")


def _add_extract(sub):
    p = sub.add_parser("extract", help="extract literal source data into a JSON schema")
    p.add_argument("path", help="UTF-8 source document")
    p.add_argument("--schema", required=True, help="JSON Schema file")
    p.add_argument("--model", default=None, help="override POOM_MODEL")


def _add_classify(sub):
    p = sub.add_parser("classify", help="classify a UTF-8 document into one label")
    p.add_argument("path", help="UTF-8 source document")
    p.add_argument("--labels", required=True, help="comma-separated allowed labels")
    p.add_argument("--bias", choices=("recall",), default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--model", default=None, help="override POOM_MODEL")


def _add_test(sub):
    p = sub.add_parser("test", help="run Phase 2 golden sets and detect regressions")
    p.add_argument("--worker", choices=("commit", "extract", "classify"), default=None)
    p.add_argument("--gate", type=float, default=90.0)
    p.add_argument("--model", default=None, help="override POOM_MODEL")
    p.add_argument("--golden-root", default=None)
    p.add_argument("--last", default=None, help="previous/current result JSON path")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--runs-dir", default=None, help="immutable run history directory")


def _add_stats(sub):
    p = sub.add_parser("stats", help="summarize recent source-free call logs")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--log", default=None, help="override POOM_LOG")
    p.add_argument("--feedback", default=None, help="override POOM_FEEDBACK")


def _add_feedback(sub):
    from poom import observability
    p = sub.add_parser("feedback", help="label a logged result without storing source")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--event", help="event_id from the v2 call log")
    target.add_argument("--last", action="store_true", help="use the latest matching call")
    p.add_argument("--worker", choices=("commit", "extract", "classify"))
    p.add_argument("--outcome", required=True, choices=observability.FEEDBACK_OUTCOMES)
    p.add_argument("--reason", choices=observability.FEEDBACK_REASONS)
    p.add_argument("--log", default=None)
    p.add_argument("--feedback-log", default=None)


def _add_route(sub):
    p = sub.add_parser("route", help="source-free deterministic delegation decision")
    p.add_argument("task", choices=("commit", "extract", "classify"))
    p.add_argument("path", nargs="?")
    p.add_argument("--schema", default=None)
    p.add_argument("--labels", default=None)
    p.add_argument("--mode", choices=("off", "shadow", "auto"), default=None)
    p.add_argument("--router-log", default=None)


def _add_audit(sub):
    p = sub.add_parser("audit", help="emit a source-free improvement report as JSON")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--log", default=None)
    p.add_argument("--feedback", default=None)
    p.add_argument("--router-log", default=None)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="poom",
        description="Local LLM workers with validators. Source text never hits stdout.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_bench(sub)
    _add_commit(sub)
    _add_extract(sub)
    _add_classify(sub)
    _add_test(sub)
    _add_stats(sub)
    _add_feedback(sub)
    _add_route(sub)
    _add_audit(sub)
    return ap


def _emit_json(obj, **kwargs):
    """Print JSON; fall back to ASCII escapes when stdout cannot encode it.

    A redirected stdout on Windows uses the legacy code page, so a non-ASCII
    result would otherwise die with UnicodeEncodeError after the work is done.
    The escaped form is the same JSON value.
    """
    try:
        print(json.dumps(obj, ensure_ascii=False, **kwargs))
    except UnicodeEncodeError:
        print(json.dumps(obj, ensure_ascii=True, **kwargs))


def _emit_text(text):
    """Print a plain-text result, failing closed if stdout cannot encode it."""
    try:
        print(text)
    except UnicodeEncodeError:
        raise SchemaFail("result is not representable in the stdout encoding; "
                         "set PYTHONIOENCODING=utf-8")


def _error(exc):
    _emit_json({"error": exc.code, "reason": exc.reason})
    return exc.exit_code


def _bench_sizes(text):
    try:
        sizes = tuple(int(item) for item in text.split(",") if item.strip())
    except ValueError:
        raise SchemaFail("sizes must be comma-separated positive integers (KB)")
    return sizes


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        if args.cmd == "bench":
            from poom import bench
            return bench.run(n=args.calls, sizes_kb=_bench_sizes(args.sizes),
                             model=args.model,
                             gate=args.gate, out_path=args.out, fewshot=args.fewshot)

        if args.cmd == "commit":
            from poom.workers import commit
            obj, _attempts = commit.run(model=args.model)
            if args.json:
                _emit_json(obj)
            else:
                _emit_text(obj["message"])
            return 0

        if args.cmd == "extract":
            from poom.workers import extract
            obj, _attempts = extract.run(args.path, args.schema, model=args.model)
            _emit_json(obj, separators=(",", ":"))
            return 0

        if args.cmd == "classify":
            from poom.workers import classify
            labels = args.labels.split(",")
            obj, _attempts = classify.run(args.path, labels, bias=args.bias,
                                          threshold=args.threshold, model=args.model)
            _emit_text(obj["label"])
            return 0

        if args.cmd == "test":
            from poom import regression
            return regression.run(root=args.golden_root, last_path=args.last,
                                  gate=args.gate, model=args.model, only=args.worker,
                                  save=not args.no_save, runs_dir=args.runs_dir)

        if args.cmd == "stats":
            from poom import observability
            if args.days <= 0:
                raise PoomError("days must be positive")
            return observability.stats(days=args.days, path=args.log,
                                       feedback=args.feedback)

        if args.cmd == "feedback":
            from poom import observability
            event_id, worker = args.event, args.worker
            if args.last:
                row = observability.latest_event(worker=worker, path=args.log)
                if row is None:
                    raise NoInput("no matching v2 event found")
                event_id, worker = row["event_id"], row.get("worker")
            else:
                row = (observability.find_event(event_id, path=args.log)
                       if event_id.strip() else None)
                if row is None:
                    raise NoInput("event_id not found in the call log")
                worker = row.get("worker")
            result = observability.add_feedback(
                event_id, args.outcome, args.reason, worker=worker,
                path=args.feedback_log)
            _emit_json(result, separators=(",", ":"))
            return 0

        if args.cmd == "route":
            from poom import router
            return router.print_decision(task=args.task, path=args.path,
                                         schema=args.schema, labels=args.labels,
                                         mode=args.mode, log_path=args.router_log)

        if args.cmd == "audit":
            from poom import audit
            if args.days <= 0:
                raise SchemaFail("days must be positive")
            return audit.run(args.days, args.log, args.feedback, args.router_log)
    except PoomError as exc:
        return _error(exc)

    print("unknown command", file=sys.stderr)
    return 1


# keep the import used so `python -m poom` fails loudly if runner is broken
_ = runner.MODEL
