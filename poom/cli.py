"""Argument parsing and routing. No model logic here."""

import argparse
import json
import sys

from poom import runner
from poom.errors import PoomError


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


def _add_stats(sub):
    p = sub.add_parser("stats", help="summarize recent source-free call logs")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--log", default=None, help="override POOM_LOG")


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
    return ap


def _error(exc):
    print(json.dumps({"error": exc.code, "reason": exc.reason}, ensure_ascii=False))
    return exc.exit_code


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        if args.cmd == "bench":
            from poom import bench
            sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
            return bench.run(n=args.calls, sizes_kb=sizes, model=args.model,
                             gate=args.gate, out_path=args.out, fewshot=args.fewshot)

        if args.cmd == "commit":
            from poom.workers import commit
            obj, _attempts = commit.run(model=args.model)
            print(json.dumps(obj, ensure_ascii=False) if args.json else obj["message"])
            return 0

        if args.cmd == "extract":
            from poom.workers import extract
            obj, _attempts = extract.run(args.path, args.schema, model=args.model)
            print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
            return 0

        if args.cmd == "classify":
            from poom.workers import classify
            labels = args.labels.split(",")
            obj, _attempts = classify.run(args.path, labels, bias=args.bias,
                                          threshold=args.threshold, model=args.model)
            print(obj["label"])
            return 0

        if args.cmd == "test":
            from poom import regression
            return regression.run(root=args.golden_root, last_path=args.last,
                                  gate=args.gate, model=args.model, only=args.worker,
                                  save=not args.no_save)

        if args.cmd == "stats":
            from poom import observability
            if args.days <= 0:
                raise PoomError("days must be positive")
            return observability.stats(days=args.days, path=args.log)
    except PoomError as exc:
        return _error(exc)

    print("unknown command", file=sys.stderr)
    return 1


# keep the import used so `python -m poom` fails loudly if runner is broken
_ = runner.MODEL
