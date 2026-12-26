"""Phase 2 golden-set execution and previous-run regression detection."""

import json
import os
import tempfile
import time

from poom import runner, validators
from poom.errors import PoomError, SchemaFail
from poom.workers import classify, commit, extract


GOLDEN_ROOT = os.path.join(os.path.dirname(__file__), "golden")
WORKERS = ("commit", "extract", "classify")


def _load_cases(root, worker):
    path = os.path.join(root, worker, "cases.json")
    try:
        with open(path, encoding="utf-8-sig") as fh:
            cases = json.load(fh)
    except (OSError, UnicodeError, ValueError, RecursionError):
        raise SchemaFail("unable to load %s golden cases" % worker)
    if not isinstance(cases, list) or len(cases) != 20:
        raise SchemaFail("%s golden set must contain exactly 20 cases" % worker)
    ids = [case.get("id") for case in cases if isinstance(case, dict)]
    if len(ids) != 20 or not all(isinstance(item, str) for item in ids) or len(set(ids)) != 20:
        raise SchemaFail("%s golden cases require 20 unique string ids" % worker)
    return cases


def _commit_matches(obj, expected):
    message = obj["message"].casefold()
    prefixes = expected.get("prefixes")
    if prefixes is None:
        prefix = expected.get("prefix")
        prefixes = [prefix] if prefix else []
    prefix_ok = not prefixes or any(
        message.startswith(prefix.casefold() + ":")
        or message.startswith(prefix.casefold() + "(") for prefix in prefixes)
    all_ok = all(item.casefold() in message for item in expected.get("contains", []))
    alternatives = expected.get("contains_any", [])
    any_ok = not alternatives or any(item.casefold() in message for item in alternatives)
    return prefix_ok and all_ok and any_ok


def _run_case(worker, case, model):
    if not isinstance(case["input"], str):
        # None would tell commit.run to read the real staged diff.
        raise ValueError("golden input must be a string")
    if worker == "commit":
        expected = case["expected"]
        if not isinstance(expected, dict) or not isinstance(expected.get("prefix", ""), str):
            raise ValueError("invalid commit expectations")
        for key in ("prefixes", "contains", "contains_any"):
            items = expected.get(key, [])
            if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
                raise ValueError("invalid commit expectation: " + key)
        obj, attempts = commit.run(source=case["input"], model=model)
        return _commit_matches(obj, expected), attempts

    with tempfile.TemporaryDirectory(prefix="poom-golden-") as temp_dir:
        source_path = os.path.join(temp_dir, "source.txt")
        with open(source_path, "w", encoding="utf-8") as fh:
            fh.write(case["input"])
        if worker == "extract":
            schema_path = os.path.join(temp_dir, "schema.json")
            with open(schema_path, "w", encoding="utf-8") as fh:
                json.dump(case["schema"], fh, ensure_ascii=False)
            obj, attempts = extract.run(source_path, schema_path, model=model)
            return validators.json_equal(obj, case["expected"]), attempts
        obj, attempts = classify.run(
            source_path, case["labels"], bias=case.get("bias"),
            threshold=case.get("threshold"), model=model)
        return obj["label"] == case["expected"], attempts


def _load_previous(path):
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, UnicodeError, RecursionError):
        return {}


def _save(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix="poom-test-", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def run(root=None, last_path=None, gate=90.0, model=None, only=None, save=True,
        runs_dir=None):
    root = root or GOLDEN_ROOT
    model = model or runner.MODEL
    selected = (only,) if only else WORKERS
    last_path = last_path or os.path.join(os.path.expanduser("~"), ".poom", "test-last.json")
    previous = _load_previous(last_path)
    previous_rates = {}
    if isinstance(previous.get("rates"), dict):
        previous_rates = {
            worker: value for worker, value in previous["rates"].items()
            if type(value) in (int, float) and 0 <= value <= 100
        }
    results = {}
    regressions = []

    for worker in selected:
        cases = _load_cases(root, worker)
        rows = []
        print("running %s golden set (%d cases) ..." % (worker, len(cases)))
        for index, case in enumerate(cases, 1):
            started = time.perf_counter()
            code = "OK"
            attempts = 0
            try:
                passed, attempts = _run_case(worker, case, model)
                if not passed:
                    code = "MISMATCH"
            except PoomError as exc:
                passed, code = False, exc.code
            except (KeyError, TypeError, ValueError):
                passed, code = False, "INVALID_CASE"
            rows.append({"id": case["id"], "passed": passed, "code": code,
                         "attempts": attempts,
                         "latency_ms": round((time.perf_counter() - started) * 1000.0, 3)})
            print("  %02d/%02d  %s  %s" %
                  (index, len(cases), case["id"], "PASS" if passed else "FAIL " + code))

        passed_count = sum(row["passed"] for row in rows)
        rate = 100.0 * passed_count / len(rows)
        previous_rate = previous_rates.get(worker)
        delta = rate - previous_rate if previous_rate is not None else None
        if delta is not None and delta <= -10.0:
            regressions.append(worker)
        results[worker] = {"passed": passed_count, "total": len(rows),
                           "rate": rate, "delta": delta, "cases": rows}

    print("\npoom test summary")
    for worker in selected:
        item = results[worker]
        delta = "baseline" if item["delta"] is None else "%+.1f%%p" % item["delta"]
        print("  %-8s %5.1f%% (%d/%d)  %s" %
              (worker, item["rate"], item["passed"], item["total"], delta))

    rates = dict(previous_rates)
    rates.update({worker: results[worker]["rate"] for worker in selected})
    below_gate = [worker for worker in selected if results[worker]["rate"] < gate]
    passed = not regressions and not below_gate
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    output = {"timestamp": timestamp, "model": model, "gate": gate,
              "passed": passed, "rates": rates, "workers": results,
              "regressions": regressions, "below_gate": below_gate}
    if save:
        runs_dir = runs_dir or os.path.join(os.path.dirname(last_path), "test-runs")
        history_name = (timestamp.replace(":", "").replace("-", "") +
                        "-%d.json" % time.time_ns())
        history_path = os.path.join(runs_dir, history_name)
        _save(history_path, output)
        print("history: %s" % history_path)
        if passed:
            _save(last_path, output)
            print("baseline promoted: %s" % last_path)
        else:
            candidate_path = os.path.join(os.path.dirname(last_path),
                                          "test-candidate.json")
            _save(candidate_path, output)
            print("baseline unchanged; failed candidate: %s" % candidate_path)

    if regressions:
        print("regression: >=10%%p drop in %s" % ", ".join(regressions))
    if below_gate:
        print("gate: below %.0f%% in %s" % (gate, ", ".join(below_gate)))
    return 0 if passed else 1
