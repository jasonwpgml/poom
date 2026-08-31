import datetime as dt
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from poom import observability, regression


class GoldenSetTest(unittest.TestCase):
    def test_each_worker_has_twenty_unique_cases(self):
        for worker in regression.WORKERS:
            cases = regression._load_cases(regression.GOLDEN_ROOT, worker)
            self.assertEqual(20, len(cases))
            self.assertEqual(20, len({case["id"] for case in cases}))

    def test_commit_expectation_checks_type_and_keywords(self):
        expected = {"prefix": "fix", "contains": ["token", "expiry"]}
        self.assertTrue(regression._commit_matches(
            {"message": "fix(auth): verify token expiry"}, expected))
        self.assertFalse(regression._commit_matches(
            {"message": "feat(auth): verify token expiry"}, expected))
        self.assertFalse(regression._commit_matches(
            {"message": "fix(auth): verify token"}, expected))
        flexible = {"prefixes": ["perf", "refactor"],
                    "contains_any": ["index", "lookup"]}
        self.assertTrue(regression._commit_matches(
            {"message": "refactor(cache): optimize lookup"}, flexible))

    @mock.patch("poom.regression._load_previous",
                return_value={"rates": {"commit": 100.0}})
    @mock.patch("poom.regression._run_case")
    @mock.patch("poom.regression._load_cases")
    def test_ten_point_drop_exits_one(self, load_cases, run_case, _previous):
        load_cases.return_value = [{"id": "case-%02d" % i} for i in range(20)]
        run_case.side_effect = [(i < 18, 1) for i in range(20)]
        with redirect_stdout(StringIO()):
            code = regression.run(only="commit", save=False, gate=0)
        self.assertEqual(1, code)


class ObservabilityTest(unittest.TestCase):
    def test_record_contains_metrics_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            with mock.patch.dict(os.environ, {"POOM_DISABLE_LOG": "0"}):
                observability.record("extract", 123, 2, "OK", 45.6, path=path)
            with open(path, encoding="utf-8") as fh:
                row = json.loads(fh.readline())
            self.assertEqual(
                {"timestamp", "worker", "input_size", "attempts", "code", "latency_ms"},
                set(row))
            self.assertEqual(123, row["input_size"])

    def test_recent_filter_and_summary(self):
        now = dt.datetime(2026, 8, 26, tzinfo=dt.timezone.utc)
        rows = [
            {"worker": "commit", "code": "OK", "attempts": 1, "latency_ms": 100},
            {"worker": "commit", "code": "SCHEMA_FAIL", "attempts": 3,
             "latency_ms": 300},
        ]
        summary = observability.summarize(rows)
        self.assertEqual(50.0, summary[0]["success_rate"])
        self.assertEqual(200.0, summary[0]["latency_mean_ms"])
        self.assertEqual({"1": 1, "3": 1}, summary[0]["attempts"])

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"timestamp": "2026-08-25T00:00:00Z",
                                     "worker": "commit"}) + "\n")
                fh.write(json.dumps({"timestamp": "2026-08-01T00:00:00Z",
                                     "worker": "commit"}) + "\n")
                fh.write("not json\n")
            self.assertEqual(1, len(observability.load_recent(7, path=path, now=now)))


if __name__ == "__main__":
    unittest.main()
