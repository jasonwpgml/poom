import datetime as dt
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from poom import audit, observability, regression, router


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

    @mock.patch("poom.regression._load_previous",
                return_value={"rates": {"commit": 100.0}})
    @mock.patch("poom.regression._save")
    @mock.patch("poom.regression._run_case")
    @mock.patch("poom.regression._load_cases")
    def test_failed_run_never_overwrites_baseline(self, load_cases, run_case,
                                                  save, _previous):
        load_cases.return_value = [{"id": "case-%02d" % i} for i in range(20)]
        run_case.side_effect = [(i < 18, 1) for i in range(20)]
        with redirect_stdout(StringIO()), tempfile.TemporaryDirectory() as directory:
            baseline = os.path.join(directory, "test-last.json")
            code = regression.run(only="commit", gate=0, last_path=baseline)
        self.assertEqual(1, code)
        saved_paths = [call.args[0] for call in save.call_args_list]
        self.assertNotIn(baseline, saved_paths)
        self.assertTrue(any(path.endswith("test-candidate.json") for path in saved_paths))

    @mock.patch("poom.regression._load_previous", return_value={"rates": {}})
    @mock.patch("poom.regression._save")
    @mock.patch("poom.regression._run_case", return_value=(True, 1))
    @mock.patch("poom.regression._load_cases")
    def test_passing_run_promotes_baseline(self, load_cases, _run_case, save, _previous):
        load_cases.return_value = [{"id": "case-%02d" % i} for i in range(20)]
        with redirect_stdout(StringIO()), tempfile.TemporaryDirectory() as directory:
            baseline = os.path.join(directory, "test-last.json")
            code = regression.run(only="commit", gate=90, last_path=baseline)
        self.assertEqual(0, code)
        self.assertIn(baseline, [call.args[0] for call in save.call_args_list])


class ObservabilityTest(unittest.TestCase):
    def test_record_contains_metrics_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "log.jsonl")
            with mock.patch.dict(os.environ, {"POOM_DISABLE_LOG": "0"}):
                observability.record("extract", 123, 2, "OK", 45.6, path=path)
            with open(path, encoding="utf-8") as fh:
                row = json.loads(fh.readline())
            self.assertTrue({"schema_version", "timestamp", "event_id", "poom_version",
                             "worker", "input_size", "attempts", "code",
                             "latency_ms"}.issubset(row))
            self.assertTrue({"source", "prompt", "output", "raw"}.isdisjoint(row))
            self.assertEqual(123, row["input_size"])

    def test_feedback_uses_controlled_metadata_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "feedback.jsonl")
            row = observability.add_feedback("event-1", "reject", "wrong_label",
                                             worker="classify", path=path)
            self.assertEqual("reject", row["outcome"])
            self.assertTrue({"source", "output", "comment"}.isdisjoint(row))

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


class RouterAuditTest(unittest.TestCase):
    def test_shadow_recommends_but_does_not_act(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "source.txt")
            schema = os.path.join(directory, "schema.json")
            with open(source, "wb") as fh:
                fh.write(b"x" * (25 * 1024))
            with open(schema, "w", encoding="utf-8") as fh:
                json.dump({"type": "object"}, fh)
            row = router.decide("extract", source, schema=schema,
                                mode="shadow", log_path=os.path.join(directory, "route.jsonl"))
        self.assertEqual("USE_POOM", row["recommended"])
        self.assertEqual("DIRECT", row["action"])

    def test_router_fails_closed_outside_validated_band(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "source.txt")
            with open(source, "wb") as fh:
                fh.write(b"x" * 1024)
            row = router.decide("classify", source, labels="a,b", mode="auto",
                                log_path=os.path.join(directory, "route.jsonl"))
        self.assertEqual("DIRECT", row["action"])

    def test_audit_contains_aggregates_not_source(self):
        with tempfile.TemporaryDirectory() as directory:
            report = audit.build(log=os.path.join(directory, "missing-log"),
                                 feedback=os.path.join(directory, "missing-feedback"),
                                 router_log=os.path.join(directory, "missing-router"))
        text = json.dumps(report)
        self.assertNotIn('"source"', text)
        self.assertEqual(0, report["calls"]["total"])


if __name__ == "__main__":
    unittest.main()
