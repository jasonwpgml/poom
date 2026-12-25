"""Regression tests for encoding, malformed-input, and boundary-condition bugs.

Everything here uses synthetic data in temporary directories and never reaches
Ollama: network entry points are mocked.
"""

import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from poom import audit, bench, cli, observability, regression, router, runner, validators
from poom.errors import NoInput, SchemaFail
from poom.workers import classify, commit, extract


os.environ["POOM_DISABLE_LOG"] = "1"

BOM = b"\xef\xbb\xbf"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _strict_json(text):
    """Parse like a non-Python consumer would: NaN/Infinity are errors."""
    def reject(name):
        raise ValueError("non-standard JSON constant %s" % name)
    return json.loads(text, parse_constant=reject)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="poom-test-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def write(self, name, data):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
        return path


class SchemaValueTest(unittest.TestCase):
    def test_non_finite_numbers_are_not_json_numbers(self):
        bounded = {"type": "number", "minimum": 0, "maximum": 1}
        self.assertTrue(validators.schema_errors(float("nan"), bounded))
        self.assertTrue(validators.schema_errors(float("inf"), {"type": "number"}))
        self.assertTrue(validators.schema_errors(float("-inf"), {"type": ["number", "null"]}))
        self.assertEqual([], validators.schema_errors(0.5, bounded))
        self.assertEqual([], validators.schema_errors(1, bounded))

    def test_enum_and_const_do_not_confuse_booleans_with_numbers(self):
        self.assertTrue(validators.schema_errors(True, {"enum": [0, 1]}))
        self.assertTrue(validators.schema_errors(False, {"const": 0}))
        self.assertTrue(validators.schema_errors(1, {"enum": [True, False]}))
        self.assertTrue(validators.schema_errors([True], {"enum": [[1]]}))
        self.assertEqual([], validators.schema_errors(True, {"enum": [True, 0]}))
        self.assertEqual([], validators.schema_errors(1, {"enum": [1.0]}))
        self.assertEqual([], validators.schema_errors({"a": [1]}, {"const": {"a": [1]}}))

    def test_unique_items_treats_true_and_one_as_distinct(self):
        schema = {"type": "array", "uniqueItems": True}
        self.assertEqual([], validators.schema_errors([1, True, 0, False], schema))
        self.assertTrue(validators.schema_errors([1, 1.0], schema))
        self.assertTrue(validators.schema_errors([{"a": 1}, {"a": 1}], schema))


class SchemaDefinitionTest(unittest.TestCase):
    def test_mistyped_keywords_are_reported_not_raised(self):
        broken = [
            {"type": [{"a": 1}]},                       # unhashable type entry
            {"type": {"a": 1}},
            {"type": 5},
            {"type": "string", "enum": "draft"},        # str enum = substring match
            {"enum": 5},
            {"type": "string", "minLength": "3"},
            {"type": "string", "maxLength": 2.5},
            {"type": "array", "minItems": -1},
            {"type": "array", "maxItems": True},
            {"type": "object", "minProperties": None},
            {"type": "number", "minimum": "0"},
            {"type": "number", "maximum": float("nan")},
            {"type": "number", "minimum": 0, "exclusiveMinimum": True},  # draft-04
            {"type": "array", "uniqueItems": "true"},
            {"type": "object", "properties": {"n": {"type": "integer", "maximum": [9]}}},
        ]
        for schema in broken:
            with self.subTest(schema=schema):
                self.assertTrue(validators.schema_definition_errors(schema))

    def test_well_typed_keywords_are_still_accepted(self):
        schema = {
            "type": "object",
            "minProperties": 1, "maxProperties": 4,
            "properties": {
                "name": {"type": ["string", "null"], "minLength": 0, "maxLength": 40,
                         "enum": ["a", None]},
                "score": {"type": "number", "minimum": 0, "maximum": 1.5,
                          "exclusiveMinimum": -1, "exclusiveMaximum": 2},
                "tags": {"type": "array", "minItems": 0, "maxItems": 3,
                         "uniqueItems": False, "items": {"type": "string"}},
            },
        }
        self.assertEqual([], validators.schema_definition_errors(schema))

    def test_bundled_golden_extract_schemas_remain_valid(self):
        for case in regression._load_cases(regression.GOLDEN_ROOT, "extract"):
            with self.subTest(case=case["id"]):
                self.assertEqual([], validators.schema_definition_errors(case["schema"]))


class ExtractFilesTest(TempDirTest):
    def test_schema_with_utf8_bom_loads(self):
        path = self.write("schema.json", BOM + b'{"type":"object"}')
        self.assertEqual({"type": "object"}, extract.read_schema(path))

    def test_schema_with_crlf_and_non_ascii_loads(self):
        body = '{\r\n  "type": "object",\r\n  "title": "주소"\r\n}\r\n'
        path = self.write("schema.json", BOM + body.encode("utf-8"))
        self.assertEqual("주소", extract.read_schema(path)["title"])

    def test_malformed_schema_files_fail_closed(self):
        broken = {
            "nan.json": b'{"type":"number","minimum":NaN}',
            "infinity.json": b'{"type":"number","enum":[Infinity]}',
            "overflow.json": b'{"type":"number","enum":[1e999]}',
            "surrogate.json": b'{"type":"object","title":"\\ud800"}',
            "deep.json": b"[" * 200000,
            "truncated.json": b'{"type":"object"',
            "latin1.json": b'{"type":"object","title":"caf\xe9"}',
            "utf16.json": '{"type":"object"}'.encode("utf-16"),
            "array.json": b"[]",
            "empty.json": b"",
            "mistyped.json": b'{"type":"string","minLength":"3"}',
            "unhashable.json": b'{"type":[{"a":1}]}',
        }
        for name, data in broken.items():
            with self.subTest(name=name):
                with self.assertRaises(SchemaFail):
                    extract.read_schema(self.write(name, data))

    def test_source_bom_is_not_document_text(self):
        self.assertEqual("Office: Seoul",
                         extract.read_source(self.write("a.txt", BOM + b"Office: Seoul")))

    def test_bom_only_source_is_empty(self):
        with self.assertRaises(NoInput):
            extract.read_source(self.write("bom.txt", BOM))
        with self.assertRaises(NoInput):
            extract.read_source(self.write("zero.txt", b""))

    def test_invalid_utf8_source_is_no_input(self):
        with self.assertRaises(NoInput):
            extract.read_source(self.write("bad.txt", b"Office: \xff\xfe Seoul"))
        with self.assertRaises(NoInput):
            extract.read_source(os.path.join(self.dir, "missing.txt"))
        with self.assertRaises(NoInput):
            extract.read_source(self.dir)

    def test_merge_keeps_true_and_one_distinct(self):
        self.assertEqual([1, True], extract._merge_values([[1], [True]], {"type": "array"}))
        self.assertEqual([0, False, "a"],
                         extract._merge_values([[0, False], ["a", 0]], {"type": "array"}))
        with self.assertRaises(ValueError):
            extract._merge_values([1, True], {})
        self.assertEqual(1, extract._merge_values([1, 1.0], {}))


class LabelsTest(unittest.TestCase):
    def test_non_string_labels_are_schema_fail(self):
        for labels in ([1, 2], ["a", None], "ab", [["a"], ["b"]]):
            with self.subTest(labels=labels):
                with self.assertRaises(SchemaFail):
                    classify.normalize_labels(labels)

    def test_labels_with_lone_surrogates_are_schema_fail(self):
        with self.assertRaises(SchemaFail):
            classify.normalize_labels(["include", "ex\udcffclude"])

    def test_valid_labels_are_unchanged(self):
        self.assertEqual(["포함", "Exclude"],
                         classify.normalize_labels([" 포함 ", "", "Exclude"]))


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class StagedDiffTest(TempDirTest):
    def git(self, *args):
        subprocess.run(["git"] + list(args), cwd=self.dir, check=True,
                       capture_output=True)

    def test_forced_color_config_does_not_reach_the_prompt(self):
        self.git("init", "-q", ".")
        self.git("config", "color.ui", "always")
        self.git("config", "core.autocrlf", "false")
        self.write("note.txt", "안녕 hello\n".encode("utf-8"))
        self.git("add", "note.txt")
        diff = commit.staged_diff(self.dir)
        self.assertNotIn("\x1b", diff)
        self.assertTrue(diff.startswith("diff --git "))
        self.assertIn("+안녕 hello", diff)

    def test_no_staged_changes_is_no_input(self):
        self.git("init", "-q", ".")
        with self.assertRaises(NoInput):
            commit.staged_diff(self.dir)


class RunnerTest(TempDirTest):
    def test_prompt_fingerprint_ignores_checkout_line_endings(self):
        seen = {}
        for style, data in (("lf", b"line one\nline two\n"),
                            ("crlf", b"line one\r\nline two\r\n")):
            self.write("p.txt", data)
            with mock.patch.object(runner, "PROMPTS_DIR", self.dir):
                seen[style] = (runner.prompt_fingerprint("p.txt"), runner.load_prompt("p.txt"))
        self.assertEqual(seen["lf"][1], seen["crlf"][1])   # same prompt is sent
        self.assertEqual(seen["lf"][0], seen["crlf"][0])   # so the hash must match
        self.write("p.txt", b"line one\nline 2\n")
        with mock.patch.object(runner, "PROMPTS_DIR", self.dir):
            self.assertNotEqual(seen["lf"][0], runner.prompt_fingerprint("p.txt"))

    def test_token_estimate_counts_bytes_not_characters(self):
        self.assertEqual(1000, runner.est_tokens("x" * 3200))          # ASCII unchanged
        hangul = "가" * 10000                                      # 30 KB of UTF-8
        self.assertGreaterEqual(runner.est_tokens(hangul), 9000)
        self.assertGreater(runner.auto_num_ctx(hangul), runner.MIN_CTX)
        self.assertEqual(1, runner.est_tokens(""))

    def test_oversized_non_ascii_prompt_fails_closed(self):
        with mock.patch.object(runner, "MAX_CTX", 8192):
            with self.assertRaises(SchemaFail):
                runner.auto_num_ctx("가" * 10000)

    def _post(self, payload):
        patcher = mock.patch("poom.runner.requests.post")
        post = patcher.start()
        self.addCleanup(patcher.stop)
        post.return_value.json.return_value = payload
        return post

    def test_call_tolerates_non_numeric_metrics(self):
        self._post({"response": '{"ok": true}', "prompt_eval_duration": None,
                    "eval_duration": "fast", "prompt_eval_count": None,
                    "eval_count": float("nan")})
        result = runner.call("prompt", {})
        self.assertTrue(result.parse_ok)
        self.assertEqual({"ok": True}, result.obj)
        self.assertEqual((0, 0, 0, 0), (result.prefill_ms, result.gen_ms,
                                        result.prompt_tokens, result.gen_tokens))
        state = {}
        runner._observe_result(state, result)
        self.assertEqual(0, state["prompt_tokens"])

    def test_call_keeps_valid_metrics(self):
        self._post({"response": "{}", "prompt_eval_duration": 2000000,
                    "eval_duration": 3500000, "prompt_eval_count": 12, "eval_count": 7})
        result = runner.call("prompt", {})
        self.assertEqual((2.0, 3.5, 12, 7), (result.prefill_ms, result.gen_ms,
                                             result.prompt_tokens, result.gen_tokens))

    def test_non_standard_json_numbers_are_a_parse_failure(self):
        for raw in ('{"value": NaN}', '{"value": Infinity}', '{"value": -Infinity}',
                    '{"value": 1e999}', "[" * 200000, "", None, 5):
            with self.subTest(raw=str(raw)[:20]):
                self._post({"response": raw})
                result = runner.call("prompt", {})
                self.assertFalse(result.parse_ok)
                self.assertIsNone(result.obj)

    def test_environment_edge_cases(self):
        code = ("import poom.runner as r, poom.observability as o, json;"
                "print(json.dumps([r.HOST, r.MODEL, r.KEEP_ALIVE, r.TIMEOUT, r.MAX_CTX,"
                " o.log_path(), o.feedback_path(), o.router_log_path()]))")
        env = dict(os.environ)
        env.update({"POOM_HOST": "http://example.invalid:11434/", "POOM_MODEL": "",
                    "POOM_KEEP_ALIVE": "", "POOM_TIMEOUT": "", "POOM_MAX_CTX": "",
                    "POOM_LOG": "", "POOM_FEEDBACK": "", "POOM_ROUTER_LOG": "",
                    "POOM_DATA_DIR": self.dir, "PYTHONIOENCODING": "utf-8"})
        proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(0, proc.returncode, proc.stderr)
        host, model, keep_alive, timeout, max_ctx, log, feedback, route = json.loads(proc.stdout)
        self.assertEqual("http://example.invalid:11434", host)   # no "//api/generate"
        self.assertEqual(("qwen2.5-coder:14b", "10m", 600.0, 32768),
                         (model, keep_alive, timeout, max_ctx))
        self.assertEqual(os.path.join(self.dir, "log.jsonl"), log)
        self.assertEqual(os.path.join(self.dir, "feedback.jsonl"), feedback)
        self.assertEqual(os.path.join(self.dir, "router.jsonl"), route)


class JsonlTest(TempDirTest):
    def test_bom_does_not_hide_the_first_row(self):
        path = self.write("log.jsonl", BOM + b'{"n":1}\r\n{"n":2}\r\n')
        self.assertEqual([1, 2], [row["n"] for row in observability.load_jsonl(path)])

    def test_undecodable_and_corrupt_lines_are_skipped(self):
        path = self.write("log.jsonl", b"".join([
            b'{"n":1}\n',
            b'{"n":"\xff\xfe"}\n',                  # not UTF-8
            b'{"n":2}\n',
            b"[" * 200000 + b"\n",                  # nests past the parser limit
            b"\n",
            b'{"n":3\n',                            # truncated
            b'[1,2]\n',                             # valid JSON, not a row
            '{"n":"한글"}\n'.encode("utf-8"),
            b'{"n":4}',                             # no final newline
        ]))
        self.assertEqual([1, 2, "한글", 4],
                         [row["n"] for row in observability.load_jsonl(path)])

    def test_utf16_log_reads_as_empty_instead_of_raising(self):
        path = self.write("log.jsonl", '{"n":1}\n{"n":2}\n'.encode("utf-16"))
        self.assertEqual([], observability.load_jsonl(path))
        self.assertEqual([], observability.load_jsonl(os.path.join(self.dir, "missing")))

    def test_append_after_missing_final_newline_keeps_both_rows(self):
        path = self.write("feedback.jsonl", b'{"event_id":"first","outcome":"accept"}')
        observability.add_feedback("second", "reject", path=path)
        observability.add_feedback("third", "accept", path=path)
        self.assertEqual(["first", "second", "third"],
                         [row["event_id"] for row in observability.load_jsonl(path)])

    def test_append_does_not_insert_blank_lines(self):
        path = os.path.join(self.dir, "nested", "feedback.jsonl")
        for event in ("a", "b", "c"):
            observability.add_feedback(event, "accept", path=path)
        with open(path, "rb") as fh:
            lines = fh.read().splitlines()
        self.assertEqual(3, len(lines))
        self.assertTrue(all(lines))

    def test_zone_less_timestamp_is_read_as_utc(self):
        now = dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc)
        path = self.write("log.jsonl", b"".join([
            b'{"timestamp":"2026-12-25T00:00:00","worker":"naive"}\n',
            b'{"timestamp":"2026-12-25T00:00:00Z","worker":"utc"}\n',
            b'{"timestamp":"2026-12-25T09:00:00+09:00","worker":"kst"}\n',
            b'{"timestamp":"2026-11-01T00:00:00","worker":"old"}\n',
            b'{"timestamp":"2027-01-01T00:00:00","worker":"future"}\n',
            b'{"timestamp":"yesterday","worker":"junk"}\n',
            b'{"timestamp":1766620800,"worker":"number"}\n',
            b'{"worker":"missing"}\n',
        ]))
        rows = observability.load_recent(7, path=path, now=now)
        self.assertEqual(["naive", "utc", "kst"], [row["worker"] for row in rows])

    def test_window_longer_than_the_calendar_does_not_overflow(self):
        now = dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc)
        path = self.write("log.jsonl", b"".join([
            b'{"timestamp":"2026-12-25T00:00:00Z","worker":"recent"}\n',
            b'{"timestamp":"0001-01-01T00:00:00Z","worker":"ancient"}\n',
            b'{"timestamp":"2027-01-01T00:00:00Z","worker":"future"}\n',
        ]))
        for days in (800000, 999999999, 10 ** 12):
            with self.subTest(days=days):
                rows = observability.load_recent(days, path=path, now=now)
                self.assertEqual(["recent", "ancient"], [row["worker"] for row in rows])


class SummaryTest(TempDirTest):
    def test_summarize_survives_wrongly_typed_rows(self):
        rows = [
            {"worker": "commit", "code": "OK", "attempts": 1, "latency_ms": 100,
             "event_id": "e1"},
            {"worker": "commit", "code": "OK", "attempts": None, "latency_ms": None,
             "event_id": ["not", "a", "string"]},
            {"worker": "commit", "code": "SCHEMA_FAIL", "latency_ms": "slow",
             "event_id": "e2"},
            {"worker": "commit", "code": "OK", "latency_ms": float("nan")},
            {"worker": ["unhashable"], "latency_ms": 1},
            {"worker": None},
        ]
        feedback = [
            {"event_id": "e1", "outcome": "accept"},
            {"event_id": "e2", "outcome": ["reject"]},
            {"event_id": ["x"], "outcome": "accept"},
            {"event_id": {"a": 1}},
            {"outcome": "accept"},
        ]
        summary = observability.summarize(rows, feedback)
        self.assertEqual(1, len(summary))
        item = summary[0]
        self.assertEqual(4, item["calls"])
        self.assertEqual(75.0, item["success_rate"])
        self.assertEqual(100.0, item["latency_mean_ms"])
        self.assertEqual({"accept": 1, "unknown": 1}, item["feedback"])

    def test_summarize_without_usable_latency_reports_zero(self):
        summary = observability.summarize([{"worker": "extract", "latency_ms": None}])
        self.assertEqual(0.0, summary[0]["latency_mean_ms"])

    def test_stats_command_survives_a_damaged_log(self):
        stamp = observability.now_iso()
        log = self.write("log.jsonl", BOM + b"".join(
            json.dumps(row).encode("utf-8") + b"\n" for row in [
                {"timestamp": stamp, "worker": "commit", "code": "OK", "attempts": 1,
                 "latency_ms": 10, "event_id": "e1"},
                {"timestamp": stamp, "worker": "commit", "latency_ms": None,
                 "event_id": ["x"]},
            ]) + b"\xff\xfe broken\n")
        feedback = self.write("feedback.jsonl",
                              b'{"event_id":"e1","outcome":["x"]}\n{"event_id":[1]}\n')
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["stats", "--days", "999999999", "--log", log,
                             "--feedback", feedback])
        self.assertEqual(0, code)
        self.assertIn("commit", out.getvalue())

    def test_audit_survives_wrongly_typed_rows(self):
        stamp = observability.now_iso()
        log = self.write("log.jsonl", b"".join(
            json.dumps(row).encode("utf-8") + b"\n" for row in [
                {"timestamp": stamp, "worker": "commit", "code": "OK", "attempts": 1,
                 "failure_modes": ["parse_fail"], "prompt_tokens": 10, "gen_tokens": 5,
                 "model": "m1", "prompt_hash": "abc"},
                {"timestamp": stamp, "worker": "commit", "code": "OK", "attempts": 10},
                {"timestamp": stamp, "worker": "commit", "code": "OK", "attempts": 2},
                {"timestamp": stamp, "worker": "extract"},               # no attempts
                {"timestamp": stamp, "worker": ["x"], "code": {"a": 1}, "attempts": [1],
                 "failure_modes": None, "prompt_tokens": None, "gen_tokens": "many",
                 "model": ["m"], "prompt_hash": 5},
                {"timestamp": stamp, "worker": "classify", "failure_modes": "parse_fail",
                 "prompt_tokens": True, "gen_tokens": float("inf"), "model": 7},
                {"timestamp": stamp, "failure_modes": [["nested"], "merge_fail", 3]},
            ]))
        feedback = self.write("feedback.jsonl", b"".join(
            json.dumps(row).encode("utf-8") + b"\n" for row in [
                {"timestamp": stamp, "event_id": "e", "outcome": "accept"},
                {"timestamp": stamp, "event_id": "e", "outcome": ["x"], "reason": {"a": 1}},
            ]))
        report = audit.build(days=30, log=log, feedback=feedback,
                             router_log=os.path.join(self.dir, "missing"))
        calls = report["calls"]
        self.assertEqual(7, calls["total"])
        self.assertEqual([1, 2, 10, "unknown"], list(calls["attempts"]))
        self.assertEqual({1: 1, 2: 1, 10: 1, "unknown": 4}, calls["attempts"])
        self.assertEqual({"parse_fail": 1, "merge_fail": 1}, calls["failure_modes"])
        self.assertEqual((10, 5), (calls["prompt_tokens"], calls["gen_tokens"]))
        self.assertEqual(["m1"], calls["models"])
        self.assertEqual({"accept": 1, "unknown": 1}, report["feedback"]["by_outcome"])
        _strict_json(json.dumps(report))


class GoldenFilesTest(TempDirTest):
    def cases(self, **first):
        cases = [{"id": "case-%02d" % index} for index in range(20)]
        cases[0].update(first)
        return cases

    def load(self, data):
        self.write(os.path.join("golden", "commit", "cases.json"), data)
        return regression._load_cases(os.path.join(self.dir, "golden"), "commit")

    def test_cases_file_with_bom_and_crlf_loads(self):
        body = json.dumps(self.cases(), indent=2).replace("\n", "\r\n").encode("utf-8")
        self.assertEqual(20, len(self.load(BOM + body)))

    def test_malformed_case_files_are_schema_fail(self):
        broken = {
            "unhashable id": json.dumps(self.cases(id=["x"])).encode(),
            "object id": json.dumps(self.cases(id={"a": 1})).encode(),
            "duplicate id": json.dumps(self.cases(id="case-01")).encode(),
            "numeric id": json.dumps(self.cases(id=3)).encode(),
            "non-object case": json.dumps(self.cases()[:19] + ["x"]).encode(),
            "nineteen": json.dumps(self.cases()[:19]).encode(),
            "invalid utf-8": b'[{"id":"\xff"}]',
            "deep": b"[" * 200000,
            "truncated": b'[{"id":"a"}',
        }
        for name, data in broken.items():
            with self.subTest(name=name):
                with self.assertRaises(SchemaFail):
                    self.load(data)

    def test_baseline_with_bom_is_not_discarded(self):
        path = self.write("test-last.json", BOM + b'{"rates":{"commit":100.0}}')
        self.assertEqual({"rates": {"commit": 100.0}}, regression._load_previous(path))

    @mock.patch("poom.regression._run_case")
    @mock.patch("poom.regression._load_cases")
    def test_regression_is_detected_against_a_bom_baseline(self, load_cases, run_case):
        load_cases.return_value = self.cases()
        run_case.side_effect = [(index < 18, 1) for index in range(20)]
        baseline = self.write("test-last.json", BOM + b'{"rates":{"commit":100.0}}')
        out = io.StringIO()
        with redirect_stdout(out):
            code = regression.run(only="commit", save=False, gate=0, last_path=baseline)
        self.assertEqual(1, code)
        self.assertIn("regression", out.getvalue())

    def test_unreadable_baseline_falls_back_to_empty(self):
        for name, data in (("bad.json", b"{"), ("list.json", b"[1]"),
                           ("latin1.json", b'{"a":"\xe9"}'), ("deep.json", b"[" * 200000)):
            with self.subTest(name=name):
                self.assertEqual({}, regression._load_previous(self.write(name, data)))

    @mock.patch("poom.regression.commit.run",
                return_value=({"message": "fix: verify token expiry"}, 1))
    @mock.patch("poom.regression._load_cases")
    def test_wrongly_shaped_cases_are_invalid_case_not_a_crash(self, load_cases, _run):
        shapes = [
            {"input": "diff", "expected": ["fix"]},                 # list, not object
            {"input": "diff", "expected": {"prefixes": [1, 2]}},     # non-string prefix
            {"input": "diff", "expected": {"contains": [None]}},
            {"input": "diff", "expected": None},
            {"input": "diff"},                                      # no expectation
        ]
        load_cases.return_value = [dict(shapes[index % len(shapes)], id="case-%02d" % index)
                                   for index in range(20)]
        out = io.StringIO()
        with redirect_stdout(out):
            code = regression.run(only="commit", save=False, gate=90,
                                  last_path=os.path.join(self.dir, "none.json"))
        self.assertEqual(1, code)
        self.assertEqual(20, out.getvalue().count("FAIL INVALID_CASE"))

    @mock.patch("poom.regression._load_cases")
    def test_non_string_golden_labels_fail_the_case_only(self, load_cases):
        load_cases.return_value = [
            {"id": "case-%02d" % index, "input": "text", "labels": [1, 2], "expected": "a"}
            for index in range(20)]
        out = io.StringIO()
        with redirect_stdout(out):
            code = regression.run(only="classify", save=False, gate=90,
                                  last_path=os.path.join(self.dir, "none.json"))
        self.assertEqual(1, code)
        self.assertEqual(20, out.getvalue().count("FAIL SCHEMA_FAIL"))


class RouterTest(TempDirTest):
    def decide(self, labels, **kwargs):
        source = self.write("source.txt", b"x" * (25 * 1024))
        return router.decide("classify", source, labels=labels,
                             log_path=os.path.join(self.dir, "route.jsonl"), **kwargs)

    def test_router_applies_the_classify_label_rules(self):
        self.assertEqual("USE_POOM", self.decide("include, exclude", mode="auto")["action"])
        for labels in ("a," + "b" * 129, "only", "a,A", "", None, " , "):
            with self.subTest(labels=labels):
                row = self.decide(labels, mode="auto")
                self.assertEqual("DIRECT", row["action"])
                self.assertEqual("missing_explicit_contract", row["reason"])

    def test_empty_router_mode_variable_means_default(self):
        with mock.patch.dict(os.environ, {"POOM_ROUTER_MODE": ""}):
            row = self.decide("include,exclude")
        self.assertEqual("shadow", row["mode"])
        self.assertEqual(("USE_POOM", "DIRECT"), (row["recommended"], row["action"]))

    def test_size_band_boundaries_are_inclusive(self):
        expected = {20 * 1024 - 1: "below_validated_size_band",
                    20 * 1024: "validated_repetitive_size_band",
                    50 * 1024: "validated_repetitive_size_band",
                    50 * 1024 + 1: "requires_chunking_review"}
        for size, reason in expected.items():
            with self.subTest(size=size):
                source = self.write("sized.txt", b"x" * size)
                row = router.decide("classify", source, labels="a,b", mode="auto",
                                    log_path=os.path.join(self.dir, "route.jsonl"))
                self.assertEqual(reason, row["reason"])

    def test_missing_or_directory_input_is_no_input(self):
        for path in (os.path.join(self.dir, "missing.txt"), self.dir, ""):
            with self.subTest(path=path):
                with self.assertRaises(NoInput):
                    router.decide("classify", path, labels="a,b",
                                  log_path=os.path.join(self.dir, "route.jsonl"))


def _legacy_stdout(encoding):
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline="\n")


def _written(stream):
    stream.flush()
    return stream.buffer.getvalue().decode(stream.encoding)


class CliTest(TempDirTest):
    def run_cli(self, argv, stdout=None):
        out = stdout or io.StringIO()
        with mock.patch.object(sys, "stdout", out):
            code = cli.main(argv)
        return code, out

    def test_extract_result_survives_a_legacy_stdout_code_page(self):
        obj = {"city": "서울", "note": "café → \U0001f600"}
        for encoding in ("cp1252", "cp949", "ascii"):
            with self.subTest(encoding=encoding):
                with mock.patch("poom.workers.extract.run", return_value=(obj, 1)):
                    code, out = self.run_cli(["extract", "doc", "--schema", "s"],
                                             _legacy_stdout(encoding))
                self.assertEqual(0, code)
                self.assertEqual(obj, json.loads(_written(out)))

    def test_utf8_stdout_keeps_readable_text(self):
        obj = {"city": "서울"}
        with mock.patch("poom.workers.extract.run", return_value=(obj, 1)):
            code, out = self.run_cli(["extract", "doc", "--schema", "s"],
                                     _legacy_stdout("utf-8"))
        self.assertEqual(0, code)
        self.assertEqual('{"city":"서울"}\n', _written(out))

    def test_commit_json_and_error_output_survive_a_legacy_code_page(self):
        obj = {"message": "fix: 한글 → ascii", "confidence": 0.9}
        with mock.patch("poom.workers.commit.run", return_value=(obj, 1)):
            code, out = self.run_cli(["commit", "--json"], _legacy_stdout("cp1252"))
        self.assertEqual(0, code)
        self.assertEqual(obj, json.loads(_written(out)))

        with mock.patch("poom.workers.commit.run",
                        side_effect=SchemaFail("$.이름: missing")):
            code, out = self.run_cli(["commit"], _legacy_stdout("cp1252"))
        self.assertEqual(2, code)
        self.assertEqual({"error": "SCHEMA_FAIL", "reason": "$.이름: missing"},
                         json.loads(_written(out)))

    def test_bench_rejects_bad_arguments_before_any_model_call(self):
        bad = (["--sizes", "1,abc"], ["--sizes", "1.5"], ["--sizes", ""],
               ["--sizes", " , "], ["--sizes", "0"], ["--sizes", "5,-1"],
               ["-n", "0"], ["-n", "-3"])
        for extra in bad:
            with self.subTest(extra=extra):
                with mock.patch("poom.runner.health",
                                side_effect=AssertionError("network used")), \
                        mock.patch("poom.runner.call",
                                   side_effect=AssertionError("network used")):
                    code, out = self.run_cli(
                        ["bench", "--out", os.path.join(self.dir, "b.json")] + extra)
                self.assertEqual(2, code)
                self.assertEqual("SCHEMA_FAIL", json.loads(out.getvalue())["error"])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "b.json")))

    def test_stats_accepts_an_enormous_window(self):
        log = self.write("log.jsonl", b'{"timestamp":"2026-12-25T00:00:00Z",'
                                      b'"worker":"commit","code":"OK"}\n')
        code, out = self.run_cli(["stats", "--days", "999999999", "--log", log,
                                  "--feedback", os.path.join(self.dir, "none")])
        self.assertEqual(0, code)
        self.assertIn("commit", out.getvalue())

    def test_non_positive_windows_are_rejected(self):
        for argv in (["stats", "--days", "0"], ["audit", "--days", "-1"]):
            with self.subTest(argv=argv):
                code, out = self.run_cli(argv)
                self.assertEqual(2, code)
                self.assertEqual("SCHEMA_FAIL", json.loads(out.getvalue())["error"])

    def test_feedback_finds_an_event_in_a_bom_log(self):
        log = self.write("log.jsonl", BOM + b'{"event_id":"e1","worker":"extract"}\r\n')
        feedback = os.path.join(self.dir, "feedback.jsonl")
        code, out = self.run_cli(["feedback", "--event", "e1", "--outcome", "accept",
                                  "--log", log, "--feedback-log", feedback])
        self.assertEqual(0, code)
        self.assertEqual("extract", json.loads(out.getvalue())["worker"])
        self.assertEqual("e1", observability.load_jsonl(feedback)[0]["event_id"])

    def test_skill_commands_match_the_cli(self):
        with open(os.path.join(REPO_ROOT, "skills", "poom-router", "SKILL.md"),
                  encoding="utf-8") as fh:
            skill = fh.read()
        self.assertTrue(skill.startswith("---\nname: poom-router\n"))
        parser = cli.build_parser()
        for command, argv in (
                ("poom route commit", ["route", "commit"]),
                ("poom route extract <path> --schema <schema-path>",
                 ["route", "extract", "doc.txt", "--schema", "schema.json"]),
                ("poom route classify <path> --labels <comma-separated-labels>",
                 ["route", "classify", "doc.txt", "--labels", "a,b"])):
            with self.subTest(command=command):
                self.assertIn("`%s`" % command, skill)
                self.assertEqual("route", parser.parse_args(argv).cmd)


class BenchTest(TempDirTest):
    def run_bench(self, out_path, sizes=(1,), wall=lambda prompt: 100.0):
        def fake_call(prompt, schema, **_kwargs):
            return runner.Result(
                raw="{}", obj={"message": "fix: handle empty input", "confidence": 0.9},
                parse_ok=True, wall_ms=wall(prompt), prefill_ms=10.0, gen_ms=50.0,
                prompt_tokens=max(1, len(prompt) // 3), gen_tokens=12, num_ctx=4096)

        with mock.patch("poom.runner.health", return_value=["test-model"]), \
                mock.patch("poom.runner.call", side_effect=fake_call), \
                redirect_stdout(io.StringIO()):
            return bench.run(n=3, sizes_kb=sizes, model="test-model", out_path=out_path)

    def test_bare_output_file_name_is_written(self):
        previous = os.getcwd()
        os.chdir(self.dir)
        try:
            code = self.run_bench("bench.json", sizes=(1, 5))
        finally:
            os.chdir(previous)
        self.assertEqual(0, code)
        with open(os.path.join(self.dir, "bench.json"), encoding="utf-8") as fh:
            self.assertEqual(3, _strict_json(fh.read())["n"])

    def test_result_file_is_valid_json_when_break_even_is_undefined(self):
        cases = {"single size": ((20,), lambda prompt: 100.0),
                 "flat curve": ((1, 5, 20), lambda prompt: 100.0)}
        for name, (sizes, wall) in cases.items():
            with self.subTest(name=name):
                path = os.path.join(self.dir, "out", name.replace(" ", "-") + ".json")
                self.assertEqual(0, self.run_bench(path, sizes=sizes, wall=wall))
                with open(path, encoding="utf-8") as fh:
                    self.assertIsNone(_strict_json(fh.read())["breakeven_kb"])

    def test_finite_break_even_is_still_reported(self):
        path = os.path.join(self.dir, "curve.json")
        self.assertEqual(0, self.run_bench(path, sizes=(1, 5, 20),
                                           wall=lambda prompt: 4000.0 + len(prompt) / 3.0))
        with open(path, encoding="utf-8") as fh:
            self.assertGreater(_strict_json(fh.read())["breakeven_kb"], 0)


if __name__ == "__main__":
    unittest.main()
