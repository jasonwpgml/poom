import datetime as dt
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

from poom import audit, bench, cli, observability, regression, runner, validators
from poom.errors import NoInput, SchemaFail
from poom.workers import classify, commit, extract


os.environ["POOM_DISABLE_LOG"] = "1"

BOM = b"\xef\xbb\xbf"


def _write(directory, name, data):
    path = os.path.join(directory, name)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


class ChunkingTest(unittest.TestCase):
    """Review of 3c07580: the two-sided boundary search made lopsided splits."""

    def test_far_trailing_line_boundary_does_not_make_a_degenerate_split(self):
        text = "x" * 1000 + "\ny"
        first, second = runner.halves(text)
        self.assertEqual(text, first + second)
        self.assertGreaterEqual(min(len(first), len(second)), len(text) // 4)

    def test_far_leading_line_boundary_does_not_make_a_degenerate_split(self):
        text = "a\n" + "b" * 1000
        first, second = runner.halves(text)
        self.assertEqual(text, first + second)
        self.assertGreaterEqual(min(len(first), len(second)), len(text) // 4)

    def test_near_boundary_is_still_preferred(self):
        self.assertEqual(("a\nbcdef", "\nghijk"), runner.halves("a\nbcdef\nghijk"))
        self.assertEqual(("abc", "def\n"), runner.halves("abcdef\n"))


class EncodingTest(unittest.TestCase):
    def test_source_bom_is_not_part_of_the_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "source.txt", BOM + "Office: Seoul\r\n".encode("utf-8"))
            self.assertEqual("Office: Seoul\n", extract.read_source(path))

    def test_bom_only_and_whitespace_only_sources_are_no_input(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, data in (("bom.txt", BOM), ("blank.txt", b" \r\n\t\r\n")):
                with self.assertRaises(NoInput):
                    extract.read_source(_write(directory, name, data))

    def test_invalid_utf8_source_is_no_input(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(NoInput):
                extract.read_source(_write(directory, "cp949.txt", "서울".encode("cp949")))

    def test_schema_file_with_bom_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "schema.json",
                          BOM + b'{"type":"object","properties":{"city":{"type":"string"}}}')
            self.assertEqual("object", extract.read_schema(path)["type"])

    def test_baseline_with_bom_still_detects_regressions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "test-last.json", BOM + b'{"rates":{"commit":100.0}}')
            self.assertEqual({"rates": {"commit": 100.0}}, regression._load_previous(path))

    def test_golden_cases_with_bom_load(self):
        cases = [{"id": "case-%02d" % index} for index in range(20)]
        with tempfile.TemporaryDirectory() as directory:
            os.makedirs(os.path.join(directory, "commit"))
            _write(os.path.join(directory, "commit"), "cases.json",
                   BOM + json.dumps(cases).encode("utf-8"))
            self.assertEqual(20, len(regression._load_cases(directory, "commit")))

    def test_log_with_bom_keeps_its_first_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "log.jsonl",
                          BOM + b'{"event_id":"first"}\r\n{"event_id":"second"}\r\n')
            self.assertEqual(["first", "second"],
                             [row["event_id"] for row in observability.load_jsonl(path)])

    def test_log_with_invalid_utf8_line_does_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "log.jsonl",
                          b'{"event_id":"first"}\n\xff\xfe broken \x80\n{"event_id":"last"}\n')
            self.assertEqual(["first", "last"],
                             [row["event_id"] for row in observability.load_jsonl(path)])


class TimestampTest(unittest.TestCase):
    NOW = dt.datetime(2026, 8, 26, tzinfo=dt.timezone.utc)

    def _recent(self, rows, days=7):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "log.jsonl",
                          "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
            return observability.load_recent(days, path=path, now=self.NOW)

    def test_naive_timestamp_is_read_as_utc_instead_of_crashing(self):
        rows = self._recent([{"timestamp": "2026-08-25T00:00:00", "worker": "commit"},
                             {"timestamp": "2026-08-01T00:00:00", "worker": "commit"}])
        self.assertEqual(1, len(rows))

    def test_offset_timestamps_are_compared_as_instants(self):
        rows = self._recent([
            # 2026-08-26T00:30+09:00 is 2026-08-25T15:30Z: inside the window.
            {"timestamp": "2026-08-26T00:30:00+09:00", "worker": "commit"},
            # 2026-08-25T23:30-09:00 is 2026-08-26T08:30Z: still in the future.
            {"timestamp": "2026-08-25T23:30:00-09:00", "worker": "commit"},
        ])
        self.assertEqual(["2026-08-26T00:30:00+09:00"], [row["timestamp"] for row in rows])

    def test_huge_day_window_does_not_overflow(self):
        rows = self._recent([{"timestamp": "2026-08-25T00:00:00Z", "worker": "commit"}],
                            days=10 ** 12)
        self.assertEqual(1, len(rows))

    def test_cli_stats_accepts_a_huge_window(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            log = _write(directory, "log.jsonl", b"")
            feedback = _write(directory, "feedback.jsonl", b"")
            self.assertEqual(0, cli.main(["stats", "--days", "999999999999",
                                          "--log", log, "--feedback", feedback]))


class MalformedLogTest(unittest.TestCase):
    def test_summary_survives_malformed_rows(self):
        rows = [
            {"worker": "commit", "code": "OK", "attempts": 1, "latency_ms": 100},
            {"worker": "commit", "code": "OK", "attempts": None, "latency_ms": None},
            {"worker": "commit", "code": "OK", "attempts": [1], "latency_ms": "slow"},
        ]
        feedback = [{"event_id": ["not", "hashable"], "outcome": "accept"}]
        summary = observability.summarize(rows, feedback)
        self.assertEqual(3, summary[0]["calls"])
        self.assertEqual(100.0, summary[0]["latency_mean_ms"])

    def test_audit_survives_malformed_rows(self):
        stamp = observability.now_iso()
        rows = [
            {"timestamp": stamp, "worker": "commit", "code": "OK",
             "attempts": 1, "prompt_tokens": 10, "gen_tokens": 5,
             "failure_modes": ["parse_fail"], "model": "m"},
            {"timestamp": stamp, "worker": None, "code": ["x"],
             "prompt_tokens": None, "gen_tokens": "many", "failure_modes": 7,
             "model": {"name": "m"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            log = _write(directory, "log.jsonl",
                         "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
            report = audit.build(log=log,
                                 feedback=os.path.join(directory, "missing-feedback"),
                                 router_log=os.path.join(directory, "missing-router"))
        json.dumps(report)
        self.assertEqual(2, report["calls"]["total"])
        self.assertEqual(10, report["calls"]["prompt_tokens"])
        self.assertEqual(5, report["calls"]["gen_tokens"])
        self.assertEqual({"parse_fail": 1}, report["calls"]["failure_modes"])
        self.assertEqual(["m"], report["calls"]["models"])
        self.assertEqual({1: 1, "unknown": 1}, report["calls"]["attempts"])


class InvokeTest(unittest.TestCase):
    @mock.patch.object(observability, "record")
    def test_interrupted_call_is_not_logged_as_ok(self, record):
        def interrupted():
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            observability.invoke("commit", {}, interrupted)
        self.assertNotEqual("OK", record.call_args.kwargs["code"])


class SchemaDefinitionTest(unittest.TestCase):
    def test_wrongly_typed_constraints_fail_closed_instead_of_crashing(self):
        bad = [
            {"type": "string", "minLength": "3"},
            {"type": "string", "maxLength": -1},
            {"type": "number", "minimum": "0"},
            {"type": "number", "exclusiveMinimum": True},
            {"type": "array", "maxItems": None},
            {"type": "array", "uniqueItems": "yes"},
            {"type": "string", "enum": "abc"},
            {"type": {"name": "string"}},
            {"type": [["string"]]},
        ]
        for schema in bad:
            self.assertTrue(validators.schema_definition_errors(schema), schema)

    def test_valid_constraints_are_still_accepted(self):
        schema = {"type": "object", "minProperties": 1, "maxProperties": 5,
                  "properties": {
                      "name": {"type": ["string", "null"], "minLength": 1, "maxLength": 20.0,
                               "enum": ["a", None]},
                      "count": {"type": "integer", "minimum": 0, "exclusiveMaximum": 9.5},
                      "tags": {"type": "array", "minItems": 0, "maxItems": 3,
                               "uniqueItems": True, "items": {"type": "string"}}}}
        self.assertEqual([], validators.schema_definition_errors(schema))

    def test_schema_file_with_bad_constraint_is_schema_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "schema.json",
                          b'{"type":"object","properties":{"n":{"type":"string","minLength":"3"}}}')
            with self.assertRaises(SchemaFail):
                extract.read_schema(path)


class NonFiniteNumberTest(unittest.TestCase):
    def test_non_finite_numbers_do_not_satisfy_number(self):
        schema = {"type": "object", "properties": {"n": {"type": "number"}}}
        for value in (float("nan"), float("inf"), float("-inf")):
            self.assertTrue(validators.schema_errors({"n": value}, schema))
        self.assertEqual([], validators.schema_errors({"n": 1.5}, schema))

    @mock.patch.object(runner.requests, "post")
    def test_nan_and_infinity_literals_are_not_valid_model_json(self, post):
        post.return_value.json.return_value = {"response": '{"n": NaN, "m": -Infinity}'}
        self.assertFalse(runner.call("prompt", {}).parse_ok)
        post.return_value.json.return_value = {"response": '{"n": 1}'}
        result = runner.call("prompt", {})
        self.assertTrue(result.parse_ok)
        self.assertEqual({"n": 1}, result.obj)


class EnvironmentTest(unittest.TestCase):
    def test_blank_settings_fall_back_to_defaults(self):
        with mock.patch.dict(os.environ, {"POOM_TIMEOUT": "", "POOM_MAX_CTX": "  ",
                                          "POOM_MODEL": "", "POOM_HOST": " "}):
            self.assertEqual(600.0, runner._env_number("POOM_TIMEOUT", "600", float))
            self.assertEqual(32768, runner._env_number("POOM_MAX_CTX", "32768", int))
            self.assertEqual("qwen2.5-coder:14b", runner._env("POOM_MODEL", "qwen2.5-coder:14b"))
            self.assertEqual("http://localhost:11434", runner._host())

    def test_host_trailing_slash_does_not_double_the_path_separator(self):
        with mock.patch.dict(os.environ, {"POOM_HOST": "http://127.0.0.1:11434/"}):
            self.assertEqual("http://127.0.0.1:11434", runner._host())

    def test_blank_data_paths_do_not_resolve_to_the_working_directory(self):
        with mock.patch.dict(os.environ, {"POOM_DATA_DIR": "", "POOM_LOG": "",
                                          "POOM_FEEDBACK": " ", "POOM_ROUTER_LOG": ""}):
            default = os.path.join(os.path.expanduser("~"), ".poom")
            self.assertEqual(default, observability.data_dir())
            self.assertEqual(os.path.join(default, "log.jsonl"), observability.log_path())
            self.assertEqual(os.path.join(default, "feedback.jsonl"),
                             observability.feedback_path())
            self.assertEqual(os.path.join(default, "router.jsonl"),
                             observability.router_log_path())


class StagedDiffTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_forced_colour_config_does_not_put_escape_codes_in_the_diff(self):
        with tempfile.TemporaryDirectory() as directory:
            def git(*args):
                subprocess.run(["git"] + list(args), cwd=directory, check=True,
                               capture_output=True)

            git("init", "-q")
            git("config", "color.ui", "always")
            git("config", "color.diff", "always")
            _write(directory, "note.txt", b"first line\nsecond line\n")
            git("add", "note.txt")
            diff = commit.staged_diff(directory)
        self.assertIn("+first line", diff)
        self.assertNotIn("\x1b", diff)


class _NarrowStdout(object):
    """A stdout whose encoding cannot represent the result (legacy Windows pipe)."""

    def __init__(self, encoding="cp1252"):
        self.raw = io.BytesIO()
        self.encoding = encoding
        self.stream = io.TextIOWrapper(self.raw, encoding=encoding, newline="\n")

    def text(self):
        self.stream.flush()
        return self.raw.getvalue().decode(self.encoding)


class OutputEncodingTest(unittest.TestCase):
    @mock.patch.object(extract, "run")
    def test_extract_json_survives_a_narrow_stdout_encoding(self, run):
        expected = {"city": "서울", "mark": "\U0001f600"}
        run.return_value = (expected, 1)
        out = _NarrowStdout()
        with redirect_stdout(out.stream):
            self.assertEqual(0, cli.main(["extract", "source.txt", "--schema", "schema.json"]))
        self.assertEqual(expected, json.loads(out.text()))

    @mock.patch.object(commit, "run")
    def test_commit_json_survives_a_narrow_stdout_encoding(self, run):
        expected = {"message": "fix: 토큰 만료 검사 수정", "confidence": 0.9}
        run.return_value = (dict(expected), 1)
        out = _NarrowStdout()
        with redirect_stdout(out.stream):
            self.assertEqual(0, cli.main(["commit", "--json"]))
        self.assertEqual(expected, json.loads(out.text()))

    @mock.patch.object(commit, "run")
    def test_unencodable_plain_message_fails_closed_without_a_traceback(self, run):
        run.return_value = ({"message": "fix: 토큰 만료 검사 수정", "confidence": 0.9}, 1)
        out = _NarrowStdout()
        with redirect_stdout(out.stream):
            self.assertEqual(2, cli.main(["commit"]))
        self.assertEqual("SCHEMA_FAIL", json.loads(out.text())["error"])

    @mock.patch.object(extract, "run")
    def test_error_reason_survives_a_narrow_stdout_encoding(self, run):
        run.side_effect = SchemaFail("$.도시: string is not a literal source substring")
        out = _NarrowStdout()
        with redirect_stdout(out.stream):
            self.assertEqual(2, cli.main(["extract", "source.txt", "--schema", "schema.json"]))
        self.assertEqual("$.도시: string is not a literal source substring",
                         json.loads(out.text())["reason"])


class BenchInputTest(unittest.TestCase):
    def _main(self, *argv):
        out = StringIO()
        with mock.patch.object(runner, "health") as health, \
                mock.patch.object(runner, "call") as call, redirect_stdout(out):
            code = cli.main(["bench"] + list(argv))
        health.assert_not_called()
        call.assert_not_called()
        return code, json.loads(out.getvalue())

    def test_invalid_sizes_and_counts_are_rejected_before_any_call(self):
        for argv in (["--sizes", "1,x"], ["--sizes", ""], ["--sizes", "0,5"],
                     ["--sizes", "-1"], ["-n", "0"], ["-n", "-3"]):
            code, payload = self._main(*argv)
            self.assertEqual(2, code, argv)
            self.assertEqual("SCHEMA_FAIL", payload["error"], argv)

    @mock.patch.object(runner, "health", return_value=["mock"])
    @mock.patch.object(runner, "call")
    @mock.patch.object(bench, "prefill_curve")
    def test_out_path_without_a_directory_is_written(self, curve, call, health):
        curve.return_value = [
            dict(kb=kb, wall_ms=ms, prompt_tokens=100, num_ctx=4096, prefill_ms=10)
            for kb, ms in [(1, 1000), (3, 2000)]]
        call.return_value = runner.Result(
            parse_ok=True, obj={"message": "fix: correct the retry", "confidence": 1},
            wall_ms=100, prefill_ms=10, gen_ms=90, gen_tokens=8)
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with redirect_stdout(StringIO()):
                    self.assertEqual(0, bench.run(n=1, model="mock", out_path="bench.json"))
                self.assertTrue(os.path.isfile(os.path.join(directory, "bench.json")))
            finally:
                os.chdir(previous)


class GoldenCaseTest(unittest.TestCase):
    @mock.patch.object(commit, "run",
                       return_value=({"message": "fix: anything", "confidence": 1}, 1))
    @mock.patch.object(regression, "_load_previous", return_value={})
    @mock.patch.object(regression, "_load_cases")
    def test_malformed_expectation_is_an_invalid_case_not_a_crash(self, load_cases,
                                                                   previous, run):
        load_cases.return_value = [
            {"id": "case-%02d" % index, "input": "diff", "expected": "fix"}
            for index in range(20)]
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(1, regression.run(only="commit", save=False))
        self.assertIn("INVALID_CASE", out.getvalue())


class FeedbackTest(unittest.TestCase):
    def test_blank_event_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            log = _write(directory, "log.jsonl", b'{"event_id":"","worker":"commit"}\n')
            feedback = os.path.join(directory, "feedback.jsonl")
            out = StringIO()
            with redirect_stdout(out):
                code = cli.main(["feedback", "--event", "", "--outcome", "accept",
                                 "--log", log, "--feedback-log", feedback])
            self.assertEqual(4, code)
            self.assertFalse(os.path.exists(feedback))


class ClassifyInputTest(unittest.TestCase):
    @mock.patch.object(runner, "call")
    def test_whitespace_only_document_never_reaches_the_model(self, call):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(directory, "blank.txt", b"\r\n  \r\n")
            with self.assertRaises(NoInput):
                classify.run(path, ["include", "exclude"])
        call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
