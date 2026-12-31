import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from poom import bench, cli, observability, regression, runner, validators
from poom.errors import SchemaFail
from poom.workers import classify, extract


class RetryTests(unittest.TestCase):
    def test_terminal_newline_is_not_a_chunk(self):
        self.assertEqual(("abc", "def\n"), runner.halves("abcdef\n"))

    @mock.patch.object(runner.requests, "post")
    def test_context_must_fit_requested_generation(self, post):
        with self.assertRaises(SchemaFail):
            runner.call("prompt", {}, num_ctx=4096, num_predict=4096)
        post.assert_not_called()

    def test_split_uses_closest_line_boundary_on_either_side(self):
        self.assertEqual(("a\nbcdef", "\nghijk"), runner.halves("a\nbcdef\nghijk"))

    @mock.patch.object(runner, "runtime_metadata", return_value={})
    @mock.patch.object(runner, "call", return_value=runner.Result(parse_ok=False))
    def test_unavailable_chunking_does_not_count_as_attempt(self, call, metadata):
        state = {}
        with self.assertRaises(SchemaFail):
            runner.run_with_retries(str.__add__, {}, lambda obj: [], "x",
                                    "shot", "fix", merge=list, state=state)
        self.assertEqual(2, call.call_count)
        self.assertEqual(2, state["attempts"])

    @mock.patch.object(runner, "runtime_metadata", return_value={})
    @mock.patch.object(runner, "call")
    def test_identical_chunks_only_sent_once(self, call, metadata):
        bad = runner.Result(parse_ok=False)
        good = runner.Result(parse_ok=True, obj="ok", prompt_tokens=7)
        call.side_effect = [bad, bad, good, good]
        state = {}
        result = runner.run_with_retries(str.__add__, {}, lambda obj: [], "abab",
                                         "shot", "fix", merge=list, state=state)
        self.assertEqual((["ok", "ok"], 3), result)
        self.assertEqual(3, call.call_count)
        self.assertEqual(7, state["prompt_tokens"])


class GoldenTests(unittest.TestCase):
    @mock.patch.object(regression, "_load_cases", return_value=[{"id": "case"}])
    @mock.patch.object(regression, "_run_case", return_value=(False, 1))
    def test_candidate_filename_as_baseline(self, run_case, load_cases):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            baseline = Path(directory) / "test-candidate.json"
            baseline.write_text('{"rates":{"commit":100}}', encoding="utf-8")
            original = baseline.read_bytes()
            self.assertEqual(1, regression.run(only="commit", last_path=baseline))
            self.assertEqual(original, baseline.read_bytes())

    @mock.patch.object(classify, "run")
    def test_golden_crlf_is_not_translated_twice(self, run):
        def check_source(path, *args, **kwargs):
            self.assertEqual("first\nsecond", extract.read_source(path))
            return {"label": "yes"}, 1

        run.side_effect = check_source
        case = {"input": "first\r\nsecond", "labels": ["yes", "no"], "expected": "yes"}
        regression._run_case("classify", case, "mock")


class OutputTests(unittest.TestCase):
    @mock.patch.object(observability, "load_jsonl")
    @mock.patch.object(observability, "_append_jsonl")
    def test_feedback_last_skips_blank_event_ids(self, append, load):
        load.return_value = [{"event_id": "usable"}, {"event_id": "  "}]
        with redirect_stdout(StringIO()):
            self.assertEqual(0, cli.main(["feedback", "--last", "--outcome", "accept"]))
        self.assertEqual("usable", append.call_args.args[1]["event_id"])

    def test_unicode_line_break_in_commit(self):
        self.assertTrue(validators.commit_errors(
            {"message": "fix: first\u2028second", "confidence": 1}))

    def test_unicode_line_break_in_label(self):
        with self.assertRaises(SchemaFail):
            classify.normalize_labels(["first\u0085second", "other"])

    @mock.patch.object(runner, "health", return_value=["mock"])
    @mock.patch.object(runner, "call")
    @mock.patch.object(bench, "prefill_curve")
    def test_benchmark_counts_empty_subject_in_length_summary(self, curve, call, health):
        curve.return_value = [
            dict(kb=kb, wall_ms=ms, prompt_tokens=100, num_ctx=4096, prefill_ms=10)
            for kb, ms in [(1, 1000), (3, 2000)]]
        call.return_value = runner.Result(
            parse_ok=True, obj={"message": "  ", "confidence": 1},
            wall_ms=100, prefill_ms=10, gen_ms=90, gen_tokens=8)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            path = os.path.join(directory, "bench.json")
            self.assertEqual(0, bench.run(n=1, model="mock", out_path=path))
            self.assertIn("message length", output.getvalue())
