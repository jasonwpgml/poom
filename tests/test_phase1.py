import json
import os
import unittest
from unittest import mock

from poom import runner, validators
from poom.errors import Escalate, SchemaFail
from poom.workers import classify, commit
from poom.workers.extract import _merge_values


os.environ["POOM_DISABLE_LOG"] = "1"


class ValidatorsTest(unittest.TestCase):
    def test_extract_requires_literal_nonempty_strings(self):
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        self.assertEqual([], validators.extract_errors({"city": "Seoul"}, schema,
                                                       "Office: Seoul"))
        self.assertIn("literal", validators.extract_errors(
            {"city": "Busan"}, schema, "Office: Seoul")[0])
        self.assertIn("empty", validators.extract_errors(
            {"city": ""}, schema, "Office: Seoul")[0])

    def test_classify_is_case_insensitive_but_closed_set(self):
        self.assertEqual([], validators.classify_errors(
            {"label": " INCLUDE ", "confidence": 0.8}, ["include", "exclude"]))
        self.assertTrue(validators.classify_errors(
            {"label": "maybe", "confidence": 0.8}, ["include", "exclude"]))

    def test_unsupported_schema_keyword_fails_closed(self):
        self.assertTrue(validators.schema_definition_errors(
            {"type": "string", "oneOf": [{"const": "a"}]}))

    def test_supported_constraints_are_enforced(self):
        schema = {"type": "array", "minItems": 2, "uniqueItems": True,
                  "items": {"type": "string", "pattern": "^[a-z]+$"}}
        self.assertTrue(validators.schema_errors(["ok"], schema))
        self.assertTrue(validators.schema_errors(["ok", "ok"], schema))
        self.assertEqual([], validators.schema_errors(["ok", "fine"], schema))


class RunnerTest(unittest.TestCase):
    def test_template_values_are_not_rescanned(self):
        prompt = runner.load_prompt("commit.txt", fewshot="SHOT", diff="{{FEWSHOT}}")
        self.assertIn("{{FEWSHOT}}", prompt)
        self.assertEqual(1, prompt.count("\nSHOT\n"))

    @mock.patch("poom.runner.runtime_metadata", return_value={"model": "test"})
    @mock.patch("poom.runner.call")
    def test_retry_changes_prompt(self, call, _metadata):
        call.side_effect = [
            runner.Result(obj={"message": "x", "confidence": 0.9}, parse_ok=True),
            runner.Result(obj={"message": "valid message", "confidence": 0.9}, parse_ok=True),
        ]

        def validate(obj):
            return [] if len(obj["message"]) >= 10 else ["too short"]

        obj, attempts = runner.run_with_retries(
            lambda source, extra: source + extra, {}, validate, "source",
            "fewshot", "correction")
        self.assertEqual("valid message", obj["message"])
        self.assertEqual(2, attempts)
        self.assertNotEqual(call.call_args_list[0].args[0], call.call_args_list[1].args[0])

    def test_retry_rejects_missing_prompt_changes(self):
        with self.assertRaises(ValueError):
            runner.run_with_retries(lambda source, extra: source, {}, lambda obj: [],
                                    "source", "", "correction")

    def test_context_overflow_fails_closed(self):
        with mock.patch.object(runner, "MAX_CTX", 4096):
            with self.assertRaises(SchemaFail):
                runner.auto_num_ctx("x" * (4096 * 4))


class MergeTest(unittest.TestCase):
    def test_extract_merge_combines_arrays_and_rejects_scalar_conflicts(self):
        schema = {
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
        }
        merged = _merge_values([{"tags": ["a"]}, {"tags": ["b", "a"]}], schema)
        self.assertEqual({"tags": ["a", "b"]}, merged)
        with self.assertRaises(ValueError):
            _merge_values(["a", "b"], {"type": "string"})

    def test_commit_merge_disagreement_forces_escalation_confidence(self):
        merged = commit._merge([
            {"message": "fix: correct alpha behavior", "confidence": 0.8},
            {"message": "fix: correct beta behavior", "confidence": 0.9},
        ])
        self.assertEqual(0.0, merged["confidence"])


class WorkerPolicyTest(unittest.TestCase):
    @mock.patch("poom.workers.commit.runner.run_with_retries")
    def test_commit_low_confidence_escalates(self, run):
        run.return_value = ({"message": "fix: valid summary", "confidence": 0.59}, 1)
        with self.assertRaises(Escalate):
            commit.run(source="staged diff")

    @mock.patch("poom.workers.classify.runner.run_with_retries")
    @mock.patch("poom.workers.classify.read_source", return_value="relevant document")
    def test_recall_mode_allows_low_confidence_include(self, _read, run):
        run.return_value = ({"label": "INCLUDE", "confidence": 0.2}, 1)
        obj, _ = classify.run("unused", ["include", "exclude"], bias="recall")
        self.assertEqual("include", obj["label"])

    @mock.patch("poom.workers.classify.runner.run_with_retries")
    @mock.patch("poom.workers.classify.read_source", return_value="relevant document")
    def test_recall_mode_escalates_uncertain_exclusion(self, _read, run):
        run.return_value = ({"label": "exclude", "confidence": 0.84}, 1)
        with self.assertRaises(Escalate):
            classify.run("unused", ["include", "exclude"], bias="recall",
                         threshold=0.85)


if __name__ == "__main__":
    unittest.main()
