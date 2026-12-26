import datetime as dt
import json
from unittest.mock import patch

import pytest

from poom import audit, bench, cli, observability, regression, router, runner, validators
from poom.errors import NoInput, OllamaDown, SchemaFail
from poom.workers import extract


@pytest.mark.parametrize("schema", [
    {"type": [{}]}, {"type": None}, {"type": []}, {"enum": 1},
    {"minimum": "1"}, {"maxLength": True}, {"minItems": -1},
    {"maxProperties": 1.5}, {"uniqueItems": "true"},
    {"pattern": "a{99999999999999999999}"}, {"required": ["a", "a"]},
])
def test_bad_schema_rejected_before_inference(tmp_path, schema):
    path = tmp_path / "schema"
    path.write_text(json.dumps({"items": schema}), encoding="utf-8")
    with pytest.raises(SchemaFail):
        extract.read_schema(path)


def test_json_equality_in_validation_and_merge():
    a, b = {"x": [True]}, {"x": [1]}
    assert not validators.conforms(a, {"enum": [b]})
    assert not validators.conforms(b, {"const": a})
    assert validators.conforms([a, b], {"uniqueItems": True})
    assert not validators.conforms([1, 1.0], {"uniqueItems": True})
    assert extract._merge_values([[a], [b]], {}) == [a, b]
    with pytest.raises(ValueError):
        extract._merge_values([True, 1], {})


def test_bom_crlf_inputs(tmp_path, monkeypatch):
    path = tmp_path / "input"
    path.write_bytes(b'\xef\xbb\xbf{"type":"string"}\r\n')
    assert extract.read_schema(path) == {"type": "string"}
    monkeypatch.setattr(runner, "PROMPTS_DIR", tmp_path)
    path.write_bytes(b"\xef\xbb\xbf{{SOURCE}}\r\n")
    assert runner.load_prompt("input", source="x") == "x\n"
    assert extract.read_source(path) == "{{SOURCE}}\n"
    path.write_bytes(b"\xef\xbb\xbf")
    with pytest.raises(NoInput):
        extract.read_source(path)


def test_golden_ids_checked_before_hashing(tmp_path):
    (tmp_path / "commit").mkdir()
    path = tmp_path / "commit" / "cases.json"
    rows = [{"id": str(i)} for i in range(20)]
    path.write_text(json.dumps(rows), encoding="utf-8-sig")
    assert regression._load_cases(tmp_path, "commit") == rows
    rows[0]["id"] = []
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SchemaFail):
        regression._load_cases(tmp_path, "commit")


@pytest.mark.parametrize("args", [
    ["bench", "--sizes", "abc"], ["bench", "--sizes", ","],
    ["bench", "--sizes", "1,0"], ["bench", "-n", "0"],
    ["test", "--gate", "nan"], ["bench", "--gate", "101"],
])
def test_invalid_cli_before_work(args, capsys):
    with patch("poom.runner.health", side_effect=AssertionError), \
            patch("poom.regression._load_previous", side_effect=AssertionError):
        assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "SCHEMA_FAIL"


@pytest.mark.parametrize("labels", ["a,b\nc", "a," + "b" * 129])
def test_auto_router_requires_usable_labels(tmp_path, labels):
    path = tmp_path / "doc"
    path.write_bytes(b"x" * router.MIN_DELEGATE_BYTES)
    row = router.decide("classify", path, labels=labels, mode="auto",
                        log_path=tmp_path / "route")
    assert row["action"] == "DIRECT"


@pytest.mark.parametrize("data", [{"eval_duration": None}, {"eval_count": "bad"},
                                  {"prompt_eval_count": -1}])
def test_malformed_metrics_are_transport_errors(data):
    with patch.object(runner.requests, "post") as post:
        post.return_value.json.return_value = {"response": "{}", **data}
        with pytest.raises(OllamaDown):
            runner.call("x", {})


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "[1e999]"])
def test_invalid_model_numbers(raw):
    with patch.object(runner.requests, "post") as post:
        post.return_value.json.return_value = {"response": raw}
        assert not runner.call("x", {}).parse_ok


def test_mixed_log_preserves_valid_neighbors(tmp_path):
    path = tmp_path / "log"
    now = dt.datetime.now(dt.timezone.utc)
    row = {"timestamp": now.isoformat(), "worker": "extract"}
    line = json.dumps(row).encode() + b"\r\n"
    path.write_bytes(b"\xef\xbb\xbf" + line + b"\xff\n" +
                     b'{"timestamp":"2020-01-01T00:00:00"}\n' + line)
    assert observability.load_recent(path=path, now=now) == [row, row]


def test_malformed_metrics_do_not_break_reports(tmp_path):
    path = tmp_path / "log"
    rows = [{"timestamp": observability.now_iso(), "worker": "extract",
             "latency_ms": val, "attempts": count, "event_id": [],
             "failure_modes": None, "model": {}, "prompt_tokens": None}
            for val, count in [(None, None), (10, 1)]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert observability.summarize(rows, rows)[0]["latency_mean_ms"] == 10
    assert audit.build(7, path, path, path)["calls"]["total"] == 2


def test_model_decoder_recursion_error():
    with patch.object(runner.requests, "post") as post, \
            patch.object(runner.json, "loads", side_effect=RecursionError):
        post.return_value.json.return_value = {"response": "[]"}
        assert not runner.call("x", {}).parse_ok


@pytest.mark.parametrize("wall_ms", [0, 12])
def test_bench_relative_output_is_valid_json(tmp_path, monkeypatch, wall_ms):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "health", lambda: ["test"])
    result = runner.Result(parse_ok=True, obj={"message": "fix a broken test", "confidence": 1},
                           wall_ms=wall_ms, gen_ms=0, prefill_ms=0, gen_tokens=1,
                           prompt_tokens=3, num_ctx=4096)
    with patch.object(runner, "call", return_value=result):
        assert bench.run(n=1, sizes_kb=(1,), model="test", out_path="result.json") == 0
    with open("result.json", encoding="utf-8") as fh:
        assert json.load(fh, parse_constant=pytest.fail)["breakeven_kb"] is None


@pytest.mark.parametrize("command", ["stats", "audit"])
def test_unrepresentable_window(command, capsys):
    with patch.object(observability, "load_jsonl", side_effect=AssertionError):
        assert cli.main([command, "--days", "9999999999"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "SCHEMA_FAIL"


def test_deeply_nested_regression_files_follow_invalid_json_handling(tmp_path):
    (tmp_path / "commit").mkdir()
    path = tmp_path / "commit" / "cases.json"
    path.write_bytes(b"[" * 10000 + b"]" * 10000)
    with pytest.raises(SchemaFail):
        regression._load_cases(tmp_path, "commit")
    assert regression._load_previous(path) == {}


def test_atomic_save_failure_keeps_previous_and_removes_temp(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_bytes(b"{}")
    with patch.object(regression.os, "replace", side_effect=OSError):
        with pytest.raises(OSError):
            regression._save(path, {"new": True})
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"{}"


@pytest.mark.parametrize("case", [
    {"input": None, "expected": {}},
    {"input": "diff", "expected": []},
    {"input": "diff", "expected": {"prefixes": [1]}},
    {"input": "diff", "expected": {"contains": "feature"}},
])
def test_invalid_golden_commit_never_uses_live_diff_or_worker(case):
    with patch.object(regression.commit, "run", side_effect=AssertionError):
        with pytest.raises(ValueError):
            regression._run_case("commit", case, "test")


@pytest.mark.parametrize("labels", ["yes,no", [1, "no"], None])
def test_non_list_or_non_string_golden_labels(labels):
    with pytest.raises(SchemaFail):
        regression.classify.normalize_labels(labels)


def test_golden_extract_boolean_is_not_number():
    case = {"input": "x", "schema": {"type": "object"}, "expected": {"flag": 1}}
    with patch.object(extract, "run", return_value=({"flag": True}, 1)):
        assert regression._run_case("extract", case, "test") == (False, 1)


def test_schema_rejects_non_json_constant(tmp_path):
    path = tmp_path / "schema"
    path.write_bytes(b'{"const": [NaN]}')
    with pytest.raises(SchemaFail):
        extract.read_schema(path)


@pytest.mark.parametrize("endpoint", ["generate", "health", "metadata"])
def test_deep_ollama_envelope(endpoint):
    with patch.object(runner.requests, "get") as get, \
            patch.object(runner.requests, "post") as post, \
            patch.object(runner, "_RUNTIME_CACHE", {}):
        get.return_value.json.side_effect = RecursionError
        post.return_value.json.side_effect = RecursionError
        if endpoint == "metadata":
            assert runner.runtime_metadata("test") == {"model": "test"}
        else:
            with pytest.raises(OllamaDown):
                if endpoint == "health":
                    runner.health()
                else:
                    runner.call("x", {})


@pytest.mark.parametrize("bad_rate", [10**400, float("inf"), True, 120])
def test_invalid_baseline_rate_does_not_affect_other_workers(tmp_path, bad_rate):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"rates": {"commit": bad_rate, "extract": 95}}),
                    encoding="utf-8")
    with patch.object(regression, "_load_cases", return_value=[{"id": "x"}]), \
            patch.object(regression, "_run_case", return_value=(True, 1)):
        assert regression.run(only="commit", last_path=path, model="test") == 0
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["workers"]["commit"]["delta"] is None
    assert result["rates"] == {"commit": 100, "extract": 95}


def test_unpaired_surrogate_in_schema_fails_before_inference(tmp_path):
    source = tmp_path / "input"
    source.write_bytes(b"example")
    schema = tmp_path / "schema"
    schema.write_bytes(br'{"properties":{"\ud800":{"type":"string"}}}')
    with patch.object(observability, "record"), \
            patch.object(runner, "run_with_retries", side_effect=AssertionError), \
            pytest.raises(SchemaFail):
        extract.run(source, schema)
    schema.write_bytes(br'{"const":"\ud83d\ude00"}')
    assert extract.read_schema(schema) == {"const": "\U0001f600"}
