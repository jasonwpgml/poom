"""Schema-bound extraction whose string leaves must quote the source exactly."""

import json

from poom import observability, runner, validators
from poom.errors import NoInput, SchemaFail


def read_source(path):
    try:
        with open(path, encoding="utf-8-sig") as fh:
            source = fh.read()
    except (OSError, UnicodeError):
        raise NoInput("unable to read input document")
    if not source:
        raise NoInput("input document is empty")
    return source


def read_schema(path):
    try:
        with open(path, encoding="utf-8-sig") as fh:
            schema = json.load(fh, parse_float=validators.finite_float,
                               parse_constant=validators.finite_float)
        # JSON escapes can introduce lone surrogates even in a UTF-8 file.
        json.dumps(schema, ensure_ascii=False).encode("utf-8")
    except (OSError, UnicodeError, ValueError, RecursionError):
        raise SchemaFail("schema file is not a valid JSON document")
    if not isinstance(schema, dict) or not schema:
        raise SchemaFail("schema must be a non-empty JSON object")
    definition_errs = validators.schema_definition_errors(schema)
    if definition_errs:
        raise SchemaFail("; ".join(definition_errs))
    return schema


def _merge_values(values, schema, path="$"):
    present = [value for value in values if value is not None]
    if not present:
        return None
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind == "object" or all(isinstance(value, dict) for value in present):
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        keys = []
        for value in present:
            for key in value:
                if key not in keys:
                    keys.append(key)
        return {key: _merge_values([value.get(key) for value in present],
                                   props.get(key, {}), "%s.%s" % (path, key))
                for key in keys}
    if kind == "array" or all(isinstance(value, list) for value in present):
        merged = []
        for value in present:
            for item in value:
                if not any(validators.json_equal(item, old) for old in merged):
                    merged.append(item)
        return merged
    nonempty = [value for value in present if value != ""]
    unique = []
    for value in nonempty:
        if not any(validators.json_equal(value, old) for old in unique):
            unique.append(value)
    if len(unique) == 1:
        return unique[0]
    if not unique:
        return present[0]
    raise ValueError("conflicting scalar values at %s" % path)


def run(path, schema_path, model=None):
    state = {}

    def operation():
        source = read_source(path)
        state["input_size"] = len(source.encode("utf-8", errors="replace"))
        schema = read_schema(schema_path)
        state["prompt_hash"] = runner.prompt_fingerprint(
            "extract.txt", "extract_fewshot.txt", "extract_correction.txt")
        state["schema_hash"] = observability.fingerprint(schema)
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))

        def build_prompt(text, extra):
            return runner.load_prompt("extract.txt", schema=schema_text,
                                      fewshot=extra, source=text)

        def validate(obj):
            return validators.extract_errors(obj, schema, source)

        fewshot = runner.load_prompt("extract_fewshot.txt")
        correction = runner.load_prompt("extract_correction.txt")
        result = runner.run_with_retries(
            build_prompt, schema, validate, source, fewshot, correction,
            merge=lambda parts: _merge_values(parts, schema),
            validate_chunk=lambda obj, chunk: validators.extract_errors(obj, schema, chunk),
            model=model, num_predict=512, state=state)
        return result

    return observability.invoke("extract", state, operation)
