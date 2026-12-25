"""Validators.

Two layers, kept separate on purpose:

  schema_errors()  — structural conformance to a (subset of) JSON Schema.
                     This is what `poom bench` gates on.
  worker-specific  — semantic checks a schema cannot express (length bounds,
                     no code fences, values must exist in the source text).

A worker without a code-decidable validator does not get built.
"""

import math
import re

_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _is_number(value):
    """A JSON number: int or finite float. NaN/Infinity are not JSON values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def json_equal(left, right):
    """JSON equality. Unlike Python's ==, true/false never equal 1/0."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left)
    return left == right


def _type_ok(value, want):
    if want == "number":
        return _is_number(value)
    if want == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if want == "boolean":
        return isinstance(value, bool)
    py = _TYPES.get(want)
    if py is None:
        return True  # unknown type keyword: not our job to police
    if py is not bool and isinstance(value, bool):
        return False
    return isinstance(value, py)


def schema_errors(value, schema, path="$"):
    """Return a list of human-readable violations. Empty list == conforms.

    Supports the subset we actually use: type, properties, required, items,
    enum, additionalProperties, minimum/maximum, minLength/maxLength.
    """
    errs = []
    if schema is True:
        return errs
    if schema is False:
        return ["%s: rejected by false schema" % path]
    if not isinstance(schema, dict):
        return ["%s: invalid schema node" % path]

    want = schema.get("type")
    if want:
        wants = want if isinstance(want, list) else [want]
        if not any(_type_ok(value, w) for w in wants):
            errs.append("%s: expected %s, got %s" % (path, "/".join(wants), type(value).__name__))
            return errs

    if "enum" in schema and not any(json_equal(value, item)
                                    for item in schema["enum"]):
        errs.append("%s: value not in enum" % path)
    if "const" in schema and not json_equal(value, schema["const"]):
        errs.append("%s: does not match const" % path)

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append("%s: shorter than minLength" % path)
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append("%s: longer than maxLength" % path)
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errs.append("%s: does not match pattern" % path)

    if _is_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append("%s: below minimum" % path)
        if "maximum" in schema and value > schema["maximum"]:
            errs.append("%s: above maximum" % path)
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errs.append("%s: not above exclusiveMinimum" % path)
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errs.append("%s: not below exclusiveMaximum" % path)

    if isinstance(value, dict):
        props = schema.get("properties", {})
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errs.append("%s: fewer than minProperties" % path)
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errs.append("%s: more than maxProperties" % path)
        for key in schema.get("required", []):
            if key not in value:
                errs.append("%s: missing required key %r" % (path, key))
        additional = schema.get("additionalProperties", True)
        for key in value:
            if key not in props:
                if additional is False:
                    errs.append("%s: unexpected property" % path)
                elif isinstance(additional, (dict, bool)):
                    errs.extend(schema_errors(value[key], additional,
                                              "%s.%s" % (path, key)))
        for key, sub in props.items():
            if key in value:
                errs.extend(schema_errors(value[key], sub, "%s.%s" % (path, key)))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append("%s: fewer than minItems" % path)
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append("%s: more than maxItems" % path)
        if schema.get("uniqueItems") is True:
            for index, item in enumerate(value):
                if any(json_equal(item, earlier) for earlier in value[:index]):
                    errs.append("%s: duplicate item" % path)
                    break
        if isinstance(schema.get("items"), (dict, bool)):
            for i, item in enumerate(value):
                errs.extend(schema_errors(item, schema["items"], "%s[%d]" % (path, i)))

    return errs


def conforms(value, schema):
    return not schema_errors(value, schema)


_SCHEMA_KEYWORDS = {
    "$schema", "title", "description", "default", "examples",
    "type", "properties", "required", "items", "enum", "const",
    "additionalProperties", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minLength", "maxLength", "pattern", "minItems",
    "maxItems", "uniqueItems", "minProperties", "maxProperties",
}
_SCHEMA_TYPES = {"object", "array", "string", "number", "integer",
                 "boolean", "null"}
_COUNT_KEYWORDS = ("minLength", "maxLength", "minItems", "maxItems",
                   "minProperties", "maxProperties")
_BOUND_KEYWORDS = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")


def schema_definition_errors(schema, path="$schema"):
    """Reject schema features the dependency-free validator cannot enforce."""
    if isinstance(schema, bool):
        return []
    if not isinstance(schema, dict):
        return ["%s: schema node must be an object or boolean" % path]
    errs = []
    for keyword in schema:
        if keyword not in _SCHEMA_KEYWORDS:
            errs.append("%s: unsupported keyword %r" % (path, keyword))
    want = schema.get("type")
    wants = want if isinstance(want, list) else [want] if want is not None else []
    if any(not isinstance(item, str) or item not in _SCHEMA_TYPES for item in wants):
        errs.append("%s: unsupported type" % path)
    if "enum" in schema and not isinstance(schema["enum"], list):
        errs.append("%s.enum: must be an array" % path)
    # A mistyped constraint would either crash the validator after the model
    # call or be silently skipped, so it is rejected up front instead.
    for keyword in _COUNT_KEYWORDS:
        if keyword in schema and not (
                isinstance(schema[keyword], int)
                and not isinstance(schema[keyword], bool) and schema[keyword] >= 0):
            errs.append("%s.%s: must be a non-negative integer" % (path, keyword))
    for keyword in _BOUND_KEYWORDS:
        if keyword in schema and not _is_number(schema[keyword]):
            errs.append("%s.%s: must be a finite number" % (path, keyword))
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        errs.append("%s.uniqueItems: must be a boolean" % path)
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        errs.append("%s.properties: must be an object" % path)
    else:
        for key, child in props.items():
            errs.extend(schema_definition_errors(child, "%s.properties.%s" % (path, key)))
    if "items" in schema:
        errs.extend(schema_definition_errors(schema["items"], path + ".items"))
    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, (dict, bool)):
        errs.append("%s.additionalProperties: must be an object or boolean" % path)
    elif isinstance(additional, dict):
        errs.extend(schema_definition_errors(additional, path + ".additionalProperties"))
    if "required" in schema and not (
            isinstance(schema["required"], list)
            and all(isinstance(item, str) for item in schema["required"])):
        errs.append("%s.required: must be an array of strings" % path)
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (TypeError, re.error):
            errs.append("%s.pattern: invalid regular expression" % path)
    return errs


# --- worker-level validators -------------------------------------------------

COMMIT_MIN = 10
COMMIT_MAX = 72
_BAD_PREFIX = ("`", '"', "'", "```")


def commit_errors(obj):
    """Semantic checks for `poom commit`. Returns list of violations."""
    errs = []
    msg = obj.get("message")
    if not isinstance(msg, str):
        return ["message: not a string"]
    if "\n" in msg or "\r" in msg:
        errs.append("message: contains a newline")
    stripped = msg.strip()
    if stripped.startswith(_BAD_PREFIX):
        errs.append("message: starts with a quote/backtick (model imitated a code block)")
    if not (COMMIT_MIN <= len(stripped) <= COMMIT_MAX):
        errs.append("message: length %d outside %d..%d" % (len(stripped), COMMIT_MIN, COMMIT_MAX))
    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        errs.append("confidence: not a number")
    elif not (0.0 <= conf <= 1.0):
        errs.append("confidence: outside 0..1")
    return errs


def classify_errors(obj, labels):
    """Validate classifier structure and normalize only for comparison."""
    errs = []
    if not isinstance(obj, dict):
        return ["$: not an object"]
    label = obj.get("label")
    if not isinstance(label, str):
        errs.append("label: not a string")
    else:
        allowed = {item.strip().casefold() for item in labels}
        if label.strip().casefold() not in allowed:
            errs.append("label: not in allowed labels")
    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        errs.append("confidence: not a number")
    elif not (0.0 <= conf <= 1.0):
        errs.append("confidence: outside 0..1")
    return errs


def _string_locations(value, path="$", out=None):
    """Collect string leaves as (path, value), without formatting their values."""
    if out is None:
        out = []
    if isinstance(value, str):
        out.append((path, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            _string_locations(item, "%s.%s" % (path, key), out)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _string_locations(item, "%s[%d]" % (path, index), out)
    return out


def extract_errors(obj, schema, source):
    """Validate schema and require every output string to occur in the source."""
    errs = schema_errors(obj, schema)
    if errs:
        return errs
    for path, value in _string_locations(obj):
        if not value:
            errs.append("%s: empty strings are not extractable evidence" % path)
        elif value not in source:
            errs.append("%s: string is not a literal source substring" % path)
    return errs
