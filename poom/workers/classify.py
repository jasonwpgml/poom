"""Closed-set single-label classification, including recall-biased screening."""

import json

from poom import observability, runner, validators
from poom.errors import Escalate, NoInput, SchemaFail
from poom.workers.extract import read_source


SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["label", "confidence"],
    "additionalProperties": False,
}


def normalize_labels(labels):
    if isinstance(labels, str):
        raise SchemaFail("labels must be a collection of strings")
    try:
        labels = list(labels)
    except TypeError:
        raise SchemaFail("labels must be a collection of strings")
    if not all(isinstance(label, str) for label in labels):
        raise SchemaFail("labels must be strings")
    cleaned = [label.strip() for label in labels if label.strip()]
    folded = [label.casefold() for label in cleaned]
    if len(cleaned) < 2:
        raise SchemaFail("at least two non-empty labels are required")
    if len(set(folded)) != len(folded):
        raise SchemaFail("labels must be unique ignoring case")
    if any("\n" in label or "\r" in label or len(label) > 128 for label in cleaned):
        raise SchemaFail("labels must be single-line strings of at most 128 characters")
    return cleaned


def run(path, labels, bias=None, threshold=None, model=None):
    state = {}

    def operation():
        source = read_source(path)
        state["input_size"] = len(source.encode("utf-8", errors="replace"))
        normalized = normalize_labels(labels)
        state["prompt_hash"] = runner.prompt_fingerprint(
            "classify.txt", "classify_fewshot.txt", "classify_correction.txt",
            "classify_recall.txt")
        state["schema_hash"] = observability.fingerprint(SCHEMA)
        state["labels_hash"] = observability.fingerprint(normalized)
        recall = bias == "recall"
        if bias not in (None, "recall"):
            raise SchemaFail("unsupported classification bias")
        cutoff = (0.85 if recall else 0.70) if threshold is None else threshold
        if not (0.0 <= cutoff <= 1.0):
            raise SchemaFail("threshold must be between 0 and 1")

        lookup = {label.casefold(): label for label in normalized}
        labels_text = json.dumps(normalized, ensure_ascii=False)
        bias_text = runner.load_prompt(
            "classify_recall.txt",
            first_label=json.dumps(normalized[0], ensure_ascii=False), threshold=cutoff)
        if not recall:
            bias_text = "Choose the single best-supported label."

        def build_prompt(text, extra):
            return runner.load_prompt("classify.txt", labels=labels_text,
                                      bias=bias_text, fewshot=extra, source=text)

        def validate(obj):
            errs = validators.schema_errors(obj, SCHEMA)
            if not errs:
                errs.extend(validators.classify_errors(obj, normalized))
            return errs

        def merge(parts):
            canonical = [lookup[item["label"].strip().casefold()] for item in parts]
            if recall and normalized[0] in canonical:
                selected = normalized[0]
                confidence = max(item["confidence"]
                                 for item, label in zip(parts, canonical)
                                 if label == selected)
            elif len(set(canonical)) == 1:
                selected = canonical[0]
                confidence = min(item["confidence"] for item in parts)
            else:
                selected = normalized[0] if recall else canonical[0]
                confidence = 0.0
            return {"label": selected, "confidence": confidence}

        fewshot = runner.load_prompt(
            "classify_fewshot.txt",
            first_label=json.dumps(normalized[0], ensure_ascii=False),
            second_label=json.dumps(normalized[-1], ensure_ascii=False))
        correction = runner.load_prompt("classify_correction.txt", labels=labels_text)
        obj, attempts = runner.run_with_retries(
            build_prompt, SCHEMA, validate, source, fewshot, correction,
            merge=merge, model=model, num_predict=96, state=state)
        obj["label"] = lookup[obj["label"].strip().casefold()]
        state["confidence"] = obj["confidence"]

        if recall:
            if obj["label"] != normalized[0] and obj["confidence"] < cutoff:
                raise Escalate("exclusion confidence below %.2f" % cutoff)
        elif obj["confidence"] < cutoff:
            raise Escalate("classification confidence below %.2f" % cutoff)
        return obj, attempts

    return observability.invoke("classify", state, operation)
