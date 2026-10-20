# Poom experiment data

Measurements and regression sets behind the numbers in the [README](../README.md).
All files here are licensed under [CC BY 4.0](LICENSE): you may copy, adapt and
redistribute them, including commercially, **as long as you credit the source**
(see [How to cite](#how-to-cite)).

## Contents

| Path | What it is | Format |
|---|---|---|
| [`phase0/bench-phase0.json`](phase0/bench-phase0.json) | Phase 0 run: 100 commit-message calls to `qwen2.5-coder:14b` (Q4_K_M) through Ollama, plus a prefill scaling curve at 1, 5, 20 and 50 KB inputs | JSON |
| [`../poom/golden/commit/cases.json`](../poom/golden/commit/cases.json) | 20 synthetic staged diffs with accepted Conventional Commit types and required keywords | JSON |
| [`../poom/golden/extract/cases.json`](../poom/golden/extract/cases.json) | 20 synthetic documents, schemas and exact expected extractions | JSON |
| [`../poom/golden/classify/cases.json`](../poom/golden/classify/cases.json) | 20 synthetic texts, label sets and expected labels | JSON |

The golden sets ship inside the package because `poom test` runs them. Every
input is invented for the test; none comes from real users or third-party text.

## `bench-phase0.json` fields

| Field | Meaning |
|---|---|
| `model`, `host`, `n` | Ollama model, server and number of calls |
| `elapsed_s` | Total wall time of the run |
| `parse_rate`, `schema_rate`, `validator_rate` | % of calls whose output parsed as JSON, matched the schema, and passed the commit-message rule (10-72 chars, one line) |
| `latency_mean_ms`, `latency_p95_ms` | Per-call wall latency |
| `failure_modes` | Count of validator failures by field (`message` = longer than 72 chars) |
| `prefill_curve[]` | For each input size `kb`: `num_ctx`, `prompt_tokens`, `prefill_ms`, `wall_ms` |
| `fit_wall`, `fit_prefill` | Linear fit `t(S) = a_s + b_s_per_kb * S` in seconds |
| `breakeven_kb` | Input size where fixed cost equals marginal cost (delegation threshold estimate) |
| `tokens_per_kb` | Average prompt tokens per KB of input |

Headline results: schema pass 100/100, validator pass 72/100 (100% with two
few-shot examples), mean latency 6.6 s, break-even about 11.6 KB.

## Reproducing

```bash
ollama pull qwen2.5-coder:14b
pip install -e .
poom bench -n 100 --sizes 1,5,20,50     # Phase 0
poom test                               # Phase 2 golden sets
```

Hardware and Ollama version affect latency; pass rates should be close.

## How to cite

Credit is required for any reuse of this data. Use GitHub's **Cite this
repository** button (from [`CITATION.cff`](../CITATION.cff)), or:

> Jason (@jasonwpgml). *Poom: validated local LLM workers for token-efficient
> delegation from coding agents*, experiment data. https://github.com/jasonwpgml/poom

```bibtex
@software{poom2026,
  author  = {Jason (jasonwpgml)},
  title   = {Poom: validated local LLM workers for token-efficient delegation from coding agents},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/jasonwpgml/poom},
  license = {Apache-2.0 (code), CC-BY-4.0 (data)}
}
```
