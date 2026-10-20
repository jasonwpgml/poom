# Poom

**English** · [한국어](README.ko.md)

**Validated local LLM workers that let coding agents (Claude Code, Codex) delegate small, checkable tasks to a local Ollama model without loading the source text into their own context.**

Poom is a Python CLI around a local model (default `qwen2.5-coder:14b` on [Ollama](https://ollama.com)). It does three narrow jobs, and every result is checked by code before it is printed:

| Worker | What it does | Code check |
|---|---|---|
| `poom commit` | Drafts a Conventional Commit message from staged changes | 10-72 chars, one line, no leading quote or backtick |
| `poom extract` | Pulls fields out of a document into a JSON Schema | Schema match, and every string must appear word-for-word in the source |
| `poom classify` | Picks one label from a closed set | Exact match against the allowed labels |

**Rule 0: input text never goes to stdout.** The calling agent only sees the validated, structured result, so a 30 KB document costs it a few hundred tokens instead of thousands.

## Why

Coding agents spend a large share of their context on reading files they only need one fact from. Poom moves that reading to a local model and makes the hand-off safe:

- **Deterministic contract.** Exit codes `0` OK, `2` SCHEMA_FAIL, `3` ESCALATE (low confidence), `4` NO_INPUT, `5` OLLAMA_DOWN. Anything but `0` means the agent does the work itself.
- **Fixed retry policy.** Few-shot prompt first, then a worker-specific correction, then split-and-merge. The same prompt is never resent.
- **Regression gates.** 20 golden cases per worker; `poom test` fails if a worker drops below 90% or falls 10 points from the last baseline.
- **Source-free logs.** `~/.poom/log.jsonl` records sizes, latency, model digest and failure mode, never the text.
- **Shadow router.** `poom route` recommends delegation only for staged commits or 20-50 KB extraction/classification with an explicit schema or label set, and by default only records the recommendation.

## Quick start

```bash
ollama pull qwen2.5-coder:14b
git clone https://github.com/jasonwpgml/poom
python -m pip install -e ./poom

poom commit                                   # draft a message for staged changes
poom extract report.txt --schema report.schema.json
poom classify abstract.txt --labels include,exclude
poom test                                     # golden-set regression check
poom bench -n 100 --sizes 1,5,20,50           # reproduce the Phase 0 benchmark
```

Requires Python 3.9+ and `requests`. Environment variables: `POOM_MODEL`, `POOM_HOST`, `POOM_TIMEOUT`, `POOM_MAX_CTX`, `POOM_KEEP_ALIVE`, `POOM_LOG`, `POOM_FEEDBACK`, `POOM_ROUTER_LOG`, `POOM_ROUTER_MODE`.

Pinned wheels are attached to [GitHub Releases](https://github.com/jasonwpgml/poom/releases); their hashes are in [`RELEASES.sha256`](RELEASES.sha256).

### Use it from an agent

[`skills/poom-router/SKILL.md`](skills/poom-router/SKILL.md) is a ready-made skill for Claude Code and Codex: run `poom route`, obey `action`, accept a result only on exit 0, fall back otherwise.

## Results

Measured with `qwen2.5-coder:14b` (Q4_K_M) on Ollama. Raw data and field definitions: [`experiments/`](experiments/README.md).

**Phase 0, 100 commit-message calls**

| Metric | Value |
|---|---|
| JSON parse rate | 100% (100/100) |
| Schema pass rate | 100% (100/100) |
| Validator pass rate | 72% (72/100), 100% (30/30) with two few-shot examples |
| Latency mean / p95 | 6.6 s / 7.3 s |

The only failure mode was messages over 72 characters (max 83). Two few-shot examples brought the max down to 69.

**Prefill scaling**

| Input | Prompt tokens | Prefill | Wall time |
|---|---|---|---|
| 1 KB | 546 | 126 ms | 6.2 s |
| 5 KB | 1,890 | 135 ms | 6.2 s |
| 20 KB | 7,047 | 236 ms | 8.0 s |
| 50 KB | 17,419 | 829 ms | 23.2 s |

Wall-time model `t(S) = 4.13 s + 0.357 s/KB × S`; break-even about 11.6 KB. Prefill is cheap; fixed generation time and long-context decode slow-down dominate.

**Phase 2 golden sets (2026-08-26):** commit 20/20, extract 20/20, classify 20/20.

## Project layout

```
poom/
  cli.py           argument parsing and dispatch
  runner.py        Ollama calls and the shared retry policy
  validators.py    JSON Schema subset checker and per-worker validators
  bench.py         Phase 0 benchmark
  regression.py    golden-set runner and regression gates
  observability.py source-free JSONL logs and stats
  router.py        deterministic shadow/auto router
  audit.py         source-free improvement report for a stronger agent
  prompts/         prompts, kept out of code
  workers/         commit / extract / classify
  golden/          20 cases per worker (CC BY 4.0)
experiments/       benchmark data (CC BY 4.0)
skills/poom-router agent skill
tests/             unit tests that do not call the model
```

## Using Poom in your own work

You are welcome to use, modify and redistribute Poom, commercially or not. Code is under the [Apache License 2.0](LICENSE) and the experiment data under [CC BY 4.0](experiments/LICENSE). **Both require credit:**

- Keep the [`NOTICE`](NOTICE) file with any copy or derivative work.
- Credit the project wherever you use the code or data (README, docs, paper, blog post, benchmark table, dataset card):

  > Built on [Poom](https://github.com/jasonwpgml/poom) by Jason ([@jasonwpgml](https://github.com/jasonwpgml)).

- To cite it in a paper, use GitHub's **Cite this repository** button ([`CITATION.cff`](CITATION.cff)) or the BibTeX in [`experiments/README.md`](experiments/README.md#how-to-cite).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Code [Apache-2.0](LICENSE), data [CC BY 4.0](experiments/LICENSE) © 2026 Jason ([@jasonwpgml](https://github.com/jasonwpgml)). See [NOTICE](NOTICE).
