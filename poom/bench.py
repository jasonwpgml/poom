"""Phase 0 — instrumentation.

Answers two questions before any worker gets built:

  1. Does this model actually hold a schema? (gate: >= 90% schema pass)
  2. How does prefill scale with input size, i.e. from what file size on is
     delegating cheaper than the upper agent reading the file itself?

Nothing here prints model input. Only metrics.
"""

import json
import math
import os
import random
import statistics
import time

from poom import runner, validators
from poom.errors import OllamaDown, SchemaFail

SCHEMA = {
    "type": "object",
    "properties": {
        "message": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["message", "confidence"],
}

DEFAULT_SIZES_KB = (1, 5, 20, 50)

_AREAS = [
    ("api/auth.py", "session token", "expiry check", "fix"),
    ("core/cache.py", "lru cache", "eviction bug", "fix"),
    ("cli/parser.py", "argument parser", "--verbose flag", "feat"),
    ("db/migrate.py", "migration runner", "rollback path", "fix"),
    ("web/router.js", "route table", "trailing slash", "fix"),
    ("lib/retry.go", "retry loop", "exponential backoff", "feat"),
    ("tests/test_io.py", "io tests", "temp file cleanup", "test"),
    ("docs/setup.md", "setup guide", "docker steps", "docs"),
    ("build/pack.sh", "packaging script", "arm64 target", "build"),
    ("ui/table.tsx", "data table", "column sorting", "feat"),
]


def _synthetic_diff(rng, target_bytes=900):
    """A plausible staged diff. Deterministic per seed; never read by a human."""
    path, thing, detail, _kind = rng.choice(_AREAS)
    head = "diff --git a/%s b/%s\nindex %07x..%07x 100644\n--- a/%s\n+++ b/%s\n" % (
        path, path, rng.randrange(16 ** 7), rng.randrange(16 ** 7), path, path)
    body = ["@@ -%d,%d +%d,%d @@\n" % (rng.randrange(1, 200), 8, rng.randrange(1, 200), 10)]
    verbs = ["compute", "resolve", "normalize", "flush", "encode", "collect", "verify"]
    body.append("-    # %s handling for %s\n" % (thing, detail))
    body.append("+    # %s handling for %s, rewritten\n" % (thing, detail))
    while sum(len(x) for x in body) < target_bytes:
        v = rng.choice(verbs)
        n = rng.randrange(2, 90)
        body.append("-    %s_%s(ctx, limit=%d)\n" % (v, thing.split()[0], n))
        body.append("+    %s_%s(ctx, limit=%d, %s=True)\n" % (v, thing.split()[0], n * 2,
                                                              detail.split()[0]))
    return head + "".join(body)


def _filler(rng, nbytes):
    """Code-shaped filler of an exact byte size, for prefill scaling."""
    out = []
    total = 0
    i = 0
    while total < nbytes:
        i += 1
        line = "    result_%d = transform(record[%d], mode=%r, retries=%d)\n" % (
            i, rng.randrange(999), rng.choice(["strict", "lenient", "audit"]),
            rng.randrange(5))
        out.append(line)
        total += len(line)
    text = "".join(out)
    return text[:nbytes]


def _build_prompt(diff, fewshot=""):
    return runner.load_prompt("commit.txt", diff=diff, fewshot=fewshot)


def _pct(n, total):
    return 100.0 * n / total if total else 0.0


def _p95(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def _failure_keys(why):
    """One key per distinct violation, with the varying numbers folded out.

    "message: length 81 outside 10..72" and "... 76 ..." are the same failure
    mode and must land in the same bucket.
    """
    keys = []
    for part in (why or "?").split("; "):
        norm = "".join("N" if ch.isdigit() else ch for ch in part)
        while "NN" in norm:
            norm = norm.replace("NN", "N")
        keys.append(norm.strip()[:60] or "?")
    return keys


def _fit(xs, ys):
    """Least squares y = a + b*x."""
    n = len(xs)
    if n < 2:
        return (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return my - b * mx, b


def reliability(n, model, seed=0, fewshot=False):
    """N calls, one prompt template, one schema, N different inputs."""
    rng = random.Random(seed)
    inputs = [_synthetic_diff(rng) for _ in range(n)]
    shots = runner.load_prompt("commit_fewshot.txt") if fewshot else ""
    rows = []
    print("running %d calls against %s%s ..." % (
        n, model or runner.MODEL, " [few-shot]" if fewshot else ""))
    for i, diff in enumerate(inputs, 1):
        res = runner.call(_build_prompt(diff, shots), SCHEMA, model=model)
        schema_ok = res.parse_ok and validators.conforms(res.obj, SCHEMA)
        val_errs = validators.commit_errors(res.obj) if schema_ok else ["schema failed"]
        msg = res.obj.get("message") if isinstance(res.obj, dict) else None
        rows.append({
            "msg_len": len(msg.strip()) if isinstance(msg, str) else None,
            "confidence": res.obj.get("confidence") if isinstance(res.obj, dict) else None,
            "parse_ok": res.parse_ok,
            "schema_ok": schema_ok,
            "valid_ok": schema_ok and not val_errs,
            "why": "" if (schema_ok and not val_errs) else (
                "no-json" if not res.parse_ok else "; ".join(val_errs)),
            "wall_ms": res.wall_ms,
            "prefill_ms": res.prefill_ms,
            "gen_ms": res.gen_ms,
            "prompt_tokens": res.prompt_tokens,
            "gen_tokens": res.gen_tokens,
        })
        if i % 10 == 0:
            print("  %3d/%d  schema %.0f%%" % (
                i, n, _pct(sum(r["schema_ok"] for r in rows), i)))
    return rows


def prefill_curve(sizes_kb, model, reps=3, seed=7):
    rng = random.Random(seed)
    out = []
    for kb in sizes_kb:
        diff = _filler(rng, kb * 1024)
        prompt = _build_prompt(diff)
        ctx = runner.auto_num_ctx(prompt)
        runner.call(prompt, SCHEMA, model=model, num_ctx=ctx, num_predict=32)  # warm
        walls, prefills, toks = [], [], []
        for _ in range(reps):
            res = runner.call(prompt, SCHEMA, model=model, num_ctx=ctx)
            walls.append(res.wall_ms)
            prefills.append(res.prefill_ms)
            toks.append(res.prompt_tokens)
        out.append({
            "kb": kb,
            "num_ctx": ctx,
            "prompt_tokens": int(statistics.median(toks)),
            "prefill_ms": statistics.median(prefills),
            "wall_ms": statistics.median(walls),
        })
        print("  %2dKB  prefill %7.0f ms  wall %7.0f ms  (%d tok, ctx %d)" % (
            kb, out[-1]["prefill_ms"], out[-1]["wall_ms"],
            out[-1]["prompt_tokens"], ctx))
    return out


def _table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = ["| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + " |"
            for row in rows]
    return "\n".join([line, sep] + body)


def run(n=100, sizes_kb=DEFAULT_SIZES_KB, model=None, gate=90.0, out_path=None,
        fewshot=False):
    model = model or runner.MODEL
    sizes_kb = tuple(sizes_kb)
    # Checked before the first model call: each of these would otherwise crash
    # in the report after the whole benchmark had already been paid for.
    if n < 1:
        raise SchemaFail("calls must be at least 1")
    if not sizes_kb or any(kb < 1 for kb in sizes_kb):
        raise SchemaFail("sizes must be one or more positive integers")
    try:
        installed = runner.health()
    except OllamaDown as exc:
        print(json.dumps({"error": "OLLAMA_DOWN", "reason": exc.reason}))
        return 5
    if model not in installed:
        print(json.dumps({"error": "OLLAMA_DOWN",
                          "reason": "model %r not installed" % model}))
        return 5

    t0 = time.time()
    rows = reliability(n, model, fewshot=fewshot)
    print("\nmeasuring prefill scaling ...")
    curve = prefill_curve(sizes_kb, model)
    elapsed = time.time() - t0

    parse = sum(r["parse_ok"] for r in rows)
    schema = sum(r["schema_ok"] for r in rows)
    valid = sum(r["valid_ok"] for r in rows)
    walls = [r["wall_ms"] for r in rows]
    prefills = [r["prefill_ms"] for r in rows]
    gens = [r["gen_ms"] for r in rows]

    schema_rate = _pct(schema, n)

    print("\n=== poom bench - %s ===" % model)
    print("host %s | %d calls | %.0fs total\n" % (runner.HOST, n, elapsed))

    print(_table(["metric", "value"], [
        ["JSON parse rate", "%.1f%%  (%d/%d)" % (_pct(parse, n), parse, n)],
        ["schema pass rate", "%.1f%%  (%d/%d)" % (schema_rate, schema, n)],
        ["validator pass rate", "%.1f%%  (%d/%d)" % (_pct(valid, n), valid, n)],
        ["latency mean", "%.0f ms" % statistics.mean(walls)],
        ["latency median", "%.0f ms" % statistics.median(walls)],
        ["latency p95", "%.0f ms" % _p95(walls)],
        ["prefill mean", "%.0f ms" % statistics.mean(prefills)],
        ["generation mean", "%.0f ms" % statistics.mean(gens)],
        ["output tokens mean", "%.0f" % statistics.mean([r["gen_tokens"] for r in rows])],
    ]))

    fails = {}
    for r in rows:
        if not r["valid_ok"]:
            for key in _failure_keys(r["why"]):
                fails[key] = fails.get(key, 0) + 1
    if fails:
        print("\nfailure modes (validator level):")
        print(_table(["mode", "count"],
                     sorted([[k, v] for k, v in fails.items()], key=lambda x: -x[1])))

    lens = [r["msg_len"] for r in rows if r["msg_len"]]
    if lens:
        print("\nmessage length (chars, limit %d):" % validators.COMMIT_MAX)
        print(_table(["min", "median", "p95", "max", "over limit"],
                     [[min(lens), int(statistics.median(lens)), int(_p95(lens)), max(lens),
                       sum(1 for x in lens if x > validators.COMMIT_MAX)]]))

    print("\nprefill scaling:")
    print(_table(["input", "prompt tok", "num_ctx", "prefill ms", "wall ms", "tok/s prefill"],
                 [[("%dKB" % c["kb"]), c["prompt_tokens"], c["num_ctx"],
                   "%.0f" % c["prefill_ms"], "%.0f" % c["wall_ms"],
                   "%.0f" % (c["prompt_tokens"] / (c["prefill_ms"] / 1000.0))
                   if c["prefill_ms"] else "-"]
                  for c in curve]))

    xs = [c["kb"] for c in curve]
    a_wall, b_wall = _fit(xs, [c["wall_ms"] / 1000.0 for c in curve])
    a_pre, b_pre = _fit(xs, [c["prefill_ms"] / 1000.0 for c in curve])
    breakeven = (a_wall / b_wall) if b_wall > 0 else float("inf")
    tok_per_kb = statistics.median(
        [c["prompt_tokens"] / float(c["kb"]) for c in curve])

    print("\ncost model (wall clock):  t(S) = %.2f s + %.3f s/KB * S" % (a_wall, b_wall))
    print("cost model (prefill):     p(S) = %.2f s + %.3f s/KB * S" % (a_pre, b_pre))
    print("break-even file size:     %.1f KB   (~%.0f tokens of upper-agent context saved)"
          % (breakeven, breakeven * tok_per_kb))
    print("  = size where the per-KB term equals the fixed overhead; below it you pay")
    print("    mostly startup cost for little saved context, above it delegation dominates.")

    print("\ncontext saved vs. time spent:")
    print(_table(["file", "tokens kept out of context", "poom wall", "tok saved / s"],
                 [[("%dKB" % kb), "%.0f" % (kb * tok_per_kb),
                   "%.1f s" % (a_wall + b_wall * kb),
                   "%.0f" % (kb * tok_per_kb / (a_wall + b_wall * kb))]
                  for kb in (1, 2, 4, 8, 16, 32, 50)]))

    verdict = "PASS" if schema_rate >= gate else "FAIL"
    print("\ngate: schema pass %.1f%% vs %.0f%% required -> %s" % (schema_rate, gate, verdict))

    out_path = out_path or os.path.join(
        os.path.expanduser("~"), ".poom", "bench-%d.json" % int(time.time()))
    # abspath: a bare file name has an empty dirname, which makedirs rejects
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "model": model, "host": runner.HOST, "n": n,
            "elapsed_s": elapsed,
            "parse_rate": _pct(parse, n), "schema_rate": schema_rate,
            "validator_rate": _pct(valid, n),
            "latency_mean_ms": statistics.mean(walls),
            "latency_p95_ms": _p95(walls),
            "failure_modes": fails,
            "prefill_curve": curve,
            "fit_wall": {"a_s": a_wall, "b_s_per_kb": b_wall},
            "fit_prefill": {"a_s": a_pre, "b_s_per_kb": b_pre},
            # inf (flat or single-point fit) is not representable in JSON
            "breakeven_kb": breakeven if math.isfinite(breakeven) else None,
            "tokens_per_kb": tok_per_kb,
        }, fh, indent=2)
    print("raw results: %s" % out_path)

    return 0 if verdict == "PASS" else 1
