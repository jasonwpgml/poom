---
name: poom-router
description: "Conservatively decide whether to use the installed local Poom CLI for a staged commit-message draft or source-grounded extraction/closed-set classification of a 20-50 KB document. Use when a task matches one of those three bounded worker types and token-efficient delegation may help. Do not use for coding, debugging, architecture, design, review, open-ended writing, or ambiguous judgment tasks."
---

# Poom Router

Poom is an untrusted local worker, not an autonomous agent. Let its deterministic router decide only among its three narrow capabilities.

1. Map the request to exactly one of `commit`, `extract`, or `classify`. If it does not match exactly, continue directly without Poom.
2. Run `poom route` before reading a large input into the main context:
   - staged commit draft: `poom route commit`
   - extraction: `poom route extract <path> --schema <schema-path>`
   - classification: `poom route classify <path> --labels <comma-separated-labels>`
3. Parse the JSON decision. Obey `action`, not `recommended`.
   - `DIRECT`: continue normally. In default `shadow` mode this records what Poom would have recommended without delegating.
   - `USE_POOM`: invoke the matching Poom command once.
4. Accept a worker result only on exit code 0. On exit 2, 3, 4, or 5, fall back to the main agent and treat the result as unavailable.
5. Validate the returned result against the user's requested contract before relying on it. Poom's `OK` means its structural validator passed, not that every semantic judgment is correct.
6. Never let `poom commit` execute a Git commit; it only drafts a message.
7. Never send free-form code changes, debugging, planning, or self-modification to Poom.

Keep `POOM_ROUTER_MODE=shadow` until real feedback shows acceptable task-level accuracy. Switch to `auto` only by explicit user choice or an established project policy.
