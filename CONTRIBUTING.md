# Contributing

Fixes, new fake phone lines, new benchmark scenarios and better docs are all welcome.

## Before your first pull request

You need to sign the [Contributor License Agreement](CLA.md). A bot asks for it on your first pull request
and it takes one comment. It lets the project keep the engine under Apache-2.0 and lets the maintainers
offer it under other terms too (the hosted service is built on this code). You keep your copyright.

## Setup

```bash
uv sync
```

```bash
uv run ruff check .
```

```bash
uv run checks/run_all.py --offline
```

```bash
uv run dolbila bench
```

None of these needs a key, places a call or sends a text. CI runs the same four.

## Rules that are not negotiable

- **No real data.** No real names, phone numbers, emails, addresses, account numbers, recordings or
  transcripts of real calls, anywhere: code, comments, tests, briefs, issues. Use invented people and the
  reserved ranges (US `555-01xx`, UK `07700 900xxx`).
- **Safe defaults stay on.** A change that turns off AI disclosure, turns on recording, lifts the daily cap
  or shrinks the blocklist by default will not be merged. Making them configurable is fine.
- **Nothing in a check may dial.** Checks and rehearsals run against the fake lines in `dolbila/fakes/`.

## What a good change looks like

- It says what a caller or the person on the other end notices differently.
- Agent behavior changes come with a check in `checks/` that fails before and passes after.
- A change to how the agent handles menus or holds comes with benchmark numbers before and after
  (`dolbila bench --model <id> --runs 3`).
- New benchmark scenarios ship with a `solution` that solves them with no mistakes; `dolbila bench` refuses to
  load one that does not.

## Reporting a bad call

Do not paste a real transcript. Describe what the other side did and what the agent did, with invented
names, or reproduce it as a fake line or a benchmark scenario.

Security problems: see [SECURITY.md](SECURITY.md), not a public issue.
