"""Run the phone-menu and hold benchmark.

dolbila bench                                   # baselines only: no key, no network
dolbila bench --model claude-haiku-5-5          # a model plays every scenario
dolbila bench --model claude-haiku-5-5 --model claude-sonnet-5-5 --runs 3 --json results.json
dolbila bench --model openai:<model-id>         # any OpenAI-compatible endpoint (OPENAI_API_KEY, OPENAI_BASE_URL)
dolbila bench --list                            # the scenarios
dolbila bench --model claude-haiku-5-5 --show tree-speech-menu    # one call, beat by beat

Nothing is dialed: the lines are scripts (bench/scenarios/*.json) and the players read and answer in text.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config  # noqa: F401  (loads .env, so a key kept there works)
from . import VERSION
from .line import Result, load, play
from .players import Naive, Oracle, make


def run(player, scenarios: list[dict], runs: int, jobs: int) -> list[Result]:
    todo = [sc for _ in range(runs) for sc in scenarios]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(lambda sc: play(sc, player.session(sc), sc["par"]), todo))


def row(name: str, results: list[Result]) -> dict:
    n = len(results)
    steps = sum(r.steps for r in results)
    out = {"player": name, "calls": n, "solved": sum(r.solved for r in results),
           "score": round(sum(r.score for r in results) / n, 1) if n else 0.0,
           "mistakes": sum(len(r.mistakes) for r in results), "errors": sum(bool(r.error) for r in results),
           "seconds_per_action": round(sum(r.seconds for r in results) / steps, 2) if steps else 0.0}
    for kind in ("tree", "hold"):
        part = [r for r in results if r.kind == kind]
        out[kind] = f"{sum(r.solved for r in part)}/{len(part)}"
    return out


def tally(mistakes: list[str]) -> str:
    return "; ".join(f"{m} x{mistakes.count(m)}" if mistakes.count(m) > 1 else m for m in dict.fromkeys(mistakes))


def show(result: Result) -> None:
    for beat in result.log:
        print(f"  heard: {beat['heard'] or '(the call is over)'}")
        if "action" in beat:
            what, arg = beat["action"]
            print(f"    -> {what}" + (f": {arg}" if arg else ""))
    print(f"  {'SOLVED' if result.solved else 'FAILED'}: {result.why}. Score {result.score}."
          + (f" Mistakes: {tally(result.mistakes)}." if result.mistakes else ""))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dolbila bench", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", action="append", default=[], help="a Claude model id, or openai:<model-id>")
    p.add_argument("--effort", default="low", help="Claude effort level (default low; 'none' sends no effort)")
    p.add_argument("--runs", type=int, default=1, help="times each model plays each scenario")
    p.add_argument("--only", default="", help="'tree', 'hold', or part of a scenario id")
    p.add_argument("--jobs", type=int, default=4, help="calls played at once")
    p.add_argument("--json", type=Path, help="write every result here")
    p.add_argument("--show", default="", help="print this scenario beat by beat for each player")
    p.add_argument("--list", action="store_true", help="list the scenarios and stop")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true", help="one line per call")
    a = p.parse_args(argv)

    scenarios = load(a.only)
    if not scenarios:
        sys.exit(f"No scenario matches {a.only!r}.")
    if a.list:
        for sc in scenarios:
            print(f"{sc['id']:30} {sc['kind']:5} par {sc['par']:2}  {sc['goal']}")
        return
    effort = "" if a.effort == "none" else a.effort
    players = ([] if a.no_baselines else [(Oracle(), 1), (Naive(), 1)]) + [(make(m, effort), a.runs) for m in a.model]
    trees = sum(sc["kind"] == "tree" for sc in scenarios)
    print(f"Dolbila phone-menu and hold benchmark v{VERSION}: {len(scenarios)} scripted lines "
          f"({trees} phone trees, {len(scenarios) - trees} holds), text only, nothing dialed.\n")
    print(f"{'player':38} {'solved':>8} {'trees':>6} {'holds':>6} {'score':>6} {'mistakes':>9} {'s/action':>9}")
    rows, everything = [], {}
    for player, runs in players:
        results = run(player, scenarios, runs, a.jobs)
        r = row(player.name, results)
        rows.append(r)
        everything[player.name] = results
        timing = f"{r['seconds_per_action']:9.2f}" if r["seconds_per_action"] >= 0.01 else f"{'-':>9}"
        print(f"{r['player']:38} {str(r['solved']) + '/' + str(r['calls']):>8} {r['tree']:>6} {r['hold']:>6} "
              f"{r['score']:6.1f} {r['mistakes']:9d} {timing}"
              + (f"   ({r['errors']} calls failed on an API error)" if r["errors"] else ""), flush=True)
    for name, results in everything.items():
        if a.verbose:
            print(f"\n{name}")
            for r in results:
                print(f"  {r.id:30} {'ok  ' if r.solved else 'FAIL'} {r.score:3d}  {r.steps:2d}/{r.par:2d} actions  "
                      f"{r.error or r.why}" + (f"  [{tally(r.mistakes)}]" if r.mistakes else ""))
        for r in results:
            if a.show and a.show in r.id:
                print(f"\n{name}: {r.id}")
                show(r)
    if not a.model:
        print("\nBaselines only. Add --model <id> to score a model (needs that provider's API key).")
    if a.json:
        a.json.write_text(json.dumps({"version": VERSION, "effort": effort, "runs": a.runs, "table": rows, "calls": {
            name: [{"id": r.id, "kind": r.kind, "solved": r.solved, "score": r.score, "why": r.why, "steps": r.steps,
                    "par": r.par, "mistakes": r.mistakes, "seconds": round(r.seconds, 2), "error": r.error,
                    "log": r.log} for r in results] for name, results in everything.items()}}, indent=1))
        print(f"\nEvery call is in {a.json}.")


if __name__ == "__main__":
    main()
