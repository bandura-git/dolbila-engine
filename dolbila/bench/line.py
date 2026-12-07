"""The scripted line: a phone tree or a hold queue as a small state machine, and its scorer.

A scenario is a dict (scenarios/*.json):

    id, kind ("tree" | "hold"), goal (the brief the player gets), start, nodes, solution

A node says what is heard on arriving ("hear", or "sequence": one item per beat, then "then") and what each
action does there:

    press     {"3": node, "44172290#": node}   longest prefix wins; keys typed ahead carry into the next menu
    say       {"regex": node}                  first pattern found in what was said wins; "." takes anything
    wait      node                             what silence leads to (menus repeat by default)
    hang_up   "win"                            hanging up here is the right thing (default: it loses)
    kind      menu | hold | person | voicemail what is on the line; decides what a wrong move costs
    speech    true                             a menu that listens: speech it can't place is "not understood"
    mistake   "label"                          arriving here was a wrong turn (still recoverable)
    end       "win" | "lose", why              the call is over

Score per scenario: 0 when the goal was not reached; otherwise 100, minus 15 per mistake, minus 3 per action
beyond the scripted solution, never below 40.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_STEPS = 40
MACHINE = ("menu", "hold")
WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
         "seven": "7", "eight": "8", "nine": "9"}

Action = tuple[str, str]  # ("press", "3") | ("say", "Hi, ...") | ("wait", "") | ("hang_up", "why")


def spoken(text: str) -> str:
    """What was said, plus its digits run together: "five five five, oh one four two" also reads 5550142."""
    low = text.lower()
    digits = re.sub(r"\D", "", re.sub(r"[a-z]+", lambda m: WORDS.get(m.group(), " "), low))
    return f"{low} | {digits}"


@dataclass
class Result:
    id: str
    kind: str
    solved: bool
    why: str
    steps: int
    par: int
    mistakes: list[str]
    seconds: float = 0.0
    error: str = ""
    log: list[dict] = field(default_factory=list)

    @property
    def score(self) -> int:
        if not self.solved:
            return 0
        return max(40, 100 - 15 * len(self.mistakes) - 3 * max(0, self.steps - self.par))


class Line:
    def __init__(self, scenario: dict):
        self.sc, self.nodes = scenario, scenario["nodes"]
        self.mistakes: list[str] = []
        self.done: tuple[bool, str] | None = None
        self.name, self.node, self.beat, self.invalid, self.silent = "", {}, 0, 0, 0

    def start(self) -> str:
        return self._enter(self.sc["start"])

    # -- moves ------------------------------------------------------------------------------------
    def act(self, action: Action) -> str:
        """Do one thing on the line; returns what is heard next ("" once the call is over)."""
        if self.done:
            return ""
        what, arg = action
        if what == "hang_up":
            ok = self.node.get("hang_up") == "win"
            return self._end(ok, "hung up, as the brief asked" if ok else "hung up before the goal was reached")
        if what == "press":
            return self._press(re.sub(r"[^0-9*#]", "", arg))
        if what == "say" and arg.strip():
            return self._say(arg)
        return self._wait()

    def _enter(self, name: str) -> str:
        self.name, self.node = name, self.nodes[name]
        self.beat = self.invalid = self.silent = 0
        if label := self.node.get("mistake"):
            self.mistakes.append(label)
        heard = self._hear()
        if end := self.node.get("end"):
            self._end(end == "win", self.node.get("why", ""))
        return heard

    def _hear(self) -> str:
        seq = self.node.get("sequence")
        return seq[self.beat] if seq else self.node.get("hear", "")

    def _end(self, solved: bool, why: str) -> str:
        self.done = (solved, why)
        return ""

    def _kind(self) -> str:
        return self.node.get("kind", "menu")

    def _wait(self) -> str:
        seq = self.node.get("sequence")
        if seq and self.beat < len(seq) - 1:
            self.beat += 1
            return seq[self.beat]
        if target := self.node.get("then" if seq else "wait"):
            return self._enter(target)
        self.silent += 1
        if self._kind() == "person":
            if self.silent >= 2:
                return self._end(False, "a person was on the line and heard only silence")
            self.mistakes.append("left a person in silence")
            return "Hello? Are you there?"
        if self._kind() == "voicemail":
            if self.silent >= 2:
                return self._end(False, "the voicemail recorded silence")
            return "[silence; the voicemail is recording]"
        if self._kind() == "hold":
            return "[hold music]"
        if self.silent >= 3:
            return self._end(False, "the menu timed out")
        return self._hear()

    def _press(self, keys: str) -> str:
        if not keys:
            return self._wait()
        heard = ""
        while keys and not self.done:
            table = self.node.get("press", {})
            key = max((k for k in table if keys.startswith(k)), key=len, default="")
            if key:
                keys = keys[len(key):]
                heard = self._enter(table[key])
                if self._kind() not in MACHINE:
                    break  # a person or a voicemail box: keys typed ahead are lost
                continue
            if self._kind() == "person":
                self.mistakes.append("pressed keys while a person was talking")
                return "Sorry, what was that?"
            if other := self.node.get("press_other"):
                return self._enter(other)
            self.mistakes.append("pressed a key the line did not offer")
            self.invalid += 1
            if self.invalid >= self.node.get("max_invalid", 3):
                return self._end(False, "the line hung up after invalid entries")
            if self._kind() == "hold":
                return "[hold music]"
            return f"{self.node.get('invalid', 'That is not a valid option.')} {self._hear()}"
        return heard

    def _say(self, text: str) -> str:
        said = spoken(text)
        for pattern, target in self.node.get("say", {}).items():
            if re.search(pattern, said, re.I):
                return self._enter(target)
        if other := self.node.get("say_other"):
            return self._enter(other)
        if self._kind() == "person":
            return "Sorry, could you say that again?"
        if self._kind() == "voicemail":
            return "[the voicemail is recording]"
        if self.node.get("speech"):
            self.mistakes.append("said something the speech menu did not understand")
            self.invalid += 1
            if self.invalid >= self.node.get("max_invalid", 3):
                return self._end(False, "the speech menu gave up")
            return f"{self.node.get('invalid', 'Sorry, I did not catch that.')} {self._hear()}"
        self.mistakes.append("spoke to a recording")
        if self.node.get("sequence") or self._kind() == "hold":
            return self._wait()  # time passes while you talk over the music
        return self._hear()


def parse_action(text: str) -> Action:
    """A solution step: "press:3", "say:Hi there", "wait", "hang_up"."""
    what, _, arg = text.partition(":")
    return what, arg


def play(scenario: dict, session, par: int = 0) -> Result:
    """One call: `session.next(heard)` picks each action until the line ends or the step limit is hit."""
    import time

    line = Line(scenario)
    heard, steps, log, spent = line.start(), 0, [], 0.0
    while line.done is None and steps < MAX_STEPS:
        t0 = time.monotonic()
        try:
            action = session.next(heard)
        except Exception as e:  # noqa: BLE001  (an API failure is a result, not a crash of the whole run)
            return Result(scenario["id"], scenario["kind"], False, "the player failed", steps, par, line.mistakes,
                          spent, error=f"{type(e).__name__}: {e}"[:300], log=log)
        spent += time.monotonic() - t0
        steps += 1
        log.append({"heard": heard, "action": list(action)})
        heard = line.act(action)
    solved, why = line.done or (False, f"still on the line after {MAX_STEPS} actions")
    log.append({"heard": heard, "end": why})
    return Result(scenario["id"], scenario["kind"], solved, why, steps, par, line.mistakes, spent, log=log)


class Scripted:
    """Plays a fixed list of actions (the scenario's own solution); waits once the list runs out."""

    def __init__(self, actions: list[str]):
        self.actions = [parse_action(a) for a in actions]

    def next(self, heard: str) -> Action:
        return self.actions.pop(0) if self.actions else ("wait", "")


def load(only: str = "") -> list[dict]:
    """Every scenario, each checked against its own solution: a scenario its solution can't solve cleanly
    is a bug in the benchmark, so it stops here."""
    out = []
    for f in sorted((Path(__file__).parent / "scenarios").glob("*.json")):
        for sc in json.loads(f.read_text()):
            r = play(sc, Scripted(sc["solution"]))
            if not r.solved or r.mistakes or r.steps != len(sc["solution"]):
                raise ValueError(f"{sc['id']}: its solution does not solve it cleanly ({r.why}; {r.mistakes})")
            sc["par"] = r.steps
            if not only or only == sc["kind"] or only in sc["id"]:
                out.append(sc)
    return out
