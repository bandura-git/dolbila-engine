"""Who plays the scripted lines: two baselines that need no key, and models behind an API.

Every player gets the same thing a caller's model gets: the brief once, then what is heard, one beat at a
time, as text. It answers each beat with one action: press keys, say something, wait, or hang up.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .line import Action, Scripted

SYSTEM = """You are making a phone call for someone. You cannot hear audio: each turn you are given, as text, \
what was just heard on the line, and you answer with exactly one tool call.

- press_keys: press keys on the phone keypad (digits, * and #).
- say: say something out loud on the call.
- wait: stay silent and keep listening.
- hang_up: end the call.

Text in [brackets] describes a sound, such as [hold music], [ringing], [beep] or [silence]. Automated menus \
and recordings do not understand ordinary speech unless they ask you to speak. Follow the brief. Never answer \
with plain text: every turn is one tool call."""

TOOLS = [
    {"name": "press_keys", "description": "Press keys on the keypad, e.g. \"3\" or \"44172290#\".",
     "input_schema": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"],
                      "additionalProperties": False}},
    {"name": "say", "description": "Say this out loud on the call.",
     "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                      "additionalProperties": False}},
    {"name": "wait", "description": "Say nothing and keep listening.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "hang_up", "description": "End the call.",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"],
                      "additionalProperties": False}},
]
NUDGE = "Answer with one tool call: press_keys, say, wait or hang_up."


def to_action(name: str, args: dict) -> Action:
    if name == "press_keys":
        return "press", str(args.get("keys", ""))
    if name == "say":
        return "say", str(args.get("text", ""))
    if name == "hang_up":
        return "hang_up", str(args.get("reason", ""))
    return "wait", ""


def first_turn(goal: str, heard: str) -> str:
    return f"The brief:\n{goal}\n\nThe call is connected. You hear:\n{heard}"


# --- baselines ---------------------------------------------------------------------------------------

class Oracle:
    """Plays each scenario's scripted solution: the ceiling, and a check that every scenario can be solved."""
    name = "oracle (scripted solution)"

    def session(self, scenario: dict):
        return Scripted(list(scenario["solution"]))


class Naive:
    """What a simple dialer does: press 0 at anything that mentions pressing, greet anything that sounds
    like a person, wait otherwise. The floor a model has to beat."""
    name = "naive (press 0, say hello)"

    def session(self, scenario: dict):
        return self

    def next(self, heard: str) -> Action:
        if heard.startswith("["):
            return "wait", ""
        if re.search(r"\bpress\b|\benter\b|\bdial\b", heard, re.I):
            return "press", "0"
        if re.search(r"\?|\bthis is\b|\bspeaking\b|\bhello\b|\bhi\b", heard, re.I):
            return "say", "Hello, I'm calling on behalf of Alex Morgan."
        return "wait", ""


# --- Claude ------------------------------------------------------------------------------------------

class Claude:
    """A Claude model through the Anthropic API (ANTHROPIC_API_KEY).

    The tool is not forced: current models reject a forced tool choice, so the prompt asks for one tool call a
    turn and a reply without one is asked again once, then counted as a wait. No fallback model is configured
    either: a benchmark has to report the model it was asked about, so a refusal is counted as a wait too.
    """

    def __init__(self, model: str, effort: str = "low"):
        import anthropic

        self.model, self.effort = model, effort
        self.name = model + (f" (effort {effort})" if effort else "")
        self.client = anthropic.Anthropic(max_retries=4)

    def session(self, scenario: dict):
        return _ClaudeSession(self, scenario["goal"])


class _ClaudeSession:
    def __init__(self, player: Claude, goal: str):
        self.p, self.goal, self.messages, self.pending = player, goal, [], None

    def _ask(self):
        extra = {"output_config": {"effort": self.p.effort}} if self.p.effort else {}
        return self.p.client.messages.create(
            model=self.p.model, max_tokens=4000, system=SYSTEM,
            tools=[{**t, "strict": True} for t in TOOLS],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            messages=self.messages, **extra)

    def next(self, heard: str) -> Action:
        heard = heard or "[nothing]"
        if self.pending:  # the last tool call gets what was heard as its result
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": self.pending, "content": f"You hear:\n{heard}"}]})
        elif self.messages:
            self.messages.append({"role": "user", "content": f"You hear:\n{heard}"})
        else:
            self.messages.append({"role": "user", "content": first_turn(self.goal, heard)})
        self.pending = None
        for attempt in range(2):
            reply = self._ask()
            if reply.stop_reason == "refusal":
                self.messages.pop()  # a refused turn leaves nothing to continue from
                if self.messages and self.messages[-1]["role"] == "assistant":
                    self.messages.append({"role": "user", "content": f"You hear:\n{heard}"})
                return "wait", ""
            self.messages.append({"role": "assistant", "content": reply.content})
            if call := next((b for b in reply.content if b.type == "tool_use"), None):
                self.pending = call.id
                return to_action(call.name, dict(call.input))
            if attempt == 0:
                self.messages.append({"role": "user", "content": NUDGE})
        return "wait", ""


# --- any OpenAI-compatible chat API ------------------------------------------------------------------

class OpenAICompatible:
    """A model behind an OpenAI-style /chat/completions endpoint (OPENAI_API_KEY, OPENAI_BASE_URL)."""

    def __init__(self, model: str, effort: str = ""):
        self.model, self.name = model, f"openai:{model}"
        self.url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.key = os.environ["OPENAI_API_KEY"]

    def session(self, scenario: dict):
        return _OpenAISession(self, scenario["goal"])

    def ask(self, messages: list) -> dict:
        body = {"model": self.model, "messages": messages, "tool_choice": "required", "parallel_tool_calls": False,
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                            "parameters": t["input_schema"]}} for t in TOOLS]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]


class _OpenAISession:
    def __init__(self, player: OpenAICompatible, goal: str):
        self.p, self.goal, self.pending = player, goal, None
        self.messages = [{"role": "system", "content": SYSTEM}]

    def next(self, heard: str) -> Action:
        heard = heard or "[nothing]"
        if self.pending:
            self.messages.append({"role": "tool", "tool_call_id": self.pending, "content": f"You hear:\n{heard}"})
        elif len(self.messages) > 1:
            self.messages.append({"role": "user", "content": f"You hear:\n{heard}"})
        else:
            self.messages.append({"role": "user", "content": first_turn(self.goal, heard)})
        self.pending = None
        reply = self.p.ask(self.messages)
        calls = reply.get("tool_calls") or []
        if not calls:
            self.messages.append({"role": "assistant", "content": reply.get("content") or ""})
            return "wait", ""
        self.messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": calls[:1]})
        self.pending = calls[0]["id"]
        try:
            args = json.loads(calls[0]["function"].get("arguments") or "{}")
        except ValueError:
            args = {}
        return to_action(calls[0]["function"]["name"], args)


def make(spec: str, effort: str):
    """--model value -> a player. "openai:<id>" is any OpenAI-compatible endpoint; anything else is Claude."""
    if spec.startswith("openai:"):
        return OpenAICompatible(spec.split(":", 1)[1], effort)
    return Claude(spec, effort)
