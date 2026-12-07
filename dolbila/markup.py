"""Keep tool-call markup out of the voice.

On hold, Claude can write its wait_on_hold call as text,
`<invoke name="wait_on_hold"></invoke>`, instead of a real tool call, and the voice reads it out. Nothing
said on a phone call ever needs "<", so from the first "<" that opens a tag the rest of
the reply is held back, never spoken, and any <invoke> in it is turned back into the tool call it meant.
With tools written into the prompt it can write just `wait_on_hold`, and the voice says
it; a tool's bare name counts as the start of markup too.
"""

from __future__ import annotations

import json
import re

# "<" followed by a letter, "/" or "!" opens a tag; "< 5" or "<3" would not, but phone speech has neither.
# <say> and </say> are not markup: they mark the words to speak (voice_gate.py) and pass through untouched.
_TAG_START = re.compile(r"<(?!/?say>)(?=[A-Za-z/!])")
_SAY_PART = re.compile(r"</?(?:s(?:ay?)?)?$")  # the end of a chunk that may still become <say> or </say>
_INVOKE = re.compile(r'<(?:\w+:)?invoke\s+name="([^"]+)"\s*>(.*?)(?:</(?:\w+:)?invoke>|$)', re.S)
_PARAM = re.compile(r'<(?:\w+:)?parameter\s+name="([^"]+)"\s*>(.*?)</(?:\w+:)?parameter>', re.S)
TOOL_NAMES = ("press_keys", "wait_on_hold", "connect_owner", "end_call")  # the agent's tools (agent.py)
# A tool's bare name, maybe with arguments: `wait_on_hold`, `end_call(reason="done")`.
_BARE = re.compile(r"\s*([a-z]+(?:_[a-z]+)+)\s*(?:\((.*?)\))?", re.S)
_KWARG = re.compile(r"""(\w+)\s*[=:]\s*(?:"([^"]*)"|'([^']*)'|([^,)]+))""")
# A complete tag, or a "<" that may still become one, for text that has already been split into lines.
_ANY_TAG = re.compile(r"<(?:\w+:)?(?:function_calls|invoke|parameter|tool_use|tool_call|function)\b.*?(?:</[^>]*>|$)"
                      r"|</?[A-Za-z!][^>]*>", re.S | re.I)


class MarkupFilter:
    """Streaming filter: feed() returns the text safe to speak now; the markup is kept in `.markup`."""

    def __init__(self, names=TOOL_NAMES) -> None:
        self.markup = ""  # everything from the first tag or bare tool name on; never spoken
        self._pending = ""  # a trailing "<" or word that may still turn out to be one
        self._names = tuple(names)
        self._name = re.compile(r"(?<![\w@.])(?:%s)(?![\w@])" % "|".join(map(re.escape, self._names))) \
            if self._names else None

    def feed(self, text: str) -> str:
        if self.markup:
            self.markup += text
            return ""
        text, self._pending = self._pending + text, ""
        tail = ""  # a "<sa" at the end waits for the next chunk to show whether it is <say> or markup
        if (m := _SAY_PART.search(text)) and m.start() < len(text):
            text, tail = text[: m.start()], text[m.start():]
        out = self._feed(text)
        if self.markup:
            self.markup += tail
        else:
            self._pending += tail
        return out

    def _feed(self, text: str) -> str:
        starts = [m.start() for m in (_TAG_START.search(text), self._name and self._name.search(text)) if m]
        # a name counts once the next character shows it's the whole word ("end_calls" is not end_call)
        starts = [i for i in starts if text[i] == "<" or self._name.match(text, i).end() < len(text)]
        if starts:
            self.markup = text[min(starts):]
            return text[: min(starts)]
        if m := re.search(r"(?<![\w@.])[a-z_]+$", text):
            if any(n.startswith(m.group()) for n in self._names):
                text, self._pending = text[: m.start()], m.group()
        return text

    def flush(self) -> str:
        out, self._pending = self._pending, ""
        if not self.markup and out in self._names:
            self.markup, out = out, ""
        return "" if self.markup else out


def tool_calls(markup: str, known: set[str] | None = None) -> list[tuple[str, str]]:
    """(name, JSON arguments) for each tool call Claude wrote as text: <invoke name="x">, a tag named after a
    known tool, or the tool's bare name at the start. Unknown tools are dropped."""
    calls = []
    for name, body in _INVOKE.findall(markup):
        name = name.split("__")[-1]  # "mcp__phone__wait_on_hold" -> "wait_on_hold"
        if known is not None and name not in known:
            continue
        args = {}
        for key, value in _PARAM.findall(body):
            value = value.strip()
            try:  # our tools take strings ("2", not 2); only objects and lists are JSON
                args[key] = json.loads(value) if value[:1] in "[{" else value
            except ValueError:
                args[key] = value
        calls.append((name, json.dumps(args)))
    if not calls and known:  # <connect_owner><parameter name="about">...</parameter></connect_owner>
        names = "|".join(map(re.escape, sorted(known)))
        for name, body in re.findall(rf"<({names})\s*>(.*?)(?:</\1>|$)", markup, re.S):
            args = {k: v.strip() for k, v in _PARAM.findall(body)}
            args.update({k: v.strip() for k, v in re.findall(r"<(\w+)>([^<]*)</\1>", body) if k != "parameter"})
            calls.append((name, json.dumps(args)))
    if not calls and (m := _BARE.match(markup)) and (known is None or m.group(1) in known):
        args = {k: next((v for v in vals if v), "").strip() for k, *vals in _KWARG.findall(m.group(2) or "")}
        calls.append((m.group(1), json.dumps(args)))
    return calls


def strip(text: str) -> str:
    """Text with any tool markup or tags removed, for transcripts and the last check before the voice."""
    return _ANY_TAG.sub("", text)
