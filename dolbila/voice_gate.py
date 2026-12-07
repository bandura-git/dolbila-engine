"""Only words meant for the other side of the call ever reach the voice.

The voice once read Claude's own reasoning to the other side: "This is an identity check I wasn't given,
and I'd rather not guess at her details. Offering to bring her on the line..." (an insurer)
and "The brief says to dial Dana in only if they say yes..." (another insurer). A phrase
filter (agent.NARRATION) only catches wordings someone has already heard. So speech has its own channel: Claude
puts the words to say inside <say>...</say>, and nothing outside those tags is ever voiced; it goes to the call log
as a private note. A reply with no <say> at all (the model forgot the format) is not spoken as it stands: a small
classifier picks out the sentences addressed to the other side, verbatim, and only those are said.

Second guard: the owner was patched in, said only "Who is this? Can I
call you back?" and hung up, and the agent told the rep "She did say go ahead, though." A sentence that says the
person we call for said, agreed to or approved something is dropped unless their own words on this call, a note
they sent, or the brief back it up.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re

logger = logging.getLogger("voice-gate")

OPEN, CLOSE = "<say>", "</say>"
CLASSIFY_MODEL = os.getenv("GATE_MODEL", "claude-haiku-5-5")
CLASSIFY_S = 4.0

# References to its own instructions that no caller ever says to the person on the line. Defense in depth for words
# that do sit inside <say>: the sentence and the rest of that reply are kept off the line (agent.mute_narration).
META = re.compile(
    r"\b(the|my|this|our|your) (brief|instructions?|prep|system prompt|prompt says)\b"
    r"|\b(the|my) notes? (say|says|said|tell|tells|told)\b|\bper (the|my) (notes|brief|instructions)\b"
    r"|\bI'?d rather not guess\b|\b(may|might|could) be an automated\b"
    r"|\b(this|it|that)('s| is| was| may be| might be) (just )?an? (automated|recorded) (prompt|system|message|voice)\b"
    r"|\bI'?ll say it once\b|\b(dial|patch|bring|get) (him|her|them|\w+) (in|on) only if\b",
    re.I)

_APPROVAL = re.compile(r"\b(yes|yeah|yep|yup|go ahead|go for it|okay|ok|sure|fine|agreed?|approved?|authori[sz]e[ds]?"
                       r"|you can|do it|sounds good|that works|please do)\b", re.I)
_BRIEF_OK = re.compile(r"\b(authori[sz]\w*|consent\w*|permission|approv\w*|go ahead|ok(ay)? (to|with))\b", re.I)
_CONSENT_WORD = re.compile(r"\b(go ahead|go-ahead|yes|okay|ok|fine|agree\w*|approv\w*|authori[sz]\w*|permission|consent\w*"
                           r"|on board|green light)\b", re.I)
_SOMEONE_ELSE = re.compile(r"\b(your|the) (colleague|coworker|co-worker|rep|representative|agent|guy|lady|person|manager"
                           r"|supervisor|operator|office|team)\b", re.I)


def leaks(text: str) -> bool:
    """True when a line talks about the agent's own brief, instructions, notes or plan."""
    return bool(META.search(text))


class SpeechGate:
    """Streaming: feed() returns the words inside <say>...</say>; everything outside is kept in `.private`."""

    def __init__(self) -> None:
        self.inside, self.saw_tag, self.said, self._gap = False, False, False, False
        self.private, self._buf = "", ""

    def _speech(self, text: str) -> str:
        if not self.said:
            text = text.lstrip()
            text = re.sub(r"^(\*\*)?(you|me|agent|assistant)(\*\*)?\s*:\s*", "", text, flags=re.I)  # a "You:" label
        elif self._gap and text.strip():  # two <say> blocks in one reply are one stretch of speech
            text = " " + text.lstrip()
        if text.strip():
            self.said, self._gap = True, False
        return text

    def feed(self, text: str) -> str:
        self._buf += text
        out = ""
        while self._buf:
            tag = CLOSE if self.inside else OPEN
            i = self._buf.lower().find(tag)
            if i < 0:  # keep a trailing "<sa" back until the next chunk shows what it is
                keep = next((n for n in range(min(len(tag) - 1, len(self._buf)), 0, -1)
                             if tag.startswith(self._buf[-n:].lower())), 0)
                part, self._buf = self._buf[: len(self._buf) - keep], self._buf[len(self._buf) - keep:]
                if self.inside:
                    out += self._speech(part)
                else:
                    self.private += part
                break
            part, self._buf = self._buf[:i], self._buf[i + len(tag):]
            if self.inside:
                out += self._speech(part)
                self._gap = True
            else:
                self.private += part
            self.inside = not self.inside
            self.saw_tag = True
        return out

    def flush(self) -> str:
        """The end of the reply: an unclosed <say> is still speech, anything else stays private."""
        rest, self._buf = self._buf, ""
        if self.inside:
            return self._speech(rest)
        self.private += rest
        return ""


def owner_words(st) -> list[str]:
    """What the person we call for actually said on this call: their hello when patched in, then the note-taker."""
    heard = list(getattr(st, "owner_heard", []) or [])
    return heard + [text for _, who, text in getattr(st, "scribe", []) if who == st.owner_name]


def _owner_refs(st) -> str:
    from .agent import PRONOUNS  # noqa: PLC0415  (agent imports this module)
    p = PRONOUNS.get(st.pronouns, PRONOUNS["he"])
    names = {w for w in re.findall(r"[A-Za-z]{3,}", st.owner_name or "")} | set(getattr(st, "owner_aliases", ()) or ())
    return "|".join(map(re.escape, sorted({p["he"], *names}, key=len, reverse=True)))


def invented_consent(sentence: str, st) -> bool:
    """True when the sentence says the person we call for said, agreed to or okayed something nothing on record backs."""
    refs = _owner_refs(st)
    said = re.search(rf"\b({refs})\s+(did\s+|just\s+|already\s+|has\s+|had\s+)?(say|said|says|told|tell)\b", sentence, re.I)
    agreed = re.search(rf"\b({refs})\s+(did\s+|has\s+|had\s+|already\s+|just\s+)?(agreed|approved|authori[sz]ed|consented|okayed"
                       rf"|signed off|gave\s+(you\s+|me\s+|us\s+)?(the\s+|her\s+|his\s+|their\s+|a\s+)?(ok|okay|go-ahead|go ahead"
                       rf"|permission|consent|approval|green light))\b", sentence, re.I)
    if not (said or agreed) or _SOMEONE_ELSE.search(sentence):
        return False
    if said and not agreed and not _CONSENT_WORD.search(sentence):
        return False  # "he said Tuesday works": a fact, from the brief or the call, not a consent
    words = owner_words(st)
    notes = " ".join(text for _, text in getattr(st, "notes", []) or [])
    if _APPROVAL.search(" ".join(words)) or _APPROVAL.search(notes):
        return False
    # Once they were on this call, "she did say go ahead" means on this call: only their own words count. Before
    # that, the brief they gave us may carry the approval ("OK to book up to $150").
    return bool(words) or not _BRIEF_OK.search(st.brief or "")


def _verbatim(line: str, text: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    return bool(norm(line)) and norm(line) in norm(text)


async def _ask_classifier(prompt: str) -> str:
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic  # noqa: PLC0415
        client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"],
                                          base_url=os.getenv("CALLER_ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
        from .llm import no_thinking  # noqa: PLC0415
        msg = await client.messages.create(model=CLASSIFY_MODEL, max_tokens=200, messages=[{"role": "user", "content": prompt}],
                                           **no_thinking(CLASSIFY_MODEL))
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    from .llm import ask  # noqa: PLC0415
    return await ask(prompt, model=CLASSIFY_MODEL, max_tokens=200, system="You sort text. Answer exactly as asked.")


async def spoken_part(text: str, ask=None) -> str:
    """From a reply written without <say> tags, the sentences meant for the other side, word for word. Anything
    about the assistant's own instructions, brief, notes, plans or reasoning is left out. "" when unsure."""
    prompt = ("An AI phone assistant wrote the text below during a live call. Some of it may be words meant to be "
              "said to the person or phone menu on the other end; some may be its private reasoning: thoughts about "
              "its brief, instructions, notes or plan, what it is about to do, or comments on what it heard.\n"
              "Copy out ONLY the sentences that are meant to be said out loud to the other end, exactly as written, "
              "one per line, in order. Leave out every sentence of reasoning, planning or commentary, even when it "
              "is mixed into a paragraph with speech. If there are none, write NONE.\n\nTEXT:\n" + text.strip())
    try:
        answer = await asyncio.wait_for((ask or _ask_classifier)(prompt), CLASSIFY_S)
    except Exception as e:
        logger.warning("speech classifier failed, saying nothing: %s", e or type(e).__name__)
        return ""
    keep = [line.strip().strip('"') for line in answer.splitlines()]
    keep = [line for line in keep if line and line.upper() != "NONE" and _verbatim(line, text) and not leaks(line)]
    return " ".join(keep)
