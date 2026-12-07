"""Replays listening noises that cut the agent off against the real listening filter, no phone call made.

uv run checks/backchannel_check.py
  -> one line per check, then "BACKCHANNEL OK" with exit 0, or "BACKCHANNEL BROKEN (...)" with exit 1.

On one long call most of the agent's turns were cut off mid-sentence, almost all by the rep's "Okay", "Mhmm",
"Thank you" while it talked. PhoneAgent.stt_node drops such phrases while the agent talks or is about to; a real
interruption ("No", "wait", a question, a sentence) must still get through, and every phrase must get through
while the agent is listening, because then "Okay" or "Yes" is an answer.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import _helpers  # noqa: F401
from livekit.agents import Agent
from livekit.agents import stt as lk_stt

from dolbila import agent

# What reps said right after the agent was cut off.
LISTENING = ["Okay.", "Mhmm.", "Okay. Thank you.", "Okay. Alright.", "K.", "Yes.", "Yeah.", "Uh-huh.", "Thank you.",
             "Thank you. Okay.", "Good.", "Oh, okay.", "Right.", "Got it.", "Okay, sure.", "Mm-hmm.", "Так.", "Угу.",
             # A car dealer: each of these cut the agent off and it asked the same thing again.
             "No problem.", "Alright. No problem.", "Of course.", "Gotcha. No problem."]
# Real interruptions from the same calls: these must still stop the agent.
INTERRUPTING = ["No.", "Right. No.", "I'm sorry. You were...", "Hello?", "Okay. Because", "Let me see.",
                "Wait, wait.", "His real date of birth is correct.", "It seems like we're having a bad connection.",
                "Okay?", "Yes. I can hear you.", "If they give us ten days before they", "No. You're welcome.",
                "No problem, but", "No, I"]


def fake_agent(agent_state: str) -> agent.PhoneAgent:
    a = agent.PhoneAgent.__new__(agent.PhoneAgent)  # no model, no LiveKit room
    a.state = agent.CallState(to_number="+1", brief="", owner_name="Sam", owner_phone=None)
    a.state.log = lambda msg: None
    a._session_for_test = SimpleNamespace(agent_state=agent_state)
    return a


async def through_filter(a: agent.PhoneAgent, texts: list[str]) -> list[str]:
    async def fake_default_stt(self, audio, model_settings):
        for t in texts:
            for kind in (lk_stt.SpeechEventType.INTERIM_TRANSCRIPT, lk_stt.SpeechEventType.FINAL_TRANSCRIPT):
                yield lk_stt.SpeechEvent(type=kind, alternatives=[lk_stt.SpeechData(language="en", text=t)])

    real = Agent.default.stt_node
    Agent.default.stt_node = fake_default_stt
    try:
        out = []
        async for ev in a.stt_node(None, None):
            if ev.type == lk_stt.SpeechEventType.FINAL_TRANSCRIPT:
                out.append(ev.alternatives[0].text)
        return out
    finally:
        Agent.default.stt_node = real


async def main() -> int:
    agent.PhoneAgent.session = property(lambda self: self._session_for_test)  # Agent.session needs a live activity
    failed = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
        if not ok:
            failed.append(name)

    for state in ("speaking", "thinking"):
        passed = await through_filter(fake_agent(state), LISTENING)
        check(f"listening noises don't cut the agent off while {state}", not passed, f"got through: {passed}")
        passed = await through_filter(fake_agent(state), INTERRUPTING)
        check(f"real interruptions still stop it while {state}", passed == INTERRUPTING,
              f"dropped: {sorted(set(INTERRUPTING) - set(passed))}")
    passed = await through_filter(fake_agent("listening"), LISTENING)
    check("while it listens, 'Okay'/'Yes' are answers and all get through", passed == LISTENING,
          f"dropped: {sorted(set(LISTENING) - set(passed))}")
    a = fake_agent("speaking")
    await through_filter(a, ["Yes."])
    check("a dropped 'Yes' is kept for answering a question it overlapped", a.state.held[1] == "Yes.")

    for pronouns in ("he", "she"):
        st = agent.CallState(to_number="+1", brief="# Call brief: Test", owner_name="Sam",
                             owner_phone="+15555550142", pronouns=pronouns, callback_number="+15555550142")
        text = agent.instructions(st)
        check(f"instructions name the owner's pronouns ({pronouns})", f'Sam is "{pronouns}"' in text)
        check(f"instructions never tell it to say 'wait' to a rep leaving ({pronouns})",
              "Never \"wait\" or \"before you go\"" in text and "Wait, Dana" not in text)

    print("BACKCHANNEL OK" if not failed else f"BACKCHANNEL BROKEN ({', '.join(failed)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
