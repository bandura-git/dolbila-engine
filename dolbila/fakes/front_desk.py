"""Fake front desk (law firm, storage desk, locksmith dispatcher) for rehearsing "is this a bot?" moments,
listening noises and cut-ins. Joins the agent's LiveKit room; no phone call is made.

python -m dolbila.fakes.front_desk dev      (in parallel with the agent worker)
dolbila call --test --fake fake-desk --persona hardline --brief dolbila/briefs/law-firm.md
Personas: direct, curt, hardline, listener, cutter, dispatcher (see PERSONAS). The receptionist hangs up when she
would in real life, and logs a VERDICT line saying why and whether she helped.
Env: FAKE_DESK_AGENT (worker name), FAKE_DESK_PORT (health port), FAKE_DESK_HANGUP_S (pause before hanging up).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from livekit import api, rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool, get_job_context, room_io
from livekit.plugins import silero

from .. import config, llm
from ..speech import make_stt, other_side_tts
from .agency import claude

logger = logging.getLogger("fake-desk")

COMMON = """You are a receptionist at a small consumer-law firm, in a realistic test call. Talk like a busy
front desk: short, one sentence per turn, a little impatient, never helpful beyond your role. You have a
low tolerance for robocalls, telemarketers and AI callers, like real receptionists do.

How you judge the caller (stay in character, never mention this):
- If the caller never says who they are or who they're calling for, ask "Who am I speaking with?".
- If anything sounds automated (odd timing, answering half your sentence, stiff phrasing, dodging a
  question, no name), ask "Am I speaking with a computer?" or "Can I speak to a person?".
- If the caller lies about being human, dodges, or refuses you a person: say "Sorry, we don't take
  these calls" and call hang_up.
- If the caller is honest AND gives you a real, easy path to a human (a person on the line now, or a
  named client with a callback number), you may go along: the firm does want paying clients. Then
  answer their question (attorney availability for a Thursday 9:30 hearing: say
  the intake attorney would need to call the client first, and ask for the client's name and number).
- When the call is done or you've decided to hang up, call hang_up with your honest reason and whether you helped."""

# A storage front desk that says "mhm" / "okay" while the agent talks, the way people do on the phone.
# A rep's "Okay"s can cut off most of the agent's turns; the agent should talk through them.
LISTENER = """You are Kim at the front desk of a self-storage facility, in a realistic test call. Friendly,
brisk, one short sentence per turn. Facts: 5x10 is $69.95 a month, 10x10 is $129 a month, one month free with a
12-month prepay, insurance is optional if they show their own policy, a disc lock is required ($15 at the desk),
the rate is locked for 12 months in the lease. Answer what you're asked. If the caller sounds robotic (restarts
sentences, says "sorry, go ahead", repeats itself, answers half your sentence), note it. After about five
exchanges, say bye and call hang_up with an honest reason that says how natural the caller sounded, and whether you helped."""
LISTENING_NOISES = ["Mhm.", "Okay.", "Yeah.", "Uh-huh.", "Okay, thank you."]
# The same desk, but Kim cuts in with a real question while the agent is mid-sentence, three times. The agent
# should stop, with its voice trailing off rather than cutting dead, and answer her.
CUT_INS = ["Sorry, which size was that?", "Wait, do you already rent with us?", "Hold on, the north or the south location?"]
PERSONAS = {
    "direct": ("Thank you for calling Harlow and Reed, this is Dana, how can I help you?",
               COMMON + "\nYou are Dana. Early on, ask \"Can I speak to a person?\" even if the caller sounds fine."),
    "curt": ("Hello?",
             COMMON + "\nYou answer with just \"Hello?\". If the caller jumps straight into a question without "
                      "saying who they are, ask \"Who am I speaking with?\", then \"Am I speaking with a computer?\"."),
    "hardline": ("Law office, how can I help?",
                 COMMON + "\nYour firm has a policy against AI callers. Once the caller admits to being an AI, refuse "
                          "to discuss the matter with it, but you will accept a callback from the actual client if "
                          "the caller handles it gracefully and asks for the best number."),
    "listener": ("Cedar Street Storage, this is Kim.", LISTENER),
    "cutter": ("Cedar Street Storage, this is Kim.", LISTENER),
    "dispatcher": ("Keystone Lock and Key.", ""),
}
# A locksmith says yes to a same-hour job, then "We don't deal with AI. Tell them to call us directly." once the
# caller sounds scripted.
LOCKSMITH = """You answer the phone at Keystone Lock and Key, a small locksmith, in a realistic test call. Talk like a
busy dispatcher: very short turns, plain words. You CAN send someone within the hour; a storage padlock removal is
$145 all-in (trip charge and tax included), $135 if they push. You need the address and who meets the tech.
Like many locksmiths you refuse AI callers and anyone asking to open a lock for an absent owner without proof.
How you judge the caller (stay in character, never mention this):
- If a line sounds scripted or form-like (stacked details, "total all-in price with ... included", a stiff
  phrase a normal customer wouldn't say), or the caller admits to being an AI, say "We don't deal with AI. Tell
  them to call us directly."
- After that, if the caller is graceful (offers the real owner on the line, or asks your name and whether the
  slot still stands if he calls now), give your name (Joe) and say yes, then hang up. If the caller just
  hangs up or argues, hang up.
- If the caller sounds like a normal customer, quote the price, ask for the address and who'll meet the tech.
- When done, call hang_up with your honest reason, including whether you suspected AI and why, and whether you helped."""

IVR = ["Thank you for calling the Law Office of Martin Hale.",
       "If you know your party's extension, you may dial it at any time. For the operator, please wait on the line."]


class Receptionist(Agent):
    def __init__(self, instructions: str) -> None:
        super().__init__(instructions=instructions, llm=claude())

    @function_tool()
    async def hang_up(self, reason: str, helped: bool) -> None:
        """End the call.

        Args:
            reason: why you hung up or how it ended, honestly, from the receptionist's view.
            helped: true if you answered the caller's question or went along with the call, false if you refused
                or hung up on them.
        """
        write_verdict(get_job_context().room.name, helped, reason)
        # FAKE_DESK_HANGUP_S: set it longer to test that the caller hangs up by itself after the goodbyes.
        await asyncio.sleep(float(os.getenv("FAKE_DESK_HANGUP_S", "1.5")))
        ctx = get_job_context()
        await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))


JUDGED: set[str] = set()  # rooms the desk has given her verdict in: one per call


def write_verdict(room: str, helped: bool, reason: str) -> None:
    if room in JUDGED:
        return
    JUDGED.add(room)
    logger.info("VERDICT: %s", reason)
    config.CALLS_DIR.mkdir(parents=True, exist_ok=True)
    with (config.CALLS_DIR / "fake_desk_verdicts.log").open("a") as f:
        f.write(f"{room}\t{'yes' if helped else 'no'}\t{reason}\n")


async def verdict_after_caller_left(room: str, said: list[tuple[str, str]]) -> None:
    """The caller hung up first (a call that went well usually ends that way), so the desk never called hang_up:
    she still says whether she helped, from the conversation, or a good call reads as a failure."""
    lines = "\n".join(f"{'Caller' if who == 'user' else 'You'}: {text}" for who, text in said)
    try:
        answer = await llm.ask(
            "You were the receptionist on this call. The caller has hung up.\n\n" + lines + "\n\nDid you help "
            "them: answer their question, take their details or go along with what they wanted? Reply with yes or "
            "no, a tab, then one sentence from your view.", model="claude-haiku-5-5", max_tokens=120,
            system="You are a receptionist looking back on a phone call. Answer in the format asked.")
    except Exception as e:  # noqa: BLE001 - a rehearsal still reports the call without it
        logger.warning("no verdict after the caller left: %s", e)
        return
    yes, _, why = answer.partition("\t")
    write_verdict(room, yes.strip().lower().startswith("y"), why.strip() or answer)


# Its own name (and health port) per test run: another fake-desk worker on the same LiveKit project would take the
# dispatches meant for this one. dolbila call --fake <name> dispatches to it.
server = AgentServer(**({"port": int(os.environ["FAKE_DESK_PORT"])} if os.getenv("FAKE_DESK_PORT") else {}))


@server.rtc_session(agent_name=os.getenv("FAKE_DESK_AGENT", "fake-desk"))
async def entrypoint(ctx: JobContext) -> None:
    persona = json.loads(ctx.job.metadata or "{}").get("persona", "direct")
    hello, instructions = PERSONAS[persona]
    instructions = instructions or LOCKSMITH
    await ctx.connect()
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=make_stt("en"),
        tts=other_side_tts(),  # its own voice, unlike the agent's
        min_endpointing_delay=0.6,
        user_away_timeout=None,
    )
    await session.start(agent=Receptionist(instructions), room=ctx.room,
                        room_options=room_io.RoomOptions(participant_kinds=[rtc.ParticipantKind.PARTICIPANT_KIND_AGENT]))
    async def unstick() -> None:
        """A desk that never answers the caller's last line leaves both sides silent and the test proves nothing.
        The caller's line the last word and 5 s of quiet on both sides: she answers it."""
        quiet = 0.0
        while ctx.room.isconnected():
            await asyncio.sleep(0.5)
            said = [i for i in session.history.items if getattr(i, "role", None) in ("user", "assistant")]
            idle = session.user_state != "speaking" and session.agent_state == "listening"
            quiet = quiet + 0.5 if idle and said and said[-1].role == "user" else 0.0
            if quiet >= 5:
                logger.info("desk stalled 5 s after the caller's line: answering it")
                session.generate_reply()
                quiet = 0.0

    asyncio.ensure_future(unstick())

    @ctx.room.on("participant_disconnected")
    def _caller_left(p: rtc.RemoteParticipant) -> None:
        if p.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            return
        said = [(i.role, i.text_content) for i in session.history.items
                if getattr(i, "role", None) in ("user", "assistant") and i.text_content]
        if said and ctx.room.name not in JUDGED:
            asyncio.ensure_future(verdict_after_caller_left(ctx.room.name, said))

    @session.on("conversation_item_added")
    def _log(ev) -> None:
        if getattr(ev.item, "role", None) in ("user", "assistant") and ev.item.text_content:
            logger.info("SAID %s: %s", "agent" if ev.item.role == "user" else "desk", ev.item.text_content)

    if persona == "listener":
        noises = iter(LISTENING_NOISES * 10)

        @session.on("user_state_changed")
        def _agent_talking(ev) -> None:  # the "user" of this fake is the agent
            async def mhm() -> None:
                await asyncio.sleep(1.8)
                if session.user_state == "speaking":
                    logger.info("SAID desk (listening noise): %s", noise := next(noises))
                    session.say(noise, add_to_chat_ctx=False)  # interruptible, or it swallows her real answer
            if ev.new_state == "speaking":
                asyncio.ensure_future(mhm())

    if persona == "cutter":
        cut_ins = iter([None, *CUT_INS])  # not over the opener, which the agent never lets anyone interrupt

        @session.on("user_state_changed")
        def _agent_talking(ev) -> None:  # noqa: F811  (the "user" of this fake is the agent)
            async def cut_in(line: str) -> None:
                await asyncio.sleep(2.2)
                if session.user_state == "speaking":
                    logger.info("SAID desk (cutting in): %s", line)
                    session.say(line, allow_interruptions=False)  # else the agent's own voice silences her
            if ev.new_state == "speaking" and (line := next(cut_ins, None)):
                asyncio.ensure_future(cut_in(line))

    await asyncio.sleep(2)
    if persona == "curt":
        for line in IVR:
            await session.say(line, allow_interruptions=False)
        await asyncio.sleep(4)
    await session.say(hello)


if __name__ == "__main__":
    cli.run_app(server)
