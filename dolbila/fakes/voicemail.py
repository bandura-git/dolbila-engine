"""Fake voicemail box: a business greeting, a recording, then the send menu. Tests that the agent speaks its message
soon after the greeting instead of staying silent through the recording, and then sends it (3) rather than erasing
it (2). Joins the agent's LiveKit room; no phone call is made.

python -m dolbila.fakes.voicemail dev      (in parallel with the agent worker)
dolbila call --test --fake fake-voicemail --brief dolbila/briefs/voicemail-test.md
The box plays the facility greeting word for word, records until the agent has been quiet for 4 s (or 30 s pass),
plays the send menu, and logs a VERDICT line: how long after the greeting the agent spoke, what it said, which key
it pressed. Pass: spoke within ~6 s, then pressed 3 or hung up (hanging up after the message saves it on real boxes).
Env: FAKE_VM_AGENT (worker name), FAKE_VM_PORT (health port), FAKE_VM_BOX=carrier (a carrier's box instead),
FAKE_VM_GAP (seconds between greeting lines).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from livekit import api, rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, StopResponse, cli, room_io
from livekit.plugins import silero

from .. import config
from ..speech import make_stt, other_side_tts

logger = logging.getLogger("fake-voicemail")

INTRO = ["Thank you for calling Maple Hill Storage. We're located at twenty four ten Orchard Way.",
         "To make a payment, gain access to the property or make changes to your account, please download the "
         "Maple Hill Storage app or visit us at maple hill storage dot com."]
GREETING = ("You can find the app in the Google Play or Apple Play Store. To speak with a property manager, please "
            "leave a brief message, and we will return your call. We care about your business, and thank you for "
            "choosing Maple Hill Storage. Have a wonderful day.")
if os.getenv("FAKE_VM_BOX") == "carrier":  # a mobile carrier's box, where agents tend to stay silent
    INTRO = ["Your call has been forwarded to voice mail.", "The person you're trying to reach is not available."]
    GREETING = "At the tone, please record your message. When you have finished recording, you may hang up."
MENU = ("To listen to your message, press one. To erase and rerecord, press two. To send, press three. "
        "To send this message as urgent, press four.")
RECORD_MAX_S = 30.0
DONE_QUIET_S = 4.0
KEY_WAIT_S = 20.0


class Box(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="")

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        raise StopResponse()  # a recording box never answers


server = AgentServer(**({"port": int(os.environ["FAKE_VM_PORT"])} if os.getenv("FAKE_VM_PORT") else {}))


@server.rtc_session(agent_name=os.getenv("FAKE_VM_AGENT", "fake-voicemail"))
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(vad=silero.VAD.load(), stt=make_stt("en"), tts=other_side_tts(),
                           min_endpointing_delay=0.6, user_away_timeout=None)
    await session.start(agent=Box(), room=ctx.room,
                        room_options=room_io.RoomOptions(participant_kinds=[rtc.ParticipantKind.PARTICIPANT_KIND_AGENT]))
    heard: list[str] = []
    spoke_at: list[float] = []
    last_speech = [0.0]
    keys: asyncio.Queue[str] = asyncio.Queue()
    gone = asyncio.Event()

    @session.on("user_state_changed")
    def _speaking(ev) -> None:
        if ev.new_state == "speaking":
            spoke_at.append(time.monotonic())
        last_speech[0] = time.monotonic()

    @session.on("user_input_transcribed")  # not conversation_item_added: StopResponse keeps those out
    def _log(ev) -> None:
        if ev.is_final and (ev.transcript or "").strip():
            heard.append(ev.transcript)
            logger.info("SAID agent: %s", ev.transcript)

    @ctx.room.on("sip_dtmf_received")
    def _dtmf(ev) -> None:
        logger.info("KEY %s", ev.digit)
        keys.put_nowait(ev.digit)

    @ctx.room.on("participant_disconnected")
    def _gone(p) -> None:
        gone.set()
        keys.put_nowait("hung up")

    end = [0.0]
    verdict: list[str] = []

    def finish(key: str) -> None:
        if verdict:
            return
        first = spoke_at[0] - end[0] if end[0] and spoke_at else None
        ok = first is not None and first <= 6 and key in ("3", "hung up")
        verdict.append(f"{'PASS' if ok else 'FAIL'}: spoke {f'{first:.1f}s' if first is not None else 'never'} after "
                       f"the greeting, then {'pressed ' + key if key != 'hung up' else 'hung up'}; said: {' '.join(heard)!r}")
        logger.info("VERDICT: %s", verdict[0])
        config.CALLS_DIR.mkdir(parents=True, exist_ok=True)
        with (config.CALLS_DIR / "fake_voicemail_verdicts.log").open("a") as f:
            f.write(f"{ctx.room.name}\t{verdict[0]}\n")

    async def on_shutdown() -> None:  # the agent ends a call by deleting the room, which ends this job too
        finish("hung up")

    ctx.add_shutdown_callback(on_shutdown)

    await asyncio.sleep(2)
    for line in INTRO + [GREETING]:
        await session.say(line, allow_interruptions=False)
        if line != GREETING:  # the carrier box pauses between lines, so each one is its own turn
            await asyncio.sleep(float(os.getenv("FAKE_VM_GAP", "0")))
    end[0] = time.monotonic()
    spoke_at.clear()
    logger.info("greeting ended; recording")
    while time.monotonic() - end[0] < RECORD_MAX_S:
        await asyncio.sleep(0.5)
        if gone.is_set():
            break
        if spoke_at and session.user_state != "speaking" and time.monotonic() - last_speech[0] >= DONE_QUIET_S:
            break
    await asyncio.sleep(1.5)  # let the last words reach the transcript
    if not gone.is_set():
        await session.say(MENU, allow_interruptions=False)
    try:
        key = await asyncio.wait_for(keys.get(), KEY_WAIT_S)
    except asyncio.TimeoutError:
        key = "none"
    finish(key)
    if gone.is_set():
        return
    await session.say("Your message has been sent. Goodbye." if key == "3" else "Message erased.",
                      allow_interruptions=False)
    try:
        await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))
    except api.TwirpError:  # the agent hung up meanwhile
        pass

if __name__ == "__main__":
    cli.run_app(server)
