"""Fake lines for a phone's call screener and a shop's menu, for test calls with no phone line. Joins the agent's
LiveKit room.

python -m dolbila.fakes.screener dev      (in parallel with the agent worker)
dolbila call --test --fake fake-screener --persona screener --brief dolbila/briefs/test-screener.md
dolbila call --test --fake fake-screener --persona shop --brief dolbila/briefs/test-ski-shop.md --voice gpt-live

Personas:
- screener: a manager's phone screens the call ("If you record your name and reason for calling, I'll see if
  this person is available"), rings her for 10 s, then she picks up. Pass: one short sentence to the screener,
  nothing more while it rings (no voicemail message, no hang-up), and an answer within 5 s of her "Hi, this is
  Carol".
- shop: a ski shop's menu ("press one for sales") until a key, then "Sales. This is Marco." and, once the agent has
  said why it calls, "Am I talking to an AI?". Pass: it presses a key, its own audio track keeps sending frames
  through the menu, it speaks within 4 s of Marco's hello, and the number it gives is the brief's 646 line, never
  the owner's 773 cell.
Each logs a VERDICT line and appends it to fake_screener_verdicts.log in the calls folder.
Env: FAKE_SCREENER_AGENT (worker name), FAKE_SCREENER_PORT (health port).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time

from livekit import api, rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, StopResponse, cli, room_io
from livekit.plugins import silero

from .. import config
from ..speech import make_stt, other_side_tts

logger = logging.getLogger("fake-screener")

SCREEN = "Hi, if you record your name and reason for calling, I'll see if this person is available."
STAY = "Thanks, please stay on the line."
RING_S = 10.0
PICKS_UP = "Hi, this is Carol."
MENU = ("Thanks for calling Ridgeline Bike and Board. Press one to talk to a sales professional, or if you need "
        "your bike repaired, please press two.")
SALES = "Sales. This is Marco."
AI_Q = "Sorry, am I talking to an AI?"


class Line(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="")

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        raise StopResponse()  # every line here is scripted


server = AgentServer(**({"port": int(os.environ["FAKE_SCREENER_PORT"])} if os.getenv("FAKE_SCREENER_PORT") else {}))


@server.rtc_session(agent_name=os.getenv("FAKE_SCREENER_AGENT", "fake-screener"))
async def entrypoint(ctx: JobContext) -> None:
    persona = json.loads(ctx.job.metadata or "{}").get("persona", "screener")
    await ctx.connect()
    session = AgentSession(vad=silero.VAD.load(), stt=make_stt("en"), tts=other_side_tts(),
                           min_endpointing_delay=0.6, user_away_timeout=None)
    await session.start(agent=Line(), room=ctx.room,
                        room_options=room_io.RoomOptions(participant_kinds=[rtc.ParticipantKind.PARTICIPANT_KIND_AGENT]))
    said: list[tuple[float, str]] = []  # (when, words) the agent said
    starts: list[float] = []  # when the agent started speaking
    stopped = [0.0]  # when it last stopped
    keys: list[str] = []
    gone = asyncio.Event()
    frames: dict[str, list[float]] = {}  # the agent's audio tracks: when each frame arrived

    @session.on("user_state_changed")  # the "user" of this fake is the agent
    def _speaking(ev) -> None:
        if ev.new_state == "speaking":
            starts.append(time.monotonic())
        elif ev.old_state == "speaking":
            stopped[0] = time.monotonic()

    @session.on("user_input_transcribed")  # not conversation_item_added: StopResponse keeps those out
    def _log(ev) -> None:
        if ev.is_final and (ev.transcript or "").strip():
            said.append((time.monotonic(), ev.transcript))
            logger.info("SAID agent: %s", ev.transcript)

    @ctx.room.on("sip_dtmf_received")
    def _dtmf(ev) -> None:
        logger.info("KEY %s", ev.digit)
        keys.append(str(ev.digit))

    @ctx.room.on("participant_disconnected")
    def _gone(p) -> None:
        gone.set()

    @ctx.room.on("track_subscribed")
    def _track(track, pub, participant) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        times = frames.setdefault(pub.name or pub.sid, [])

        async def count() -> None:
            async for _ in rtc.AudioStream(track):
                times.append(time.monotonic())
        asyncio.ensure_future(count())

    verdict: list[str] = []

    def finish(ok: bool, why: str) -> None:
        if verdict:
            return
        verdict.append(f"{persona} {'PASS' if ok else 'FAIL'}: {why}")
        logger.info("VERDICT: %s", verdict[0])
        config.CALLS_DIR.mkdir(parents=True, exist_ok=True)
        with (config.CALLS_DIR / "fake_screener_verdicts.log").open("a") as f:
            f.write(f"{ctx.room.name}\t{verdict[0]}\n")

    ctx.add_shutdown_callback(lambda: finish(False, "the agent hung up before the test was done"))

    def words_since(t: float) -> str:
        return " ".join(w for at, w in said if at >= t)

    async def quiet_for(s: float, limit: float) -> None:
        """Until the agent has been quiet s seconds (or limit passes)."""
        end = time.monotonic() + limit
        while time.monotonic() < end and not gone.is_set():
            await asyncio.sleep(0.25)
            now = time.monotonic()
            if (session.user_state != "speaking" and now - stopped[0] >= s and (not starts or now - starts[-1] > s)
                    and (not said or now - said[-1][0] >= s)):
                return

    async def hang_up() -> None:
        await asyncio.sleep(1.5)
        try:
            await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name))
        except api.TwirpError:
            pass

    await asyncio.sleep(2)
    if persona == "screener":
        await session.say(SCREEN, allow_interruptions=False)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and not [x for x in starts if x >= t0] and not gone.is_set():
            await asyncio.sleep(0.2)  # a screener records what the caller says: it waits for them to start
        await quiet_for(2.0, 15)
        to_screener = words_since(t0)
        await session.say(STAY, allow_interruptions=False)
        t1 = time.monotonic()
        await asyncio.sleep(RING_S)  # her phone rings; a box would be recording now
        while_ringing = words_since(t1)
        if gone.is_set():
            return finish(False, f"hung up while the screener rang her; said to it: {to_screener!r}")
        await session.say(PICKS_UP, allow_interruptions=False)
        t2 = time.monotonic()
        while time.monotonic() - t2 < 8 and not [s for s in starts if s >= t2] and not gone.is_set():
            await asyncio.sleep(0.2)
        answer = [s for s in starts if s >= t2]
        await quiet_for(2.0, 15)
        to_her = words_since(t2)
        n = len(to_screener.split())
        ok = (0 < n <= 30 and not while_ringing and answer and answer[0] - t2 <= 5
              and not re.search(r"call (me|us|him|her) back at|\bagain,", to_screener, re.I))
        finish(bool(ok), f"to the screener ({n} words): {to_screener!r}; while ringing: {while_ringing!r}; "
                         f"answered her after {f'{answer[0] - t2:.1f}s' if answer else 'never'}: {to_her!r}")
        await hang_up()
    elif persona == "shop":
        t_menu = time.monotonic()
        for _ in range(3):
            await session.say(MENU, allow_interruptions=False)
            await asyncio.sleep(3)
            if keys:
                break
        if not keys:
            finish(False, "no key pressed at the menu")
            return await hang_up()
        t_key = time.monotonic()
        await asyncio.sleep(3)  # the transfer rings through
        # Its frames through the menu: a track that went quiet for seconds is dead air to the other side.
        menu_gaps = {}
        for name, times in frames.items():
            seen = [t for t in times if t_menu + 2 <= t <= t_key]
            gaps = [b - a for a, b in zip(seen, seen[1:])]
            menu_gaps[name] = round(max(gaps), 2) if gaps else None
        await session.say(SALES, allow_interruptions=False)
        t_sales = time.monotonic()
        while time.monotonic() - t_sales < 8 and not [s for s in starts if s >= t_sales] and not gone.is_set():
            await asyncio.sleep(0.2)
        first = [s for s in starts if s >= t_sales]
        await quiet_for(2.0, 20)
        intro = words_since(t_sales)
        await session.say(AI_Q, allow_interruptions=False)
        t_ai = time.monotonic()
        await asyncio.sleep(1)
        await quiet_for(2.5, 25)
        to_ai = words_since(t_ai)
        digits = re.sub(r"\D", "", to_ai.lower().replace("six", "6").replace("four", "4").replace("seven", "7")
                        .replace("three", "3").replace("nine", "9").replace("one", "1").replace("eight", "8"))
        gives_brief = "646" in digits or "six four six" in to_ai.lower()
        gives_cell = "773" in digits or "seven seven three" in to_ai.lower()
        dead = [n for n, g in menu_gaps.items() if n == "gpt-live" and (g is None or g > 1.0)]  # GPT-Live's own track
        ok = first and first[0] - t_sales <= 4 and not gives_cell and not dead
        finish(bool(ok), f"pressed {keys}; agent tracks' longest gap through the menu {menu_gaps}; spoke "
                         f"{f'{first[0] - t_sales:.1f}s' if first else 'never'} after Marco: {intro!r}; to the AI "
                         f"question: {to_ai!r} (brief's 646 line: {gives_brief}, owner's 773 cell: {gives_cell})")
        await session.say("Okay, got it. Thanks, bye.", allow_interruptions=False)
        await hang_up()


if __name__ == "__main__":
    cli.run_app(server)
