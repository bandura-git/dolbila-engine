"""Fake government office line for latency tests: a robot menu, hold, then a human representative "Maria".
Tests the language key, stating a reason to a speech menu, waiting out hold, and the hand-off to a person.
Joins the same LiveKit room as the agent, so no real phone call is made.

python -m dolbila.fakes.agency dev      (in parallel with the agent worker)
dolbila call --test --fake fake-agency --brief dolbila/briefs/test.md
Ukrainian (a mobile operator's menu + operator):  FAKE_LANG=uk python -m dolbila.fakes.agency dev
                                                  dolbila call --test --fake fake-agency --language uk --brief dolbila/briefs/test-uk.md
"""

from __future__ import annotations

import asyncio
import logging
import os

from livekit import rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool, room_io
from livekit.plugins import anthropic, silero

from .. import config  # noqa: F401  (importing it loads the env file)
from ..speech import make_stt, make_tts

logger = logging.getLogger("fake-agency")

ROBOT = """You play the Northfield Licensing Office automated phone system in a test. Speak only these lines, in order,
one per turn, word for word, and nothing else:
1. (already said) "Thank you for calling the Northfield Licensing Office. For English, press 1. Para español, oprima 2."
2. After the caller presses a key: "In a few words, tell me the reason for your call."
3. After the caller states a reason: call the transfer_to_officer tool. Say nothing yourself.
If the caller says something off-script, repeat your current line."""

MARIA = """You are Maria, a Northfield Licensing Office representative, in a test call. Be realistic and brief
(one or two sentences per turn). Flow: ask who you are speaking with; ask for the reference number;
confirm the card's mailing date is three weeks ago; say you're opening a non-delivery service request;
give service request number S R 7 4 1 2 9; say it can take up to 30 days; then say goodbye."""


UK_ROBOT = """You play the Obrii Mobile Ukraine automated phone menu in a test, in Ukrainian. Speak only these
lines, in order, one per turn, word for word, and nothing else:
1. (already said) "Вітаємо в «Обрій Мобайл». Щоб змінити мову обслуговування, натисніть дев'ять. Щоб зв'язатися з оператором, натисніть нуль."
2. After the caller presses 0 (or says "оператор"): call the transfer_to_officer tool. Say nothing yourself.
If the caller presses another key or says something else, repeat line 1."""

UK_OPERATOR = """Ти Оксана, оператор «Обрій Мобайл», у тестовому дзвінку. Говори лише українською, коротко
(одне-два речення). Сценарій: запитай, яке питання; запитай номер, який треба відновити; запитай серійний
номер нової eSIM; скажи, що для перевірки власника потрібен сам абонент (паспорт або PUK-код старої картки),
і попроси з'єднати з ним. Якщо з'єднати не можуть, назви номер звернення 4 7 1 1 2 і скажи, що чекаєте
лист на support@example.com; потім попрощайся."""

LANG = os.getenv("FAKE_LANG", "en")
HOLD = {"en": ("Please hold while I transfer you to a representative.", "Your call is important to us. Please stay on the line."),
        "uk": ("Зачекайте, будь ласка, з'єдную з оператором.", "Ваш дзвінок дуже важливий для нас. Залишайтеся на лінії.")}
GREETING = {"en": "Thank you for calling the Northfield Licensing Office. For English, press 1. Para español, oprima 2.",
            "uk": "Вітаємо в «Обрій Мобайл». Щоб змінити мову обслуговування, натисніть дев'ять. Щоб зв'язатися з оператором, натисніть нуль."}


class Robot(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=UK_ROBOT if LANG == "uk" else ROBOT, llm=claude())

    @function_tool()
    async def transfer_to_officer(self) -> None:
        """Put the caller on hold, then a live officer picks up."""
        s = self.session
        await s.say(HOLD[LANG][0], allow_interruptions=False)
        await asyncio.sleep(4)
        await s.say(HOLD[LANG][1], allow_interruptions=False)
        await asyncio.sleep(4)
        s.update_agent(Maria())


class Maria(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=UK_OPERATOR if LANG == "uk" else MARIA, llm=claude())

    async def on_enter(self) -> None:
        await self.session.say("«Обрій Мобайл», оператор Оксана, добрий день. Чим можу допомогти?" if LANG == "uk"
                               else "Hi, thank you for holding, this is Maria with the Northfield Licensing Office. How can I help you?")


def claude() -> anthropic.LLM:
    """The fakes' talking model: Claude Haiku with the plain API key (ANTHROPIC_API_KEY)."""
    return anthropic.LLM(
        model="claude-haiku-5-5",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url="https://api.anthropic.com",
    )


server = AgentServer()


@server.rtc_session(agent_name="fake-agency")
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=make_stt(LANG),
        tts=make_tts(LANG, model="cartesia/sonic-3"),  # default voice, so it sounds unlike the agent
        min_endpointing_delay=0.6,
        user_away_timeout=None,
    )
    await session.start(
        agent=Robot(),
        room=ctx.room,
        room_options=room_io.RoomOptions(participant_kinds=[rtc.ParticipantKind.PARTICIPANT_KIND_AGENT]),
    )

    @ctx.room.on("sip_dtmf_received")
    def _dtmf(d: rtc.SipDTMF) -> None:
        logger.info("caller pressed %s", d.digit)
        session.generate_reply(user_input=f"[caller pressed {d.digit}]")

    await asyncio.sleep(2)
    await session.say(GREETING[LANG])
    # Real menus repeat themselves until a key is pressed.
    pressed = asyncio.Event()
    ctx.room.on("sip_dtmf_received", lambda d: pressed.set())
    for _ in range(3):
        try:
            await asyncio.wait_for(pressed.wait(), 10)
            break
        except asyncio.TimeoutError:
            await session.say(GREETING[LANG])


if __name__ == "__main__":
    cli.run_app(server)
