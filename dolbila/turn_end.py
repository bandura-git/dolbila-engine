"""Whether the other side has finished talking, decided by Jev (TypeSafe's System One model) in ~0.1 s.

Without it every reply waits a fixed 0.5 s of silence after their last word: slow after a finished sentence, and
still early enough to cut in when they pause mid-sentence to think.
Jev reads their words so far and says finished or not: a finished sentence gets an answer after 0.25 s of silence,
an unfinished one ("...but still has to come faster after I") waits up to 1.5 s for the rest, and an unsure one
keeps the old 0.5 s. Measured from a laptop: 85 ms median, 115 ms p90; at P >= 0.8 or <= 0.2 it was
right 54 times out of 54. English only. Any error or a slow answer falls back to the old 0.5 s.

TYPESAFE_API_KEY turns it on; without it the session keeps the fixed 0.5 s.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import aiohttp
from livekit.agents import llm

logger = logging.getLogger("dolbila.turn")

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.getenv("JEV_MODEL", "jev-latest")
FINISHED_DELAY = 0.25  # silence before answering a sentence Jev calls finished (endpointing min_delay)
UNFINISHED_DELAY = 1.5  # the most we wait for the rest of one it calls unfinished (endpointing max_delay)
UNSURE_DELAY = 0.5  # the old fixed wait, for everything in between
FINISHED_P, UNFINISHED_P = 0.8, 0.2
TIMEOUT_S = 0.4
QUESTIONS = {
    "turn": {
        "type": "choice",
        "instructions": "On a phone call, has the caller finished their turn, so the agent can reply now? Judge "
                        "only by the caller's words: a complete thought, answer or question is finished; a sentence "
                        "that stops mid-clause, on a conjunction, filler, or an unfinished list or number is not "
                        "finished.",
        "criteria": {
            "finished": "The caller's last utterance is a complete thought, answer or question; the agent should "
                        "reply now.",
            "not_finished": "The caller stopped mid-sentence (trailing 'and', 'but', 'like', 'um', 'my name is', an "
                            "incomplete phrase) and will keep talking; the agent should wait.",
        },
    },
}


def enabled(language: str) -> bool:
    return language == "en" and bool(os.getenv("TYPESAFE_API_KEY"))


class JevTurnDetector:
    """LiveKit's turn detector protocol: answers after min_delay unless predict_end_of_turn comes in under
    unlikely_threshold, then after max_delay. An unsure answer is held back here until the old 0.5 s."""

    def __init__(self, log=None) -> None:
        self._key = os.environ["TYPESAFE_API_KEY"]
        self._http: aiohttp.ClientSession | None = None
        self._log = log or (lambda s: None)

    @property
    def model(self) -> str:
        return MODEL

    @property
    def provider(self) -> str:
        return "typesafe"

    async def unlikely_threshold(self, language) -> float | None:
        return UNFINISHED_P

    async def supports_language(self, language) -> bool:
        return True  # only English calls get this detector (see enabled)

    async def warm(self) -> None:
        """Open the connection while the phone rings, so the first answer doesn't pay for TLS."""
        try:
            await self._ask("", "Hello?")
        except Exception as e:
            logger.info("warming Jev failed: %s", e)

    async def _ask(self, agent_line: str, heard: str) -> float:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=TIMEOUT_S))
        body = {"model": MODEL, "state": {"agent_last_line": agent_line, "caller_transcript_so_far": heard},
                "questions": QUESTIONS}
        async with self._http.post(URL, json=body, headers={"Authorization": f"Bearer {self._key}"}) as r:
            r.raise_for_status()
            return float((await r.json())["answers"]["turn"]["probabilities"]["finished"])

    async def predict_end_of_turn(self, chat_ctx: llm.ChatContext, *, timeout: float | None = None) -> float:
        t0 = time.monotonic()
        heard, agent_line = "", ""
        for item in reversed(chat_ctx.items):
            if item.type != "message":
                continue
            if item.role == "user" and not agent_line and not heard:
                heard = (item.text_content or "").strip()
            elif item.role == "assistant" and heard:
                agent_line = (item.text_content or "").strip()
                break
        if not heard:
            return 1.0
        try:
            p = await asyncio.wait_for(self._ask(agent_line, heard), TIMEOUT_S)
        except Exception as e:
            logger.info("Jev didn't answer (%s): the old 0.5 s wait", e)
            p = 0.5
        took = time.monotonic() - t0
        if p >= FINISHED_P:
            verdict = "finished"
        elif p <= UNFINISHED_P:
            verdict = "unfinished"
        else:  # LiveKit has only two waits, so the one in between is spent here
            verdict = "unsure"
            await asyncio.sleep(max(0.0, UNSURE_DELAY - FINISHED_DELAY - took))
            p = 1.0
        self._log(f"turn end: {verdict} ({took * 1000:.0f} ms) on \"{heard[-60:]}\"")
        return p

    async def aclose(self) -> None:
        if self._http and not self._http.closed:
            await self._http.close()
