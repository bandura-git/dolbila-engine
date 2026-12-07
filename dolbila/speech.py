"""Speech-to-text and voice for the phone agent and the fake test line, each with a fallback chain.

Listening: Deepgram -> Cartesia -> LiveKit Inference.
Speaking:  Cartesia -> ElevenLabs -> the Mac's `say` -> LiveKit Inference  (Ukrainian and Russian)
           Cartesia -> Deepgram -> ElevenLabs -> the Mac's `say` -> LiveKit Inference  (English)
           TTS_MODEL="elevenlabs/eleven_v4_turbo" puts Eleven v4, then the same voice on Eleven flash, in front of
           Cartesia (any language).
A provider is in the chain only when its key is in .env (DEEPGRAM_API_KEY, CARTESIA_API_KEY, ELEVEN_API_KEY);
LiveKit Inference is always last. When one refuses (free credit used up, 429/402, outage) LiveKit's FallbackAdapter
moves to the next, even mid-call, and keeps retrying the first one in the background.
Free allowances: Deepgram $200 one-time credit; Cartesia 20k credits a month; ElevenLabs 10k credits a month;
LiveKit ~$2.50 a month (when it runs out the agent goes deaf). Deepgram has no Ukrainian voice, so
it's skipped for "uk"; English uses Deepgram before ElevenLabs so ElevenLabs' small allowance is kept for calls
only it can voice.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import random
import re
import shutil
import tempfile
import time
import wave

import aiohttp
from livekit.agents import APIConnectionError, inference, stt, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.plugins import cartesia, deepgram, elevenlabs

from . import config

STT_MODEL = os.getenv("STT_MODEL", "deepgram/nova-3")  # model name for Deepgram and LiveKit Inference
# Jacqueline: "confident, young American adult female" (Cartesia). Override with TTS_MODEL.
CARTESIA_VOICE = "cartesia/sonic-3:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
TTS_MODEL = os.getenv("TTS_MODEL", CARTESIA_VOICE)
# Backup voice when Cartesia is out: Deepgram Aura-2 "Thalia" (clear, confident, American female).
DEEPGRAM_VOICE = os.getenv("DEEPGRAM_VOICE", "aura-2-thalia-en")
# Multilingual v2 sounds the most natural in Ukrainian; eleven_flash_v2_5 is faster and costs half the credits.
ELEVEN_MODEL = os.getenv("ELEVEN_MODEL", "eleven_multilingual_v2")
ELEVEN_MODEL_EN = os.getenv("ELEVEN_MODEL_EN", "eleven_flash_v2_5")
# A premade voice, so the default works on every ElevenLabs plan (Voice Library voices return 402 on the free
# one): Jessica, conversational. Set ELEVEN_VOICE to any voice ID your account can use.
ELEVEN_VOICE = os.getenv("ELEVEN_VOICE", "cgSgspJ2msm6clMCkdW9")
# Google Chirp 3 HD "Gacrux" (TTS_MODEL="google/chirp3-hd:Gacrux"): a calm, mature voice, a touch quick like
# someone who makes these calls all day. Speech stays in Google's US.
CHIRP_RATE = float(os.getenv("CHIRP_RATE", "1.05"))
# Each language can have its own native voice instead of the English one with an accent.
ELEVEN_VOICES = {"en": ELEVEN_VOICE, "uk": os.getenv("ELEVEN_VOICE_UK", ELEVEN_VOICE),
                 "ru": os.getenv("ELEVEN_VOICE_RU", ELEVEN_VOICE)}
# Calm, even delivery for phone calls: a bit more stable than the default, no added style.
ELEVEN_SETTINGS = elevenlabs.VoiceSettings(stability=0.55, similarity_boost=0.75, style=0.0,
                                           use_speaker_boost=True, speed=0.92)  # a touch slower: 1.0 sounded too fast


# The Mac's own voices (`say`): free, offline, nothing to run out. With Cartesia out of credit, the next voice,
# LiveKit Inference, once made audio that a phone company's operators never heard.
MAC_VOICES = {"en": "Samantha", "uk": "Lesya", "ru": "Milena"}
MAC_SAMPLE_RATE = 24000  # same as Cartesia and LiveKit, so the fallback chain doesn't resample


class MacVoice(tts.TTS):
    def __init__(self, voice: str, rate: int = 185) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=MAC_SAMPLE_RATE, num_channels=1)
        self._voice, self._rate = voice, rate

    @property
    def model(self) -> str:
        return self._voice

    @property
    def provider(self) -> str:
        return "macos"

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
                   ) -> tts.ChunkedStream:
        return _MacVoiceStream(tts=self, input_text=text, conn_options=conn_options)


class _MacVoiceStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        voice: MacVoice = self._tts  # type: ignore[assignment]
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "say.wav")
            proc = await asyncio.create_subprocess_exec(
                "say", "-v", voice._voice, "-r", str(voice._rate), "-o", out,
                f"--data-format=LEI16@{MAC_SAMPLE_RATE}", "--", self._input_text,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            _, err = await proc.communicate()
            if proc.returncode:
                raise APIConnectionError(f"say failed: {err.decode(errors='replace')[:200]}")
            with wave.open(out) as w:
                pcm = w.readframes(w.getnframes())
        output_emitter.initialize(request_id=utils.shortuuid(), sample_rate=MAC_SAMPLE_RATE,
                                  num_channels=1, mime_type="audio/pcm")
        output_emitter.push(pcm)
        output_emitter.flush()


# Eleven v4 ranks first on the Artificial Analysis voice arena. It is only served on the Text to
# Dialogue WebSocket, which LiveKit's ElevenLabs plugin doesn't speak, hence this small client: one socket per
# sentence, audio streamed back as it arrives. v4 has only Stability and Similarity (no speed or style).
# TTS_MODEL="elevenlabs/eleven_v4_turbo[:voice_id]" puts it first, with Cartesia Jacqueline behind it.
ELEVEN_DIALOGUE_URL = "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
ELEVEN_DIALOGUE_RATE = 24000
# Each sentence is voiced on its own, so every one came out in the same even tone ("too the same"; it should
# also sound like it's thinking now and then). v4 ignores a speed setting but follows
# these tags, never reading them out. Measured on one sentence: plain 4.3 s, [casual] 4.2, [thoughtful] 4.6,
# [hesitant] 4.7, [quickly] 3.7, [slowly] 5.7 (too slow to use).
# "The melody of the voice should be different every time", or it sounds
# robotic. So every sentence gets a tag now, never the same one twice running; none of these is read
# out (checked with Deepgram on the same sentence). A sentence with "uh"/"um" in it is said in a thinking tone.
THINKING = re.compile(r"^\W*(hmm+|let me (see|think|check))\b|\b(um+|uh+)\b(?!-)", re.I)  # not "uh-huh"
# Then: "not robotic, but too artistic", "book kind of intonation". So everyday tones only: no [warmly], [upbeat].
# Then: "too 'sexy' or too playful" where it needed to be quick, like reading back a cell number.
# So no [relaxed] (slow and breathy) or [curious] (playful) at all; [thoughtful] only on a thinking lead-in.
# Then, on a test call, it sounded like screaming on "the background didn't start... we're
# fixing it now". Measured: v4 jumps to ~390 Hz on stressed words (her usual ~220) in every one of these tones, at
# any stability, [quickly] highest; [calmly] and [evenly] keep the peaks ~70 Hz lower at the same loudness.
# So no [quickly], and a line about a problem or a sorry is said only calmly.
TONES = ("[casual]", "[conversational]", "[matter-of-fact]", "[calmly]")
CALM_TONES = ("[calmly]", "[evenly]")
TROUBLE = re.compile(r"\b(sorry|apologi[sz]e|didn'?t|doesn'?t|isn'?t|wasn'?t|won'?t|can'?t|couldn'?t|not working|"
                     r"problem|issue|bug|broke|wrong|mistake|fix|fixing|fixed|error|fail)", re.I)
# A number read out or back (a phone number, a price, an extension), and a short acknowledgement: plain and businesslike.
NUMBERS = re.compile(r"\d{3}|\b(zero|oh|one|two|three|four|five|six|seven|eight|nine)\W+"
                     r"(zero|oh|one|two|three|four|five|six|seven|eight|nine)\W+"
                     r"(zero|oh|one|two|three|four|five|six|seven|eight|nine)\b|\b(hundred|thousand)\b", re.I)
PLAIN_TONES = ("[matter-of-fact]", "[casual]")
# "Oh okay" should sound like an exclamation only when it's really a surprise; otherwise it's a
# reaction or a filler and should be flatter. Measured on Amy: a short ack in [casual] peaks at 350-410 Hz (her
# speech sits near 220), [evenly] and [calmly] at 230-265 Hz and a few dB softer. So a filler ack is said evenly, and
# only an "Oh, ..." (played just for news, agent.NEWS_ACKS) keeps the livelier tones.
FILLER_TONES = ("[evenly]", "[calmly]")
SURPRISE_TONES = ("[casual]", "[conversational]")
SURPRISE = re.compile(r"^\W*oh\b", re.I)
# A plain "Okay," came out with the same pitch and length on every render, at any stability (measured:
# 0.80 s, ending at 192 Hz, nine times out of nine), so it sounded recorded; a tag changes it.
_last_tone = ["", 0.0]  # the tone, and when a short acknowledgement was said in it
# Then: an instant "Got it," and the reply after it were "two different intonations, two different worlds";
# "it all has to be on the same flow". So the sentence right after a short acknowledgement keeps its tone.
FLOW_S = 4.0
# On a rehearsal: "you make a lot of endings very higher", every question rose the same way and was
# "too clean", yet it must still be heard as a question. People say a what/when/how question falling, so most of
# those lose their "?" in the voice (the transcript keeps it); and a question is never said [curious], which rose most.
WH_QUESTION = re.compile(r"(^|[.!?]\s+)\W*((so|and|okay|um|uh|like|but)\W+)*(what|when|where|which|who|how|why)\b"
                         r"[^.!?]*\?\s*$", re.I)
QUESTION_TONES = ("[casual]", "[conversational]", "[matter-of-fact]")
FALL_ODDS = 0.6


def delivery(text: str, language: str) -> str:
    """The sentence with a tone tag in front, varied from sentence to sentence. English only: the tags are."""
    if language != "en" or text.lstrip().startswith("["):
        return text
    short = len(text.split()) <= 3 or (text.rstrip().endswith(",") and len(text.split()) <= 5)  # an instant ack
    question = text.rstrip().endswith("?")
    if question and WH_QUESTION.search(text) and random.random() < FALL_ODDS:
        text = text.rstrip()[:-1] + "."
    if not short and _last_tone[1] and time.monotonic() - _last_tone[1] < FLOW_S and not (
            question and _last_tone[0] not in QUESTION_TONES):
        tag = _last_tone[0]
    else:
        # The thinking tone only on a lead-in said on its own ("Hm, what else."), never over a question: "the
        # thinking intonation should come before the question, not in the question".
        tones = (PLAIN_TONES if NUMBERS.search(text) and not question else QUESTION_TONES if question
                 else ("[thoughtful]", "[hesitant]") if THINKING.search(text)
                 else (SURPRISE_TONES if SURPRISE.search(text) else FILLER_TONES) if short
                 else CALM_TONES if TROUBLE.search(text) else TONES)
        tag = random.choice([t for t in tones if t != _last_tone[0]] or tones)
    _last_tone[:] = [tag, time.monotonic() if short else 0.0]
    return f"{tag} {text}" if tag else text


# When ElevenLabs runs out of credits mid-month, every line first tried it, failed, was retried (LiveKit
# retries a voice ~2 s whatever the error) and only then fell back. The first "out of credits" now leaves it out of
# every call for an hour; after a top-up it is back within the hour.
ELEVEN_OUT = config.DATA_DIR / "eleven-out"
ELEVEN_OUT_S = 3600


def eleven_ok() -> bool:
    try:
        return time.time() - ELEVEN_OUT.stat().st_mtime > ELEVEN_OUT_S
    except OSError:
        return True


def eleven_refused(data: object) -> None:
    if "quota" in str(data):
        with contextlib.suppress(OSError):
            ELEVEN_OUT.touch()


class ElevenDialogueVoice(tts.TTS):
    def __init__(self, model: str, voice: str, language: str,
                 http_session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=ELEVEN_DIALOGUE_RATE, num_channels=1)
        self._model, self._voice, self._language, self._http = model, voice, language, http_session

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "elevenlabs"

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
                   ) -> tts.ChunkedStream:
        return _ElevenDialogueStream(tts=self, input_text=text, conn_options=conn_options)


class _ElevenDialogueStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        voice: ElevenDialogueVoice = self._tts  # type: ignore[assignment]
        if not eleven_ok():  # out of credits since this call began: straight to the next voice
            raise APIConnectionError("elevenlabs v4: out of credits")
        output_emitter.initialize(request_id=utils.shortuuid(), sample_rate=ELEVEN_DIALOGUE_RATE,
                                  num_channels=1, mime_type="audio/pcm")
        params = {"model_id": voice._model, "output_format": f"pcm_{ELEVEN_DIALOGUE_RATE}",
                  "language_code": voice._language}
        try:
            http = voice._http or utils.http_context.http_session()
        except RuntimeError:  # outside a call (speech_check.py): a session just for this line
            http = None
        try:
            async with contextlib.AsyncExitStack() as stack:
                http = http or await stack.enter_async_context(aiohttp.ClientSession())
                ws = await stack.enter_async_context(http.ws_connect(
                    ELEVEN_DIALOGUE_URL, params=params, headers={"xi-api-key": os.environ["ELEVEN_API_KEY"]},
                    timeout=aiohttp.ClientWSTimeout(ws_close=self._conn_options.timeout)))
                await ws.send_json({"voices": [voice._voice],
                                    "voice_settings": {"stability": 0.5, "similarity": 0.75}})
                await ws.send_json({"inputs": [{"text": delivery(self._input_text, voice._language),
                                                "voice_id": voice._voice}]})
                await ws.send_json({"close_socket": True})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    data = msg.json()
                    if data.get("error") or data.get("message"):  # e.g. out of credits: Cartesia takes over
                        eleven_refused(data)
                        raise APIConnectionError(f"elevenlabs v4: {str(data)[:200]}")
                    if data.get("audio"):
                        output_emitter.push(base64.b64decode(data["audio"]))
                    if data.get("is_final"):
                        break
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"elevenlabs v4: {e}") from e
        output_emitter.flush()


def stt_chain(lang: str = "en", http_session: aiohttp.ClientSession | None = None) -> list[tuple[str, stt.STT]]:
    """lang: "en" or a language code such as "uk". Returns [(provider, stt)] in fallback order."""
    chain: list[tuple[str, stt.STT]] = []
    if os.getenv("DEEPGRAM_API_KEY"):
        model = STT_MODEL.split("/", 1)[-1].split(":")[0]
        # mip_opt_out: Deepgram may otherwise keep call audio to improve its models, and no AI should be
        # trained on a user's calls.
        chain.append(("deepgram", deepgram.STT(
            model=model, language={"en": "en-US", "ru": "multi"}.get(lang, lang), mip_opt_out=True,
            http_session=http_session)))
    if os.getenv("CARTESIA_API_KEY"):
        chain.append(("cartesia", cartesia.STT(model="ink-whisper", language=lang, http_session=http_session)))
    model = STT_MODEL if lang == "en" or ":" in STT_MODEL else f"{STT_MODEL}:{lang}"
    chain.append(("livekit", inference.STT(model, http_session=http_session)))
    return chain


def tts_chain(lang: str = "en", model: str = TTS_MODEL,
              http_session: aiohttp.ClientSession | None = None) -> list[tuple[str, tts.TTS]]:
    """model: "cartesia/<model>[:voice_id]"; no voice id = Cartesia's default voice."""
    chain: list[tuple[str, tts.TTS]] = []
    if model.startswith("google/"):
        from livekit.plugins import google  # only a Google voice needs it
        voice = model.partition(":")[2] or "Gacrux"
        chain.append(("google", google.TTS(voice_name=f"en-US-Chirp3-HD-{voice}", language="en-US",
                                           speaking_rate=CHIRP_RATE, location="us")))
        model = CARTESIA_VOICE
    # ElevenLabs before Deepgram: Deepgram's Aura voice sounded robotic on test calls. English uses the faster flash model (half the credits).
    flash = ([("elevenlabs", elevenlabs.TTS(
        voice_id=ELEVEN_VOICES.get(lang, ELEVEN_VOICE), model=ELEVEN_MODEL_EN if lang == "en" else ELEVEN_MODEL,
        voice_settings=ELEVEN_SETTINGS, language=lang, http_session=http_session))]
        if os.getenv("ELEVEN_API_KEY") and eleven_ok() else [])
    if model.startswith("elevenlabs/"):
        name, _, voice = model.split("/", 1)[1].partition(":")
        if flash:
            chain.append(("elevenlabs-v4", ElevenDialogueVoice(name, voice or ELEVEN_VOICES.get(lang, ELEVEN_VOICE), lang,
                                                                      http_session)))
        # The same voice on the flash model right behind v4, so a v4 hiccup isn't heard as a new person. Cartesia
        # comes after it: when its credits run out it answers a 402 in 0.2 s, so it costs little to try.
        chain += flash
        flash, model = [], CARTESIA_VOICE
    if os.getenv("CARTESIA_API_KEY") and model.startswith("cartesia/"):
        name, _, voice = model.split("/", 1)[1].partition(":")
        chain.append(("cartesia", cartesia.TTS(
            model=name, language=lang, http_session=http_session, **({"voice": voice} if voice else {}))))
    chain += flash
    if os.getenv("DEEPGRAM_API_KEY") and lang == "en":
        chain.append(("deepgram", deepgram.TTS(model=DEEPGRAM_VOICE, http_session=http_session)))
    if lang in MAC_VOICES and shutil.which("say"):
        chain.append(("macos", MacVoice(MAC_VOICES[lang])))
    lk = {"language": lang} if lang != "en" else {}
    chain.append(("livekit", inference.TTS(model, http_session=http_session, **lk)))
    return chain


def make_stt(lang: str = "en", http_session: aiohttp.ClientSession | None = None) -> stt.STT:
    chain = [s for _, s in stt_chain(lang, http_session)]
    return chain[0] if len(chain) == 1 else stt.FallbackAdapter(chain)


def make_tts(lang: str = "en", model: str = TTS_MODEL) -> tts.TTS:
    chain = [t for _, t in tts_chain(lang, model)]
    return chain[0] if len(chain) == 1 else tts.FallbackAdapter(chain)


def other_side_tts() -> tts.TTS:
    """The voice of a fake line in a rehearsal: not the agent's, and it works with no speech key at all
    (LiveKit Inference) as well as with a Deepgram key."""
    if os.getenv("DEEPGRAM_API_KEY"):
        return deepgram.TTS(model="aura-2-thalia-en")
    return inference.TTS("cartesia/sonic-3")
