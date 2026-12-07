"""Can the agent hear and speak? Checks the fallback chains in speech.py, and with keys tests every provider live.

uv run checks/speech_check.py [uk|ru] [--offline]
  -> one line per check, then "SPEECH OK" with exit 0, or "SPEECH DOWN (...)" with exit 1.

Offline (no keys, no network): the chains are built in the right order from whichever keys are set, the optional
Google voice is never imported unless asked for, a provider out of credit is left out for an hour, and the tone
tags go on English sentences only.

Live (LIVEKIT_API_KEY set and no --offline): one line per provider, and it fails when either chain has nothing
working. Run it before relying on a call: when every listener is out of credit the agent connects but hears
nothing. Each live run costs a few characters of voice.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import _helpers  # noqa: F401
import aiohttp
from livekit import rtc
from livekit.agents import stt as lk_stt

from dolbila import speech
from dolbila.speech import stt_chain, tts_chain

PHRASE = "Hello, this is a quick test of the phone line."
SAY = {"en": "Okay.", "uk": "Добре.", "ru": "Хорошо."}
KEYS = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_URL", "DEEPGRAM_API_KEY", "CARTESIA_API_KEY", "ELEVEN_API_KEY")
failed: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
    if not ok:
        failed.append(name)


@contextlib.contextmanager
def keys(**set_to: str):
    """Only these provider keys set (fake values: nothing here connects), the real ones put back after."""
    saved = {k: os.environ.pop(k, None) for k in KEYS}
    os.environ.update(set_to)
    try:
        yield
    finally:
        for k in KEYS:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]


async def offline() -> None:
    lk = {"LIVEKIT_API_KEY": "fake", "LIVEKIT_API_SECRET": "fake", "LIVEKIT_URL": "wss://example.invalid"}
    every = {**lk, "DEEPGRAM_API_KEY": "fake", "CARTESIA_API_KEY": "fake", "ELEVEN_API_KEY": "fake"}
    mac = ["macos"] if sys.platform == "darwin" and speech.shutil.which("say") else []
    speech.ELEVEN_OUT.unlink(missing_ok=True)
    async with aiohttp.ClientSession() as http:
        with keys(**every):
            got = [n for n, _ in stt_chain(http_session=http)]
            check("listening: Deepgram, then Cartesia, then LiveKit", got == ["deepgram", "cartesia", "livekit"], str(got))
            got = [n for n, _ in tts_chain(http_session=http)]
            want = ["cartesia", "elevenlabs", "deepgram"] + mac + ["livekit"]
            check("voice: Cartesia, ElevenLabs, Deepgram, the Mac's own, LiveKit", got == want, str(got))
            got = [n for n, _ in tts_chain("uk", http_session=http)]
            check("a Ukrainian call never gets the English-only Deepgram voice", "deepgram" not in got, str(got))
            got = [n for n, _ in tts_chain(model="elevenlabs/eleven_v3", http_session=http)]
            check("an ElevenLabs v4 voice has the same voice on flash right behind it",
                  got[:2] == ["elevenlabs-v4", "elevenlabs"], str(got))
            check("the optional Google voice is not imported unless asked for",
                  "livekit.plugins.google" not in sys.modules)
            speech.eleven_refused({"detail": {"status": "quota_exceeded"}})
            got = [n for n, _ in tts_chain(http_session=http)]
            check("ElevenLabs out of credit: left out of the next calls", "elevenlabs" not in got, str(got))
            old = time.time() - speech.ELEVEN_OUT_S - 60
            os.utime(speech.ELEVEN_OUT, (old, old))
            check("  ... and back after an hour", speech.eleven_ok())
            speech.ELEVEN_OUT.unlink(missing_ok=True)
            speech.eleven_refused({"detail": "some other error"})
            check("  ... another error doesn't leave it out", speech.eleven_ok())
        with keys(**lk):
            got = [n for n, _ in stt_chain(http_session=http)]
            check("with only LiveKit's keys it still listens through LiveKit", got == ["livekit"], str(got))
            got = [n for n, _ in tts_chain(http_session=http)]
            check("  ... and speaks through the Mac's voice and LiveKit", got == mac + ["livekit"], str(got))
            got = [n for n, _ in stt_chain("uk", http_session=http)]
            check("  ... in the call's language", got == ["livekit"], str(got))
    check("tone tags: none on a Ukrainian sentence", speech.delivery("Добрий день.", "uk") == "Добрий день.")
    check("  ... none added to a sentence that has one", speech.delivery("[calm] Sure.", "en") == "[calm] Sure.")
    tagged = speech.delivery("I'm calling about the order from last week.", "en")
    check("  ... one in front of an English sentence", tagged.startswith("[") and tagged.endswith("last week."), tagged)


def test_audio() -> list[rtc.AudioFrame]:
    """PHRASE spoken by macOS `say`, as 100 ms frames of 16 kHz mono (silence if `say` isn't available).
    Real speech matters: some providers (Cartesia) never answer pure silence and the test times out."""
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "phrase.wav"
        try:
            subprocess.run(["say", "-o", str(wav), "--data-format=LEI16@16000", PHRASE], check=True, capture_output=True)
            with wave.open(str(wav)) as w:
                pcm = w.readframes(w.getnframes())
        except Exception:
            pcm = b""
    pcm += b"\0" * 32000  # one second of silence so the provider closes the utterance
    return [rtc.AudioFrame(pcm[i:i + 3200].ljust(3200, b"\0"), 16000, 1, 1600) for i in range(0, len(pcm), 3200)]


async def listens(stt, frames: list[rtc.AudioFrame]) -> tuple[str | None, str]:
    """(error or None, what it heard). OK as soon as a final transcript arrives."""
    stream = stt.stream()

    async def push() -> None:
        for f in frames:
            stream.push_frame(f)
            await asyncio.sleep(0.1)
        stream.end_input()

    pusher = asyncio.ensure_future(push())
    heard = ""
    try:
        async with asyncio.timeout(20):
            async for ev in stream:
                if ev.type == lk_stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives[0].text.strip():
                    heard = ev.alternatives[0].text.strip()
                    break
    except Exception as e:
        return repr(e)[:160], ""
    finally:
        pusher.cancel()
        await stream.aclose()
    return None, heard


async def speaks(tts, lang: str = "en") -> str | None:
    """None when the provider returns real audio (not just silence) for a short phrase."""
    loudest = 0
    try:
        async with asyncio.timeout(20):
            async for ev in tts.synthesize(SAY.get(lang, SAY["en"])):
                loudest = max(loudest, max(memoryview(bytes(ev.frame.data)).cast("h"), default=0))
    except Exception as e:
        return repr(e)[:160]
    return None if loudest > 500 else "returned only silence"


async def live(lang: str) -> None:
    """lang: the call language whose voice chain to check (a Ukrainian call never uses the English voices)."""
    frames = test_audio()
    heard, voiced = [], []
    async with aiohttp.ClientSession() as http:
        for name, provider in stt_chain(lang, http_session=http):
            err, text = await listens(provider, frames)
            print(f"     listening {name:8} " + (f"OK heard: {text!r}" if err is None else f"DOWN {err}"))
            if err is None:
                heard.append(name)
        for name, provider in tts_chain(lang, http_session=http):
            err = await speaks(provider, lang)
            print(f"     voice {lang} {name:8} " + ("OK" if err is None else f"DOWN {err}"))
            if err is None:
                voiced.append(name)
    check(f"something listens live (first working: {heard[0] if heard else 'none'})", bool(heard))
    check(f"something speaks live (first working: {voiced[0] if voiced else 'none'})", bool(voiced))


async def main() -> int:
    lang = next((a for a in sys.argv[1:] if not a.startswith("-")), "en")
    await offline()
    if "--offline" in sys.argv or not os.getenv("LIVEKIT_API_KEY"):
        print("  skipped (needs LIVEKIT_API_KEY): the live test of every speech provider")
    else:
        await live(lang)
    print("SPEECH OK" if not failed else f"SPEECH DOWN ({', '.join(failed)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
