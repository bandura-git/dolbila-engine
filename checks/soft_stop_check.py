"""Plays a tone through LiveKit's real call audio output and stops it mid-word, no phone call made.

uv run checks/soft_stop_check.py
  -> one line per check, then "SOFT STOP OK" with exit 0, or "SOFT STOP BROKEN (...)" with exit 1.

When someone talks over the agent, LiveKit drops the audio queued for the line and the voice used to stop dead.
soft_stop.py plays the next TRAIL_S (0.6 s) of that dropped audio again, fading to silence. Checked here:
a real interruption fades once, from the exact point the line had reached; a pause that turns out to be a false
interruption fades and then resumes almost where it stopped; LiveKit's second drop doesn't cut the fade short.
"""

from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace

import _helpers  # noqa: F401
import numpy as np
from livekit import rtc
from livekit.agents.voice.room_io import _output

from dolbila import soft_stop

RATE = 24000
failures: list[str] = []
sent: list[tuple[float, np.ndarray, bool]] = []  # (when, samples, is_fade) as handed to LiveKit's native queue
native_clears = 0

_capture = rtc.AudioSource.capture_frame
_clear = rtc.AudioSource.clear_queue


async def recording_capture(self, frame):  # type: ignore[no-untyped-def]
    pcm = np.frombuffer(frame.data, dtype=np.int16).copy()
    sent.append((time.monotonic(), pcm, frame.samples_per_channel > RATE // 10))  # LiveKit sends 50 ms frames
    await _capture(self, frame)


def recording_clear(self) -> None:  # type: ignore[no-untyped-def]
    global native_clears
    native_clears += 1
    _clear(self)


rtc.AudioSource.capture_frame = recording_capture  # type: ignore[method-assign]
rtc.AudioSource.clear_queue = recording_clear  # type: ignore[method-assign]


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def voice(seconds: float) -> np.ndarray:
    """A rising tone, so any stretch of it can be found again by its samples."""
    t = np.arange(int(seconds * RATE)) / RATE
    return (12000 * np.sin(2 * np.pi * (200 * t + 150 * t * t))).astype(np.int16)


def where(original: np.ndarray, piece: np.ndarray, scale: np.ndarray | None = None) -> int:
    """The sample offset in `original` that `piece` starts at (first 40 samples, allowing for the fade)."""
    head = piece[:40].astype(float)
    ramp = np.ones(40) if scale is None else scale[:40]
    for k in range(len(original) - 40):
        if np.abs(original[k:k + 40] * ramp - head).max() <= 2:
            return k
    return -1


async def speak(audio: np.ndarray):  # type: ignore[no-untyped-def]
    out = _output._ParticipantAudioOutput(
        SimpleNamespace(off=lambda *_: None), sample_rate=RATE, num_channels=1, track_publish_options=rtc.TrackPublishOptions()
    )
    finished: list[bool] = []
    out.on_playback_finished = lambda *, playback_position, interrupted, **_: finished.append(interrupted)  # type: ignore[method-assign]
    out._subscribed_fut.set_result(None)  # no room here: pretend the caller's side is listening
    out._forwarding_task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(rtc.AudioFrame(audio.tobytes(), RATE, 1, len(audio)))
    out.flush()
    return out, finished


def fades() -> list[tuple[float, np.ndarray]]:
    return [(t, pcm) for t, pcm, fade in sent if fade]


async def interruption() -> None:
    print("-- someone talks over the agent")
    sent.clear()
    audio = voice(3)
    out, finished = await speak(audio)
    await asyncio.sleep(1.0)
    heard = sum(len(p) for _, p, _ in sent) / RATE - out._audio_source.queued_duration
    stop_at = time.monotonic()
    out.clear_buffer()
    await asyncio.sleep(0.6)
    f = fades()
    check("one fade-out, not a dead stop", len(f) == 1, f"{len(f)} fades")
    if not f:
        return
    when, pcm = f[0]
    check("the fade starts right away", when - stop_at < 0.03, f"{(when - stop_at) * 1000:.0f} ms")
    check(f"it lasts {soft_stop.TRAIL_S} s", soft_stop.TRAIL_S - 0.05 <= len(pcm) / RATE <= soft_stop.TRAIL_S + 0.01,
          f"{len(pcm) / RATE:.2f} s")
    ramp = soft_stop.trail(len(pcm))
    k = where(audio, pcm, ramp)
    check("it continues from the exact point the line had reached", k >= 0 and abs(k / RATE - heard) < 0.03,
          f"fade starts at {k / RATE:.2f} s, line had played {heard:.2f} s")
    check("it starts at full volume", np.abs(pcm[:240]).max() > 6000, f"peak {np.abs(pcm[:240]).max()}")
    check("it ends in silence", pcm[-1] == 0 and np.abs(pcm[-240:]).max() < 30, f"peak {np.abs(pcm[-240:]).max()}")
    check("nothing plays after it", sent[-1][2], "")
    check("LiveKit still sees an interruption", finished == [True], str(finished))
    await out.aclose()


async def false_interruption() -> None:
    print("-- a noise pauses the agent, then it carries on")
    sent.clear()
    audio = voice(3)
    out, finished = await speak(audio)
    await asyncio.sleep(0.8)
    out.pause()
    await asyncio.sleep(0.6)
    f = fades()
    check("the pause fades out too", len(f) == 1, f"{len(f)} fades")
    out.resume()
    await asyncio.sleep(2.5 + soft_stop.TRAIL_S)
    if not f:
        return
    ramp = soft_stop.trail(len(f[0][1]))
    k = where(audio, f[0][1], ramp)
    after = [pcm for t, pcm, fade in sent if not fade and t > f[0][0]]
    resumed = where(audio, after[0]) if after else -1
    skipped = (resumed - k) / RATE - len(f[0][1]) / RATE
    check("it resumes almost where the fade began", k >= 0 and resumed > k and skipped < 0.15,
          f"skips {skipped * 1000:.0f} ms of speech after the fade")
    check("it then finishes the line", finished == [False], str(finished))
    await out.aclose()


async def pause_then_interruption() -> None:
    print("-- a pause that turns into a real interruption")
    sent.clear()
    global native_clears
    audio = voice(3)
    out, finished = await speak(audio)
    await asyncio.sleep(0.8)
    out.pause()
    await asyncio.sleep(0.1)
    native_clears = 0
    out.clear_buffer()
    await asyncio.sleep(0.6)
    check("the second drop leaves the fade playing", native_clears == 0 and len(fades()) == 1,
          f"{native_clears} native clears, {len(fades())} fades")
    check("LiveKit still sees an interruption", finished == [True], str(finished))
    await out.aclose()


def curve() -> None:
    print("-- the fade's shape")
    ramp = soft_stop.trail(RATE)
    check("it starts at full volume and ends at zero", ramp[0] == 1 and ramp[-1] == 0, f"{ramp[0]}, {ramp[-1]}")
    check("it only ever gets quieter", bool(np.all(np.diff(ramp) <= 0)))
    check("it is down to -34 dB where the last stretch to zero begins", abs(soft_stop.gain(0.85) - 10 ** (-1.7)) < 1e-3,
          f"{soft_stop.gain(0.85):.4f}")


async def resume_then_interruption() -> None:
    print("-- it carries on during the fade, then is really cut off")
    sent.clear()
    audio = voice(4)
    out, finished = await speak(audio)
    await asyncio.sleep(0.8)
    out.pause()
    await asyncio.sleep(0.1)
    out.resume()
    await asyncio.sleep(0.2)
    out.clear_buffer()
    await asyncio.sleep(0.2 + soft_stop.TRAIL_S)
    f = fades()
    check("two fades", len(f) == 2, f"{len(f)} fades")
    if len(f) == 2:
        first, second = f
        k = len(first[1]) * 0.3 / soft_stop.TRAIL_S  # where the first fade was when it was cut (roughly)
        check("the second fade starts no louder than the first had got to",
              np.abs(second[1][:240]).max() <= np.abs(first[1][int(k) - 2400:int(k)]).max() * 1.5 + 5,
              f"{np.abs(second[1][:240]).max()} vs {np.abs(first[1][int(k) - 2400:int(k)]).max()}")
    check("LiveKit still sees an interruption", finished == [True], str(finished))
    await out.aclose()


async def main() -> None:
    out = _output._ParticipantAudioOutput(
        SimpleNamespace(off=lambda *_: None), sample_rate=RATE, num_channels=1, track_publish_options=rtc.TrackPublishOptions()
    )
    check("the call's audio output uses the trailing source", isinstance(out._audio_source, soft_stop.TrailingSource))
    await interruption()
    await false_interruption()
    await pause_then_interruption()
    curve()
    await resume_then_interruption()


asyncio.run(main())
print("SOFT STOP OK" if not failures else f"SOFT STOP BROKEN ({', '.join(failures)})")
sys.exit(1 if failures else 0)
