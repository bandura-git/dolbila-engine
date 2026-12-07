"""When someone talks over the agent, its voice trails off over a fraction of a second instead of stopping dead.

LiveKit 1.5.8 stops the agent by dropping the audio queued for the line in one go, so the voice cuts out
mid-syllable, often with a click. People don't stop like that: they finish the sound they're on and fade.
Here the outgoing line keeps a record of the audio it queued. When LiveKit drops that queue (an interruption,
or the pause before it decides whether it was one), the next TRAIL_S of the dropped audio is played again
with the volume easing down to silence. If the interruption turns out to be false, the agent resumes as before.

`import soft_stop` before the session starts; agent.py does. It touches only the agent's own outgoing audio.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time

import numpy as np
from livekit import rtc
from livekit.agents.voice.room_io import _output

logger = logging.getLogger("dolbila")

QUEUE_MS = 700   # LiveKit's own is 200; a bigger queue leaves enough unplayed audio to fade (it adds no delay)
TRAIL_S = 0.6    # how long the voice takes to fade out (0.3 s sounded abrupt)
MIN_TRAIL_S = 0.05  # less unplayed audio than this: the line was ending anyway, nothing to fade


def gain(t: np.ndarray | float) -> np.ndarray | float:
    """Volume at fraction t of the fade: drops evenly in loudness to -40 dB, the way a voice trails off, then to 0."""
    return 10 ** (-2 * t) * np.minimum(1, (1 - t) / 0.15)


def trail(n: int) -> np.ndarray:
    return gain(np.linspace(0, 1, n))


class TrailingSource(rtc.AudioSource):
    def __init__(self, sample_rate: int, num_channels: int) -> None:
        super().__init__(sample_rate, num_channels, queue_size_ms=QUEUE_MS)
        self._sent: collections.deque[np.ndarray] = collections.deque()  # queued audio, oldest first
        self._sent_s = 0.0
        self._lock = asyncio.Lock()
        self._cleared = 0          # bumped by every clear, so a frame waiting for room knows its line was dropped
        self._fading_until = 0.0
        self._fade_s = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        cleared = self._cleared
        # Only hand a frame over when there's room, so none is ever stuck inside LiveKit when the queue is
        # dropped (it would play at full volume after the fade, out of order).
        while self.queued_duration and self.queued_duration + frame.duration > QUEUE_MS / 1000 - 0.01:
            await asyncio.sleep(0.01)
        async with self._lock:
            if self._cleared != cleared:
                return  # its line was cut while it waited
            await super().capture_frame(frame)
        pcm = np.frombuffer(frame.data, dtype=np.int16)
        self._sent.append(pcm)
        self._sent_s += frame.duration
        while self._sent_s - len(self._sent[0]) / self.num_channels / self.sample_rate > QUEUE_MS / 1000:
            self._sent_s -= len(self._sent.popleft()) / self.num_channels / self.sample_rate

    def clear_queue(self) -> None:
        self._cleared += 1
        fade_left = max(self._fading_until - time.monotonic(), 0.0)
        if fade_left and not self._sent:
            return  # only the fade is queued: LiveKit drops the queue twice per stop, the second must not cut it
        tail = self._unplayed(self.queued_duration - fade_left)
        # Speech resumed behind a fade that is still playing: the new fade starts as quiet as that one is now,
        # not back at full volume.
        start = float(gain(1 - fade_left / self._fade_s)) if fade_left else 1.0
        super().clear_queue()
        self._sent.clear()
        self._sent_s = 0.0
        self._fade_s = len(tail) / self.num_channels / self.sample_rate
        if self._fade_s >= MIN_TRAIL_S:
            self._fading_until = time.monotonic() + self._fade_s
            logger.info("soft stop: voice trails off over %.2f s", self._fade_s)
            asyncio.ensure_future(self._fade_out(tail, start))

    def _unplayed(self, unplayed_s: float) -> np.ndarray:
        """The first TRAIL_S of the audio that was queued but not yet heard."""
        if not self._sent or unplayed_s <= 0:
            return np.zeros(0, dtype=np.int16)
        audio = np.concatenate(list(self._sent))
        start = max(len(audio) - int(unplayed_s * self.sample_rate) * self.num_channels, 0)
        return audio[start:start + int(TRAIL_S * self.sample_rate) * self.num_channels]

    async def _fade_out(self, tail: np.ndarray, start: float) -> None:
        n = len(tail) // self.num_channels
        faded = (tail.reshape(n, self.num_channels) * (start * trail(n))[:, None]).astype(np.int16)
        try:
            async with self._lock:
                await super().capture_frame(rtc.AudioFrame(faded.tobytes(), self.sample_rate, self.num_channels, n))
        except Exception:
            logger.exception("soft stop: fade-out failed")


def _install() -> None:
    original = _output._ParticipantAudioOutput.__init__

    def __init__(self, room, *, sample_rate: int, num_channels: int, **kwargs) -> None:  # type: ignore[no-untyped-def]
        original(self, room, sample_rate=sample_rate, num_channels=num_channels, **kwargs)
        self._audio_source = TrailingSource(sample_rate, num_channels)  # before the track is published

    _output._ParticipantAudioOutput.__init__ = __init__


_install()
