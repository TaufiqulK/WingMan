"""Speech to text and text to speech, both on the local GPU."""

import asyncio
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import onnx_asr
import onnxruntime as ort
from kokoro_onnx import Kokoro
from kokoro_onnx.sliding import Timing

from . import models


def tidy(text: str) -> str:
    """Fix what the recogniser can't know: WingMan's name, and "bye" heard as "by"."""
    text = re.sub(r"\bwing[ -]?man\b", "WingMan", text.strip(), flags=re.IGNORECASE)
    alone = r"(^|[.!?,] )(?:by|buy)(?=,?(?: WingMan)?[.!?]*$)"
    return re.sub(
        alone, lambda m: m[1] + ("bye" if m[1] == ", " else "Bye"), text, flags=re.IGNORECASE
    )


class Transcriber:
    """NVIDIA Parakeet. `v2` is English only; `v3` covers 25 languages."""

    SAMPLE_RATE = 16_000
    STEP = SAMPLE_RATE // 2

    def __init__(self, version: str) -> None:
        # The GPU keeps separate state for every thread that uses a model, and
        # building it is slow. One fixed thread per model does that only once.
        self.thread = ThreadPoolExecutor(1, "transcriber")
        self.model = onnx_asr.load_model(
            path=models.parakeet(version), providers=models.gpu_providers()
        )

    async def hear(self, audio: np.ndarray) -> str:
        """The words in 16 kHz mono audio."""
        return await asyncio.get_running_loop().run_in_executor(self.thread, self._run, audio)

    async def nudge(self) -> None:
        """Run on half a second of silence, just to give the GPU something to do."""
        await self.hear(np.zeros(self.STEP, dtype=np.float32))

    def _run(self, audio: np.ndarray) -> str:
        # The GPU is slow the first time it meets a new length, so round lengths up
        # to half a second. That leaves only a few, and `warm_up` covers them.
        padding = -len(audio) % self.STEP
        padded = np.pad(audio, (0, padding))
        return tidy(self.model.recognize(padded, sample_rate=self.SAMPLE_RATE))

    def warm_up(self) -> None:
        silences = [np.zeros(steps * self.STEP, dtype=np.float32) for steps in range(1, 21)]
        list(self.thread.map(self._run, silences))


# How long to pause after each mark, in seconds.
PAUSES = {",": 0.18, ";": 0.25, ":": 0.25, "—": 0.25} | dict.fromkeys(".!?…", 0.32)
CLOSING = "\"”')"  # these can come between a mark and the pause it asks for


def add_pauses(
    audio: np.ndarray, sounds: list[Timing], rate: int
) -> tuple[np.ndarray, list[Timing]]:
    """Give every mark inside the text the pause it asks for.

    Left to itself, Kokoro runs straight through more than half of all commas.
    """
    size = rate // 200  # 5 ms
    loudness = np.sqrt((audio[: len(audio) // size * size].reshape(-1, size) ** 2).mean(1))
    if not len(loudness):
        return audio, sounds
    quiet = loudness < loudness.max() * 0.02

    pieces, moved = [], []
    cut, added, mark = 0, 0.0, ""
    for i, sound in enumerate(sounds):
        if sound.phoneme in PAUSES:
            mark = sound.phoneme
        elif sound.phoneme.isspace() and mark and i + 1 < len(sounds):
            # The gap can fall a little to either side of where the mark is timed.
            first = max(int(sound.start * 200) - 24, cut // size)
            last = min(int(sounds[i + 1].start * 200) + 6, len(loudness))
            start, length = _longest_run(quiet[first:last])
            missing = PAUSES[mark] - length / 200
            if last > first and missing > 0.01:
                middle = start + length // 2 if length else int(loudness[first:last].argmin())
                at = (first + middle) * size
                pieces += [_faded(audio[cut:at], rate), np.zeros(int(missing * rate))]
                cut = at
                added += missing
            mark = ""
        elif sound.phoneme not in CLOSING:
            mark = ""
        moved.append(Timing(sound.phoneme, sound.start + added, sound.end + added))
    pieces.append(_faded(audio[cut:], rate) if pieces else audio)
    return np.concatenate(pieces), moved


def _longest_run(flags: np.ndarray) -> tuple[int, int]:
    """Where the longest unbroken run of True starts, and its length."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    if not len(edges):
        return 0, 0
    starts, lengths = edges[::2], edges[1::2] - edges[::2]
    return int(starts[lengths.argmax()]), int(lengths.max())


def _faded(audio: np.ndarray, rate: int) -> np.ndarray:
    """Soften both ends over 10 ms, so that a cut doesn't click."""
    audio = audio.copy()
    ramp = np.linspace(0, 1, min(rate // 100, len(audio) // 2))
    if len(ramp):
        audio[: len(ramp)] *= ramp
        audio[-len(ramp) :] *= ramp[::-1]
    return audio


@dataclass
class Speech:
    audio: np.ndarray  # 16-bit mono samples at 24 kHz
    words: list[tuple[str, float]]  # each word, and the second at which it is spoken


def blend_voices(blend: str, voices: Mapping[str, np.ndarray]) -> np.ndarray:
    parts = [part.strip().partition(":") for part in blend.split("+")]
    for name, _, _ in parts:
        if name not in voices:
            raise ValueError(f"Unknown voice {name!r}. Pick from: {', '.join(voices)}")
    shares = [float(share or 1) for _, _, share in parts]
    mixed = sum(voices[name] * share for (name, _, _), share in zip(parts, shares))
    return (mixed / sum(shares)).astype(np.float32)


class Voice:
    """Kokoro 82M."""

    SAMPLE_RATE = 24_000

    def __init__(self, blend: str, speed: float) -> None:
        """`blend` is one voice, or several with their shares: "am_michael:7+am_fenrir:3"."""
        self.thread = ThreadPoolExecutor(1, "voice")  # see Transcriber
        model, voices = models.kokoro()
        session = ort.InferenceSession(model, providers=models.gpu_providers())
        self.on_gpu = "CUDAExecutionProvider" in session.get_providers()
        self.kokoro = Kokoro.from_session(session, str(voices))
        self.style = blend_voices(blend, self.kokoro.voices)
        self.speed = speed
        self.language = "en-gb" if blend.startswith("b") else "en-us"

    async def say(self, text: str) -> Speech:
        return await asyncio.get_running_loop().run_in_executor(self.thread, self._run, text)

    def _run(self, text: str) -> Speech:
        audio, _, sounds = self.kokoro.create_timed(
            text, self.style, self.speed, self.language, sentence_pause=0, clause_pause=0
        )
        audio, sounds = add_pauses(audio, sounds, self.SAMPLE_RATE)
        words = self._time_words(text.split(), sounds, len(audio) / self.SAMPLE_RATE)
        pause = PAUSES.get(text.rstrip(CLOSING)[-1:], 0.08)  # Kokoro trims the natural gap
        audio = np.append(audio, np.zeros(int(pause * self.SAMPLE_RATE)))
        return Speech((np.clip(audio, -1, 1) * 32767).astype("<i2"), words)

    def _time_words(
        self, words: list[str], sounds: list, seconds: float
    ) -> list[tuple[str, float]]:
        """Work out when each written word is spoken, from the timing of every sound."""
        starts = []  # of each spoken word
        between_words = True
        for sound in sounds:
            if between_words and not sound.phoneme.isspace():
                starts.append(sound.start)
            between_words = sound.phoneme.isspace()

        # One written word can be several spoken ones: "2018" is "twenty eighteen".
        spoken = [1] * len(words)
        if len(starts) != len(words):
            spoken = [len(self.kokoro.tokenizer.phonemize(w, self.language).split()) for w in words]
        if sum(spoken) == len(starts):
            firsts = [sum(spoken[:i]) for i in range(len(words))]
            return [(w, starts[min(i, len(starts) - 1)]) for w, i in zip(words, firsts)]

        # They still don't line up, so go by the length of each word instead.
        letters = [len(word) + 1 for word in words]
        return [(word, seconds * sum(letters[:i]) / sum(letters)) for i, word in enumerate(words)]

    def warm_up(self) -> None:
        texts = ["Hey!", "Sure, I can help with that.", "Here's a longer one, to be safe."]
        list(self.thread.map(self._run, texts))
