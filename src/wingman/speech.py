"""Speech to text and text to speech, both on the local GPU."""

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import onnx_asr
import onnxruntime as ort
from kokoro_onnx import Kokoro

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


@dataclass
class Speech:
    audio: np.ndarray  # 16-bit mono samples at 24 kHz
    words: list[tuple[str, float]]  # each word, and the second at which it is spoken


class Voice:
    """Kokoro 82M."""

    SAMPLE_RATE = 24_000

    def __init__(self, name: str, speed: float) -> None:
        self.thread = ThreadPoolExecutor(1, "voice")  # see Transcriber
        model, voices = models.kokoro()
        session = ort.InferenceSession(model, providers=models.gpu_providers())
        self.on_gpu = "CUDAExecutionProvider" in session.get_providers()
        self.kokoro = Kokoro.from_session(session, str(voices))
        if name not in self.kokoro.voices:
            raise ValueError(
                f"Unknown voice {name!r}. Pick one of: {', '.join(self.kokoro.voices)}"
            )
        self.name = name
        self.speed = speed
        self.language = "en-gb" if name.startswith("b") else "en-us"

    async def say(self, text: str) -> Speech:
        return await asyncio.get_running_loop().run_in_executor(self.thread, self._run, text)

    def _run(self, text: str) -> Speech:
        audio, _, sounds = self.kokoro.create_timed(text, self.name, self.speed, self.language)
        words = self._time_words(text.split(), sounds, len(audio) / self.SAMPLE_RATE)
        pause = 0.22 if text[-1:] in ".!?" else 0.08  # Kokoro trims the natural gap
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
