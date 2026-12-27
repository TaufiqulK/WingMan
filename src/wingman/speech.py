"""Speech to text and text to speech, both on the local GPU."""

import re
import threading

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

    STEP = 8_000  # samples in half a second

    def __init__(self, version: str) -> None:
        providers = models.gpu_providers()
        self.model = onnx_asr.load_model(path=models.parakeet(version), providers=providers)

    def __call__(self, audio: np.ndarray) -> str:
        # The GPU is slow the first time it meets a new length, so round lengths up
        # to half a second. That leaves only a few, and `warm_up` covers them.
        padding = -len(audio) % self.STEP
        return tidy(self.model.recognize(np.pad(audio, (0, padding)), sample_rate=16_000))

    def warm_up(self) -> None:
        for steps in range(1, 21):
            self(np.zeros(steps * self.STEP, dtype=np.float32))


class Voice:
    """Kokoro 82M."""

    SAMPLE_RATE = 24_000

    def __init__(self, name: str, speed: float) -> None:
        model, voices = models.kokoro()
        session = ort.InferenceSession(model, providers=models.gpu_providers())
        self.kokoro = Kokoro.from_session(session, str(voices))
        if name not in self.kokoro.voices:
            raise ValueError(
                f"Unknown voice {name!r}. Pick one of: {', '.join(self.kokoro.voices)}"
            )
        self.name = name
        self.speed = speed
        self.language = "en-gb" if name.startswith("b") else "en-us"
        self.lock = threading.Lock()  # espeak, which works out pronunciation, isn't thread-safe

    def __call__(self, text: str) -> np.ndarray:
        """Speak the text. Returns 16-bit mono samples at 24 kHz."""
        with self.lock:
            audio, _ = self.kokoro.create(text, self.name, self.speed, self.language)
        pause = 0.22 if text[-1:] in ".!?" else 0.08  # Kokoro trims the natural gap
        audio = np.append(audio, np.zeros(int(pause * self.SAMPLE_RATE)))
        return (np.clip(audio, -1, 1) * 32767).astype("<i2")

    def warm_up(self) -> None:
        for text in ("Hey!", "Sure, I can help with that.", "Here's a longer one, to be safe."):
            self(text)
