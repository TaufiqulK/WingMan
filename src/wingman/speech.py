"""Speech to text and text to speech, both on the local GPU."""

import threading

import numpy as np
import onnx_asr
import onnxruntime as ort
from kokoro_onnx import Kokoro

from . import models


class Transcriber:
    """NVIDIA Parakeet. `v2` is English only; `v3` covers 25 languages."""

    def __init__(self, version: str) -> None:
        providers = models.gpu_providers()
        self.model = onnx_asr.load_model(path=models.parakeet(version), providers=providers)

    def __call__(self, audio: np.ndarray) -> str:
        return self.model.recognize(audio, sample_rate=16_000).strip()


class Voice:
    """Kokoro 82M."""

    SAMPLE_RATE = 24_000

    def __init__(self, name: str, speed: float) -> None:
        model, voices = models.kokoro()
        session = ort.InferenceSession(model, providers=models.gpu_providers())
        self.kokoro = Kokoro.from_session(session, str(voices))
        if name not in self.kokoro.voices:
            raise ValueError(f"Unknown voice {name!r}. Pick one of: {', '.join(self.kokoro.voices)}")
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
