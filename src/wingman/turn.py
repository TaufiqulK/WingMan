"""Work out when the user is talking, and when they have finished.

Two small models share the job. Silero answers "is this 32 ms speech?" many
times a second. When it hears a short pause, Smart Turn listens to the whole
sentence and answers "did they finish, or are they just thinking?". That lets
WingMan reply quickly without cutting people off mid-thought.
"""

from collections import deque
from enum import Enum, auto

import numpy as np

from . import models

SAMPLE_RATE = 16_000
FRAME = 512  # samples per frame: 32 ms, the size Silero expects
FRAME_MS = 1000 * FRAME / SAMPLE_RATE


def frames(ms: float) -> int:
    return max(1, round(ms / FRAME_MS))


class SpeechDetector:
    """Silero VAD. Keeps a running state, so use one per conversation."""

    CONTEXT = 64  # samples of the previous frame the model wants to see again

    def __init__(self) -> None:
        self.session = models.cpu_session(models.silero())
        self.rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(self.CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Probability from 0 to 1 that this frame contains speech."""
        audio = np.concatenate([self.context, frame])
        self.context = frame[-self.CONTEXT :]
        inputs = {"input": audio[None], "state": self.state, "sr": self.rate}
        probability, self.state = self.session.run(None, inputs)
        return float(probability.item())


class TurnModel:
    """Smart Turn v3. Shared by every conversation, it keeps no state."""

    SECONDS = 8
    N_FFT, HOP, MELS = 400, 160, 80

    def __init__(self) -> None:
        self.session = models.cpu_session(models.smart_turn())
        self.window = np.hanning(self.N_FFT + 1)[:-1]
        self.filters = _mel_filters(SAMPLE_RATE, self.N_FFT, self.MELS)

    def __call__(self, audio: np.ndarray) -> float:
        """Probability from 0 to 1 that the speaker has finished their turn."""
        features = self.features(audio)[None].astype(np.float32)
        return float(self.session.run(None, {"input_features": features})[0].item())

    def features(self, audio: np.ndarray) -> np.ndarray:
        """The log-mel spectrogram Whisper uses, which Smart Turn was trained on."""
        size = self.SECONDS * SAMPLE_RATE
        audio = audio[-size:]
        audio = np.pad(audio, (size - len(audio), 0))  # speech sits at the end
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        padded = np.pad(audio, self.N_FFT // 2, mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, self.N_FFT)[:: self.HOP]
        power = np.abs(np.fft.rfft(windows[:-1] * self.window)) ** 2
        mel = np.log10(np.maximum(self.filters @ power.T, 1e-10))
        return (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0


def _mel_filters(rate: int, n_fft: int, count: int) -> np.ndarray:
    """Triangular filters on the Slaney mel scale (linear to 1 kHz, then log)."""
    log_step = np.log(6.4) / 27

    def to_mel(hz: float) -> float:
        return hz * 3 / 200 if hz < 1000 else 15 + np.log(hz / 1000) / log_step

    mels = np.linspace(to_mel(0), to_mel(rate / 2), count + 2)
    hz = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp(log_step * (mels - 15)))
    bins = np.linspace(0, rate / 2, n_fft // 2 + 1)
    rising = (bins - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    falling = (hz[2:, None] - bins) / (hz[2:] - hz[1:-1])[:, None]
    triangles = np.maximum(0, np.minimum(rising, falling))
    return triangles * (2 / (hz[2:] - hz[:-2]))[:, None]


class Event(Enum):
    STARTED = auto()  # the user began talking
    QUIET = auto()  # they just stopped: worth drafting a reply in case they are done
    PAUSED = auto()  # a short silence: worth asking Smart Turn if they are done
    ENDED = auto()  # silent for longer than we were willing to wait


class TurnTracker:
    """Turns a stream of speech probabilities into turn events."""

    START_MS = 96  # speech needed before it counts as talking
    INTERRUPT_MS = 256  # the same while WingMan talks, so a cough can't cut it off
    QUIET_MS = 64  # silence at which to start drafting a reply
    PAUSE_MS = 192  # silence at which to ask Smart Turn, which is trained on about 200 ms
    PATIENCE_MS = 2000  # longest silence we sit through if the sentence sounds unfinished
    LONGEST_MS = 60_000  # a turn this long is answered even if they are still going
    LEAD_IN_MS = 400  # audio kept from before speech was noticed
    ON, OFF = 0.5, 0.35  # two thresholds, so a wavering score doesn't flicker

    def __init__(self) -> None:
        self.lead_in: deque[np.ndarray] = deque(maxlen=frames(self.LEAD_IN_MS + self.INTERRUPT_MS))
        self.reset()

    def reset(self) -> None:
        self.talking = False
        self.speech_run = 0
        self.silence = 0
        self.patience_ms: float = self.PATIENCE_MS
        self.recording: list[np.ndarray] = []

    @property
    def silence_ms(self) -> float:
        return self.silence * FRAME_MS

    def audio(self) -> np.ndarray:
        return np.concatenate(self.recording)

    def judge(self, finished: float) -> bool:
        """Take Smart Turn's verdict, from 0 to 1. True if the user is done.

        If not, the less finished they sound, the longer we wait: about a second
        for a toss-up, two for "I was thinking that maybe we could...".
        """
        self.patience_ms = self.PATIENCE_MS * (1 - finished)
        return finished > 0.5

    def push(self, frame: np.ndarray, probability: float, wingman_talking: bool) -> Event | None:
        if not self.talking:
            self.lead_in.append(frame)
            self.speech_run = self.speech_run + 1 if probability >= self.ON else 0
            needed = self.INTERRUPT_MS if wingman_talking else self.START_MS
            if self.speech_run < frames(needed):
                return None
            self.talking = True
            self.silence = 0
            self.recording = list(self.lead_in)
            self.lead_in.clear()
            return Event.STARTED

        self.recording.append(frame)
        if len(self.recording) >= frames(self.LONGEST_MS):
            return Event.ENDED
        if probability >= self.OFF:
            self.silence = 0
            self.patience_ms = self.PATIENCE_MS
            return None
        self.silence += 1
        if self.silence >= frames(self.patience_ms):
            return Event.ENDED
        if self.silence == frames(self.QUIET_MS):
            return Event.QUIET
        return Event.PAUSED if self.silence == frames(self.PAUSE_MS) else None
