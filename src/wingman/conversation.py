"""One live conversation: audio in from the browser, audio and captions out.

The trick that makes WingMan feel quick is the draft. As soon as the user goes
quiet, a reply is drafted in full (transcribe, ask Claude, speak the first
chunk) while Smart Turn is still deciding whether they have finished. If they
have, the reply is already under way. If they carry on talking, it is thrown
away and nobody ever hears it.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Protocol

import anthropic
import numpy as np

from .brain import ARRIVED, Brain, speakable
from .memory import Memory
from .speech import Transcriber, Voice
from .turn import FRAME, Event, SpeechDetector, TurnModel, TurnTracker

log = logging.getLogger("wingman")

CAPTION_EVERY = 0.25  # seconds between updates of the user's live caption


@dataclass
class Engine:
    """The loaded models, shared by every conversation."""

    transcriber: Transcriber
    voice: Voice
    turn_model: TurnModel
    client: anthropic.AsyncAnthropic
    claude_model: str
    memory: Memory


class Browser(Protocol):
    async def send_json(self, data: dict) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...


@dataclass
class Spoken:
    text: str
    start: float
    end: float


class Reply:
    """Something WingMan says. Held back until it is approved."""

    def __init__(self, browser: Browser, engine: Engine, brain: Brain, quiet_since: float) -> None:
        self.audio: np.ndarray | None = None  # what the user said, if this answers them
        self.browser = browser
        self.engine = engine
        self.brain = brain
        self.quiet_since = quiet_since  # when the user stopped talking
        self.approved = asyncio.Event()
        self.said = ""  # the same as text
        self.leaving = False  # this reply is a goodbye
        self.spoken: list[Spoken] = []
        self.timings: dict[str, int] = {}
        self.task: asyncio.Task | None = None

    def greet(self) -> None:
        self.approved.set()
        self.task = asyncio.create_task(self._answer(ARRIVED))

    def draft(self, audio: np.ndarray) -> None:
        self.audio = audio
        self.task = asyncio.create_task(self._listen(audio))

    async def _listen(self, audio: np.ndarray) -> None:
        started = perf_counter()
        said = await self.engine.transcriber.hear(audio)
        self.timings["transcribe"] = _ms(started)
        if not any(c.isalnum() for c in said):  # a cough, a door, a chair
            await self.approved.wait()
            await self.browser.send_json({"type": "state", "state": "listening"})
            return
        await self._answer(said)

    async def _answer(self, said: str) -> None:
        self.said = said
        try:
            await self._speak(speakable(self._ask_claude(said)))
        except anthropic.APIError as error:
            log.warning("Claude request failed: %s", error)
            await self.approved.wait()
            await self.browser.send_json({"type": "error", "message": explain(error)})
        if self.leaving:
            await self.browser.send_json({"type": "bye"})

    async def _ask_claude(self, said: str) -> AsyncIterator[str]:
        started = perf_counter()
        waiting = asyncio.create_task(self._keep_gpu_awake())
        try:
            async for piece in self.brain.reply(said, self._on_goodbye):
                waiting.cancel()
                self.timings.setdefault("claude", _ms(started))
                yield piece
        finally:
            waiting.cancel()

    async def _keep_gpu_awake(self) -> None:
        """Give the GPU small jobs while Claude thinks.

        Left idle for even half a second, a laptop GPU drops to a tenth of its
        speed, and the voice then takes twice as long to start.
        """
        while self.engine.transcriber.on_gpu:
            await self.engine.transcriber.nudge()
            await asyncio.sleep(0.02)

    def _on_goodbye(self) -> None:
        self.leaving = True

    async def _speak(self, chunks: AsyncIterator[str]) -> None:
        async for text in chunks:
            started = perf_counter()
            audio = await self.engine.voice.say(text)
            self.timings.setdefault("voice", _ms(started))
            await self.approved.wait()

            now = perf_counter()
            first = not self.spoken
            if first and self.audio is not None:
                self.timings["total"] = _ms(self.quiet_since)
                log.info("%s", self.timings)
                await self.browser.send_json({"type": "timings", **self.timings})
            start = max(now, self.playing_until)
            self.spoken.append(Spoken(text, start, start + len(audio) / Voice.SAMPLE_RATE))
            await self.browser.send_json({"type": "wingman", "text": text, "first": first})
            await self.browser.send_bytes(audio.tobytes())

    @property
    def playing_until(self) -> float:
        return self.spoken[-1].end if self.spoken else 0.0

    def heard(self, now: float) -> str:
        """The part of the reply the user has actually heard by now."""
        words: list[str] = []
        for part in self.spoken:
            fraction = (now - part.start) / (part.end - part.start)
            if fraction < 1:
                in_part = part.text.split()
                words += in_part[: int(max(fraction, 0) * len(in_part))]
                break
            words += part.text.split()
        else:
            if self.task is None or self.task.done():
                return " ".join(words)
        return " ".join(words) + " —" if words else ""


class Conversation:
    def __init__(self, browser: Browser, engine: Engine) -> None:
        self.browser = browser
        self.engine = engine
        self.now = f"{datetime.now():%A, %d %B %Y, %I:%M %p}"
        self.brain = Brain(engine.client, engine.claude_model, self.now, engine.memory.read())
        self.detector = SpeechDetector()
        self.tracker = TurnTracker()
        self.draft: Reply | None = None  # prepared but not approved yet
        self.reply: Reply | None = None  # approved, and possibly playing
        self.tasks: set[asyncio.Task] = set()  # turn checks and live captions
        self.captioning = False

    def start(self) -> None:
        self.reply = self._new_reply()
        self.reply.greet()

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        self._drop_draft()
        if self.reply:
            self._settle(self.reply)
        await self.engine.memory.update(
            self.engine.client, self.engine.claude_model, self.brain.history, self.now
        )

    async def hear(self, data: bytes) -> None:
        """Take one 32 ms frame of 16-bit, 16 kHz microphone audio."""
        if len(data) != FRAME * 2:
            return
        frame = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        talking = self.reply is not None and perf_counter() < self.reply.playing_until
        event = self.tracker.push(frame, self.detector(frame), talking)

        if self.draft and self.tracker.silence == 0:
            self._drop_draft()  # they carried on, so the draft is out of date
        match event:
            case Event.STARTED:
                await self._finish_reply()
                await self.browser.send_json({"type": "state", "state": "hearing"})
                self._run(self._caption())
            case Event.QUIET:
                self.draft = self._new_reply()
                self.draft.draft(self.tracker.audio())
            case Event.PAUSED:
                self._run(self._check_turn(self.draft))
            case Event.ENDED:
                await self._approve()
            case None if self.tracker.talking and self.tracker.silence == 0:
                self._run(self._caption())

    def _run(self, work: Coroutine) -> None:
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _caption(self) -> None:
        """Show the user's words as they say them. This also gets the GPU up to speed."""
        if self.captioning:
            return
        self.captioning = True
        try:
            text = await self.engine.transcriber.hear(self.tracker.audio())
            if text and self.tracker.talking:
                await self.browser.send_json({"type": "you", "text": text})
            await asyncio.sleep(CAPTION_EVERY)
        finally:
            self.captioning = False

    def _new_reply(self) -> Reply:
        quiet_since = perf_counter() - self.tracker.silence_ms / 1000
        return Reply(self.browser, self.engine, self.brain, quiet_since)

    def _drop_draft(self) -> None:
        if self.draft and self.draft.task:
            self.draft.task.cancel()
        self.draft = None

    async def _check_turn(self, draft: Reply | None) -> None:
        finished = await asyncio.to_thread(self.engine.turn_model, self.tracker.audio())
        if draft is not None and draft is self.draft and self.tracker.judge(finished):
            await self._approve()

    async def _approve(self) -> None:
        self.reply, self.draft = self.draft, None
        self.tracker.reset()
        if self.reply:
            await self.browser.send_json({"type": "state", "state": "thinking"})
            if self.reply.said:
                await self.browser.send_json({"type": "you", "text": self.reply.said})
            self.reply.approved.set()

    async def _finish_reply(self) -> None:
        """Close the last reply, cutting it short if it is still going."""
        reply, self.reply = self.reply, None
        if reply and self._settle(reply):
            await self.browser.send_json({"type": "stop"})

    def _settle(self, reply: Reply) -> bool:
        """Stop a reply and remember what was heard of it. True if that cut it short."""
        now = perf_counter()
        heard = reply.heard(now)
        unfinished = not reply.task.done() or now < reply.playing_until
        reply.task.cancel()
        if unfinished and not heard and reply.audio is not None:
            # They were only pausing. Treat both halves as one thing they said.
            self.tracker.recording.insert(0, reply.audio)
        elif reply.said:
            self.brain.remember(reply.said, heard)
        return unfinished


def explain(error: anthropic.APIError) -> str:
    """What went wrong with Claude, and what to do about it."""
    match error:
        case anthropic.AuthenticationError():
            return "Claude rejected the API key. Check ANTHROPIC_API_KEY in the .env file."
        case anthropic.RateLimitError():
            return "Claude's rate limit was reached. Wait a minute, then try again."
        case anthropic.APIConnectionError():
            return "Couldn't reach Claude. Check your internet connection."
        case anthropic.APIStatusError() if "credit balance" in error.message:
            return "Your Claude account is out of credits. Add some at platform.claude.com."
        case _:
            return f"Claude returned an error: {error.message}"


def _ms(since: float) -> int:
    return round((perf_counter() - since) * 1000)
