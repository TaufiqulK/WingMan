"""One live conversation: audio in from the browser, audio and captions out.

The trick that makes WingMan feel quick is the draft. As soon as the user goes
quiet, a reply is drafted in full (transcribe, ask Claude, speak the first
chunk) while Smart Turn is still deciding whether they have finished. If they
have, the reply is already under way. If they carry on talking, it is thrown
away and nobody ever hears it.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Protocol

import anthropic
import numpy as np

from .brain import Brain, speakable
from .memory import Memory
from .speech import Transcriber, Voice
from .turn import FRAME, Event, SpeechDetector, TurnModel, TurnTracker

log = logging.getLogger("wingman")

GREETING = "Hey! I'm WingMan. What's up?"
GOODBYE = "See you later! Take care!"
GOODBYES = {"bye", "bye bye", "goodbye", "bye wingman", "goodbye wingman", "exit", "quit"}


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
        self.browser = browser
        self.engine = engine
        self.brain = brain
        self.quiet_since = quiet_since  # when the user stopped talking
        self.approved = asyncio.Event()
        self.said = ""  # what the user said
        self.spoken: list[Spoken] = []
        self.timings: dict[str, int] = {}
        self.task: asyncio.Task | None = None

    def greet(self) -> None:
        self.approved.set()
        self.task = asyncio.create_task(self._speak(_only(GREETING)))

    def draft(self, audio: np.ndarray) -> None:
        self.task = asyncio.create_task(self._answer(audio))

    async def _answer(self, audio: np.ndarray) -> None:
        started = perf_counter()
        said = await asyncio.to_thread(self.engine.transcriber, audio)
        self.timings["transcribe"] = _ms(started)
        if not any(c.isalnum() for c in said):  # a cough, a door, a chair
            await self.approved.wait()
            await self.browser.send_json({"type": "state", "state": "listening"})
            return
        self.said = said

        leaving = is_goodbye(said)
        pieces = _only(GOODBYE) if leaving else self._ask_claude(said)
        try:
            await self._speak(speakable(pieces))
        except anthropic.APIError as error:
            log.warning("Claude request failed: %s", error)
            await self.approved.wait()
            await self.browser.send_json({"type": "error", "message": explain(error)})
        if leaving:
            await self.browser.send_json({"type": "bye"})

    async def _ask_claude(self, said: str) -> AsyncIterator[str]:
        started = perf_counter()
        async for piece in self.brain.reply(said):
            self.timings.setdefault("claude", _ms(started))
            yield piece

    async def _speak(self, chunks: AsyncIterator[str]) -> None:
        async for text in chunks:
            started = perf_counter()
            audio = await asyncio.to_thread(self.engine.voice, text)
            self.timings.setdefault("voice", _ms(started))
            await self.approved.wait()

            now = perf_counter()
            if not self.spoken and self.said:
                self.timings["total"] = _ms(self.quiet_since)
                log.info("%s", self.timings)
                await self.browser.send_json({"type": "timings", "said": self.said, **self.timings})
            start = max(now, self.playing_until)
            self.spoken.append(Spoken(text, start, start + len(audio) / Voice.SAMPLE_RATE))
            await self.browser.send_json({"type": "wingman", "text": text})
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
        self.checks: set[asyncio.Task] = set()

    def start(self) -> None:
        self.reply = self._new_reply()
        self.reply.greet()

    async def close(self) -> None:
        for check in self.checks:
            check.cancel()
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
            case Event.QUIET:
                self.draft = self._new_reply()
                self.draft.draft(self.tracker.audio())
            case Event.PAUSED:
                check = asyncio.create_task(self._check_turn(self.draft))
                self.checks.add(check)
                check.add_done_callback(self.checks.discard)
            case Event.ENDED:
                await self._approve()

    def _new_reply(self) -> Reply:
        quiet_since = perf_counter() - self.tracker.silence_ms / 1000
        return Reply(self.browser, self.engine, self.brain, quiet_since)

    def _drop_draft(self) -> None:
        if self.draft and self.draft.task:
            self.draft.task.cancel()
        self.draft = None

    async def _check_turn(self, draft: Reply | None) -> None:
        finished = await asyncio.to_thread(self.engine.turn_model, self.tracker.audio())
        if finished > 0.5 and draft is not None and draft is self.draft:
            await self._approve()

    async def _approve(self) -> None:
        self.reply, self.draft = self.draft, None
        self.tracker.reset()
        if self.reply:
            await self.browser.send_json({"type": "state", "state": "thinking"})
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
        if reply.said:
            self.brain.remember(reply.said, heard)
        return unfinished


def is_goodbye(said: str) -> bool:
    """True if any sentence is just a goodbye, as in "That's all. Bye, WingMan!"."""
    sentences = re.split(r"[.!?]+", said.lower())
    return any(re.sub(r"[^a-z ]", "", s).strip() in GOODBYES for s in sentences)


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


async def _only(text: str) -> AsyncIterator[str]:
    yield text


def _ms(since: float) -> int:
    return round((perf_counter() - since) * 1000)
