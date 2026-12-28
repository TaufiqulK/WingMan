"""One live conversation: audio in from the browser, audio and captions out.

The trick that makes WingMan feel quick is the draft. As soon as the user goes
quiet, a reply is drafted in full (transcribe, ask Claude, speak the first
chunk) while Smart Turn is still deciding whether they have finished. If they
have, the reply is already under way. If they carry on talking, it is thrown
away and nobody ever hears it.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Protocol

import anthropic
import numpy as np

from .brain import ARRIVED, Brain, speakable
from .memory import Notes, remember
from .sleepy import EVERYONE_OUT, OUT_OF_TIME, STILL_TALKING, TAKE_A_BREAK, pick
from .speech import Speech, Transcriber, Voice
from .turn import FRAME, Event, SpeechDetector, TurnModel, TurnTracker

log = logging.getLogger("wingman")

CAPTION_EVERY = 0.25  # seconds between updates of the user's live caption
LAST_WORDS_WAIT = 10  # seconds a reply may run past the time limit
DOZE_SECONDS = 20  # how long to stay around, half asleep, once their time is up


@dataclass
class Engine:
    """The loaded models, shared by every conversation."""

    transcriber: Transcriber
    voice: Voice
    turn_model: TurnModel
    client: anthropic.AsyncAnthropic
    claude_model: str


class Browser(Protocol):
    async def send_json(self, data: dict) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...


@dataclass
class Spoken:
    speech: Speech
    start: float

    @property
    def end(self) -> float:
        return self.start + len(self.speech.audio) / Voice.SAMPLE_RATE


class Reply:
    """Something WingMan says. Held back until it is approved."""

    def __init__(
        self,
        browser: Browser,
        engine: Engine,
        brain: Brain,
        quiet_since: float = 0.0,
        for_owner: bool = True,
    ) -> None:
        self.for_owner = for_owner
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

    def tell(self, line: str) -> None:
        """Say a ready-made line."""
        self.approved.set()
        self.task = asyncio.create_task(self._speak(speakable(_only(line), min_opening=999)))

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
            message = explain(error) if self.for_owner else ASK_LATER
            await self.browser.send_json({"type": "error", "message": message})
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
        while self.engine.voice.on_gpu:
            await self.engine.transcriber.nudge()
            await asyncio.sleep(0.02)

    def _on_goodbye(self) -> None:
        self.leaving = True

    async def _speak(self, chunks: AsyncIterator[str]) -> None:
        async for text in chunks:
            started = perf_counter()
            speech = await self.engine.voice.say(text)
            self.timings.setdefault("voice", _ms(started))
            await self.approved.wait()

            now = perf_counter()
            first = not self.spoken
            if first and self.audio is not None:
                self.timings["total"] = _ms(self.quiet_since)
                log.info("%s", self.timings)
                await self.browser.send_json({"type": "timings", **self.timings})
            start = max(now, self.playing_until)
            self.spoken.append(Spoken(speech, start))
            await self.browser.send_json({"type": "wingman", "words": speech.words, "first": first})
            await self.browser.send_bytes(speech.audio.tobytes())

    @property
    def finished(self) -> bool:
        """Said, and heard, to the end."""
        done = self.task is not None and self.task.done()
        return done and perf_counter() >= self.playing_until

    @property
    def playing_until(self) -> float:
        return self.spoken[-1].end if self.spoken else 0.0

    def heard(self, now: float) -> str:
        """The part of the reply the user has actually heard by now."""
        words = [
            word
            for part in self.spoken
            for word, second in part.speech.words
            if part.start + second < now
        ]
        if self.finished:
            return " ".join(words)
        return " ".join(words) + " —" if words else ""


class Conversation:
    def __init__(
        self, browser: Browser, engine: Engine, notes: Notes, for_owner: bool = True
    ) -> None:
        self.notes = notes
        self.for_owner = for_owner
        self.time_up = False  # no more transcribing, and no more Claude
        self.lines_left: list[str] = []  # what to say if they keep talking anyway
        self.browser = browser
        self.engine = engine
        self.now = f"{datetime.now():%A, %d %B %Y, %I:%M %p}"
        self.brain = Brain(engine.client, engine.claude_model, self.now, notes.read())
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
        await remember(
            self.engine.client,
            self.engine.claude_model,
            self.notes,
            self.brain.history,
            self.now,
        )

    async def take_a_break(self) -> None:
        """This conversation has gone on long enough, but they have time for another."""
        await self._stop_listening()
        await self._say_line(pick(TAKE_A_BREAK))
        await self.browser.send_json({"type": "bye"})

    async def run_out(self, everyone: bool = False) -> None:
        """They have no time left today. Doze for a bit, grumbling if they talk, then hang up."""
        await self._stop_listening()
        await self._say_line(pick(EVERYONE_OUT if everyone else OUT_OF_TIME))
        self.lines_left = random.sample(STILL_TALKING, 2)
        until = perf_counter() + DOZE_SECONDS
        while self.lines_left and perf_counter() < until:
            await asyncio.sleep(0.1)
        if self.reply and self.reply.task:
            await asyncio.wait([self.reply.task])
        await self.browser.send_json({"type": "bye"})

    async def _stop_listening(self) -> None:
        self.time_up = True
        self._drop_draft()
        self.tracker.reset()
        # Let WingMan finish a sentence, but not a story.
        deadline = perf_counter() + LAST_WORDS_WAIT
        while self.reply and not self.reply.finished and perf_counter() < deadline:
            await asyncio.sleep(0.05)
        await self._finish_reply()

    async def _say_line(self, line: str) -> None:
        self.reply = self._new_reply()
        self.reply.tell(line)
        await asyncio.wait([self.reply.task])

    async def _hear_while_dozing(self, event: Event | None) -> None:
        """Notice that they said something, without finding out what."""
        if event not in (Event.PAUSED, Event.ENDED):
            return
        self.tracker.reset()
        if self.lines_left and (self.reply is None or self.reply.finished):
            self.reply = self._new_reply()
            self.reply.tell(self.lines_left.pop())

    async def hear(self, data: bytes) -> None:
        """Take one 32 ms frame of 16-bit, 16 kHz microphone audio."""
        if len(data) != FRAME * 2:
            return
        frame = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        talking = self.reply is not None and perf_counter() < self.reply.playing_until
        event = self.tracker.push(frame, self.detector(frame), talking)

        if self.time_up:
            await self._hear_while_dozing(event)
            return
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
                if not self.draft:  # they never paused, so nothing has been drafted
                    self.draft = self._new_reply()
                    self.draft.draft(self.tracker.audio())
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
            if text and self.tracker.talking and not self.time_up:
                await self.browser.send_json({"type": "you", "text": text})
            await asyncio.sleep(CAPTION_EVERY)
        finally:
            self.captioning = False

    def _new_reply(self) -> Reply:
        quiet_since = perf_counter() - self.tracker.silence_ms / 1000
        return Reply(self.browser, self.engine, self.brain, quiet_since, self.for_owner)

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
        unfinished = not reply.finished
        reply.task.cancel()
        if unfinished and not heard and reply.audio is not None:
            # They were only pausing. Treat both halves as one thing they said.
            self.tracker.recording.insert(0, reply.audio)
        elif reply.said:
            self.brain.remember(reply.said, heard)
        return unfinished


ASK_LATER = "WingMan lost its train of thought. Try again in a minute."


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
