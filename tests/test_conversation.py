"""Whole conversations, with stand-ins for the models and the browser."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_brain import FakeClaude

from wingman.brain import ARRIVED
from wingman.conversation import Conversation, Engine
from wingman.server import create_app
from wingman.speech import Voice
from wingman.turn import FRAME

LOUD = (np.ones(FRAME) * 9000).astype("<i2").tobytes()
QUIET = bytes(FRAME * 2)


class FakeBrowser:
    def __init__(self):
        self.messages, self.audio = [], 0

    async def send_json(self, data):
        self.messages.append(data)

    async def send_bytes(self, data):
        self.audio += len(data)

    def of(self, kind):
        return [message for message in self.messages if message["type"] == kind]


class FakeTranscriber:
    on_gpu = False

    def __init__(self, text="Hello there"):
        self.text, self.lengths = text, []

    async def hear(self, audio):
        self.lengths.append(int((np.abs(audio) > 0.1).sum()))
        return self.text


class FakeVoice:
    seconds = 0.05

    async def say(self, text):
        return np.zeros(int(self.seconds * Voice.SAMPLE_RATE), dtype="<i2")


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        "wingman.conversation.SpeechDetector",
        lambda: lambda frame: 0.9 if np.abs(frame).max() > 0.1 else 0.0,
    )
    memory = SimpleNamespace(read=lambda: "", updated=[])

    async def update(client, model, history, today):
        memory.updated.append(list(history))

    memory.update = update
    return Engine(
        FakeTranscriber(), FakeVoice(), lambda audio: 0.9, FakeClaude("Hi you. Nice."), "m", memory
    )


async def play(conversation, frame, count):
    for _ in range(count):
        await conversation.hear(frame)
        await asyncio.sleep(0.004)


async def greeted(engine):
    browser = FakeBrowser()
    conversation = Conversation(browser, engine)
    conversation.start()
    await asyncio.sleep(0.2)
    return browser, conversation


def test_question_and_answer(engine):
    async def run():
        browser, conversation = await greeted(engine)
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 10)
        await asyncio.sleep(0.2)
        await conversation.close()
        return browser

    browser = asyncio.run(run())
    states = [message["state"] for message in browser.of("state")]
    assert states == ["hearing", "thinking"]
    assert browser.of("you")[-1]["text"] == "Hello there"
    assert [m["text"] for m in browser.of("wingman")] == ["Hi you.", "Nice."] * 2
    assert [m["first"] for m in browser.of("wingman")] == [True, False] * 2
    assert browser.audio > 0
    assert engine.memory.updated == [
        [
            {"role": "user", "content": ARRIVED},
            {"role": "assistant", "content": "Hi you. Nice."},
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": "Hi you. Nice."},
        ]
    ]


def test_interrupting_stops_the_voice_and_remembers_only_what_was_heard(engine):
    async def run():
        browser, conversation = await greeted(engine)
        engine.voice.seconds = 0.4
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 8)
        await asyncio.sleep(0.4)
        await play(conversation, LOUD, 15)
        history = conversation.brain.history
        await conversation.close()
        return browser, history

    browser, history = asyncio.run(run())
    assert browser.of("stop")
    assert history[3]["content"] == "Hi you. —"


def test_pausing_mid_sentence_keeps_both_halves(engine):
    class SlowVoice(FakeVoice):
        async def say(self, text):
            await asyncio.sleep(0.3)
            return await super().say(text)

    async def run():
        _, conversation = await greeted(engine)
        engine.voice = SlowVoice()
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 8)  # judged finished, but they carry on
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 8)
        await conversation.close()

    asyncio.run(run())
    assert max(engine.transcriber.lengths) == 30 * FRAME


def test_a_cough_gets_no_reply(engine):
    engine.transcriber.text = ""

    async def run():
        browser, conversation = await greeted(engine)
        before = len(browser.of("wingman"))
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 10)
        await asyncio.sleep(0.1)
        await conversation.close()
        return browser, before

    browser, before = asyncio.run(run())
    assert len(browser.of("wingman")) == before
    assert browser.of("state")[-1]["state"] == "listening"


def test_goodbye_hangs_up(engine):
    async def run():
        browser, conversation = await greeted(engine)
        engine.client.pieces = ["Night! <bye>"]
        await play(conversation, LOUD, 15)
        await play(conversation, QUIET, 10)
        await asyncio.sleep(0.1)
        await conversation.close()
        return browser

    assert asyncio.run(run()).messages[-1] == {"type": "bye"}


@pytest.mark.parametrize("origin", [None, "https://evil.example", "http://evil.example:8765"])
def test_other_websites_cannot_connect(engine, origin):
    headers = {"origin": origin, "host": "localhost:8765"} if origin else {}
    client = TestClient(create_app(engine))
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/talk", headers=headers):
        pass


def test_our_own_page_can_connect(engine):
    client = TestClient(create_app(engine), base_url="http://localhost:8765")
    assert "WingMan" in client.get("/").text
    headers = {"origin": "http://localhost:8765", "host": "localhost:8765"}
    with client.websocket_connect("/talk", headers=headers) as socket:
        assert socket.receive_json()["type"] == "wingman"
