"""Whole conversations, with stand-ins for the models and the browser."""

import asyncio
import json

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_brain import FakeClaude

from wingman import server
from wingman.brain import ARRIVED
from wingman.conversation import Conversation, Engine
from wingman.guests import Guests
from wingman.memory import NotesFile
from wingman.server import create_app
from wingman.sleepy import EVERYONE_OUT, OUT_OF_TIME, STILL_TALKING, TAKE_A_BREAK
from wingman.speech import Speech, Voice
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
    def __init__(self, text="Hello there"):
        self.text, self.lengths = text, []

    async def hear(self, audio):
        self.lengths.append(int((np.abs(audio) > 0.1).sum()))
        return self.text


class FakeVoice:
    seconds = 0.05
    on_gpu = False

    async def say(self, text):
        words = text.split()
        audio = np.zeros(int(self.seconds * Voice.SAMPLE_RATE), dtype="<i2")
        return Speech(audio, [(w, self.seconds * i / len(words)) for i, w in enumerate(words)])


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        "wingman.conversation.SpeechDetector",
        lambda: lambda frame: 0.9 if np.abs(frame).max() > 0.1 else 0.0,
    )
    remembered = []

    async def remember(client, model, notes, history, today):
        remembered.append(list(history))

    monkeypatch.setattr("wingman.conversation.remember", remember)
    engine = Engine(FakeTranscriber(), FakeVoice(), lambda _: 0.9, FakeClaude("Hi you. Nice."), "m")
    engine.remembered = remembered
    return engine


class NoNotes:
    def read(self):
        return ""


def said(browser):
    """What WingMan said, one string per chunk."""
    return [" ".join(word for word, _ in m["words"]) for m in browser.of("wingman")]


async def play(conversation, frame, count):
    for _ in range(count):
        await conversation.hear(frame)
        await asyncio.sleep(0.004)


async def greeted(engine):
    browser = FakeBrowser()
    conversation = Conversation(browser, engine, NoNotes())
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
    assert said(browser) == ["Hi you.", "Nice."] * 2
    assert [m["first"] for m in browser.of("wingman")] == [True, False] * 2
    assert browser.audio > 0
    assert engine.remembered == [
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
    assert history[3]["content"] in ("Hi you. —", "Hi you. Nice. —")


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


def test_talking_without_a_pause_is_answered_eventually(engine, monkeypatch):
    monkeypatch.setattr("wingman.turn.TurnTracker.LONGEST_MS", 640)

    async def run():
        browser, conversation = await greeted(engine)
        await play(conversation, LOUD, 25)
        await conversation.close()
        return browser

    assert "thinking" in [m["state"] for m in asyncio.run(run()).of("state")]


def test_out_of_time_means_no_transcribing_and_no_claude(engine):
    async def run():
        browser = FakeBrowser()
        conversation = Conversation(browser, engine, NoNotes(), for_owner=False)
        ending = asyncio.create_task(conversation.run_out())
        await asyncio.sleep(0.2)
        for _ in range(4):
            await play(conversation, LOUD, 15)
            await play(conversation, QUIET, 10)
            await asyncio.sleep(0.1)
        await asyncio.wait_for(ending, 2)
        await conversation.close()
        return browser

    browser = asyncio.run(run())
    lines = " ".join(said(browser))
    assert any(line in lines for line in OUT_OF_TIME)
    assert sum(line in lines for line in STILL_TALKING) == 2
    assert browser.messages[-1] == {"type": "bye"}
    assert not browser.of("you")
    assert not engine.transcriber.lengths
    assert not engine.client.requests


WEBSITE = "https://wingman-test.vercel.app"


class Visitor:
    """Someone on the website, reaching this computer through Cloudflare."""

    def __init__(self, client, address="203.0.113.5", origin=WEBSITE):
        self.client = client
        self.headers = {"origin": origin, "host": "x.trycloudflare.com"}
        self.headers["cf-connecting-ip"] = address

    def visit(self, **hello):
        return self.client.websocket_connect("/talk", headers=self.headers), json.dumps(hello)

    def welcome(self, **hello):
        connection, hello = self.visit(**hello)
        with connection as socket:
            socket.send_text(hello)
            return socket.receive_json()


@pytest.fixture
def guests():
    return Guests(":memory:")


@pytest.fixture
def client(engine, guests, tmp_path):
    return TestClient(create_app(engine, NotesFile(tmp_path / "memory.md"), guests, WEBSITE))


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"origin": "https://evil.example", "host": "localhost:8765"},
        {"origin": "http://evil.example:8765", "host": "localhost:8765"},
        {"origin": "http://evil.example:8765", "host": "evil.example:8765"},
        {"origin": "https://evil.vercel.app", "host": "x.trycloudflare.com"},
        {"origin": "http://localhost:8765", "host": "localhost:8765", "cf-ray": "1"},
    ],
)
def test_other_websites_cannot_connect(client, headers):
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/talk", headers=headers):
        pass


def test_the_owner_needs_no_name_and_has_no_limits(client, guests):
    assert "WingMan" in client.get("/").text
    headers = {"origin": "http://localhost:8765", "host": "localhost:8765"}
    with client.websocket_connect("/talk", headers=headers) as socket:
        socket.send_text("{}")
        assert socket.receive_json() == {"type": "welcome"}
        assert socket.receive_json()["type"] == "wingman"
    assert guests.left_for_everyone() == guests.seconds_total


def test_a_guest_gets_an_account_and_five_minutes(client):
    visitor = Visitor(client)
    first = visitor.welcome(name="Ana")
    assert (first["name"], first["seconds"]) == ("Ana", 300)
    assert 470 < first["today"] <= 475
    again = visitor.welcome(token=first["token"], name="Someone else")
    assert (again["name"], again["token"]) == ("Ana", first["token"])


def test_a_guest_can_be_forgotten(client, guests):
    visitor = Visitor(client)
    token = visitor.welcome(name="Ana")["token"]
    assert visitor.welcome(forget=True, token=token) == {"type": "forgotten"}
    assert guests.db.execute("SELECT count(*) FROM guests").fetchone() == (0,)


def test_nonsense_is_ignored(client):
    connection, _ = Visitor(client).visit()
    with connection as socket:
        socket.send_text("[1]")
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()


def test_only_a_few_guests_at_once(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_GUESTS", 1)
    connection, hello = Visitor(client).visit(name="Ana")
    with connection as socket:
        socket.send_text(hello)
        assert socket.receive_json()["type"] == "welcome"
        assert Visitor(client).welcome(name="Ben") == {"type": "busy"}


def lines_until_hung_up(client, **hello):
    connection, hello = Visitor(client).visit(**hello)
    lines = []
    with connection as socket:
        socket.send_text(hello)
        while True:
            message = socket.receive()
            if message["type"] == "websocket.close":
                return " ".join(lines)
            data = json.loads(message.get("text") or "{}")
            lines += [word for word, _ in data.get("words", [])]


def test_long_conversations_end_with_a_break(client, monkeypatch):
    monkeypatch.setattr(server, "CONVERSATION_SECONDS", 0.5)
    monkeypatch.setattr(server, "FAREWELL_SECONDS", 0)
    lines = lines_until_hung_up(client, name="Ana")
    assert any(line in lines for line in TAKE_A_BREAK)


def test_when_the_day_is_used_up_nobody_gets_claude(client, guests, engine, monkeypatch):
    monkeypatch.setattr(server, "FAREWELL_SECONDS", 0)
    monkeypatch.setattr("wingman.conversation.DOZE_SECONDS", 0.1)
    guests.seconds_total = 0
    lines = lines_until_hung_up(client, name="Ana")
    assert any(line in lines for line in EVERYONE_OUT)
    assert not engine.client.requests


def test_audio_faster_than_real_time_is_cut_off(client):
    connection, hello = Visitor(client).visit(name="Ana")
    with connection as socket:
        socket.send_text(hello)
        for _ in range(400):
            socket.send_bytes(QUIET)
        while (message := socket.receive())["type"] != "websocket.close":
            pass
    assert message["code"] == 1008
