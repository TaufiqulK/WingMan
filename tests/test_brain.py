import asyncio
from types import SimpleNamespace

import pytest

from wingman.brain import GOODBYE, REFUSED, Brain, speakable
from wingman.speech import tidy


class FakeClaude:
    """Streams the given pieces in place of the real API."""

    def __init__(self, *pieces, stop_reason="end_turn"):
        self.pieces, self.stop_reason = pieces, stop_reason
        self.messages = self
        self.requests = []

    def stream(self, **request):
        self.request = request
        self.requests.append(request)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    @property
    async def text_stream(self):
        for piece in self.pieces:
            yield piece

    async def get_final_message(self):
        return SimpleNamespace(stop_reason=self.stop_reason)


async def stream(*pieces):
    for piece in pieces:
        yield piece


def collect(chunks):
    async def run():
        return [chunk async for chunk in chunks]

    return asyncio.run(run())


def ask(claude):
    goodbyes = []
    brain = Brain(claude, "model", "Monday", "")
    said = "".join(collect(brain.reply("Hi", lambda: goodbyes.append(True))))
    return said.strip(), bool(goodbyes)


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["Hi there. How", " are you?"], ["Hi there.", "How are you?"]),
        (["Hiking sounds great, and I", "'m in. Go, go."],
         ["Hiking sounds great,", "and I'm in.", "Go, go."]),
        (["Dr. Lee charges 3.50 for it. Wow."], ["Dr. Lee charges 3.50 for it.", "Wow."]),
        (["That costs 1,000,000 dollars."], ["That costs 1,000,000 dollars."]),
        (["**Sure** thing! 😀"], ["Sure thing!"]),
        (["😀"], []),
        ([], []),
    ],
)  # fmt: skip
def test_text_is_spoken_in_natural_chunks(pieces, expected):
    assert collect(speakable(stream(*pieces))) == expected


def test_an_ordinary_reply():
    assert ask(FakeClaude("Hey", " you.")) == ("Hey you.", False)


def test_hanging_up_is_acted_on_but_never_spoken():
    assert ask(FakeClaude("Sleep well. <", "by", "e>")) == ("Sleep well.", True)
    assert ask(FakeClaude("<bye>")) == (GOODBYE, True)


def test_other_angle_brackets_are_kept():
    assert ask(FakeClaude("I <3", " you.")) == ("I <3 you.", False)


def test_a_refusal_is_said_out_loud():
    assert ask(FakeClaude(stop_reason="refusal")) == (REFUSED, False)


def test_history_is_sent_with_the_next_message():
    claude = FakeClaude("Paris.")
    brain = Brain(claude, "model", "Monday", "- Has a dog")
    brain.remember("Capital of France?", "Paris.")
    brain.remember("And", "")  # interrupted before a word was heard
    collect(brain.reply("Spain?", lambda: None))
    contents = [message["content"] for message in claude.request["messages"]]
    assert contents == ["Capital of France?", "Paris.", "And", "Spain?"]
    assert "- Has a dog" in claude.request["system"]


@pytest.mark.parametrize(
    ("heard", "fixed"),
    [
        ("By.", "Bye."),
        ("Buy, wing man.", "Bye, WingMan."),
        ("Okay that's all, by Wing Man.", "Okay that's all, bye WingMan."),
        ("Hey Wingman, what's up?", "Hey WingMan, what's up?"),
        ("What are you standing by?", "What are you standing by?"),
        ("I need to buy milk.", "I need to buy milk."),
        ("By the way, hi.", "By the way, hi."),
    ],
)
def test_misheard_goodbyes_and_names(heard, fixed):
    assert tidy(heard) == fixed
