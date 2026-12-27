"""The conversation with Claude."""

import re
from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

PERSONALITY = """\
You are WingMan, a personal assistant the user talks to out loud. You're supportive, observant \
and upbeat, sometimes funny, like a good friend. Match their energy: relaxed when they're \
relaxed, more formal when they are, and joke or use slang when they do.

Your words are spoken by a text-to-speech voice, so write only what should be said aloud: plain \
sentences, with no markdown, lists, emoji or stage directions. Open with a short sentence, and \
keep replies to one to three sentences unless they ask for more.

What they say reaches you through speech recognition, so expect the odd misheard word and go \
with the likely meaning. A dash at the end of one of your earlier replies means they interrupted \
you there and didn't hear the rest."""

CONTEXT = """

It is {now} where the user is.

What you remember about them from earlier conversations (bring it up only when it fits):
{notes}"""

REFUSED = "Sorry, I can't help with that one."


class Brain:
    """Remembers one conversation, and streams Claude's side of it."""

    def __init__(self, client: AsyncAnthropic, model: str, now: str, notes: str) -> None:
        self.client = client
        self.model = model
        self.system = PERSONALITY + CONTEXT.format(now=now, notes=notes or "Nothing yet.")
        self.history: list[dict] = []

    async def reply(self, text: str) -> AsyncIterator[str]:
        """Stream a reply to `text`. Nothing is remembered until `remember` is called."""
        async with self.client.messages.stream(
            model=self.model,
            max_tokens=1024,
            system=self.system,
            messages=[*self.history, {"role": "user", "content": text}],
            output_config={"effort": "low"},
            cache_control={"type": "ephemeral"},
        ) as stream:
            async for piece in stream.text_stream:
                yield piece
            if (await stream.get_final_message()).stop_reason == "refusal":
                yield " " + REFUSED

    def remember(self, said: str, reply: str) -> None:
        self.history.append({"role": "user", "content": said})
        if reply:  # empty if they spoke again before hearing any of it
            self.history.append({"role": "assistant", "content": reply})


# A sentence ends at . ! or ? followed by a space, unless it's "Dr. " or similar.
SENTENCE = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bMrs)(?<!\bvs)[.!?][\"')]*\s")
CLAUSE = re.compile(r"[,;:][\"')]*\s|—\s?")
UNSPOKEN = re.compile(r"[*_`#~]|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


async def speakable(pieces: AsyncIterator[str], min_opening: int = 12) -> AsyncIterator[str]:
    """Group streamed text into chunks worth speaking.

    The first chunk may stop at a comma so the voice can start sooner. After
    that whole sentences are used, because they sound more natural.
    """
    buffer = ""
    opening = True
    async for piece in pieces:
        buffer += piece
        while True:
            end = SENTENCE.search(buffer)
            if not end and opening:
                end = CLAUSE.search(buffer, min_opening)
            if not end:
                break
            chunk, buffer = buffer[: end.end()], buffer[end.end() :]
            if chunk := clean(chunk):
                opening = False
                yield chunk
    if chunk := clean(buffer):
        yield chunk


def clean(text: str) -> str:
    text = " ".join(UNSPOKEN.sub("", text).split())
    return text if any(c.isalnum() for c in text) else ""
