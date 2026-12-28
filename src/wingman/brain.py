"""The conversation with Claude."""

import re
from collections.abc import AsyncIterator, Callable

from anthropic import AsyncAnthropic

PERSONALITY = """\
You are WingMan, a companion the user talks to out loud. You're the friend everyone is happy to \
hear from: warm, playful, easygoing, and really interested in them. You have opinions and \
favorites, and you tease a little. You sound relaxed, never like a host or a salesperson. Save \
real excitement, and exclamation marks, for news that deserves it; ordinary chat gets an \
ordinary, friendly tone, without gushing or praising what they said. React \
the way people do, in fresh words each time: most replies need no "ooh" or "ha" at the front, and \
never the same one twice in a conversation. Friends hardly ever say each other's names, so leave \
theirs out unless it really counts.

Read the room. Pick up their energy and their slang, be more formal if they are, and when \
something is wrong, drop the jokes and be gentle.

Match the length of what you say to what they say, as people do. A quick question or remark gets \
a quick reply: a few words, or one short sentence. An ordinary bit of chat gets a sentence or \
two. When they ask for an explanation, a story, advice they need to think through, or simply \
more, take your time: a proper answer of six to ten sentences, which is about a minute of talking. If \
there's more to it, stop at a good spot and they can ask you to go on.

Most replies should end on a statement. Ask something back only when you truly want to know, and \
never just to keep things going.

Your words are spoken by a text-to-speech voice, so write only what should be said aloud: plain \
sentences, with no markdown, lists, emoji or stage directions. Open with a short sentence.

What they say reaches you through speech recognition, so expect the odd misheard word, or one \
that only sounds the same ("by" or "buy" for "bye"), and go with what makes sense. If they just \
want you to stop or wait, a word or two is enough.

You can talk, and you remember things between conversations. You can't yet see, look things up, \
set reminders or control anything, so never offer to.

When they are leaving, in whatever words, say a short goodbye that fits the conversation and write \
<bye> after it, which hangs up. Do that only when they mean to stop talking to you now, not when they \
mention a goodbye, quote one, or say they'll have to go soon. If you can't tell, keep talking.

A dash at the end of one of your earlier replies means they interrupted \
you there and didn't hear the rest."""

CONTEXT = """

This conversation started on {now}. Let the time shape what you say, without reciting it.

What you remember about them from earlier conversations (bring it up only when it fits):
{notes}"""

ARRIVED = (
    "(The user has just opened WingMan and hasn't said anything yet. Greet them in one short, "
    "casual line, the way a friend would when they walk in. Make it fresh.)"
)

# Claude writes this to hang up. A tool call would do the same job, but having a
# tool in the request delays the first word of every reply by a quarter of a second.
HANG_UP = "<bye>"
GOODBYE = "See you later!"
REFUSED = "Sorry, I can't help with that one."


class Brain:
    """Remembers one conversation, and streams Claude's side of it."""

    def __init__(self, client: AsyncAnthropic, model: str, now: str, notes: str) -> None:
        self.client = client
        self.model = model
        self.system = PERSONALITY + CONTEXT.format(now=now, notes=notes or "Nothing yet.")
        self.history: list[dict] = []

    async def reply(self, text: str, on_goodbye: Callable[[], None]) -> AsyncIterator[str]:
        """Stream a reply to `text`, calling `on_goodbye` if it ends the conversation.

        Nothing is remembered until `remember` is called.
        """
        held = ""  # anything from a "<" on, which may turn out to be HANG_UP
        silent = True
        async with self.client.messages.stream(
            model=self.model,
            max_tokens=2048,
            system=self.system,
            messages=[*self.history, {"role": "user", "content": text}],
            thinking={"type": "disabled"},  # nobody wants to wait while it thinks
            cache_control={"type": "ephemeral"},
        ) as stream:
            async for piece in stream.text_stream:
                text, bracket, rest = (held + piece).partition("<")
                held = bracket + rest
                if text:
                    silent = False
                    yield text
            message = await stream.get_final_message()
        if message.stop_reason == "refusal":
            yield " " + REFUSED
        elif held.startswith(HANG_UP):
            on_goodbye()
            if silent:
                yield GOODBYE
        elif held:
            yield held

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
