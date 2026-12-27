"""What WingMan remembers about the user between conversations.

It is one plain text file on this computer. Read it, edit it, or delete it to
make WingMan forget.
"""

import logging
from pathlib import Path

import anthropic

log = logging.getLogger("wingman")

INSTRUCTIONS = """\
You keep the notes a voice assistant called WingMan has about its user. You get the current notes \
and a conversation that just ended. Return the updated notes and nothing else.

Keep what a good friend would remember: their name, people and pets they mention, what they're \
working on, plans with dates, likes and dislikes, and how they like to be talked to. Leave out \
small talk, one-off questions, passwords, and anything they asked to have forgotten. Replace facts \
that have changed. Write one short fact per line starting with "- ", 40 lines at most. If there is \
nothing worth keeping, return the current notes unchanged, or the single word NONE if there are \
none."""


class Memory:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> str:
        return self.path.read_text(encoding="utf-8").strip() if self.path.exists() else ""

    async def update(
        self, client: anthropic.AsyncAnthropic, model: str, history: list[dict], today: str
    ) -> None:
        """Fold a finished conversation into the notes."""
        if len(history) < 3:  # only the greeting: they never said anything
            return
        names = {"user": "User", "assistant": "WingMan"}
        transcript = "\n".join(f"{names[turn['role']]}: {turn['content']}" for turn in history)
        request = (
            f"Today is {today}.\n\n<notes>\n{self.read() or 'NONE'}\n</notes>\n\n"
            f"<conversation>\n{transcript}\n</conversation>"
        )
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=4096,
                system=INSTRUCTIONS,
                messages=[{"role": "user", "content": request}],
            )
        except anthropic.APIError as error:
            log.warning("Couldn't save memories of this conversation: %s", error)
            return
        notes = "".join(block.text for block in response.content if block.type == "text").strip()
        # Only a complete answer may replace the notes.
        if response.stop_reason == "end_turn" and notes.startswith("- "):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".part")
            partial.write_text(notes + "\n", encoding="utf-8")
            partial.replace(self.path)
