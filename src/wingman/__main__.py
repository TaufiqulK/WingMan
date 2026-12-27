"""Start WingMan: `uv run wingman`."""

import logging
import os
import sys
import threading
import webbrowser
from pathlib import Path
from time import perf_counter

import uvicorn
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("wingman").setLevel(logging.INFO)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("No Claude API key found. Copy .env.example to .env and add ANTHROPIC_API_KEY.")

    print("Starting WingMan. The first run downloads about 3 GB of speech models.", flush=True)
    started = perf_counter()
    engine = load_engine()
    print(f"Ready in {perf_counter() - started:.1f} s.")

    # Imported late so the messages above appear straight away.
    from .server import create_app

    port = int(os.getenv("WINGMAN_PORT", "8765"))
    url = f"http://localhost:{port}"
    print(f"Open {url} and press Ctrl+C here to stop.", flush=True)
    if os.getenv("WINGMAN_OPEN_BROWSER", "1") == "1":
        threading.Timer(0.5, webbrowser.open, [url]).start()
    uvicorn.run(
        create_app(engine),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        ws_per_message_deflate=False,  # compressing live audio only adds delay
    )


def load_engine():
    from .conversation import Engine
    from .memory import Memory
    from .speech import Transcriber, Voice
    from .turn import TurnModel

    engine = Engine(
        transcriber=Transcriber(os.getenv("WINGMAN_STT", "v2")),
        voice=Voice(
            os.getenv("WINGMAN_VOICE", "am_michael"), float(os.getenv("WINGMAN_SPEED", "1.1"))
        ),
        turn_model=TurnModel(),
        client=AsyncAnthropic(),
        claude_model=os.getenv("WINGMAN_MODEL", "claude-haiku-5-5"),
        memory=Memory(ROOT / "data" / "memory.md"),
    )
    # The first run of each model is slow, so get it out of the way now.
    engine.transcriber.warm_up()
    engine.voice.warm_up()
    return engine


if __name__ == "__main__":
    main()
