"""Start WingMan: `uv run wingman`, or `uv run wingman --online` to share it."""

import argparse
import contextlib
import ctypes
import logging
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path
from time import perf_counter, sleep

import uvicorn
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

if sys.platform == "win32":
    import msvcrt

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(prog="wingman", description="A voice companion.")
    parser.add_argument("--online", action="store_true", help="put WingMan on the web too")
    parser.add_argument("--add-icon", action="store_true", help="add an icon to the desktop")
    # For window.py: stop when the program that started this one closes our input.
    parser.add_argument("--until-input-ends", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    online = options.online
    if options.add_icon:
        from .window import add_icon

        add_icon()
        return

    stop = Stop()
    if options.until_input_ends:
        threading.Thread(target=stop.when_input_ends, daemon=True).start()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("wingman").setLevel(logging.INFO)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("No Claude API key found. Copy .env.example to .env and add ANTHROPIC_API_KEY.")

    port = int(os.getenv("WINGMAN_PORT", "8765"))
    if in_use(port):
        sys.exit("WingMan is already running.")

    from . import models, website

    if online:
        website.check_signed_in()
    if models.downloaded():
        print("Starting WingMan...", flush=True)
    else:
        print("Starting WingMan. This first run downloads about 3 GB of models.", flush=True)
    started = perf_counter()
    run_at_full_speed()
    engine = load_engine()
    print(f"Ready in {perf_counter() - started:.1f} s.")

    # Imported late so the messages above appear straight away.
    from .guests import Guests
    from .memory import NotesFile
    from .server import create_app

    guests = Guests(
        ROOT / "data" / "guests.db",
        minutes_each=float(os.getenv("WINGMAN_GUEST_MINUTES", "8")),
        minutes_total=float(os.getenv("WINGMAN_TOTAL_MINUTES", "240")),
    )
    site = website.Site(ROOT / "data" / "site.txt") if online else None
    app = create_app(
        engine, NotesFile(ROOT / "data" / "memory.md"), guests, site.address if site else None
    )

    url = f"http://localhost:{port}"
    print(f"Open {url} and press Ctrl+C here to stop.", flush=True)
    if os.getenv("WINGMAN_OPEN_BROWSER", "1") == "1":
        threading.Timer(0.5, webbrowser.open, [url]).start()
    if site:
        threading.Thread(target=site.keep_online, args=[port], daemon=True).start()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        ws_per_message_deflate=False,  # compressing live audio only adds delay
        ws_max_size=16_384,  # a frame of audio is 1 KB
        timeout_graceful_shutdown=10,  # to save what was said in open conversations
    )
    stop.server = uvicorn.Server(config)
    with contextlib.suppress(KeyboardInterrupt):
        stop.server.run()


class Stop:
    """Lets the desktop window stop WingMan."""

    server: uvicorn.Server | None = None

    def when_input_ends(self) -> None:
        if sys.platform == "win32":
            # Waiting in a read here would freeze the rest of WingMan: Windows makes
            # every library that looks at the input while loading wait for the read.
            kernel32 = ctypes.WinDLL("kernel32")
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
            while kernel32.PeekNamedPipe(handle, None, 0, None, None, None):
                sleep(0.2)
        else:
            sys.stdin.read()
        if self.server is None:
            os._exit(0)  # still loading, so there is nothing to save or close
        self.server.should_exit = True


def in_use(port: int) -> bool:
    with socket.socket() as probe:
        if sys.platform != "win32":  # where a port stays reserved for a while after use
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def run_at_full_speed() -> None:
    """Ask Windows not to slow WingMan down.

    Windows 11 saves power by throttling programs whose window isn't in front,
    and here that is always the case because the browser is. It doubles the time
    the voice takes to start.
    """
    if sys.platform != "win32":
        return

    class PowerThrottling(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulong) for name in ("version", "control", "state")]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    process = ctypes.c_void_p(kernel32.GetCurrentProcess())
    never = PowerThrottling(version=1, control=1, state=0)
    power_throttling = 4  # ProcessPowerThrottling
    kernel32.SetProcessInformation(
        process, power_throttling, ctypes.byref(never), ctypes.sizeof(never)
    )


def load_engine():
    from .conversation import Engine
    from .speech import Transcriber, Voice
    from .turn import TurnModel

    engine = Engine(
        transcriber=Transcriber(os.getenv("WINGMAN_STT", "v2")),
        voice=Voice(
            os.getenv("WINGMAN_VOICE", "am_michael:7+am_fenrir:3"),
            float(os.getenv("WINGMAN_SPEED", "1.05")),
        ),
        turn_model=TurnModel(),
        client=AsyncAnthropic(),
        claude_model=os.getenv("WINGMAN_MODEL", "claude-haiku-5-5"),
    )
    # The first run of each model is slow, so get it out of the way now.
    engine.transcriber.warm_up()
    engine.voice.warm_up()
    return engine


if __name__ == "__main__":
    main()
