"""The local web server: the page, and the live audio connection."""

import asyncio
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .conversation import Conversation, Engine
from .guests import CONVERSATION_SECONDS, Guest, Guests
from .memory import NotesFile
from .turn import FRAME_MS

STATIC = Path(__file__).parent / "static"
MAX_GUESTS = 4  # talking at once, so that replies stay quick for everyone
HELLO_SECONDS = 10  # how long a browser has to introduce itself
STARTING_COSTS = 5  # seconds of a guest's time, so reconnecting endlessly isn't free
FAREWELL_SECONDS = 15  # for the last line to finish playing before the line goes dead


def create_app(engine: Engine, owner: NotesFile, guests: Guests, website: str | None) -> Starlette:
    """`website` is the address of the online page, if WingMan is online."""
    talking: set[WebSocket] = set()

    async def talk(websocket: WebSocket) -> None:
        # Browsers let any site open a socket to this computer. Only accept our
        # own pages, so that others can't hold conversations on the owner's key.
        for_owner = is_owner(websocket)
        from_website = website is not None and websocket.headers.get("origin") == website
        if not for_owner and not from_website:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        try:
            hello = await introduction(websocket)
            if hello is None:
                await websocket.close(code=1008)
            elif for_owner:
                await websocket.send_json({"type": "welcome"})
                await converse(websocket, Conversation(websocket, engine, owner))
            elif hello.get("forget"):
                guests.forget(str(hello.get("token")))
                await websocket.send_json({"type": "forgotten"})
                await websocket.close()
            elif len(talking) >= MAX_GUESTS:
                await websocket.send_json({"type": "busy"})
                await websocket.close()
            else:
                talking.add(websocket)
                await host(websocket, hello)
        except WebSocketDisconnect:
            pass
        finally:
            talking.discard(websocket)

    async def host(websocket: WebSocket, hello: dict) -> None:
        guest, token = guests.sign_in(
            str(hello.get("token") or ""),
            str(hello.get("name") or ""),
            websocket.headers.get("cf-connecting-ip", ""),
            hello.get("traits"),
        )
        if guests.left(guest) > 0:
            guests.spend(guest, STARTING_COSTS)
        left = guests.left(guest)
        await websocket.send_json(
            {
                "type": "welcome",
                "name": guest.name,
                "token": token,
                "seconds": min(left, CONVERSATION_SECONDS),
                "today": left,
            }
        )
        conversation = Conversation(websocket, engine, guests.notes(guest), for_owner=False)
        clock = asyncio.create_task(keep_time(websocket, conversation, guest, left))
        try:
            await converse(websocket, conversation, greet=left > 0)
        finally:
            clock.cancel()

    async def keep_time(
        websocket: WebSocket, conversation: Conversation, guest: Guest, left: float
    ) -> None:
        started = last = perf_counter()
        try:
            while left > 0:
                await asyncio.sleep(min(1, left))
                now = perf_counter()
                guests.spend(guest, now - last)
                last = now
                left = guests.left(guest)
                if left > 0 and now - started >= CONVERSATION_SECONDS:
                    await conversation.take_a_break()
                    break
            else:
                await conversation.run_out(everyone=guests.left_for_everyone() <= 0)
            await asyncio.sleep(FAREWELL_SECONDS)
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass  # they left while WingMan was saying goodnight

    async def converse(
        websocket: WebSocket, conversation: Conversation, greet: bool = True
    ) -> None:
        if greet:
            conversation.start()
        started = perf_counter()
        frames = 0
        try:
            while True:
                await conversation.hear(await websocket.receive_bytes())
                # Real microphones run in real time. Anything faster is someone
                # trying to squeeze hours of audio into their minutes.
                frames += 1
                if frames * FRAME_MS / 1000 > (perf_counter() - started) * 1.1 + 5:
                    await websocket.close(code=1008)
                    return
        except WebSocketDisconnect:
            pass
        finally:
            await conversation.close()

    return Starlette(
        routes=[
            WebSocketRoute("/talk", talk),
            Mount("/", StaticFiles(directory=STATIC, html=True)),
        ]
    )


async def introduction(websocket: WebSocket) -> dict | None:
    """The first message, which says who is connecting. None if it isn't from our page."""
    try:
        hello = json.loads(await asyncio.wait_for(websocket.receive_text(), HELLO_SECONDS))
    except (TimeoutError, ValueError, KeyError):
        return None
    return hello if isinstance(hello, dict) else None


def is_owner(websocket: WebSocket) -> bool:
    """True for the page opened on this computer, which has no limits.

    Visitors reach the same port through Cloudflare, which always adds headers
    of its own.
    """
    if any(name.startswith("cf-") for name in websocket.headers):
        return False
    origin = urlsplit(websocket.headers.get("origin", ""))
    same_page = origin.netloc == websocket.headers.get("host")
    return same_page and origin.hostname in ("localhost", "127.0.0.1")
