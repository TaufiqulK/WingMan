"""The local web server: the page, and the live audio connection."""

from pathlib import Path
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .conversation import Conversation, Engine

STATIC = Path(__file__).parent / "static"


def create_app(engine: Engine) -> Starlette:
    async def talk(websocket: WebSocket) -> None:
        # Browsers let any site open a socket to localhost. Only accept our own
        # page, so another site can't hold conversations on the user's API key.
        origin = urlsplit(websocket.headers.get("origin", ""))
        ours = origin.netloc == websocket.headers.get("host")
        if not ours or origin.hostname not in ("localhost", "127.0.0.1"):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        conversation = Conversation(websocket, engine)
        conversation.start()
        try:
            while True:
                await conversation.hear(await websocket.receive_bytes())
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
