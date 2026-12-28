"""Puts WingMan on the web for free, while this computer does the work.

Vercel serves the page. The page then connects straight to this computer
through a Cloudflare tunnel, so nothing needs opening on the home router. A free
tunnel gets a new address every time it starts, so the page is published again
with the current one.
"""

import atexit
import ctypes
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

STATIC = Path(__file__).parent / "static"
TOOLS = Path(__file__).resolve().parents[2] / "tools"

VERCEL = "vercel@69.10.0"
CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/"
BUILDS = {  # file and SHA-256 for each system
    "win32": (
        "cloudflared-windows-amd64.exe",
        "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264",
    ),
    "linux": (
        "cloudflared-linux-amd64",
        "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
    ),
}

# The page may only load its own files and only connect to a tunnel.
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; "
    "connect-src 'self' wss://*.trycloudflare.com; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
VERCEL_CONFIG = {
    "framework": None,
    "buildCommand": None,
    "installCommand": None,
    "outputDirectory": ".",
    "headers": [
        {
            "source": "/(.*)",
            "headers": [
                {"key": "Content-Security-Policy", "value": POLICY},
                {"key": "Permissions-Policy", "value": "microphone=(self), camera=()"},
                {"key": "Referrer-Policy", "value": "no-referrer"},
                {"key": "X-Content-Type-Options", "value": "nosniff"},
            ],
        },
        {"source": "/server.json", "headers": [{"key": "Cache-Control", "value": "no-store"}]},
    ],
}


class Site:
    def __init__(self, saved_name: Path) -> None:
        """The site picks a random free name once, then keeps it."""
        if not saved_name.exists():
            saved_name.parent.mkdir(parents=True, exist_ok=True)
            saved_name.write_text(f"hey-wingman-{secrets.token_hex(3)}", encoding="utf-8")
        self.name = saved_name.read_text(encoding="utf-8").strip()
        self.address = f"https://{self.name}.vercel.app"
        self.closing = threading.Event()

    def keep_online(self, port: int) -> None:
        stay_awake()
        atexit.register(self.closing.set)
        while not self.closing.is_set():
            tunnel = None
            try:
                tunnel, address = open_tunnel(port)
                self.publish(address)
                print(f"Online at {self.address} for as long as this keeps running.", flush=True)
                self.watch(address)
                if not self.closing.is_set():
                    print("The tunnel stopped working. Opening a new one...", flush=True)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                print(f"Couldn't go online: {error}\nTrying again in a minute.", flush=True)
                self.closing.wait(60)
            finally:
                if tunnel:
                    tunnel.kill()

    def watch(self, tunnel: str) -> None:
        """Return once the tunnel has been unreachable for three minutes."""
        failures = 0
        while failures < 3 and not self.closing.wait(60):
            failures = 0 if reachable(tunnel) else failures + 1

    def publish(self, tunnel: str) -> None:
        """Put the page on Vercel, pointing at the tunnel."""
        with tempfile.TemporaryDirectory() as folder:
            shutil.copytree(STATIC, folder, dirs_exist_ok=True)
            server = {"url": tunnel.replace("https://", "wss://")}
            Path(folder, "server.json").write_text(json.dumps(server), encoding="utf-8")
            Path(folder, "vercel.json").write_text(json.dumps(VERCEL_CONFIG), encoding="utf-8")
            vercel("deploy", folder, "--prod", "--yes", "--project", self.name,
                   "--create-if-missing")  # fmt: skip
        with urllib.request.urlopen(f"{self.address}/server.json", timeout=30) as response:
            if json.load(response) != server:
                raise RuntimeError(f"{self.address} isn't showing the new page.")


def reachable(address: str) -> bool:
    try:
        with urllib.request.urlopen(address, timeout=20):
            return True
    except OSError:
        return False


def check_signed_in() -> None:
    if sys.platform not in BUILDS:
        sys.exit("Going online works on Windows and Linux only.")
    if not shutil.which("npx"):
        sys.exit("Going online needs Node.js. Install it from https://nodejs.org")
    try:
        vercel("whoami")
    except RuntimeError as error:
        if "login" in str(error):
            sys.exit("Sign in to Vercel first, with: npx vercel login")
        sys.exit("Couldn't reach Vercel. Check your internet connection.")
    except subprocess.TimeoutExpired:
        sys.exit("Vercel didn't answer. Check your internet connection.")


def vercel(*arguments: str) -> str:
    command = [shutil.which("npx"), "--yes", VERCEL, *arguments]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"Vercel said: {(result.stderr or result.stdout).strip()[-500:]}")
    return result.stdout


def cloudflared() -> Path:
    name, checksum = BUILDS[sys.platform]
    path = TOOLS / name
    if not path.exists():
        print("Downloading the Cloudflare tunnel (56 MB, first time only)...", flush=True)
        with urllib.request.urlopen(CLOUDFLARED + name, timeout=60) as response:
            program = response.read()
        if hashlib.sha256(program).hexdigest() != checksum:
            raise RuntimeError("The tunnel download was damaged.")
        TOOLS.mkdir(exist_ok=True)
        path.write_bytes(program)
        path.chmod(0o755)
    return path


def open_tunnel(port: int) -> tuple[subprocess.Popen, str]:
    """Start a tunnel to this port. Returns it with its public address."""
    command = [cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
    tunnel = subprocess.Popen(
        command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
        encoding="utf-8", errors="replace",
    )  # fmt: skip
    atexit.register(tunnel.kill)
    address: list[str] = []
    connected = threading.Event()

    def follow_log() -> None:  # to the end, or the tunnel would stall on a full pipe
        for line in tunnel.stderr:
            address.extend(re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", line))
            if "Registered tunnel connection" in line:
                connected.set()

    threading.Thread(target=follow_log, daemon=True).start()
    if connected.wait(timeout=30) and address:
        return tunnel, address[0]
    tunnel.kill()
    raise RuntimeError("Cloudflare didn't open a tunnel.")


def stay_awake() -> None:
    """Keep Windows from going to sleep while people may be visiting."""
    if sys.platform == "win32":
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)
