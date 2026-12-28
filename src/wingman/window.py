"""A small window that wakes WingMan up, online, and puts it back to sleep.

`uv run wingman --add-icon` puts an icon for it on the desktop. WingMan itself
runs as a separate, hidden program, which stops when this window does.
"""

import ctypes
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ICON = Path(__file__).with_name("wingman.ico")
SKY, INK, CLOUD = "#7cc4f5", "#10243f", "#ffffff"
FONT = "Bahnschrift"
ONLINE = "Online at "  # how website.py starts the line with the address


class Window:
    def __init__(self, command: list[str]) -> None:
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.address = ""
        self.last_line = ""
        self.sleeping = False
        self.build()
        self.program = subprocess.Popen(
            command,
            cwd=ROOT,
            env=os.environ | {"WINGMAN_OPEN_BROWSER": "0", "PYTHONUTF8": "1"},
            stdin=subprocess.PIPE,  # closing this tells WingMan to stop
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self.read, daemon=True).start()
        self.root.after(100, self.update)

    def build(self) -> None:
        self.root = tk.Tk()
        self.root.configure(bg=SKY, padx=36, pady=28)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.sleep)
        if sys.platform == "win32":
            self.root.iconbitmap(ICON)
        scale = self.root.winfo_fpixels("1i") / 96
        self.face = tk.Canvas(
            self.root, width=130 * scale, height=130 * scale, bg=SKY, highlightthickness=0
        )
        self.face.pack()
        self.scale = scale
        self.title = tk.Label(self.root, bg=SKY, fg=INK, font=(FONT, 20, "bold"))
        self.title.pack(pady=(14, 4))
        self.detail = tk.Label(
            self.root, bg=SKY, fg=INK, font=(FONT, 11), wraplength=340 * scale, width=42
        )
        self.detail.pack()
        self.links = tk.Frame(self.root, bg=SKY)
        self.links.pack(pady=(8, 0))
        self.copy = self.link("Copy link", self.copy_address)
        self.link("Talk on this PC", self.talk_here)
        self.links.pack_forget()
        self.button = tk.Button(
            self.root,
            text="Sleep",
            command=self.sleep,
            bg=INK,
            fg=CLOUD,
            activebackground=INK,
            activeforeground=CLOUD,
            disabledforeground=CLOUD,
            relief="flat",
            cursor="hand2",
            font=(FONT, 13, "bold"),
            padx=26,
            pady=6,
        )
        self.button.pack(pady=(18, 0))
        self.show("WingMan is waking up", "This takes about half a minute.", awake=False)

    def link(self, text: str, action) -> tk.Button:
        button = tk.Button(
            self.links,
            text=text,
            command=action,
            bg=SKY,
            fg=INK,
            activebackground=SKY,
            activeforeground=INK,
            relief="flat",
            borderwidth=0,
            cursor="hand2",
            font=(FONT, 11, "underline"),
        )
        button.pack(side="left", padx=10)
        return button

    def show(self, title: str, detail: str, awake: bool) -> None:
        self.root.title(title)
        self.title.configure(text=title)
        self.detail.configure(text=detail)
        self.draw_face(awake)

    def draw_face(self, awake: bool) -> None:
        def at(*numbers: float) -> list[float]:
            return [number * self.scale for number in numbers]

        self.face.delete("all")
        line = {"width": 10 * self.scale, "outline": INK}
        thin = {"width": 6 * self.scale, "style": "arc", "outline": INK}
        self.face.create_oval(*at(8, 8, 122, 122), fill=CLOUD, **line)
        if awake:
            self.face.create_oval(*at(39, 48, 51, 60), fill=INK, outline="")
            self.face.create_oval(*at(79, 48, 91, 60), fill=INK, outline="")
            self.face.create_arc(*at(43, 58, 87, 92), start=205, extent=130, **thin)
        else:
            self.face.create_arc(*at(35, 44, 55, 60), start=200, extent=140, **thin)
            self.face.create_arc(*at(75, 44, 95, 60), start=200, extent=140, **thin)
            self.face.create_oval(*at(59, 78, 71, 90), fill=INK, outline="")

    def read(self) -> None:
        for line in self.program.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)  # it has stopped

    def update(self) -> None:
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                self.stopped()
            elif line:
                self.last_line = line
                self.follow(line)
        self.root.after(100, self.update)

    def follow(self, line: str) -> None:
        """Turn what WingMan prints into something to show."""
        if self.sleeping:
            return
        if line.startswith(ONLINE):
            self.address = line.removeprefix(ONLINE).split()[0]
            self.show("WingMan is awake", self.address.removeprefix("https://"), awake=True)
            self.copy.configure(text="Copy link")
            self.links.pack(pady=(8, 0), before=self.button)
        elif line.startswith("Ready in"):
            self.show("WingMan is waking up", "Almost there. Going online...", awake=False)
        elif line.startswith("Couldn't go online"):
            self.show("WingMan can't get online", f"{line} Trying again in a minute.", awake=False)
        elif line.startswith("The tunnel stopped"):
            self.show("WingMan is reconnecting", "The connection dropped.", awake=False)

    def stopped(self) -> None:
        if self.sleeping:
            self.root.destroy()
            return
        self.show("WingMan couldn't wake up", self.last_line, awake=False)
        self.links.pack_forget()
        self.button.configure(text="Close", command=self.root.destroy)
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)

    def sleep(self) -> None:
        if self.sleeping:
            return
        self.sleeping = True
        self.show("WingMan is going to sleep", "Saving memories...", awake=False)
        self.links.pack_forget()
        self.button.configure(state="disabled")
        self.program.stdin.close()
        self.root.after(20_000, self.give_up)

    def give_up(self) -> None:
        """It didn't stop when asked, so stop it and everything it started."""
        if sys.platform == "win32":
            command = ["taskkill", "/T", "/F", "/PID", str(self.program.pid)]
            subprocess.run(command, check=False, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.program.kill()

    def copy_address(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.address)
        self.copy.configure(text="Copied")

    def talk_here(self) -> None:
        webbrowser.open(f"http://localhost:{os.getenv('WINGMAN_PORT', '8765')}")


def add_icon() -> None:
    """Put an icon that opens this window on the Windows desktop."""
    if sys.platform != "win32":
        sys.exit("The desktop icon works on Windows only.")
    script = """
    $shell = New-Object -ComObject WScript.Shell
    $path = Join-Path ([Environment]::GetFolderPath('Desktop')) 'WingMan.lnk'
    $icon = $shell.CreateShortcut($path)
    $icon.TargetPath = $env:WINGMAN_PYTHON
    $icon.Arguments = '-m wingman.window'
    $icon.WorkingDirectory = $env:WINGMAN_ROOT
    $icon.IconLocation = $env:WINGMAN_ICON
    $icon.Description = 'Wake WingMan up'
    $icon.Save()
    """
    places = {
        "WINGMAN_PYTHON": str(Path(sys.executable).with_name("pythonw.exe")),
        "WINGMAN_ROOT": str(ROOT),
        "WINGMAN_ICON": str(ICON),
    }
    command = ["powershell", "-NoProfile", "-Command", script]
    subprocess.run(command, env=os.environ | places, check=True)
    print("Added a WingMan icon to your desktop.")


def main() -> None:
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled screens
        # Without a name of its own, Windows would show Python's icon in the taskbar.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("wingman")
    python = Path(sys.executable)
    python = python.with_name(python.name.replace("pythonw", "python"))
    command = [str(python), "-u", "-m", "wingman", "--online", "--until-input-ends"]
    Window(command).root.mainloop()


if __name__ == "__main__":
    main()
