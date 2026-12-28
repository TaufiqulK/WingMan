# WingMan

A voice companion you talk to like a person. Say something and it answers out loud in about a second, in character, with a stick figure whose mouth moves as it speaks.

### [Talk to WingMan](https://hey-wingman-b371bb.vercel.app)

[![WingMan, a stick figure, replying to someone who just got a puppy](docs/wingman.png)](https://hey-wingman-b371bb.vercel.app)

Open the link, type a name, press **Start talking** and allow the microphone. There's nothing to install and no password.

- **It isn't always awake.** WingMan runs on my own computer, so if the page says it's asleep, try again later.
- **You get 8 minutes a day**, up to 5 minutes per conversation. The countdown is in the corner.
- **It remembers you** next time, in the same browser. **Forget me** on the page deletes your name and everything it remembers.
- **What happens to your words:** your voice is turned into text on my computer and the recording isn't kept. The text goes to Claude, which writes the replies. WingMan's notes about you are saved on my computer, where no other visitor can see them.

## What it does

- **Talk normally.** There is no button to hold. WingMan can tell a finished sentence from a pause to think, and waits for you.
- **Interrupt it.** Start talking and it stops. It knows which part of its reply you heard.
- **It reads the room.** A quick remark gets a quick reply, and a big question gets a proper answer.
- **Its words appear as it says them**, one at a time.
- **It knows when you're leaving**, however you say it, says goodbye and hangs up.

## How it works

```mermaid
flowchart LR
    mic[Microphone] --> vad[Silero VAD<br>is this speech?]
    vad -- short pause --> turn[Smart Turn<br>are they done?]
    vad -- short pause --> stt[Parakeet<br>speech to text]
    stt --> claude[Claude Haiku 5.5]
    claude -- sentence by sentence --> tts[Kokoro<br>text to speech]
    tts --> gate{Done?}
    turn --> gate
    gate -- yes --> out[Speaker and avatar]
    gate -- no --> bin[Thrown away]
```

Most voice assistants wait for silence, then transcribe, then think, then speak. WingMan starts drafting its reply 64 ms after you go quiet, while it is still working out whether you have finished. If you have, the reply is already on its way. If you carry on, the draft is dropped and you never hear it.

Typical timing on a laptop RTX 4070, from the end of your sentence to the start of the reply:

| Step | Time |
| --- | --- |
| Notice the quiet | 64 ms |
| Transcribe | 30 to 90 ms |
| First words from Claude | 550 to 850 ms |
| Speak the first phrase | 120 to 200 ms |
| **Total** | **about 0.9 to 1.3 s** |

If your sentence sounds unfinished, WingMan deliberately waits up to two seconds for the rest.

## Run your own

You need Windows (Linux should work but hasn't been tested), an NVIDIA graphics card with about 5 GB of free memory, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a [Claude API key](https://platform.claude.com).

```sh
git clone https://github.com/TaufiqulK/WingMan.git
cd WingMan
cp .env.example .env    # then put your key in .env
uv run wingman
```

The page opens by itself, with no name to enter and no time limit. Press Ctrl+C in the terminal to stop WingMan.

The first run downloads about 3 GB of speech models. After that it starts in 10 to 20 seconds. It also works without an NVIDIA card, but replies are slower. Speech recognition and the voice run on your computer and cost nothing, so you only pay for the Claude API.

### Put yours online

```sh
npx vercel login          # once, needs Node.js and a free Vercel account
uv run wingman --online
```

WingMan picks a free `vercel.app` address, keeps it from then on, and prints it once the page is live. Vercel only serves the page. Your computer does the talking, through a free Cloudflare tunnel, so visitors can reach WingMan only while this command is running.

On Windows, `uv run wingman --add-icon` puts an icon on your desktop that does this without a terminal. It opens a small window that shows when WingMan is awake, with the link to share and a button to put it back to sleep.

When a visitor's 8 minutes are up, WingMan stops listening, makes excuses and hangs up. A new name or a cleared browser doesn't bring more time. No website can recognize a device with certainty, though: someone determined can get around it by changing both their browser and their network, and two identical phones on the same Wi-Fi share their minutes. So there is also a limit of an hour a day per network, and 4 hours a day for all visitors together. To be sure of what you spend, set a monthly limit in the [Claude Console](https://platform.claude.com/spending/spend-limits) as well.

## Settings

Put any of these in `.env`:

| Setting | Default | What it does |
| --- | --- | --- |
| `WINGMAN_GUEST_MINUTES` | `8` | Minutes a day for each visitor's device |
| `WINGMAN_TOTAL_MINUTES` | `240` | Minutes a day for all visitors together |
| `WINGMAN_VOICE` | `am_michael:7+am_fenrir:3` | Any [Kokoro voice](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md), or a blend. `am_michael` alone is calmer, more `am_fenrir` is livelier |
| `WINGMAN_SPEED` | `1.05` | Speaking speed, from 0.5 to 2 |
| `WINGMAN_STT` | `v2` | `v2` is the most accurate for English, `v3` understands 25 European languages |
| `WINGMAN_MODEL` | `claude-haiku-5-5` | The Claude model. It has to be one that can answer without thinking first, which the newest Sonnet and Opus can't |
| `WINGMAN_PORT` | `8765` | The port the page is served on |
| `WINGMAN_OPEN_BROWSER` | `1` | `0` stops the page opening by itself |

WingMan's personality is the text at the top of [`brain.py`](src/wingman/brain.py). What it says when a visitor's time is up is in [`sleepy.py`](src/wingman/sleepy.py). Its memory of you is a plain text file, `data/memory.md`. Edit it to correct something, or delete it to make WingMan forget. Visitors' names, memories and minutes are in `data/guests.db`.

## The code

```text
src/wingman/
  __main__.py       starts everything
  server.py         serves the page and the live audio connection
  conversation.py   one conversation: drafts, interruptions, timing
  turn.py           when you are talking, and when you have finished
  speech.py         speech to text and text to speech
  brain.py          personality, history, streaming replies from Claude
  memory.py         what WingMan remembers between conversations
  guests.py         visitors' accounts and time limits
  sleepy.py         what it says when time is up
  website.py        puts the page on Vercel and opens the tunnel
  window.py         the desktop window that wakes WingMan up
  models.py         downloads and loads the speech models
  static/           the page, the microphone and the stick figure
```

Run the tests with `uv run pytest`.

## Roadmap

- [x] Real-time voice conversation
- [x] Memory between conversations
- [x] Avatar with a mouth that follows the voice
- [x] Online version, with accounts, separate memories and time limits
- [ ] Vision: expressions, outfits and surroundings through the camera
- [ ] Tone of voice: laughs, sighs and whispers
- [ ] A more expressive avatar

## Built with

[Parakeet TDT 0.6B](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) (CC BY 4.0), [Kokoro 82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0), [Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3) (BSD 2-Clause), [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) and [Claude](https://platform.claude.com).
