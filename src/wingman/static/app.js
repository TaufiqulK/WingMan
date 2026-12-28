const $ = (id) => document.getElementById(id);
const STATES = { listening: "Listening", hearing: "Hearing you", thinking: "Thinking", talking: "Talking" };

// The owner's own page needs no name and has no limits.
const ONLINE = !["localhost", "127.0.0.1"].includes(location.hostname);
const ASLEEP = ONLINE
  ? "WingMan is asleep right now. Try again later."
  : "WingMan isn't running. Start it again with: uv run wingman";

let session = null;

$("talk").addEventListener("click", () => (session ? session.end() : start()));
$("forget").addEventListener("click", forget);
$("intro").addEventListener("submit", (event) => {
  event.preventDefault();
  start();
});
introduce();

// Ask for a name on the first visit, and say hello on the next ones.
function introduce() {
  const name = ONLINE && localStorage.getItem("name");
  $("intro").hidden = !ONLINE || Boolean(name);
  $("forget").hidden = !name;
  $("wingman").textContent = name ? `Hey ${name}! Want to talk?` : "Say hi, and I'll talk back.";
}

async function start() {
  if (!$("intro").hidden && !$("name").value.trim()) {
    show("Tell me your name first.");
    $("name").focus();
    return;
  }
  $("talk").disabled = true;
  $("forget").hidden = true;
  try {
    await Session.open();
    if (session) $("talk").textContent = "End conversation";
  } catch (error) {
    show(
      error.name === "NotAllowedError"
        ? "The microphone is blocked. Allow it from the icon in the address bar, then try again."
        : error.name === "NotFoundError"
          ? "No microphone found. Plug one in, then try again."
          : error.message,
    );
    $("forget").hidden = !ONLINE || !localStorage.getItem("name");
  }
  $("talk").disabled = false;
}

async function forget() {
  if (!confirm("WingMan will delete your name and everything it remembers about you.")) return;
  try {
    const socket = await connect();
    socket.send(JSON.stringify({ forget: true, token: localStorage.getItem("token") }));
    await new Promise((resolve, reject) => {
      socket.onmessage = resolve;
      socket.onclose = () => reject(new Error(ASLEEP));
    });
    localStorage.clear();
    introduce();
    show("Forgotten.");
  } catch (error) {
    show(error.message);
  }
}

function show(status) {
  $("status").textContent = status;
}

async function connect() {
  let url = location.origin.replace("http", "ws");
  if (ONLINE) {
    // The computer WingMan runs on gets a new address each time it starts.
    const response = await fetch("server.json", { cache: "no-store" });
    if (!response.ok) throw new Error(ASLEEP);
    ({ url } = await response.json());
  }
  const socket = new WebSocket(`${url}/talk`);
  socket.binaryType = "arraybuffer";
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onclose = () => reject(new Error(ASLEEP));
  });
  return socket;
}

// Things that stay the same when someone clears their browser, so that one
// device gets one share of the day. The server keeps only a scrambled version.
function traits() {
  const gl = document.createElement("canvas").getContext("webgl");
  const info = gl?.getExtension("WEBGL_debug_renderer_info");
  const sides = [screen.width, screen.height].sort((a, b) => a - b);
  return {
    screen: sides.join("x"),
    zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
    cores: navigator.hardwareConcurrency,
    touch: navigator.maxTouchPoints,
    graphics: gl && String(gl.getParameter(info?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER)),
  };
}

class Session {
  static async open() {
    session = new Session();
    const opened = session;
    try {
      // Made first, because phones only allow sound that starts with a tap.
      opened.player = new Player((talking) => opened.onTalking(talking));
      // Echo cancellation keeps WingMan from hearing itself, so you can
      // interrupt it without wearing headphones.
      opened.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      opened.socket = await connect();
      opened.socket.onclose = () => opened.end(ASLEEP);
      opened.socket.onmessage = ({ data }) =>
        typeof data === "string" ? opened.onMessage(JSON.parse(data)) : opened.player.play(data, opened.words);
      opened.socket.send(
        JSON.stringify(
          ONLINE
            ? {
                token: localStorage.getItem("token"),
                name: localStorage.getItem("name") ?? $("name").value,
                traits: traits(),
              }
            : {},
        ),
      );
      await opened.sendMicrophone();
      if (opened.ended) opened.close(); // the server turned us away meanwhile
    } catch (error) {
      if (opened.ended) return;
      opened.end();
      throw error;
    }
  }

  async sendMicrophone() {
    let source;
    try {
      this.context = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
      source = this.context.createMediaStreamSource(this.stream);
    } catch {
      // Firefox only records at the microphone's own rate. mic.js converts it.
      this.context?.close();
      this.context = new AudioContext({ latencyHint: "interactive" });
      source = this.context.createMediaStreamSource(this.stream);
    }
    await this.context.audioWorklet.addModule("mic.js");
    const mic = new AudioWorkletNode(this.context, "mic", { numberOfOutputs: 0 });
    mic.port.onmessage = ({ data }) => {
      if (this.socket.readyState === WebSocket.OPEN) this.socket.send(data);
    };
    source.connect(mic);
  }

  onMessage(message) {
    switch (message.type) {
      case "welcome":
        if (!ONLINE) break;
        localStorage.setItem("token", message.token);
        localStorage.setItem("name", message.name);
        $("intro").hidden = true;
        $("wingman").textContent = "";
        this.startTimer(message.seconds, message.today);
        break;
      case "busy":
        this.end("WingMan is talking to a few other people. Try again in a couple of minutes.");
        break;
      case "state":
        this.state = message.state;
        this.leaving = false; // they had one more thing to say
        show(STATES[message.state]);
        break;
      case "timings":
        this.timings = message;
        break;
      case "you":
        $("you").textContent = message.text;
        break;
      case "wingman": // the audio for these words is the next thing to arrive
        this.words = message.words.map(([word, second], index) => [
          second,
          () => {
            if (message.first && index === 0) $("wingman").textContent = "";
            $("wingman").textContent += ` ${word}`;
            $("said").scrollTop = $("said").scrollHeight;
          },
        ]);
        break;
      case "stop":
        this.player.stop();
        break;
      case "error":
        this.state = "error";
        show(message.message);
        break;
      case "bye":
        this.leaving = true;
        if (!this.player.playing) this.end();
        break;
    }
  }

  onTalking(talking) {
    if (talking) {
      const { total } = this.timings ?? {};
      this.timings = null; // the next thing said may not be an answer
      show(total ? `Talking, answered in ${(total / 1000).toFixed(2)} seconds` : STATES.talking);
    } else if (this.leaving) {
      this.end();
    } else if (this.state !== "hearing" && this.state !== "error") {
      show(STATES.listening);
    }
  }

  startTimer(seconds, today) {
    const started = performance.now();
    const tick = () => {
      const gone = (performance.now() - started) / 1000;
      this.today = Math.max(0, today - gone);
      $("timer").textContent = `${clock(Math.max(0, seconds - gone))} left`;
    };
    tick();
    $("timer").hidden = false;
    this.timer = setInterval(tick, 250);
  }

  end(status = "Conversation ended.") {
    this.ended = true;
    clearInterval(this.timer);
    $("timer").hidden = true;
    if (session === this) {
      session = null;
      $("talk").textContent = "Start talking";
      $("forget").hidden = !ONLINE || !localStorage.getItem("name");
      if (this.today !== undefined && status === "Conversation ended.") {
        status =
          this.today >= 1
            ? `You have ${clock(this.today)} left to talk today.`
            : "That's all for today. Come back tomorrow.";
      }
      show(status);
    }
    this.close();
  }

  close() {
    if (this.socket) {
      this.socket.onclose = null;
      this.socket.close();
    }
    this.stream?.getTracks().forEach((track) => track.stop());
    if (this.context?.state !== "closed") this.context?.close();
    this.player?.close();
  }
}

function clock(seconds) {
  const whole = Math.ceil(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

// Plays WingMan's voice, and moves the mouth to match what is audible right now.
class Player {
  static RATE = 24000;
  sources = new Set();
  words = new Set();
  nextStart = 0;
  loudness = new Float32Array(512);

  constructor(onTalking) {
    this.onTalking = onTalking;
    this.context = new AudioContext({ sampleRate: Player.RATE, latencyHint: "interactive" });
    this.output = this.context.createAnalyser();
    this.output.fftSize = this.loudness.length;
    this.output.connect(this.context.destination);
    this.context.resume();
    this.animate();
  }

  get playing() {
    return this.sources.size > 0;
  }

  // `words` pairs each word with the second at which it is spoken.
  play(data, words) {
    const samples = Float32Array.from(new Int16Array(data), (sample) => sample / 32768);
    const buffer = this.context.createBuffer(1, samples.length, Player.RATE);
    buffer.copyToChannel(samples, 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.output);
    source.onended = () => {
      this.sources.delete(source);
      if (!this.playing) this.onTalking(false);
    };
    if (!this.playing) this.onTalking(true);
    this.sources.add(source);
    this.nextStart = Math.max(this.nextStart, this.context.currentTime);
    source.start(this.nextStart);
    const wait = this.nextStart - this.context.currentTime + (this.context.outputLatency || 0);
    for (const [second, reveal] of words) this.words.add(setTimeout(reveal, (wait + second) * 1000));
    this.nextStart += buffer.duration;
  }

  stop() {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    this.words.forEach(clearTimeout);
    this.words.clear();
    this.nextStart = 0;
  }

  animate = () => {
    this.output.getFloatTimeDomainData(this.loudness);
    const level = Math.sqrt(this.loudness.reduce((sum, x) => sum + x * x, 0) / this.loudness.length);
    $("figure").setAttribute("class", level > 0.035 ? "open" : "closed");
    this.frame = requestAnimationFrame(this.animate);
  };

  close() {
    this.stop();
    cancelAnimationFrame(this.frame);
    if (this.context.state !== "closed") this.context.close();
    $("figure").setAttribute("class", "closed");
  }
}
