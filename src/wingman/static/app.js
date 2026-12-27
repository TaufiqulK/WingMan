const $ = (id) => document.getElementById(id);
const STATES = { listening: "Listening", hearing: "Hearing you", thinking: "Thinking", talking: "Talking" };

let session = null;

$("talk").addEventListener("click", () => (session ? session.end() : start()));

async function start() {
  $("talk").disabled = true;
  try {
    session = await Session.open();
    $("talk").textContent = "End conversation";
  } catch (error) {
    show(
      error.name === "NotAllowedError"
        ? "The microphone is blocked. Allow it from the icon in the address bar, then try again."
        : error.name === "NotFoundError"
          ? "No microphone found. Plug one in, then try again."
          : error.message,
    );
  }
  $("talk").disabled = false;
}

function show(status) {
  $("status").textContent = status;
}

class Session {
  static async open() {
    const session = new Session();
    try {
      // Echo cancellation keeps WingMan from hearing itself, so you can
      // interrupt it without wearing headphones.
      session.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      session.player = new Player((talking) => session.onTalking(talking));
      await session.connect();
      await session.sendMicrophone();
      return session;
    } catch (error) {
      session.end();
      throw error;
    }
  }

  connect() {
    this.socket = new WebSocket(`${location.protocol.replace("http", "ws")}//${location.host}/talk`);
    this.socket.binaryType = "arraybuffer";
    this.socket.onmessage = ({ data }) =>
      typeof data === "string" ? this.onMessage(JSON.parse(data)) : this.player.play(data, this.caption);
    return new Promise((resolve, reject) => {
      this.socket.onopen = resolve;
      this.socket.onclose = () => {
        reject(new Error("WingMan isn't running. Start it again with: uv run wingman"));
        this.end("WingMan stopped. Start it again with: uv run wingman");
      };
    });
  }

  async sendMicrophone() {
    this.context = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
    await this.context.audioWorklet.addModule("mic.js");
    const mic = new AudioWorkletNode(this.context, "mic", { numberOfOutputs: 0 });
    mic.port.onmessage = ({ data }) => {
      if (this.socket.readyState === WebSocket.OPEN) this.socket.send(data);
    };
    this.context.createMediaStreamSource(this.stream).connect(mic);
  }

  onMessage(message) {
    switch (message.type) {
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
      case "wingman": // the audio for this text is the next thing to arrive
        this.caption = () => {
          if (message.first) $("wingman").textContent = "";
          $("wingman").textContent += ` ${message.text}`;
          $("said").scrollTop = $("said").scrollHeight;
        };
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
        break;
    }
  }

  onTalking(talking) {
    if (talking) {
      const { total } = this.timings ?? {};
      show(total ? `Talking, answered in ${(total / 1000).toFixed(2)} seconds` : STATES.talking);
    } else if (this.leaving) {
      this.end();
    } else if (this.state !== "hearing" && this.state !== "error") {
      show(STATES.listening);
    }
  }

  end(status = "Conversation ended.") {
    if (session === this) {
      session = null;
      $("talk").textContent = "Start talking";
      show(status);
    }
    if (this.socket) {
      this.socket.onclose = null;
      this.socket.close();
    }
    this.stream?.getTracks().forEach((track) => track.stop());
    this.context?.close();
    this.player?.close();
  }
}

// Plays WingMan's voice, and moves the mouth to match what is audible right now.
class Player {
  sources = new Set();
  captions = new Set();
  nextStart = 0;
  loudness = new Float32Array(512);

  constructor(onTalking) {
    this.onTalking = onTalking;
    this.context = new AudioContext({ sampleRate: 24000, latencyHint: "interactive" });
    this.output = this.context.createAnalyser();
    this.output.fftSize = this.loudness.length;
    this.output.connect(this.context.destination);
    this.context.resume();
    this.animate();
  }

  // Calls `onStart` at the moment this piece of audio is heard.
  play(data, onStart) {
    const samples = Float32Array.from(new Int16Array(data), (sample) => sample / 32768);
    const buffer = this.context.createBuffer(1, samples.length, this.context.sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.output);
    source.onended = () => {
      this.sources.delete(source);
      if (!this.sources.size) this.onTalking(false);
    };
    if (!this.sources.size) this.onTalking(true);
    this.sources.add(source);
    this.nextStart = Math.max(this.nextStart, this.context.currentTime);
    source.start(this.nextStart);
    this.captions.add(setTimeout(onStart, (this.nextStart - this.context.currentTime) * 1000));
    this.nextStart += buffer.duration;
  }

  stop() {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    this.captions.forEach(clearTimeout);
    this.captions.clear();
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
    this.context.close();
    $("figure").setAttribute("class", "closed");
  }
}
