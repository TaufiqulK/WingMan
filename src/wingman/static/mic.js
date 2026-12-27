// Runs on the browser's audio thread: packs the microphone into 32 ms frames.
const FRAME = 512;

class Mic extends AudioWorkletProcessor {
  frame = new Int16Array(FRAME);
  filled = 0;

  process([input]) {
    for (const sample of input[0] ?? []) {
      this.frame[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767;
      if (this.filled === FRAME) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(FRAME);
        this.filled = 0;
      }
    }
    return true;
  }
}

registerProcessor("mic", Mic);
