// Runs on the browser's audio thread: packs the microphone into 32 ms frames of
// 16 kHz audio.
const FRAME = 512;
const STEP = sampleRate / 16000; // microphone samples per sample we send

class Mic extends AudioWorkletProcessor {
  frame = new Int16Array(FRAME);
  filled = 0;
  sum = 0;
  count = 0;
  due = STEP;

  process([input]) {
    for (const sample of input[0] ?? []) {
      // Browsers that can't record at 16 kHz send more samples: average them down.
      this.sum += sample;
      this.count += 1;
      if (this.count < this.due) continue;
      this.add(this.sum / this.count);
      this.due += STEP - this.count; // carries the remainder when STEP isn't whole
      this.sum = 0;
      this.count = 0;
    }
    return true;
  }

  add(sample) {
    this.frame[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767;
    if (this.filled === FRAME) {
      this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
      this.frame = new Int16Array(FRAME);
      this.filled = 0;
    }
  }
}

registerProcessor("mic", Mic);
