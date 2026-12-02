/**
 * Pure audio helpers shared by the page and the transcription worker
 * (no DOM APIs here, so it can run inside a Web Worker).
 */

export const SAMPLE_RATE = 16000;
/** 20 ms analysis frames. */
export const FRAME = 320;

/** RMS energy of each 20 ms frame. */
export function frameRms(pcm: Float32Array, frame = FRAME): Float32Array {
  const count = Math.ceil(pcm.length / frame);
  const out = new Float32Array(count);
  for (let f = 0; f < count; f++) {
    const start = f * frame;
    const end = Math.min(start + frame, pcm.length);
    let sum = 0;
    for (let i = start; i < end; i++) {
      const v = pcm[i]!;
      sum += v * v;
    }
    out[f] = Math.sqrt(sum / Math.max(1, end - start));
  }
  return out;
}

/** Value below which `ratio` of the frames fall (e.g. 0.95 → 95th percentile). */
export function percentile(values: Float32Array, ratio: number): number {
  if (values.length === 0) return 0;
  const step = Math.max(1, Math.floor(values.length / 20000));
  const sample: number[] = [];
  for (let i = 0; i < values.length; i += step) sample.push(values[i]!);
  sample.sort((a, b) => a - b);
  return sample[Math.min(sample.length - 1, Math.floor(ratio * sample.length))] ?? 0;
}

/**
 * Splits `totalFrames` into pieces of at most `maxFrames`, cutting at the quietest
 * moment (a pause in the speech) found between `minFrames` and `maxFrames`.
 * Returns the frame boundaries, starting with 0 and ending with `totalFrames`.
 */
export function planCuts(
  energies: Float32Array,
  maxFrames: number,
  minFrames: number,
  smoothFrames: number,
): number[] {
  const total = energies.length;
  const cuts = [0];
  if (total <= maxFrames) {
    cuts.push(total);
    return cuts;
  }

  // Prefix sums make the moving average O(1) per position.
  const prefix = new Float64Array(total + 1);
  for (let i = 0; i < total; i++) prefix[i + 1] = prefix[i]! + energies[i]!;
  const half = Math.max(1, Math.floor(smoothFrames / 2));
  const avg = (center: number) => {
    const a = Math.max(0, center - half);
    const b = Math.min(total, center + half);
    return (prefix[b]! - prefix[a]!) / Math.max(1, b - a);
  };

  let start = 0;
  while (total - start > maxFrames) {
    const lo = start + minFrames;
    const hi = start + maxFrames;
    let best = hi;
    let bestScore = Number.POSITIVE_INFINITY;
    for (let f = lo; f <= hi; f++) {
      // Slight preference for later cuts so pieces stay close to the maximum length.
      const score = avg(f) * (1 + (0.15 * (hi - f)) / Math.max(1, hi - lo)) + 1e-7 * (hi - f);
      if (score < bestScore) {
        bestScore = score;
        best = f;
      }
    }
    cuts.push(best);
    start = best;
  }
  cuts.push(total);
  return cuts;
}

/** Float PCM (-1..1) → 16-bit PCM WAV, mono. */
export function encodeWav(samples: Float32Array, sampleRate = SAMPLE_RATE): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  const out = new Int16Array(buffer, 44, samples.length);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]!));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return buffer;
}

/**
 * Reads a 16-bit PCM mono WAV at 16 kHz (the format produced by `encodeWav`).
 * Returns null for any other format so the caller can fall back to a full decoder.
 */
export function decodeWav16kMono(buffer: ArrayBuffer): Float32Array | null {
  if (buffer.byteLength < 44) return null;
  const view = new DataView(buffer);
  const tag = (o: number) => String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;

  let offset = 12;
  let ok = false;
  while (offset + 8 <= buffer.byteLength) {
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === "fmt ") {
      const format = view.getUint16(body, true);
      const channels = view.getUint16(body + 2, true);
      const rate = view.getUint32(body + 4, true);
      const bits = view.getUint16(body + 14, true);
      ok = format === 1 && channels === 1 && rate === SAMPLE_RATE && bits === 16;
      if (!ok) return null;
    } else if (id === "data") {
      if (!ok) return null;
      const length = Math.min(size, buffer.byteLength - body) >> 1;
      const pcm = new Float32Array(length);
      for (let i = 0; i < length; i++) pcm[i] = view.getInt16(body + i * 2, true) / 0x8000;
      return pcm;
    }
    offset = body + size + (size % 2);
  }
  return null;
}
