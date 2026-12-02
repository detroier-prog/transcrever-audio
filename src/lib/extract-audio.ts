import type { FFmpeg } from "@ffmpeg/ffmpeg";
import {
  FRAME,
  SAMPLE_RATE,
  decodeWav16kMono,
  encodeWav,
  frameRms,
  planCuts,
} from "./audio-math";

export { SAMPLE_RATE };

/** Size of the WAV parts: 16 kHz, mono, 16-bit. */
export const BYTES_PER_SECOND = SAMPLE_RATE * 2;

export type AudioPart = {
  name: string;
  blob: Blob;
  startSeconds: number;
  endSeconds: number;
};

export type ExtractProgress = (info: { stage: "loading" | "decoding" | "splitting"; ratio?: number }) => void;

const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv|avi|wmv|flv|3gp|3g2|mpeg|mpg|ogv|ts|mts|m2ts|vob)$/i;
const AUDIO_EXT = /\.(mp3|wav|m4a|webm|ogg|oga|opus|aac|flac|wma|aif|aiff|amr)$/i;

export function isVideoFile(f: File) {
  return f.type.startsWith("video/") || VIDEO_EXT.test(f.name);
}

export function isAudioFile(f: File) {
  return f.type.startsWith("audio/") || AUDIO_EXT.test(f.name);
}

/** Duration reported by the browser's media player (0 when the format is not playable). */
export function readMediaDuration(f: Blob, kind: "video" | "audio" = "video"): Promise<number> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(f);
    const el = document.createElement(kind);
    el.preload = "metadata";
    let settled = false;
    const done = (d: number) => {
      if (settled) return;
      settled = true;
      URL.revokeObjectURL(url);
      el.removeAttribute("src");
      resolve(Number.isFinite(d) && d > 0 ? d : 0);
    };
    el.onloadedmetadata = () => {
      if (Number.isFinite(el.duration)) {
        done(el.duration);
        return;
      }
      // Some recordings (MediaRecorder WebM) report Infinity until the end is reached.
      el.ontimeupdate = () => {
        el.ontimeupdate = null;
        done(el.duration);
      };
      try {
        el.currentTime = 1e9;
      } catch {
        done(0);
      }
    };
    el.onerror = () => done(0);
    setTimeout(() => done(0), 15000);
    el.src = url;
  });
}

/* ------------------------------------------------------------------ */
/* Decoding                                                            */
/* ------------------------------------------------------------------ */

function mixToMono(buffer: AudioBuffer): Float32Array {
  if (buffer.numberOfChannels === 1) return buffer.getChannelData(0);
  const out = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i]! += data[i]!;
  }
  const scale = 1 / buffer.numberOfChannels;
  for (let i = 0; i < out.length; i++) out[i]! *= scale;
  return out;
}

/** Fast path: the browser's own decoder (works for most MP3, WAV, M4A, MP4, WEBM, OGG files). */
async function decodeNative(file: Blob): Promise<Float32Array> {
  const data = await file.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const audio = await ctx.decodeAudioData(data);
  return mixToMono(audio);
}

let ffmpegPromise: Promise<FFmpeg> | null = null;

function getFFmpeg(onLoading?: () => void): Promise<FFmpeg> {
  if (!ffmpegPromise) {
    onLoading?.();
    ffmpegPromise = (async () => {
      const [{ FFmpeg }, { toBlobURL }, { default: coreUrl }, { default: wasmUrl }] = await Promise.all([
        import("@ffmpeg/ffmpeg"),
        import("@ffmpeg/util"),
        import("@ffmpeg/core?url"),
        import("@ffmpeg/core/wasm?url"),
      ]);
      const ffmpeg = new FFmpeg();
      await ffmpeg.load({
        coreURL: await toBlobURL(new URL(coreUrl, window.location.href).href, "text/javascript"),
        wasmURL: await toBlobURL(new URL(wasmUrl, window.location.href).href, "application/wasm"),
      });
      return ffmpeg;
    })().catch((e) => {
      ffmpegPromise = null;
      throw e;
    });
  }
  return ffmpegPromise;
}

/**
 * Robust path: FFmpeg compiled to WebAssembly. Reads the file in place (no full copy in
 * memory), so it handles big videos and formats the browser cannot play (AVI, WMV, MKV…).
 */
async function decodeWithFFmpeg(
  file: File,
  duration: number,
  onProgress?: ExtractProgress,
): Promise<Float32Array> {
  const ffmpeg = await getFFmpeg(() => onProgress?.({ stage: "loading" }));
  const { FFFSType } = await import("@ffmpeg/ffmpeg");
  const dir = `/in${Date.now()}`;
  const output = "/audio.pcm";
  const logs: string[] = [];

  const onLog = ({ message }: { message: string }) => {
    logs.push(message);
    if (logs.length > 40) logs.shift();
    const m = message.match(/time=\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)/);
    if (m && duration > 0) {
      const t = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
      onProgress?.({ stage: "decoding", ratio: Math.min(1, t / duration) });
    }
  };

  ffmpeg.on("log", onLog);
  await ffmpeg.createDir(dir);
  await ffmpeg.mount(FFFSType.WORKERFS, { files: [file] }, dir);
  try {
    onProgress?.({ stage: "decoding", ratio: 0 });
    const code = await ffmpeg.exec([
      "-hide_banner",
      "-nostdin",
      "-i",
      `${dir}/${file.name}`,
      "-map",
      "0:a:0",
      "-vn",
      "-sn",
      "-dn",
      "-ac",
      "1",
      "-ar",
      String(SAMPLE_RATE),
      "-f",
      "s16le",
      "-acodec",
      "pcm_s16le",
      output,
    ]);
    if (code !== 0) {
      const text = logs.join("\n");
      if (/matches no streams|does not contain any stream|Stream map '0:a:0'/i.test(text)) {
        throw new Error("Este arquivo não tem faixa de áudio.");
      }
      throw new Error("Não foi possível ler o áudio deste arquivo. Tente convertê-lo para MP4 ou MP3.");
    }
    const data = (await ffmpeg.readFile(output)) as Uint8Array;
    await ffmpeg.deleteFile(output).catch(() => undefined);
    const samples = new Int16Array(data.buffer, data.byteOffset, data.byteLength >> 1);
    const pcm = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) pcm[i] = samples[i]! / 0x8000;
    return pcm;
  } finally {
    ffmpeg.off("log", onLog);
    await ffmpeg.unmount(dir).catch(() => undefined);
    await ffmpeg.deleteDir(dir).catch(() => undefined);
  }
}

/** Longest audio the browser's own decoder handles comfortably in memory. */
const NATIVE_MAX_SECONDS = 30 * 60;
const NATIVE_MAX_BYTES = 300 * 1024 * 1024;

/** Decodes any audio or video file to 16 kHz mono PCM. */
export async function decodeToPcm(
  input: Blob,
  options: { name?: string; duration?: number; onProgress?: ExtractProgress } = {},
): Promise<Float32Array> {
  const file =
    input instanceof File ? input : new File([input], options.name ?? "audio", { type: input.type });

  // Our own WAV parts are read directly.
  if (/\.wav$/i.test(file.name) || file.type === "audio/wav") {
    const pcm = decodeWav16kMono(await file.arrayBuffer());
    if (pcm) return pcm;
  }

  const duration =
    options.duration ?? (await readMediaDuration(file, isVideoFile(file) ? "video" : "audio"));
  const preferNative =
    (duration > 0 && duration <= NATIVE_MAX_SECONDS && file.size <= NATIVE_MAX_BYTES) ||
    // Unknown duration (e.g. a fresh microphone recording) but a small file.
    (duration === 0 && file.size <= 50 * 1024 * 1024);

  if (preferNative) {
    try {
      options.onProgress?.({ stage: "decoding" });
      return await decodeNative(file);
    } catch {
      /* fall back to FFmpeg */
    }
  }

  try {
    return await decodeWithFFmpeg(file, duration, options.onProgress);
  } catch (e) {
    if (!preferNative && file.size <= NATIVE_MAX_BYTES) {
      try {
        return await decodeNative(file);
      } catch {
        /* report the FFmpeg error below */
      }
    }
    if (e instanceof Error && /faixa de áudio|converte/.test(e.message)) throw e;
    throw new Error(
      "Não foi possível extrair o áudio deste arquivo. Verifique se ele não está corrompido ou converta para MP4/MP3.",
    );
  }
}

/** Reads one of our parts (or any audio blob) back as PCM. */
export async function blobToPcm(blob: Blob, name = "audio.wav"): Promise<Float32Array> {
  return decodeToPcm(blob, { name });
}

/* ------------------------------------------------------------------ */
/* Splitting                                                           */
/* ------------------------------------------------------------------ */

function baseName(name: string) {
  return (name.replace(/\.[^.]+$/, "") || "audio").replace(/[^\p{L}\p{N}_ .-]+/gu, "_").trim() || "audio";
}

/** Splits PCM into WAV parts of at most `partSeconds`, cutting in a pause of the speech. */
export function splitPcmIntoParts(pcm: Float32Array, name: string, partSeconds: number): AudioPart[] {
  const energies = frameRms(pcm);
  const framesPerSecond = SAMPLE_RATE / FRAME;
  const maxFrames = Math.max(1, Math.floor(partSeconds * framesPerSecond));
  const minFrames = Math.floor(maxFrames * 0.8);
  const cuts = planCuts(energies, maxFrames, minFrames, Math.round(0.5 * framesPerSecond));
  const base = baseName(name);
  const parts: AudioPart[] = [];
  for (let i = 0; i < cuts.length - 1; i++) {
    const a = cuts[i]! * FRAME;
    const b = Math.min(pcm.length, cuts[i + 1]! * FRAME);
    const blob = new Blob([encodeWav(pcm.subarray(a, b))], { type: "audio/wav" });
    parts.push({
      name: cuts.length > 2 ? `${base}-parte-${String(i + 1).padStart(2, "0")}.wav` : `${base}.wav`,
      blob,
      startSeconds: a / SAMPLE_RATE,
      endSeconds: b / SAMPLE_RATE,
    });
  }
  return parts;
}

/** Decodes a video/audio file and splits its audio track into WAV parts. */
export async function extractAudioParts(
  file: File,
  partSeconds: number,
  options: { duration?: number; onProgress?: ExtractProgress } = {},
): Promise<{ parts: AudioPart[]; durationSeconds: number }> {
  const pcm = await decodeToPcm(file, options);
  if (pcm.length < SAMPLE_RATE / 2) {
    throw new Error("Não foi encontrado áudio neste arquivo (ou ele é curto demais).");
  }
  options.onProgress?.({ stage: "splitting" });
  // Let the UI paint before the (synchronous) split.
  await new Promise((r) => setTimeout(r, 0));
  return {
    parts: splitPcmIntoParts(pcm, file.name, partSeconds),
    durationSeconds: pcm.length / SAMPLE_RATE,
  };
}
