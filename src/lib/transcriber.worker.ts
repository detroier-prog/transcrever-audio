/// <reference lib="webworker" />
/**
 * Runs the speech-recognition AI (Whisper) inside the browser, so transcription
 * is free, unlimited and the audio never leaves the user's computer.
 */
import {
  AutoModel,
  AutoModelForAudioFrameClassification,
  AutoProcessor,
  WhisperTextStreamer,
  env,
  pipeline,
} from "@huggingface/transformers";
// The AI runtime is served from this site (no CDN needed).
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import { FRAME, SAMPLE_RATE, frameRms, percentile, planCuts } from "./audio-math";
import {
  HALLUCINATIONS,
  attributeSpeakers,
  collapseRepeats,
  isPromptEcho,
  parseTimestampedTokens,
  repetitionScore,
  type RawSegment,
} from "./segment-tools";
import { clusterSpeakers } from "./speakers";
import type { Segment } from "./transcript-format";
import {
  MODELS,
  SEGMENTATION_MODEL,
  VOICEPRINT_MODELS,
  type Device,
  type TranscribeOptions,
  type VoiceTurn,
  type WorkerEvent,
  type WorkerRequest,
} from "./transcriber-protocol";

declare const self: DedicatedWorkerGlobalScope;

/* eslint-disable @typescript-eslint/no-explicit-any */
type AsrPipeline = any;

const post = (event: WorkerEvent) => self.postMessage(event);

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = {
    mjs: new URL(ortMjsUrl, self.location.href).href,
    wasm: new URL(ortWasmUrl, self.location.href).href,
  };
}

/* ------------------------------------------------------------------ */
/* Model loading                                                       */
/* ------------------------------------------------------------------ */

let asr: AsrPipeline | null = null;
let asrKey = "";
let segmentation: { processor: any; model: any } | null = null;
let voiceprint: { processor: any; model: any } | null = null;
let voiceprintUnavailable = false;

function progressFor(id: number) {
  return (info: any) => {
    if (info?.status === "progress" && info.file) {
      post({ type: "download", id, file: `${info.name}/${info.file}`, loaded: info.loaded ?? 0, total: info.total ?? 0 });
    } else if (info?.status === "done" && info.file) {
      post({ type: "download", id, file: `${info.name}/${info.file}`, loaded: 0, total: 0, done: true });
    }
  };
}

function dtypeFor(options: TranscribeOptions, device: Device) {
  if (device === "wasm") return { encoder_model: "q8", decoder_model_merged: "q8" };
  // On the GPU the decoder runs well in 4 bits; the encoder needs more precision.
  const encoder = options.fp16 && options.model !== "base" ? "fp16" : "fp32";
  return { encoder_model: encoder, decoder_model_merged: "q4" };
}

async function loadAsr(id: number, options: TranscribeOptions): Promise<AsrPipeline> {
  let device: Device = options.device;
  if (MODELS[options.model].needsWebGPU && (device !== "webgpu" || !options.fp16)) {
    throw new Error("A qualidade Máxima precisa de uma placa de vídeo compatível (WebGPU). Escolha Equilibrada.");
  }
  const key = `${options.model}|${device}|${options.fp16}`;
  if (asr && asrKey === key) return asr;
  if (asr) {
    await asr.dispose?.().catch?.(() => undefined);
    asr = null;
  }

  const create = (dev: Device) =>
    pipeline("automatic-speech-recognition", MODELS[options.model].id, {
      device: dev,
      dtype: dtypeFor(options, dev) as any,
      progress_callback: progressFor(id),
    });

  try {
    asr = await create(device);
  } catch (e) {
    if (device !== "webgpu" || MODELS[options.model].needsWebGPU) throw e;
    // The GPU path failed (driver, memory…): fall back to the processor.
    device = "wasm";
    post({ type: "device", id, device });
    asr = await create(device);
  }
  asrKey = `${options.model}|${device}|${options.fp16}`;
  return asr;
}

async function loadSegmentation(id: number) {
  if (segmentation) return segmentation;
  const [processor, model] = await Promise.all([
    AutoProcessor.from_pretrained(SEGMENTATION_MODEL, { progress_callback: progressFor(id) }),
    AutoModelForAudioFrameClassification.from_pretrained(SEGMENTATION_MODEL, {
      // This model only runs on the processor (WebGPU is not supported for it).
      device: "wasm",
      dtype: "fp32",
      progress_callback: progressFor(id),
    }),
  ]);
  segmentation = { processor, model };
  return segmentation;
}

async function loadVoiceprint(id: number) {
  if (voiceprint) return voiceprint;
  if (voiceprintUnavailable) return null;
  for (const repo of VOICEPRINT_MODELS) {
    try {
      const [processor, model] = await Promise.all([
        AutoProcessor.from_pretrained(repo, { progress_callback: progressFor(id) }),
        AutoModel.from_pretrained(repo, { device: "wasm", dtype: "fp32", progress_callback: progressFor(id) }),
      ]);
      voiceprint = { processor, model };
      return voiceprint;
    } catch {
      /* try the next copy of the model */
    }
  }
  voiceprintUnavailable = true;
  return null;
}

/* ------------------------------------------------------------------ */
/* Speaker identification                                              */
/* ------------------------------------------------------------------ */

/**
 * The voice detector reports, for every moment, which of up to 3 local voices is talking
 * (or two at once). Classes, in order: nobody, 1, 2, 3, 1+2, 1+3, 2+3.
 */
const POWERSET: number[][] = [[], [1], [2], [3], [1, 2], [1, 3], [2, 3]];

function voicesOfClass(classId: number, labels: Record<string, string>): number[] {
  if (Object.keys(labels).length === POWERSET.length || Object.keys(labels).length === 0) {
    return POWERSET[classId] ?? [];
  }
  const label = String(labels[classId] ?? "");
  if (/no.?speaker/i.test(label)) return [];
  return (label.match(/\d+/g) ?? []).map(Number);
}

async function detectVoices(audio: Float32Array) {
  const { processor, model } = segmentation!;
  const inputs = await processor(audio);
  const { logits } = await model(inputs);
  const raw: { id: number; start: number; end: number }[] =
    processor.post_process_speaker_diarization(logits, audio.length)[0] ?? [];
  const labels: Record<string, string> = model.config?.id2label ?? {};
  return raw.map((r) => ({ start: r.start, end: r.end, voices: voicesOfClass(r.id, labels) }));
}

async function voiceprintOf(samples: Float32Array): Promise<Float32Array> {
  const { processor, model } = voiceprint!;
  const inputs = await processor(samples);
  const output = await model(inputs);
  const tensor = output.embeddings ?? Object.values(output)[0];
  return new Float32Array(tensor.data as ArrayLike<number>);
}

const WINDOW_S = 10; // the voice detector was trained on 10-second windows
const STEP_S = 5; // windows overlap by half, so every voice is seen in context
const MIN_VOICEPRINT_S = 0.4;
const MAX_VOICEPRINT_S = 10;

/**
 * Finds who speaks when and takes a voiceprint of every voice in every 10-second window.
 * The voiceprints of ALL parts are later grouped together, so a person keeps the same
 * number from the first to the last part.
 */
async function diarize(id: number, audio: Float32Array) {
  post({ type: "stage", id, stage: "diarizing" });
  await loadSegmentation(id);
  const hasVoiceprints = !!(await loadVoiceprint(id));

  const turns: VoiceTurn[] = [];
  const embeddings: Float32Array[] = [];
  const durations: number[] = [];
  const total = audio.length;
  if (total < SAMPLE_RATE / 2) {
    post({ type: "diarized", id, turns, embeddings, durations, voiceprints: hasVoiceprints });
    return;
  }

  if (!hasVoiceprints) {
    // Fallback: one pass over the whole part; voices numbered within this part only.
    const order = new Map<number, number>();
    for (const seg of await detectVoices(audio)) {
      for (const v of seg.voices) {
        if (!order.has(v)) order.set(v, order.size + 1);
        if (seg.end - seg.start >= 0.05) turns.push({ start: seg.start, end: seg.end, voice: -1, local: order.get(v)! });
      }
    }
    post({ type: "diarized", id, turns, embeddings, durations, voiceprints: false });
    return;
  }

  const win = WINDOW_S * SAMPLE_RATE;
  const step = STEP_S * SAMPLE_RATE;
  const starts: number[] = [];
  if (total <= win) starts.push(0);
  else {
    for (let s = 0; s + win < total; s += step) starts.push(s);
    if (starts.at(-1) !== total - win) starts.push(total - win);
  }
  const centers = starts.map((s) => s + Math.min(win, total) / 2);

  for (let w = 0; w < starts.length; w++) {
    const s0 = starts[w]!;
    const sub = audio.subarray(s0, Math.min(total, s0 + win));
    // Each moment is taken from the window where it is closest to the centre.
    const keepStart = w === 0 ? 0 : (centers[w - 1]! + centers[w]!) / 2;
    const keepEnd = w === starts.length - 1 ? total : (centers[w]! + centers[w + 1]!) / 2;

    const exclusive = new Map<number, [number, number][]>();
    const windowTurns: { start: number; end: number; local: number }[] = [];
    for (const seg of await detectVoices(sub)) {
      if (seg.voices.length === 0) continue;
      const a = Math.max(0, Math.round(seg.start * SAMPLE_RATE));
      const b = Math.min(sub.length, Math.round(seg.end * SAMPLE_RATE));
      if (b <= a) continue;
      if (seg.voices.length === 1) {
        const list = exclusive.get(seg.voices[0]!) ?? [];
        list.push([a, b]);
        exclusive.set(seg.voices[0]!, list);
      }
      for (const local of seg.voices) {
        const ta = Math.max(s0 + a, keepStart);
        const tb = Math.min(s0 + b, keepEnd);
        if (tb - ta > 0.05 * SAMPLE_RATE) windowTurns.push({ start: ta / SAMPLE_RATE, end: tb / SAMPLE_RATE, local });
      }
    }

    // One voiceprint per voice in this window, from the moments it speaks alone.
    const voiceIndex = new Map<number, number>();
    for (const [local, ranges] of exclusive) {
      const length = Math.min(
        MAX_VOICEPRINT_S * SAMPLE_RATE,
        ranges.reduce((acc, [a, b]) => acc + (b - a), 0),
      );
      if (length < MIN_VOICEPRINT_S * SAMPLE_RATE) continue;
      const samples = new Float32Array(length);
      let offset = 0;
      for (const [a, b] of ranges) {
        const piece = sub.subarray(a, Math.min(b, a + (length - offset)));
        samples.set(piece, offset);
        offset += piece.length;
        if (offset >= length) break;
      }
      voiceIndex.set(local, embeddings.length);
      embeddings.push(await voiceprintOf(samples));
      durations.push(length / SAMPLE_RATE);
    }
    for (const t of windowTurns) {
      turns.push({ start: t.start, end: t.end, voice: voiceIndex.get(t.local) ?? -1 });
    }
    post({ type: "diarize-progress", id, done: w + 1, total: starts.length });
  }

  post({ type: "diarized", id, turns, embeddings, durations, voiceprints: true });
}

/* ------------------------------------------------------------------ */
/* Where there is speech                                              */
/* ------------------------------------------------------------------ */

/**
 * Marks every 20 ms frame that contains speech, using the voice detector. Music, noise and
 * silence are left unmarked — that is where Whisper tends to invent text.
 * Returns null when the detector is unavailable or its answer looks unreliable.
 */
async function speechFrames(id: number, audio: Float32Array, energies: Float32Array): Promise<Uint8Array | null> {
  try {
    await loadSegmentation(id);
  } catch {
    return null;
  }
  const frames = energies.length;
  const mask = new Uint8Array(frames);
  const win = WINDOW_S * SAMPLE_RATE;
  for (let s = 0; s < audio.length; s += win) {
    const sub = audio.subarray(s, Math.min(audio.length, s + win));
    if (sub.length < SAMPLE_RATE) {
      // Too short to judge: keep it.
      mask.fill(1, Math.floor(s / FRAME));
      continue;
    }
    for (const seg of await detectVoices(sub)) {
      if (seg.voices.length === 0) continue;
      const a = Math.floor((s + seg.start * SAMPLE_RATE) / FRAME);
      const b = Math.ceil((s + seg.end * SAMPLE_RATE) / FRAME);
      mask.fill(1, Math.max(0, a), Math.min(frames, b));
    }
  }
  // Be generous at the edges of speech (0.3 s), so no syllable is lost.
  const pad = Math.round(0.3 * (SAMPLE_RATE / FRAME));
  const padded = new Uint8Array(frames);
  for (let f = 0; f < frames; f++) {
    if (mask[f]) padded.fill(1, Math.max(0, f - pad), Math.min(frames, f + pad + 1));
  }

  // Safety net: if the detector heard almost nothing in clearly loud audio, don't trust it.
  const speech = padded.reduce((a, v) => a + v, 0);
  const loudThreshold = Math.max(0.01, percentile(energies, 0.95) * 0.15);
  let loud = 0;
  for (let f = 0; f < frames; f++) if (energies[f]! > loudThreshold) loud++;
  if (speech < frames * 0.02 && loud > frames * 0.2) return null;
  return padded;
}

type Window = { start: number; end: number; active: boolean; energy: number; speechSeconds: number };

/** ≤ 30 s windows cut at pauses; windows without speech are skipped. */
function planWindows(audio: Float32Array, energies: Float32Array, speech: Uint8Array | null): Window[] {
  const fps = SAMPLE_RATE / FRAME;
  // Prefer cutting where nobody speaks.
  const cost = speech ? energies.map((e, f) => (speech[f] ? e + 0.02 : e * 0.05)) : energies;
  const cuts = planCuts(cost, Math.floor(29.5 * fps), Math.floor(15 * fps), Math.round(0.3 * fps));
  const threshold = Math.max(0.004, percentile(energies, 0.95) * 0.08);
  const windows: Window[] = [];
  for (let i = 0; i < cuts.length - 1; i++) {
    const a = cuts[i]!;
    const b = cuts[i + 1]!;
    let activeFrames = 0;
    let sum = 0;
    for (let f = a; f < b; f++) {
      sum += energies[f]!;
      if (speech ? speech[f] : energies[f]! > threshold) activeFrames++;
    }
    windows.push({
      start: a * FRAME,
      end: Math.min(audio.length, b * FRAME),
      active: activeFrames >= 0.3 * fps,
      energy: sum / Math.max(1, b - a),
      speechSeconds: activeFrames / fps,
    });
  }
  return windows;
}

/** Silences long stretches without speech (music, noise) inside a window, keeping margins. */
function muteNonSpeech(window: Float32Array, speech: Uint8Array | null, startSample: number): Float32Array {
  if (!speech) return window;
  const out = window.slice();
  const first = Math.floor(startSample / FRAME);
  const frames = Math.ceil(window.length / FRAME);
  const fps = SAMPLE_RATE / FRAME;
  const minRun = Math.round(4 * fps);
  const margin = Math.round(0.75 * fps);
  let run = -1;
  for (let f = 0; f <= frames; f++) {
    const isSpeech = f === frames || speech[first + f] === 1;
    if (!isSpeech && run < 0) run = f;
    if (isSpeech && run >= 0) {
      if (f - run >= minRun) {
        const a = (run + margin) * FRAME;
        const b = Math.min(out.length, (f - margin) * FRAME);
        if (b > a) out.fill(0, a, b);
      }
      run = -1;
    }
  }
  return out;
}

/** Asks Whisper which language is being spoken in the loudest windows (majority vote). */
async function detectLanguage(model: AsrPipeline, audio: Float32Array, windows: Window[]): Promise<string | null> {
  const config = model.model?.generation_config ?? {};
  const langToId: Record<string, number> | undefined = config.lang_to_id;
  const start = config.decoder_start_token_id;
  if (!langToId || start == null) return null;
  const idToLang = new Map(Object.entries(langToId).map(([token, tokenId]) => [Number(tokenId), token.replace(/[<|>]/g, "")]));

  const candidates = windows
    .filter((w) => w.active)
    .sort((a, b) => b.energy - a.energy)
    .slice(0, 3);
  const votes = new Map<string, number>();
  for (const w of candidates) {
    const { input_features } = await model.processor(audio.subarray(w.start, w.end));
    const output = await model.model.generate({
      inputs: input_features,
      decoder_input_ids: [start],
      max_new_tokens: 1,
    });
    const sequence: (number | bigint)[] = (output.sequences ?? output).tolist()[0];
    const lang = idToLang.get(Number(sequence.at(-1)));
    if (lang) votes.set(lang, (votes.get(lang) ?? 0) + 1);
  }
  let best: string | null = null;
  let bestVotes = 0;
  for (const [lang, n] of votes) {
    if (n > bestVotes) {
      best = lang;
      bestVotes = n;
    }
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Recognizing what is said                                            */
/* ------------------------------------------------------------------ */

const MAX_VOCABULARY_TOKENS = 60;
const MAX_CONTEXT_TOKENS = 100;
/** Set when this browser's model can't take a hint; plain recognition is used from then on. */
let hintsUnsupported = false;

/**
 * Runs Whisper on one window (≤ 30 s). A "hint" — names/terms typed by the user plus the end of
 * the previous sentence — is given before the audio, which helps with spelling, names and
 * continuity. Returns sentences with times relative to the window.
 */
async function recognize(
  model: AsrPipeline,
  audio: Float32Array,
  language: string,
  hint: { vocabulary: string; context: string },
  generation: Record<string, unknown>,
  streamer: unknown,
): Promise<RawSegment[]> {
  const tokenizer = model.tokenizer;
  const config = model.model.generation_config ?? {};
  const length = audio.length / SAMPLE_RATE;
  const clamp = (segments: RawSegment[]) =>
    segments.map((s) => {
      const start = Math.min(length, Math.max(0, s.start));
      const end = Number.isFinite(s.end) ? Math.min(length, Math.max(start, s.end)) : length;
      return { start, end, text: s.text };
    });

  if (!hintsUnsupported) {
    try {
      const sot = config.decoder_start_token_id;
      const langId = config.lang_to_id?.[`<|${language}|>`];
      const taskId = config.task_to_id?.transcribe;
      if (sot == null || langId == null || taskId == null) throw new Error("no prompt tokens");
      let prefix: number[] = [sot, langId, taskId];

      const prev = config.prev_sot_token_id ?? tokenizer.convert_tokens_to_ids("<|startofprev|>");
      const encode = (text: string, max: number) =>
        text.trim() ? (tokenizer.encode(` ${text.trim()}`, { add_special_tokens: false }) as number[]).slice(-max) : [];
      const hintIds = [
        ...encode(hint.vocabulary, MAX_VOCABULARY_TOKENS),
        ...encode(hint.context, MAX_CONTEXT_TOKENS),
      ].filter((t) => t < tokenizer.timestamp_begin);
      if (prev != null && hintIds.length > 0) prefix = [prev, ...hintIds, ...prefix];

      const { input_features } = await model.processor(audio);
      const frames = Math.min(input_features.dims[2], Math.ceil(audio.length / 160));
      const features = frames < input_features.dims[2] ? input_features.slice(null, null, [0, frames]) : input_features;
      const output = await model.model.generate({
        inputs: features,
        decoder_input_ids: prefix,
        return_timestamps: true,
        streamer,
        ...generation,
      });
      const sequence: (number | bigint)[] = (output.sequences ?? output).tolist()[0];
      const generated = sequence.map(Number).slice(prefix.length);
      const eos = Array.isArray(config.eos_token_id) ? config.eos_token_id[0] : config.eos_token_id;
      const segments = parseTimestampedTokens(generated, tokenizer.timestamp_begin, eos, (ids) =>
        tokenizer.decode(ids, { skip_special_tokens: true }),
      );
      const textTokens = generated.filter((t) => t < tokenizer.timestamp_begin && t !== eos).length;
      if (segments.length === 0 && textTokens > 3) throw new Error("could not read the output");
      return clamp(segments);
    } catch {
      // Fall back to the library's standard recognition (no hint) for the rest of the job.
      hintsUnsupported = true;
    }
  }

  const result = await model(audio, {
    language,
    task: "transcribe",
    return_timestamps: true,
    streamer,
    ...generation,
  });
  const chunks: { text: string; timestamp: [number | null, number | null] }[] = result?.chunks ?? [];
  return clamp(
    chunks.map((c) => ({
      start: c.timestamp?.[0] ?? 0,
      end: c.timestamp?.[1] ?? Number.NaN,
      text: String(c.text ?? "").trim(),
    })),
  );
}

/** How much text compresses (Whisper's own test for "stuck in a loop"). */
async function compressionRatio(text: string): Promise<number> {
  const bytes = new TextEncoder().encode(text);
  if (bytes.length < 60 || typeof CompressionStream === "undefined") return 1;
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  const size = (await new Response(stream).arrayBuffer()).byteLength;
  return bytes.length / Math.max(1, size);
}

/** 0 = looks right; higher = more likely wrong (repeated, invented or missing). */
async function badness(text: string, speechSeconds: number): Promise<number> {
  if (!text.trim()) return speechSeconds >= 1.5 ? 2 : 0;
  let score = 0;
  const ratio = await compressionRatio(text);
  if (ratio > 2.4) score += ratio - 2.4 + 1;
  const repeated = repetitionScore(text);
  if (repeated > 0.4) score += repeated + 1;
  // Far more text than anyone can say in that time = invented text.
  const rate = text.length / Math.max(1, speechSeconds);
  if (rate > 32) score += 1;
  return score;
}

/**
 * Recognizes a window; if the result looks wrong (loops, invented or missing text) it tries
 * again without the previous sentence and with different settings, keeping the best result.
 */
async function recognizeCarefully(
  model: AsrPipeline,
  audio: Float32Array,
  language: string,
  vocabulary: string,
  context: string,
  speechSeconds: number,
  onPartial: (text: string) => void,
): Promise<{ segments: RawSegment[]; good: boolean }> {
  const attempts: { context: string; generation: Record<string, unknown> }[] = [
    { context, generation: {} },
    { context: "", generation: { repetition_penalty: 1.15, no_repeat_ngram_size: 6 } },
    { context: "", generation: { do_sample: true, temperature: 0.4, top_k: 20 } },
  ];
  let best: { segments: RawSegment[]; score: number } | null = null;
  for (const attempt of attempts) {
    let partial = "";
    let lastPost = 0;
    const streamer = new WhisperTextStreamer(model.tokenizer, {
      skip_prompt: true,
      callback_function: (text: string) => {
        partial += text;
        const now = performance.now();
        if (now - lastPost > 120) {
          lastPost = now;
          onPartial(partial.trim());
        }
      },
    });
    const segments = await recognize(model, audio, language, { vocabulary, context: attempt.context }, attempt.generation, streamer);
    const score = await badness(segments.map((s) => s.text).join(" "), speechSeconds);
    if (!best || score < best.score) best = { segments, score };
    if (score === 0) break;
  }
  return { segments: best!.segments, good: best!.score === 0 };
}

async function transcribe(id: number, audio: Float32Array, options: TranscribeOptions) {
  post({ type: "stage", id, stage: "loading" });
  const model = await loadAsr(id, options);

  const energies = frameRms(audio);
  const speech = await speechFrames(id, audio, energies);
  const windows = planWindows(audio, energies, speech);

  let language = options.language;
  if (language === "auto") {
    post({ type: "stage", id, stage: "detecting" });
    language = (await detectLanguage(model, audio, windows).catch(() => null)) ?? "pt";
    post({ type: "language", id, language });
  }

  post({ type: "stage", id, stage: "transcribing" });
  const vocabulary = (options.vocabulary ?? "").trim();
  const turns = options.turns;
  let context = options.context ?? "";
  let lastText = "";
  let lastSpeaker: number | undefined;

  for (let i = 0; i < windows.length; i++) {
    const w = windows[i]!;
    const offset = w.start / SAMPLE_RATE;
    const segments: Segment[] = [];

    if (w.active) {
      const input = muteNonSpeech(audio.subarray(w.start, w.end), speech, w.start);
      const { segments: raw, good } = await recognizeCarefully(
        model,
        input,
        language,
        vocabulary,
        context,
        w.speechSeconds,
        (text) => post({ type: "partial", id, start: offset, text }),
      );

      const kept: string[] = [];
      for (const seg of raw) {
        const text = collapseRepeats(seg.text);
        if (!text || HALLUCINATIONS.some((re) => re.test(text))) continue;
        if (isPromptEcho(text, `${vocabulary} ${context}`)) continue;
        if (text === lastText) continue; // the same sentence repeated across a cut
        lastText = text;
        kept.push(text);
        const absolute = { start: offset + seg.start, end: offset + seg.end, text };
        if (!turns) {
          segments.push(absolute);
          continue;
        }
        for (const piece of attributeSpeakers(absolute, turns)) {
          const speaker = piece.speaker ?? lastSpeaker ?? 1;
          segments.push({ ...piece, speaker });
          lastSpeaker = speaker;
        }
      }
      // The end of what was just said becomes the hint for the next window (only if it looked right).
      context = good ? `${context} ${kept.join(" ")}`.trim().slice(-400) : "";
    }

    post({ type: "segments", id, segments, done: i + 1, total: windows.length });
  }

  post({ type: "done", id, language, context });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "transcribe") {
      await transcribe(msg.id, msg.audio, msg.options);
    } else if (msg.type === "diarize") {
      await diarize(msg.id, msg.audio);
    } else if (msg.type === "cluster") {
      const { labels, registry } = clusterSpeakers(msg.embeddings, msg.durations, {
        numSpeakers: msg.numSpeakers,
        registry: msg.registry,
      });
      post({ type: "clustered", id: msg.id, labels, registry });
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    post({ type: "error", id: msg.id, message });
  }
};
