/// <reference lib="webworker" />
/**
 * Runs the speech-recognition AI (Whisper) inside the browser, so transcription
 * is free, unlimited and the audio never leaves the user's computer.
 */
import {
  AutoModel,
  AutoModelForAudioFrameClassification,
  AutoProcessor,
  LogitsProcessor,
  LogitsProcessorList,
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
  finishedPart,
  isHintEcho,
  parseTimestampedTokens,
  repetitionScore,
  sameSentence,
  sentenceLength,
  splitSentences,
  doubtsInText,
  wordsFromTokens,
  type RawSegment,
  type TokenStep,
} from "./segment-tools";
import { MaskedScorer } from "./masked-scorer";
import { clusterSpeakers } from "./speakers";
import { reviewText, type ReviewDoubt } from "./word-review";
import { loadChecker } from "./spell-checker";
import type { Segment } from "./transcript-format";
import {
  MODELS,
  REVIEW_MODEL,
  SEGMENTATION_MODEL,
  modelDtypes,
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
if (env.backends.onnx.wasm && ortMjsUrl && ortWasmUrl) {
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
  return modelDtypes(options.model, device, options.fp16);
}

async function loadAsr(id: number, options: TranscribeOptions): Promise<AsrPipeline> {
  let device: Device = options.device;
  if (MODELS[options.model].needsWebGPU && (device !== "webgpu" || !options.fp16)) {
    throw new Error("A qualidade Máxima precisa de uma placa de vídeo compatível (WebGPU). Escolha Equilibrada.");
  }
  const key = `${options.model}|${device}|${options.fp16}|${JSON.stringify(dtypeFor(options, device))}`;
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
  asrKey = `${options.model}|${device}|${options.fp16}|${JSON.stringify(dtypeFor(options, device))}`;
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
  // Blocks overlap by half, so a word on the border of one block is in the middle of another.
  const step = STEP_S * SAMPLE_RATE;
  for (let s = 0; s < audio.length; s += step) {
    const sub = audio.subarray(s, Math.min(audio.length, s + win));
    if (sub.length < SAMPLE_RATE) {
      // Too short to judge: keep it.
      mask.fill(1, Math.floor(s / FRAME));
      break;
    }
    for (const seg of await detectVoices(sub)) {
      if (seg.voices.length === 0) continue;
      const a = Math.floor((s + seg.start * SAMPLE_RATE) / FRAME);
      const b = Math.ceil((s + seg.end * SAMPLE_RATE) / FRAME);
      mask.fill(1, Math.max(0, a), Math.min(frames, b));
    }
    if (s + win >= audio.length) break;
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

/**
 * The voice detector can miss quiet voices (someone far from the microphone). Stretches that
 * are clearly louder than the background noise are also treated as possible speech, so they
 * are never silenced or skipped — Whisper decides what is said there.
 */
function withClearSound(speech: Uint8Array, energies: Float32Array): Uint8Array {
  const frames = energies.length;
  const fps = SAMPLE_RATE / FRAME;
  // Smooth over 0.2 s so single clicks don't count.
  const half = Math.round(0.1 * fps);
  const prefix = new Float64Array(frames + 1);
  for (let f = 0; f < frames; f++) prefix[f + 1] = prefix[f]! + energies[f]!;
  const smooth = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    const a = Math.max(0, f - half);
    const b = Math.min(frames, f + half + 1);
    smooth[f] = (prefix[b]! - prefix[a]!) / (b - a);
  }
  const floor = percentile(smooth, 0.1);
  const voiced: number[] = [];
  for (let f = 0; f < frames; f++) if (speech[f]) voiced.push(smooth[f]!);
  if (voiced.length < fps) return speech;
  voiced.sort((x, y) => x - y);
  const voiceLevel = voiced[Math.floor(voiced.length / 2)]!;
  const limit = floor + 0.35 * Math.max(0, voiceLevel - floor);
  const out = speech.slice();
  for (let f = 0; f < frames; f++) if (smooth[f]! > limit) out[f] = 1;
  return out;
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

/** Long stretches without speech (music, noise) inside a window, keeping margins (in samples). */
function nonSpeechRanges(length: number, speech: Uint8Array | null, startSample: number): [number, number][] {
  if (!speech) return [];
  const ranges: [number, number][] = [];
  const first = Math.floor(startSample / FRAME);
  const frames = Math.ceil(length / FRAME);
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
        const b = Math.min(length, (f - margin) * FRAME);
        if (b > a) ranges.push([a, b]);
      }
      run = -1;
    }
  }
  return ranges;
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

/**
 * The hint can use ~221 tokens (448 positions − 224 for the new text − the start codes):
 * the context of the hearing (names first), then the end of the previous text.
 */
const MAX_VOCABULARY_TOKENS = 110;
const MAX_CONTEXT_TOKENS = 110;
/** Whisper hears 30 seconds at a time and writes at most 224 pieces of text for them. */
const CHUNK_SECONDS = 30;
const MAX_NEW_TOKENS = 224;
const MAX_DECODER_POSITIONS = 448;
const TIME_PRECISION = 0.02;
/** The first sentence of a chunk must start in its first second (OpenAI's rule): nothing is skipped. */
const MAX_INITIAL_TIMESTAMP = 1.0;
/** "Hear again" settings, from strict to freer, used when a result looks broken. */
const TEMPERATURES = [0, 0.2, 0.4, 0.6];
/** Below this average certainty, the text is probably wrong (OpenAI's threshold). */
const LOGPROB_THRESHOLD = -1.0;
/** Other pieces of text remembered at each step (to suggest other words for unclear ones). */
const ALTERNATIVES = 6;

/**
 * Whisper's timestamp rules, exactly as in OpenAI's reference implementation (the library's
 * version lacks two of them: times can't go backwards, and the first sentence must start in
 * the first second). It also measures how sure the AI was of each piece of text it chose.
 */
class TimestampRules extends LogitsProcessor {
  sumLogprob = 0;
  count = 0;
  /** For each piece of text chosen: its certainty and the best other pieces at that point. */
  readonly steps: TokenStep[] = [];
  private pending: { data: Float32Array; scale: number } | null = null;

  constructor(
    private readonly timestampBegin: number,
    private readonly eos: number,
    private readonly noTimestamps: number,
    private readonly beginIndex: number,
    private readonly temperature: number,
  ) {
    super();
  }

  /** Adds the certainty of the token chosen at the previous step (its scores are final by now). */
  settle(token: number | undefined) {
    const pending = this.pending;
    this.pending = null;
    if (!pending || token === undefined) return;
    const { data, scale } = pending;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) if (data[i]! > max) max = data[i]!;
    if (!Number.isFinite(max)) return;
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += Math.exp((data[i]! - max) * scale);
    const norm = Math.log(sum);
    const logprob = (data[token]! - max) * scale - norm;
    if (Number.isFinite(logprob)) {
      this.sumLogprob += logprob;
      this.count++;
    }
    // The best other words/pieces the AI considered here (only text, not times or codes).
    const alts: [number, number][] = [];
    if (token < this.eos) {
      const limit = Math.min(this.eos, data.length);
      for (let i = 0; i < limit; i++) {
        if (i === token) continue;
        const v = data[i]!;
        if (alts.length === ALTERNATIVES && v <= alts[ALTERNATIVES - 1]![1]) continue;
        let k = alts.length < ALTERNATIVES ? alts.length : ALTERNATIVES - 1;
        while (k > 0 && alts[k - 1]![1] < v) k--;
        alts.splice(k, 0, [i, v]);
        if (alts.length > ALTERNATIVES) alts.pop();
      }
      for (const a of alts) a[1] = (a[1] - max) * scale - norm;
    }
    // How likely a time (the end of a sentence) was here instead: not a doubt about the word.
    let times = 0;
    for (let i = this.timestampBegin; i < data.length; i++) times += Math.exp((data[i]! - max) * scale - norm);
    this.steps.push({ logprob, alts: alts.filter((a) => Number.isFinite(a[1])), times });
  }

  get avgLogprob() {
    return this.count > 0 ? this.sumLogprob / this.count : 0;
  }

  _call(inputIds: bigint[][], logits: any) {
    const ids = inputIds[0]!;
    if (ids.length > this.beginIndex) this.settle(Number(ids[ids.length - 1]));
    const data: Float32Array = logits[0].data;
    const tb = this.timestampBegin;
    data[this.noTimestamps] = -Infinity;

    const seq = ids.slice(this.beginIndex).map(Number);
    if (seq.length === 0) {
      // Start with a time, and not later than the first second.
      data.fill(-Infinity, 0, tb);
      data.fill(-Infinity, tb + Math.round(MAX_INITIAL_TIMESTAMP / TIME_PRECISION) + 1);
    } else {
      const lastWasTime = seq[seq.length - 1]! >= tb;
      const penultimateWasTime = seq.length < 2 || seq[seq.length - 2]! >= tb;
      if (lastWasTime) {
        if (penultimateWasTime) data.fill(-Infinity, tb);
        else data.fill(-Infinity, 0, this.eos);
      }
      // Times can't go backwards, and every sentence has a length.
      for (let k = seq.length - 1; k >= 0; k--) {
        if (seq[k]! >= tb) {
          data.fill(-Infinity, tb, lastWasTime && !penultimateWasTime ? seq[k]! : seq[k]! + 1);
          break;
        }
      }
    }

    // If a time is more likely than any word, write the time.
    let maxText = -Infinity;
    for (let i = 0; i < tb; i++) if (data[i]! > maxText) maxText = data[i]!;
    let maxTime = -Infinity;
    for (let i = tb; i < data.length; i++) if (data[i]! > maxTime) maxTime = data[i]!;
    if (Number.isFinite(maxTime)) {
      let sum = 0;
      for (let i = tb; i < data.length; i++) sum += Math.exp(data[i]! - maxTime);
      if (maxTime + Math.log(sum) > maxText) data.fill(-Infinity, 0, tb);
    }

    this.pending = { data, scale: this.temperature > 0 ? this.temperature : 1 };
    return logits;
  }
}

/** Builds the hint given before the audio: names/terms typed by the user + the previous text. */
function promptTokens(model: AsrPipeline, language: string, vocabulary: string, context: string): number[] {
  const tokenizer = model.tokenizer;
  const config = model.model.generation_config ?? {};
  const sot = config.decoder_start_token_id;
  const langId = config.lang_to_id?.[`<|${language}|>`];
  const taskId = config.task_to_id?.transcribe;
  if (sot == null || langId == null || taskId == null) throw new Error("O modelo não informou os códigos de idioma.");
  const prefix = [sot, langId, taskId];
  const prev = config.prev_sot_token_id ?? tokenizer.convert_tokens_to_ids("<|startofprev|>");
  const encode = (text: string) =>
    text.trim() ? (tokenizer.encode(` ${text.trim()}`, { add_special_tokens: false }) as number[]) : [];
  const hint = [
    // The context of the hearing starts with the names (most useful): keep its beginning.
    ...encode(vocabulary).slice(0, MAX_VOCABULARY_TOKENS),
    // The previous text: keep its end, right before the new audio.
    ...encode(context).slice(-MAX_CONTEXT_TOKENS),
  ].filter((t) => t < tokenizer.timestamp_begin);
  return prev != null && hint.length > 0 ? [prev, ...hint, ...prefix] : prefix;
}

/**
 * One pass of Whisper over ≤ 30 s of audio. Returns the raw tokens and how sure the AI was.
 *
 * What Whisper "hears" after the end of the audio, and in long stretches without speech
 * (`quiet`, in samples), is a neutral level — the same the library uses for padding — rather
 * than absolute digital silence: in tests, absolute silence made Whisper stop early and skip
 * sentences that came later in the chunk.
 */
async function decodeChunk(
  model: AsrPipeline,
  audio: Float32Array,
  prefix: number[],
  temperature: number,
  streamer: unknown,
  quiet: [number, number][],
): Promise<{ tokens: number[]; steps: TokenStep[]; avgLogprob: number }> {
  const tokenizer = model.tokenizer;
  const config = model.model.generation_config ?? {};
  const eos: number = Array.isArray(config.eos_token_id) ? config.eos_token_id[0] : config.eos_token_id;
  const noTimestamps: number = config.no_timestamps_token_id ?? tokenizer.timestamp_begin - 1;
  const { input_features } = await model.processor(audio);
  const [, mels, total] = input_features.dims as [number, number, number];
  const data = input_features.data as Float32Array;
  const neutral = (from: number, to: number) => {
    for (let m = 0; m < mels; m++) data.fill(0, m * total + from, m * total + to);
  };
  // Feature frames are 10 ms (160 samples).
  neutral(Math.min(total, Math.ceil(audio.length / 160)), total);
  for (const [a, b] of quiet) neutral(Math.max(0, Math.floor(a / 160)), Math.min(total, Math.ceil(b / 160)));

  const rules = new TimestampRules(tokenizer.timestamp_begin, eos, noTimestamps, prefix.length, temperature);
  const processors = new LogitsProcessorList();
  processors.push(rules);
  // The library adds its own processors to this list; ours must run last to see the final scores.
  processors.push = (item: any) => void processors.processors.splice(processors.processors.length - 1, 0, item);

  const output = await model.model.generate({
    inputs: input_features,
    decoder_input_ids: prefix,
    return_timestamps: false,
    max_new_tokens: Math.min(MAX_NEW_TOKENS, MAX_DECODER_POSITIONS - prefix.length - 1),
    logits_processor: processors,
    streamer,
    ...(temperature > 0 ? { do_sample: true, temperature, top_k: 0 } : { do_sample: false }),
  });
  const generated: number[] = (output.sequences ?? output).tolist()[0].map(Number).slice(prefix.length);
  rules.settle(generated.at(-1));
  while (generated.length > 0 && generated.at(-1) === eos) generated.pop();
  return { tokens: generated, steps: rules.steps.slice(0, generated.length), avgLogprob: rules.avgLogprob };
}

/** How much text compresses (Whisper's own test for "stuck in a loop"). */
async function compressionRatio(text: string): Promise<number> {
  const bytes = new TextEncoder().encode(text);
  if (bytes.length < 60 || typeof CompressionStream === "undefined") return 1;
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  const size = (await new Response(stream).arrayBuffer()).byteLength;
  return bytes.length / Math.max(1, size);
}

/**
 * How wrong a result looks: 0 = looks right; higher = more likely wrong.
 * `broken` = repeated, invented or missing text (worth listening again with freer settings);
 * otherwise only the AI's own certainty was low.
 */
async function assess(
  text: string,
  speechSeconds: number,
  avgLogprob: number,
): Promise<{ score: number; broken: boolean }> {
  if (!text.trim()) return speechSeconds >= 1.5 ? { score: 2, broken: true } : { score: 0, broken: false };
  let score = 0;
  const ratio = await compressionRatio(text);
  if (ratio > 2.4) score += ratio - 2.4 + 1;
  const repeated = repetitionScore(text);
  if (repeated > 0.4) score += repeated + 1;
  // Far more text than anyone can say in that time = invented text.
  const rate = text.length / Math.max(1, speechSeconds);
  if (rate > 32) score += 1;
  const broken = score > 0;
  // The AI itself was unsure of what it wrote.
  if (avgLogprob < LOGPROB_THRESHOLD) score += LOGPROB_THRESHOLD - avgLogprob + 0.5;
  return { score, broken };
}

type Heard = { tokens: number[]; steps: TokenStep[]; good: boolean };

/**
 * Recognizes ≤ 30 s of audio. If the result looks wrong it listens again and keeps the best
 * result: first without the previous text (which is often what misled the AI), then — only for
 * clearly broken text (loops, invented text, nothing written although someone speaks) — with
 * gradually freer settings, like OpenAI's Whisper does.
 */
async function hear(
  model: AsrPipeline,
  audio: Float32Array,
  quiet: [number, number][],
  language: string,
  vocabulary: string,
  context: string,
  speechSeconds: number,
  onPartial: (text: string) => void,
): Promise<Heard> {
  const tokenizer = model.tokenizer;
  const decode = (ids: number[]) => tokenizer.decode(ids, { skip_special_tokens: true });
  const attempts: { context: string; temperature: number }[] = [{ context, temperature: 0 }];
  if (context) attempts.push({ context: "", temperature: 0 });
  for (const t of TEMPERATURES.slice(1)) attempts.push({ context: "", temperature: t });

  let best: { tokens: number[]; steps: TokenStep[]; score: number; logprob: number } | null = null;
  for (let a = 0; a < attempts.length; a++) {
    const attempt = attempts[a]!;
    let partial = "";
    let lastPost = 0;
    const streamer = new WhisperTextStreamer(tokenizer, {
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
    const prefix = promptTokens(model, language, vocabulary, attempt.context);
    const { tokens, steps, avgLogprob } = await decodeChunk(model, audio, prefix, attempt.temperature, streamer, quiet);
    const text = parseTimestampedTokens(tokens, tokenizer.timestamp_begin, -1, decode, TIME_PRECISION)
      .map((s) => s.text)
      .join(" ");
    const { score, broken } = await assess(text, speechSeconds, avgLogprob);
    if (!best || score < best.score || (score === best.score && avgLogprob > best.logprob)) {
      best = { tokens, steps, score, logprob: avgLogprob };
    }
    if (score === 0) break;
    // Text that is only "unsure" is heard once more without the previous text, not with freer settings.
    if (!broken && attempts[a + 1]?.temperature !== 0) break;
  }
  return { tokens: best!.tokens, steps: best!.steps, good: best!.score === 0 };
}

/** Seconds of speech between two moments of the audio (by the voice detector; all if unknown). */
function speechBetween(speech: Uint8Array | null, startSample: number, endSample: number): number {
  if (!speech) return (endSample - startSample) / SAMPLE_RATE;
  let frames = 0;
  const a = Math.max(0, Math.floor(startSample / FRAME));
  const b = Math.min(speech.length, Math.ceil(endSample / FRAME));
  for (let f = a; f < b; f++) frames += speech[f]!;
  return (frames * FRAME) / SAMPLE_RATE;
}

/** The library's standard recognition (no hint), used only if the detailed one fails. */
async function plainRecognition(
  model: AsrPipeline,
  chunk: Float32Array,
  quiet: [number, number][],
  language: string,
  offset: number,
): Promise<RawSegment[]> {
  const input = chunk.slice();
  for (const [a, b] of quiet) input.fill(0, a, b);
  const length = chunk.length / SAMPLE_RATE;
  const result = await model(input, { language, task: "transcribe", return_timestamps: true });
  const chunks: { text: string; timestamp: [number | null, number | null] }[] = result?.chunks ?? [];
  return chunks
    .map((c) => {
      const start = Math.min(length, Math.max(0, c.timestamp?.[0] ?? 0));
      const end = Math.min(length, Math.max(start, c.timestamp?.[1] ?? length));
      return { start: offset + start, end: offset + end, text: String(c.text ?? "").trim() };
    })
    .filter((s) => s.text);
}

/**
 * Recognizes one window (≤ 30 s, cut at a pause). Whisper is asked again, from the end of the
 * last complete sentence, whenever it left part of the window unheard:
 * - it stopped in the middle of a sentence (OpenAI's rule), or
 * - it said "that's all" although the voice detector still hears someone speaking.
 * The text recognized so far is the hint for the next pass, so nothing is repeated.
 */
async function recognizeWindow(
  model: AsrPipeline,
  audio: Float32Array,
  window: Window,
  speech: Uint8Array | null,
  language: string,
  vocabulary: string,
  context: string,
  onPartial: (offset: number, text: string) => void,
): Promise<{ segments: RawSegment[]; good: boolean }> {
  const tokenizer = model.tokenizer;
  const tb: number = tokenizer.timestamp_begin;
  const decode = (ids: number[]) => tokenizer.decode(ids, { skip_special_tokens: true });
  const out: RawSegment[] = [];
  let good = true;
  let seek = window.start;
  let hint = context;
  for (let pass = 0; pass < 6 && window.end - seek >= 0.3 * SAMPLE_RATE; pass++) {
    const end = Math.min(window.end, seek + CHUNK_SECONDS * SAMPLE_RATE);
    const speechSeconds = speechBetween(speech, seek, end);
    if (speech && speechSeconds < 0.3) break;
    const chunk = audio.subarray(seek, end);
    const offset = seek / SAMPLE_RATE;
    const quiet = nonSpeechRanges(chunk.length, speech, seek);
    let heard: Heard;
    try {
      heard = await hear(model, chunk, quiet, language, vocabulary, hint, speechSeconds, (text) =>
        onPartial(offset, text),
      );
    } catch (e) {
      // Safety net: if this browser can't run the detailed recognition, use the library's standard one.
      if (!(e instanceof Error) || /memory|OOM|allocation|Aborted/i.test(e.message)) throw e;
      out.push(...(await plainRecognition(model, chunk, quiet, language, offset)));
      good = false;
      seek = end;
      continue;
    }
    good &&= heard.good;

    let tokens = heard.tokens;
    let advance = end - seek;
    const finished = finishedPart(tokens, tb, TIME_PRECISION);
    const last = tokens.at(-1) ?? -1;
    if (finished.seconds !== null) {
      // Cut off in the middle of a sentence: hear the rest again only if somebody speaks there.
      const restStart = seek + Math.round(finished.seconds * SAMPLE_RATE);
      if (finished.seconds >= 1 && restStart < end && speechBetween(speech, restStart, end) >= 0.5) {
        tokens = finished.keep;
        advance = restStart - seek;
      }
    } else if (last >= tb) {
      // Whisper stopped early although people keep talking in the rest of the chunk.
      const restStart = seek + Math.round((last - tb) * TIME_PRECISION * SAMPLE_RATE);
      const margin = Math.round(0.3 * SAMPLE_RATE);
      if (
        restStart - seek >= 0.5 * SAMPLE_RATE &&
        end - restStart >= SAMPLE_RATE &&
        speechBetween(speech, restStart + margin, end) >= 1
      ) {
        advance = restStart - seek;
      }
    }

    const segments = parseTimestampedTokens(tokens, tb, -1, decode, TIME_PRECISION);
    // How sure the AI was of each word, to point out the unclear ones.
    const words = wordsFromTokens(tokens, heard.steps.slice(0, tokens.length), tb, decode);
    let pointer = 0;
    const length = advance / SAMPLE_RATE;
    for (const s of segments) {
      const start = Math.min(length, Math.max(0, s.start));
      const stop = Number.isFinite(s.end) ? Math.min(length, Math.max(start, s.end)) : length;
      const { next } = doubtsInText(s.text, words, pointer);
      out.push({ start: offset + start, end: offset + stop, text: s.text, words: words.slice(pointer, next) });
      pointer = next;
    }
    hint = `${hint} ${segments.map((s) => s.text).join(" ")}`.trim().slice(-500);
    seek += advance;
  }
  return { segments: out, good };
}

async function transcribe(id: number, audio: Float32Array, options: TranscribeOptions) {
  post({ type: "stage", id, stage: "loading" });
  const model = await loadAsr(id, options);

  const energies = frameRms(audio);
  const detected = await speechFrames(id, audio, energies);
  const speech = detected ? withClearSound(detected, energies) : null;
  // Moments the voice starts again after a pause: used to time each sentence of long chunks.
  const onsets: number[] = [];
  if (speech) {
    for (let f = 1; f < speech.length; f++) if (speech[f] && !speech[f - 1]) onsets.push((f * FRAME) / SAMPLE_RATE);
  }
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
  const previousText = MODELS[options.model].previousText;
  let context = previousText ? (options.context ?? "") : "";
  let lastText = "";
  let lastSpeaker: number | undefined;
  const onPartial = (start: number, text: string) => post({ type: "partial", id, start, text });

  for (let i = 0; i < windows.length; i++) {
    const w = windows[i]!;
    const segments: Segment[] = [];

    if (w.active) {
      const { segments: raw, good } = await recognizeWindow(model, audio, w, speech, language, vocabulary, context, onPartial);

      const kept: string[] = [];
      for (const seg of raw) {
        const text = collapseRepeats(seg.text);
        if (!text || HALLUCINATIONS.some((re) => re.test(text))) continue;
        if (isHintEcho(text, vocabulary, context)) continue;
        // The same long sentence twice in a row comes from a cut, not from the speaker.
        if (sameSentence(text, lastText) && sentenceLength(text) >= 20) continue;
        lastText = text;
        kept.push(text);
        // One time per sentence, even when Whisper returns a long chunk.
        const pieces: Segment[] = [];
        for (const sentence of splitSentences({ start: seg.start, end: seg.end, text }, onsets)) {
          if (!turns) {
            pieces.push(sentence);
            continue;
          }
          for (const piece of attributeSpeakers(sentence, turns)) {
            const speaker = piece.speaker ?? lastSpeaker ?? 1;
            pieces.push({ ...piece, speaker });
            lastSpeaker = speaker;
          }
        }
        // The words the AI was unsure of, in the sentence where they ended up.
        let pointer = 0;
        for (const piece of pieces) {
          const found = doubtsInText(piece.text, seg.words ?? [], pointer);
          pointer = found.next;
          segments.push(found.doubts.length ? { ...piece, doubts: found.doubts } : piece);
        }
      }
      // The end of what was just said becomes the hint for the next window (only if it looked right).
      context = previousText && good ? `${context} ${kept.join(" ")}`.trim().slice(-500) : "";
    }

    post({ type: "segments", id, segments, done: i + 1, total: windows.length });
  }

  post({ type: "done", id, language, context });
}

/* ------------------------------------------------------------------ */
/* Reviewing the words (after transcription)                           */
/* ------------------------------------------------------------------ */

let scorer: MaskedScorer | null = null;
/** Set by a "stop-review" message: the review ends and returns what it has checked so far. */
let reviewStopRequested = false;

async function review(id: number, text: string, baseUrl: string, terms: string[], doubts: ReviewDoubt[]) {
  reviewStopRequested = false;
  post({ type: "stage", id, stage: "reviewing" });
  // Free the speech model's memory: the language model needs room (the speech model reloads from cache).
  if (asr) {
    await asr.dispose?.().catch?.(() => undefined);
    asr = null;
    asrKey = "";
  }
  const [words, model] = await Promise.all([
    loadChecker(baseUrl),
    scorer ?? MaskedScorer.load(REVIEW_MODEL, { device: "wasm", dtype: "q8", progress_callback: progressFor(id) }),
  ]);
  scorer = model;
  const items = await reviewText(text, {
    checker: words,
    scorer: model,
    protectedTerms: terms,
    doubts,
    onProgress: (done, total) => post({ type: "review-progress", id, done, total }),
    stop: () => reviewStopRequested,
  });
  post({ type: "reviewed", id, items });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (msg.type === "stop-review") {
    reviewStopRequested = true;
    return;
  }
  try {
    if (msg.type === "transcribe") {
      await transcribe(msg.id, msg.audio, msg.options);
    } else if (msg.type === "diarize") {
      await diarize(msg.id, msg.audio);
    } else if (msg.type === "review") {
      await review(msg.id, msg.text, msg.baseUrl, msg.terms, msg.doubts);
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
