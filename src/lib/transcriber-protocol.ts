import type { SpeakerProfile } from "./speakers";
import type { Segment } from "./transcript-format";
import type { ReviewDoubt, ReviewItem } from "./word-review";

export type { SpeakerProfile };

export type ModelKey = "base" | "small" | "turbo";
export type Device = "webgpu" | "wasm";

export const MODELS: Record<
  ModelKey,
  {
    id: string;
    label: string;
    hint: string;
    size: Record<Device, string>;
    needsWebGPU?: boolean;
    /**
     * Whether the end of the previous text is given as a hint for the next window. It helps the
     * smaller models keep whole sentences; in tests it made the largest one slightly less faithful
     * to spontaneous speech, so that one hears each window on its own.
     */
    previousText: boolean;
  }
> = {
  base: {
    id: "onnx-community/whisper-base",
    label: "Rápida",
    hint: "mais leve; boa para áudios limpos",
    size: { webgpu: "≈ 210 MB", wasm: "≈ 80 MB" },
    previousText: true,
  },
  small: {
    id: "onnx-community/whisper-small",
    label: "Equilibrada",
    hint: "recomendada para português",
    size: { webgpu: "≈ 410 MB", wasm: "≈ 250 MB" },
    previousText: true,
  },
  turbo: {
    id: "onnx-community/whisper-large-v3-turbo",
    label: "Máxima",
    hint: "melhor precisão; exige placa de vídeo (WebGPU)",
    size: { webgpu: "≈ 1,6 GB", wasm: "—" },
    needsWebGPU: true,
    previousText: false,
  },
};

export type Dtypes = { encoder_model: string; decoder_model_merged: string };

/**
 * Number precision of each part of the model. On the graphics card the part that writes the text
 * (decoder) runs in 4 bits: in tests with Portuguese audio, 16 bits gave no better transcriptions
 * and would mean a new download; the part that listens (encoder) needs more precision.
 */
export function modelDtypes(model: ModelKey, device: Device, fp16: boolean): Dtypes {
  if (device === "wasm") return { encoder_model: "q8", decoder_model_merged: "q8" };
  return { encoder_model: fp16 && model !== "base" ? "fp16" : "fp32", decoder_model_merged: "q4" };
}

/** Names of the model files downloaded for these precisions. */
export function modelFiles(dtypes: Dtypes): string[] {
  const suffix = (dtype: string) => (dtype === "fp32" ? "" : dtype === "q8" ? "_quantized" : `_${dtype}`);
  return Object.entries(dtypes).map(([part, dtype]) => `${part}${suffix(dtype)}.onnx`);
}

/** Finds when each voice speaks, in 10-second windows. */
export const SEGMENTATION_MODEL = "onnx-community/pyannote-segmentation-3.0";
/** Turns a stretch of speech into a "voiceprint", so voices can be recognized across the whole file. */
export const VOICEPRINT_MODELS = [
  "onnx-community/wespeaker-voxceleb-resnet34-LM",
  "Xenova/wespeaker-voxceleb-resnet34-LM",
];

/** Someone speaking, found by the voice detector. `voice` points to its voiceprint (-1 = too short). */
export type VoiceTurn = { start: number; end: number; voice: number; local?: number };
/** Someone speaking, with the final speaker number. */
export type SpeakerTurn = { start: number; end: number; speaker: number };

export type TranscribeOptions = {
  model: ModelKey;
  device: Device;
  /** Whether the GPU supports 16-bit floats (smaller, faster models). */
  fp16: boolean;
  /** Whisper language code (e.g. "pt"), or "auto" to detect it. */
  language: string;
  /** Who speaks when (speaker identification on), in seconds from the start of the audio. */
  turns?: SpeakerTurn[];
  /** Names and terms that appear in the audio, typed by the user (helps spelling). */
  vocabulary?: string;
  /** End of the previous part's text, so the next part continues naturally. */
  context?: string;
};

export type Stage = "loading" | "diarizing" | "grouping" | "detecting" | "transcribing" | "reviewing";

/** "Fill in the blank" language model that judges whether a word makes sense in its sentence. */
export const REVIEW_MODEL = "Xenova/xlm-roberta-base";

export type WorkerRequest =
  | { type: "transcribe"; id: number; audio: Float32Array; options: TranscribeOptions }
  | { type: "diarize"; id: number; audio: Float32Array }
  | {
      type: "cluster";
      id: number;
      embeddings: Float32Array[];
      durations: number[];
      numSpeakers: number | null;
      registry: SpeakerProfile[];
    }
  | { type: "stop-review"; id: number }
  | {
      type: "review";
      id: number;
      text: string;
      /** Address of the site, to fetch the dictionary files. */
      baseUrl: string;
      /** Names and terms of the context: never changed. */
      terms: string[];
      /** Words the speech AI was unsure of, with the other words it considered. */
      doubts: ReviewDoubt[];
    };

export type WorkerEvent =
  | { type: "stage"; id: number; stage: Stage }
  | { type: "download"; id: number; file: string; loaded: number; total: number; done?: boolean }
  | { type: "device"; id: number; device: Device }
  | { type: "language"; id: number; language: string }
  | { type: "partial"; id: number; start: number; text: string }
  | { type: "segments"; id: number; segments: Segment[]; done: number; total: number }
  | { type: "done"; id: number; language: string; context: string }
  | { type: "diarize-progress"; id: number; done: number; total: number }
  | {
      type: "diarized";
      id: number;
      turns: VoiceTurn[];
      embeddings: Float32Array[];
      durations: number[];
      /** False when the voiceprint model could not be loaded (speakers numbered per part). */
      voiceprints: boolean;
    }
  | { type: "clustered"; id: number; labels: number[]; registry: SpeakerProfile[] }
  | { type: "review-progress"; id: number; done: number; total: number }
  | { type: "reviewed"; id: number; items: ReviewItem[] }
  | { type: "error"; id: number; message: string };
