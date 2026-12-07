import type { Segment } from "./transcript-format";
import type { ReviewDoubt, ReviewItem } from "./word-review";
import {
  MODELS,
  modelDtypes,
  modelFiles,
  type Device,
  type ModelKey,
  type SpeakerProfile,
  type Stage,
  type TranscribeOptions,
  type VoiceTurn,
  type WorkerEvent,
  type WorkerRequest,
} from "./transcriber-protocol";

export { MODELS, type Device, type ModelKey, type SpeakerProfile, type Stage, type VoiceTurn };
export type { SpeakerTurn } from "./transcriber-protocol";

export type Capabilities = { webgpu: boolean; fp16: boolean };

let capabilitiesPromise: Promise<Capabilities> | null = null;

/** Whether this browser can run the AI on the graphics card (much faster). */
export function detectCapabilities(): Promise<Capabilities> {
  capabilitiesPromise ??= (async () => {
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
      if (!gpu) return { webgpu: false, fp16: false };
      const adapter = await gpu.requestAdapter();
      if (!adapter) return { webgpu: false, fp16: false };
      return { webgpu: true, fp16: adapter.features.has("shader-f16") };
    } catch {
      return { webgpu: false, fp16: false };
    }
  })();
  return capabilitiesPromise;
}

/** Whether the files this browser will use for a model were already downloaded into its cache. */
export async function isModelCached(model: ModelKey, caps: Capabilities | null): Promise<boolean> {
  try {
    if (typeof caches === "undefined") return false;
    const cache = await caches.open("transformers-cache");
    const urls = (await cache.keys()).map((req) => req.url);
    const prefix = `/${MODELS[model].id}/`;
    if (!caps) return urls.some((url) => url.includes(prefix) && url.includes(".onnx"));
    const files = modelFiles(modelDtypes(model, caps.webgpu ? "webgpu" : "wasm", caps.fp16));
    return files.every((file) => urls.some((url) => url.includes(prefix) && url.endsWith(`/${file}`)));
  } catch {
    return false;
  }
}

export type TranscribeCallbacks = {
  onStage?: (stage: Stage) => void;
  onDownload?: (loaded: number, total: number) => void;
  onDevice?: (device: Device) => void;
  onLanguage?: (language: string) => void;
  /** All finished segments so far, plus the text being recognized right now. */
  onUpdate?: (segments: Segment[], partial: { start: number; text: string } | null) => void;
  /** Work done in the current step (windows of audio). */
  onProgress?: (done: number, total: number) => void;
};

export type DiarizeResult = {
  turns: VoiceTurn[];
  embeddings: Float32Array[];
  durations: number[];
  voiceprints: boolean;
};

export class TranscriptionCancelled extends Error {
  constructor() {
    super("Transcrição interrompida.");
  }
}

type Request = WorkerRequest extends infer R ? (R extends { id: number } ? Omit<R, "id"> : never) : never;

class TranscriberClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private active: { id: number; reject: (e: Error) => void } | null = null;

  private getWorker() {
    if (!this.worker) {
      this.worker = new Worker(new URL("./transcriber.worker.ts", import.meta.url), { type: "module" });
    }
    return this.worker;
  }

  /**
   * Sends one request to the worker and relays its events until `settle` returns a result.
   * Only one request runs at a time.
   */
  private run<T>(
    request: Request,
    transfer: Transferable[],
    callbacks: TranscribeCallbacks,
    settle: (msg: WorkerEvent) => { value: T } | undefined,
  ): Promise<T> {
    if (this.active) this.cancel();
    const worker = this.getWorker();
    const id = this.nextId++;
    const downloads = new Map<string, { loaded: number; total: number }>();

    return new Promise<T>((resolve, reject) => {
      this.active = { id, reject };

      const finish = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        if (this.active?.id === id) this.active = null;
      };

      const onError = (e: ErrorEvent) => {
        finish();
        this.dropWorker();
        reject(new Error(e.message || "O transcritor parou de funcionar. Recarregue a página e tente de novo."));
      };

      const onMessage = (event: MessageEvent<WorkerEvent>) => {
        const msg = event.data;
        if (msg.id !== id) return;
        switch (msg.type) {
          case "stage":
            callbacks.onStage?.(msg.stage);
            return;
          case "download": {
            const current = downloads.get(msg.file);
            if (msg.done) {
              if (current) downloads.set(msg.file, { loaded: current.total, total: current.total });
            } else {
              downloads.set(msg.file, { loaded: msg.loaded, total: msg.total });
            }
            let loaded = 0;
            let total = 0;
            for (const d of downloads.values()) {
              loaded += d.loaded;
              total += d.total;
            }
            callbacks.onDownload?.(loaded, total);
            return;
          }
          case "device":
            callbacks.onDevice?.(msg.device);
            return;
          case "language":
            callbacks.onLanguage?.(msg.language);
            return;
          case "diarize-progress":
          case "review-progress":
            callbacks.onProgress?.(msg.done, msg.total);
            return;
          case "error":
            finish();
            reject(new Error(friendlyError(msg.message)));
            return;
        }
        const result = settle(msg);
        if (result) {
          finish();
          resolve(result.value);
        }
      };

      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);
      worker.postMessage({ ...request, id }, transfer);
    });
  }

  /** Transcribes 16 kHz mono audio. Times in the result are seconds from the start of `audio`. */
  transcribe(
    audio: Float32Array,
    options: TranscribeOptions,
    callbacks: TranscribeCallbacks = {},
  ): Promise<{ segments: Segment[]; language: string; context: string }> {
    const segments: Segment[] = [];
    const copy = audio.slice(); // the caller keeps its own audio
    return this.run({ type: "transcribe", audio: copy, options }, [copy.buffer], callbacks, (msg) => {
      if (msg.type === "partial") {
        callbacks.onUpdate?.(segments, { start: msg.start, text: msg.text });
      } else if (msg.type === "segments") {
        segments.push(...msg.segments);
        callbacks.onUpdate?.(segments, null);
        callbacks.onProgress?.(msg.done, msg.total);
      } else if (msg.type === "done") {
        return { value: { segments, language: msg.language, context: msg.context } };
      }
      return undefined;
    });
  }

  /** Finds who speaks when in 16 kHz mono audio and takes a voiceprint of each voice. */
  diarize(audio: Float32Array, callbacks: TranscribeCallbacks = {}): Promise<DiarizeResult> {
    const copy = audio.slice();
    return this.run({ type: "diarize", audio: copy }, [copy.buffer], callbacks, (msg) =>
      msg.type === "diarized"
        ? {
            value: {
              turns: msg.turns,
              embeddings: msg.embeddings,
              durations: msg.durations,
              voiceprints: msg.voiceprints,
            },
          }
        : undefined,
    );
  }

  /** Groups voiceprints from all parts into speakers (Falante 1, 2…), reusing known voices. */
  cluster(
    embeddings: Float32Array[],
    durations: number[],
    numSpeakers: number | null,
    registry: SpeakerProfile[],
  ): Promise<{ labels: number[]; registry: SpeakerProfile[] }> {
    return this.run(
      { type: "cluster", embeddings, durations, numSpeakers, registry },
      [],
      {},
      (msg) => (msg.type === "clustered" ? { value: { labels: msg.labels, registry: msg.registry } } : undefined),
    );
  }

  /**
   * Reviews the words of the transcript: words that do not exist or do not make sense in the
   * sentence. Returns the changes and the words to check (nothing is applied here).
   */
  review(
    text: string,
    terms: string[],
    doubts: ReviewDoubt[],
    callbacks: TranscribeCallbacks = {},
  ): Promise<ReviewItem[]> {
    const baseUrl = new URL(import.meta.env.BASE_URL, window.location.href).href;
    return this.run({ type: "review", text, baseUrl, terms, doubts }, [], callbacks, (msg) =>
      msg.type === "reviewed" ? { value: msg.items } : undefined,
    );
  }

  /** Ends a running word review early; it still returns what it has checked so far. */
  stopReview() {
    this.worker?.postMessage({ type: "stop-review", id: 0 });
  }

  /** Stops the current work immediately (the models are reloaded from cache next time). */
  cancel() {
    const active = this.active;
    this.active = null;
    this.dropWorker();
    active?.reject(new TranscriptionCancelled());
  }

  private dropWorker() {
    this.worker?.terminate();
    this.worker = null;
  }
}

/** A clear explanation, followed by the original error so the user can report it precisely. */
function friendlyError(message: string) {
  const detail = message.trim().slice(0, 300);
  let friendly = "";
  if (/Failed to fetch|NetworkError|net::|ERR_|Load failed|network/i.test(message)) {
    friendly =
      "Não foi possível baixar o modelo de IA. Verifique a internet. Redes de empresas e órgãos públicos às vezes " +
      "bloqueiam o site huggingface.co, de onde o modelo é baixado — tente outra rede (ex.: o 4G do celular).";
  } else if (/memory|OOM|allocation|out of bounds|Aborted\(/i.test(message)) {
    friendly = "Faltou memória para transcrever. Feche outras abas, escolha a qualidade Rápida ou use partes menores.";
  } else if (/404|not found|could not locate|Unsupported model/i.test(message)) {
    friendly = "Um arquivo do modelo de IA não foi encontrado. Tente outra qualidade de transcrição.";
  }
  if (!friendly) return detail || "Erro ao transcrever o áudio.";
  return `${friendly}\nDetalhe técnico: ${detail}`;
}

export const transcriber = new TranscriberClient();
