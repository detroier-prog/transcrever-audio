import type { SpellRequest, SpellResponse, SpellResult } from "./spell.worker";

export type { SpellResult };

let worker: Worker | null = null;
let nextId = 1;
const waiting = new Map<number, { resolve: (r: SpellResult[]) => void; reject: (e: Error) => void }>();
/** Answers already known (the dictionary does not change), so only new words are checked. */
const known = new Map<string, SpellResult>();

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL("./spell.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<SpellResponse>) => {
      const msg = event.data;
      const entry = waiting.get(msg.id);
      waiting.delete(msg.id);
      if (!entry) return;
      if ("error" in msg) entry.reject(new Error(msg.error));
      else entry.resolve(msg.results);
    };
    worker.onerror = (e) => {
      for (const entry of waiting.values()) entry.reject(new Error(e.message || "Falha no verificador de palavras."));
      waiting.clear();
      worker?.terminate();
      worker = null;
    };
  }
  return worker;
}

/** Whether each word exists in Portuguese (and close real words when it does not). */
export async function checkWords(words: string[]): Promise<Map<string, SpellResult>> {
  const missing = [...new Set(words)].filter((w) => !known.has(w));
  if (missing.length) {
    const id = nextId++;
    const baseUrl = new URL(import.meta.env.BASE_URL, window.location.href).href;
    const results = await new Promise<SpellResult[]>((resolve, reject) => {
      waiting.set(id, { resolve, reject });
      getWorker().postMessage({ id, baseUrl, words: missing } satisfies SpellRequest);
    });
    for (const r of results) known.set(r.word, r);
  }
  return new Map(words.map((w) => [w, known.get(w)!]));
}
