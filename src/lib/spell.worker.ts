/// <reference lib="webworker" />
/**
 * Checks which words do not exist in Portuguese, apart from the transcriber (so it never
 * interrupts a transcription). Used to show those words in red.
 */
import { loadChecker } from "./spell-checker";
import { closeEnough } from "./word-review";

declare const self: DedicatedWorkerGlobalScope;

export type SpellRequest = { id: number; baseUrl: string; words: string[] };
export type SpellResult = { word: string; ok: boolean; suggestions: string[] };
export type SpellResponse = { id: number; results: SpellResult[] } | { id: number; error: string };

self.onmessage = async (event: MessageEvent<SpellRequest>) => {
  const { id, baseUrl, words } = event.data;
  try {
    const checker = await loadChecker(baseUrl);
    const results = words.map((word): SpellResult => {
      const lower = word.toLowerCase();
      if (checker.isWord(word) || checker.isWord(lower)) return { word, ok: true, suggestions: [] };
      const suggestions = [
        ...new Set(
          checker
            .suggest(lower)
            .filter((s) => !/\s/.test(s) && s.toLowerCase() !== lower && closeEnough(lower, s) && checker.isWord(s)),
        ),
      ].slice(0, 4);
      return { word, ok: false, suggestions };
    });
    self.postMessage({ id, results } satisfies SpellResponse);
  } catch (e) {
    self.postMessage({ id, error: e instanceof Error ? e.message : String(e) } satisfies SpellResponse);
  }
};
