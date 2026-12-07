/**
 * Portuguese spelling check, inside a worker: common words come from a list (fast), anything
 * else is asked to Hunspell with the VERO dictionary (the one used by LibreOffice).
 */
import type { WordChecker } from "./word-review";

/**
 * Fetches a .gz text file. Some servers send it as is, others already unpacked (they mark .gz
 * files as "Content-Encoding: gzip" and the browser unpacks them): the first bytes tell which.
 */
async function fetchGzipText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Não foi possível carregar o dicionário ${url.split("/").pop()} (${res.status}).`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return new TextDecoder().decode(bytes);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).text();
}

let loading: Promise<WordChecker> | null = null;

/** Loads the dictionaries once (`baseUrl` = address of the site, ending in "/"). */
export function loadChecker(baseUrl: string): Promise<WordChecker> {
  loading ??= (async () => {
    const [list, aff, dic, { loadModule }] = await Promise.all([
      fetchGzipText(`${baseUrl}lexico/palavras-pt.tsv.gz`),
      fetchGzipText(`${baseUrl}lexico/pt_BR.aff.gz`),
      fetchGzipText(`${baseUrl}lexico/pt_BR.dic.gz`),
      import("hunspell-asm"),
    ]);
    const known = new Set<string>();
    for (const line of list.split("\n")) {
      if (!line || line.startsWith("#")) continue;
      known.add(line.slice(0, line.indexOf("\t")));
    }
    const factory = await loadModule();
    const encoder = new TextEncoder();
    const hunspell = factory.create(
      factory.mountBuffer(encoder.encode(aff), "pt_BR.aff"),
      factory.mountBuffer(encoder.encode(dic), "pt_BR.dic"),
    );
    return {
      isWord: (word: string) => known.has(word.toLowerCase()) || hunspell.spell(word),
      suggest: (word: string) => hunspell.suggest(word),
    };
  })();
  loading.catch(() => {
    loading = null; // try again next time (e.g. the internet came back)
  });
  return loading;
}
