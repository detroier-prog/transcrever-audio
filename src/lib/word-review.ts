/**
 * Review of the words in a transcript, after transcription:
 *
 * - "inexistente": a word that does not exist in Portuguese ("depoimeto") is replaced by the
 *   closest real word ("depoimento") when one clearly fits the sentence;
 * - "contexto": a real word that does not make sense there ("a seção da Câmara") is replaced by
 *   a word that sounds the same and fits ("sessão") when the language model is clearly surer;
 * - "verificar": a word that does not exist and has no safe replacement is only pointed out.
 *
 * Every change is reported with its time in the audio, for the user to check and undo. Times,
 * speaker labels, names and terms of the context are never changed.
 *
 * The spelling checker and the language model are passed in (see the worker), so this logic
 * can be tested without them.
 */
import { PROTECTED, WORD, fold } from "./autocorrect";
import { confusableWith } from "./confusions";
import { PART_HEADER_RE, TIMESTAMP_GLOBAL_RE, stampToSeconds } from "./transcript-format";

export type ReviewKind = "inexistente" | "contexto" | "verificar";

export type ReviewItem = {
  /** Unique id (used to undo it). */
  key: string;
  /** Line of the transcript and position of the word in it (characters). */
  line: number;
  start: number;
  end: number;
  from: string;
  /** Replacement, or null when the word is only pointed out. */
  to: string | null;
  kind: ReviewKind;
  /** Audio part and second (within the part) where the sentence starts. */
  part: number;
  seconds: number | null;
  /** A few words around it, for the report. */
  snippet: string;
};

export interface WordChecker {
  isWord(word: string): boolean;
  suggest(word: string): string[];
}

export interface ContextScorer {
  /** Higher = fits better. One score per candidate, in order. */
  score(left: string, candidates: string[], right: string): Promise<number[]>;
}

/**
 * How much surer the language model must be before a real word is swapped. Chosen on a test set
 * of hearing sentences: every real mistake scored above it except one borderline case, and no
 * correct sentence did — wrongly changing a correct word is worse than missing a mistake.
 */
export const CONTEXT_MARGIN = 1.0;
/** A word that does not exist only needs a replacement that fits better than it. */
export const NONWORD_MARGIN = 0.5;

/**
 * Very common words of the confusion list: checked last, so that a review stopped early has
 * already covered words that do not exist and the rarer (and more telling) swaps.
 */
const FREQUENT = new Set(["mas", "mais", "sem", "cem", "houve", "ouve", "auto", "alto", "autos", "altos", "mal", "mau", "sede", "cede"]);
const priority = (c: { kind: string; word: string }) =>
  c.kind === "inexistente" ? 0 : FREQUENT.has(c.word.toLowerCase()) ? 2 : 1;

function editDistance(a: string, b: string): number {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[b.length]!;
}

/** Suggestions must look like the word that was heard (no "recognização" → "criogenização"). */
function closeEnough(word: string, candidate: string): boolean {
  const a = fold(word);
  const b = fold(candidate);
  return editDistance(a, b) <= (a.length <= 4 ? 1 : 2);
}

const matchCase = (original: string, word: string) =>
  original[0] && original[0] !== original[0].toLowerCase() ? word[0]!.toUpperCase() + word.slice(1) : word;

type Candidate = {
  line: number;
  start: number;
  end: number;
  word: string;
  options: string[];
  kind: "inexistente" | "contexto";
  left: string;
  right: string;
  part: number;
  seconds: number | null;
};

/** The line with times, part headers and speaker labels blanked out (same length, positions kept). */
function cleanLine(line: string): string {
  return line.replace(new RegExp(PROTECTED.source, "gm"), (m) => " ".repeat(m.length));
}

function snippetAround(clean: string, start: number, end: number): string {
  const before = clean.slice(0, start).trim().split(/\s+/).slice(-5).join(" ");
  const after = clean.slice(end).trim().split(/\s+/).slice(0, 5).join(" ");
  return `${before ? "…" + before + " " : ""}«${clean.slice(start, end)}»${after ? " " + after + "…" : ""}`;
}

/** Finds the words to look at and what each could be replaced by. */
export function findCandidates(text: string, checker: WordChecker, protectedTerms: string[]): {
  candidates: Candidate[];
  unknown: ReviewItem[];
} {
  const keep = new Set<string>();
  for (const term of protectedTerms) for (const w of term.split(/\s+/)) if (w) keep.add(fold(w));

  const candidates: Candidate[] = [];
  const unknown: ReviewItem[] = [];
  let part = 0;
  text.split("\n").forEach((line, index) => {
    const header = line.trim().match(PART_HEADER_RE);
    if (header) {
      part = Number(header[1]) - 1;
      return;
    }
    if (!line.trim()) return;
    const clean = cleanLine(line);
    const stamps = [...line.matchAll(TIMESTAMP_GLOBAL_RE)].map((m) => ({
      at: m.index!,
      seconds: stampToSeconds(m[1]!, m[2]!, m[3]),
    }));

    for (const m of clean.matchAll(WORD)) {
      const word = m[0];
      const start = m.index!;
      const end = start + word.length;
      if (/\d/.test(word) || word.length < 2) continue;
      if (word.length >= 2 && word === word.toUpperCase()) continue; // acronym
      if (keep.has(fold(word))) continue; // a name or term from the context
      const before = clean.slice(0, start).trimEnd();
      const sentenceStart = !before || /[.!?…:]["”')\]]*$/.test(before);
      if (!sentenceStart && word[0] !== word[0]!.toLowerCase()) continue; // proper noun

      const lower = word.toLowerCase();
      const seconds = [...stamps].reverse().find((s) => s.at < start)?.seconds ?? null;
      const left = clean.slice(0, start).replace(/\s+/g, " ").trim().slice(-160);
      const right = clean.slice(end).replace(/\s+/g, " ").trim().slice(0, 100);

      if (!checker.isWord(word) && !checker.isWord(lower)) {
        const options = [
          ...new Set(
            checker
              .suggest(lower)
              .filter((s) => !/\s/.test(s) && s.toLowerCase() !== lower && closeEnough(lower, s) && checker.isWord(s)),
          ),
        ].slice(0, 5);
        if (options.length) {
          candidates.push({ line: index, start, end, word, options, kind: "inexistente", left, right, part, seconds });
        } else {
          unknown.push({
            key: `${index}:${start}:${word}`,
            line: index,
            start,
            end,
            from: word,
            to: null,
            kind: "verificar",
            part,
            seconds,
            snippet: snippetAround(clean, start, end),
          });
        }
        continue;
      }
      const group = confusableWith(lower);
      if (group) {
        candidates.push({
          line: index,
          start,
          end,
          word,
          options: group.filter((g) => g !== lower),
          kind: "contexto",
          left,
          right,
          part,
          seconds,
        });
      }
    }
  });
  return { candidates, unknown };
}

/**
 * Reviews the transcript. `onProgress(done, total)` reports the words already judged;
 * `stop()` returning true ends the review early (results so far are returned).
 */
export async function reviewText(
  text: string,
  {
    checker,
    scorer,
    protectedTerms = [],
    onProgress,
    stop,
  }: {
    checker: WordChecker;
    scorer: ContextScorer;
    protectedTerms?: string[];
    onProgress?: (done: number, total: number) => void;
    stop?: () => boolean;
  },
): Promise<ReviewItem[]> {
  const found = findCandidates(text, checker, protectedTerms);
  const unknown = found.unknown;
  const candidates = [...found.candidates].sort((a, b) => priority(a) - priority(b));
  const lines = text.split("\n");
  const items: ReviewItem[] = [...unknown];
  onProgress?.(0, candidates.length);

  for (let i = 0; i < candidates.length; i++) {
    // Give the worker a chance to read messages (such as "stop") between words.
    await new Promise((resolve) => setTimeout(resolve, 0));
    if (stop?.()) break;
    const c = candidates[i]!;
    const options = c.options.map((o) => matchCase(c.word, o));
    const scores = await scorer.score(c.left, [c.word, ...options], c.right);
    let best = 1;
    for (let k = 2; k < scores.length; k++) if (scores[k]! > scores[best]!) best = k;
    const gain = scores[best]! - scores[0]!;
    const margin = c.kind === "inexistente" ? NONWORD_MARGIN : CONTEXT_MARGIN;
    const snippet = snippetAround(cleanLine(lines[c.line]!), c.start, c.end);
    const base = { line: c.line, start: c.start, end: c.end, from: c.word, part: c.part, seconds: c.seconds, snippet };
    if (Number.isFinite(gain) && gain >= margin) {
      items.push({ ...base, key: `${c.line}:${c.start}:${c.word}`, to: options[best - 1]!, kind: c.kind });
    } else if (c.kind === "inexistente") {
      items.push({ ...base, key: `${c.line}:${c.start}:${c.word}`, to: null, kind: "verificar" });
    }
    onProgress?.(i + 1, candidates.length);
  }
  return items.sort((a, b) => a.line - b.line || a.start - b.start);
}

/**
 * Applies the review's replacements (except the undone ones) to the text. If the text moved a
 * little since the review (e.g. another correction was undone), the word is looked for nearby
 * on the same line; if it is gone, that replacement is skipped.
 */
export function applyReview(text: string, items: ReviewItem[], undone: Set<string> = new Set()): string {
  const lines = text.split("\n");
  const byLine = new Map<number, ReviewItem[]>();
  for (const item of items) {
    if (!item.to || undone.has(item.key)) continue;
    byLine.set(item.line, [...(byLine.get(item.line) ?? []), item]);
  }
  for (const [index, list] of byLine) {
    let line = lines[index];
    if (line === undefined) continue;
    for (const item of [...list].sort((a, b) => b.start - a.start)) {
      let at: number = line.slice(item.start, item.end) === item.from ? item.start : -1;
      if (at < 0) {
        let bestDistance = Infinity;
        for (const m of line.matchAll(WORD)) {
          if (m[0] === item.from && Math.abs(m.index! - item.start) < bestDistance) {
            bestDistance = Math.abs(m.index! - item.start);
            at = m.index!;
          }
        }
      }
      if (at >= 0) line = line.slice(0, at) + item.to + line.slice(at + item.from.length);
    }
    lines[index] = line;
  }
  return lines.join("\n");
}
