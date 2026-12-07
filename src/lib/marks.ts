/**
 * Words to check after the transcription, shown in red:
 * - "inexistente": the word does not exist in Portuguese (dictionary);
 * - "incerta": the speech AI was unsure of what it heard (low certainty).
 *
 * The AI's doubts are found again in the current text by the word, the word before it and the
 * time of the sentence, so they survive corrections elsewhere in the text; a doubtful word that
 * was corrected (by hand or by the review) is no longer marked.
 */
import { WORD, fold } from "./autocorrect";
import type { Doubt } from "./segment-tools";
import type { SpellResult } from "./spell";
import { PART_HEADER_RE, TIMESTAMP_GLOBAL_RE, stampToSeconds } from "./transcript-format";
import { cleanLine, reviewableWords, snippetAround, type ReviewDoubt } from "./word-review";

/** A doubt and where it was said: audio part and second (within the part) of its sentence. */
export type PlacedDoubt = Doubt & { part: number; seconds: number; end: number };

/** About when a doubtful word is said (its place in the sentence), a second early to hear it in context. */
const listenAt = (d: PlacedDoubt) => Math.max(d.seconds, d.seconds + (d.end - d.seconds) * d.at - 1);

export type Mark = {
  line: number;
  start: number;
  end: number;
  word: string;
  kind: "inexistente" | "incerta";
  part: number;
  /** Second (within the part) to listen from: a little before the word, when known. */
  seconds: number | null;
  /** How sure the speech AI was (0–1), when known. */
  prob: number | null;
  /** Real words it may be instead: dictionary suggestions or other words the AI considered. */
  options: string[];
  snippet: string;
};

/** Time tolerance (seconds) when finding a doubt again: times in the text are whole seconds. */
const SLACK = 1.5;

type Located = { line: number; start: number; end: number; doubt: PlacedDoubt };

/** Finds the AI's doubts in the text (each at most once, in order). */
export function locateDoubts(text: string, doubts: PlacedDoubt[]): Located[] {
  type W = { line: number; start: number; end: number; folded: string; prev: string; before: number; after: number };
  // Words and written times of each part, in order (position = line and column).
  const parts = new Map<number, { words: W[]; stamps: { pos: number; seconds: number }[] }>();
  let part = 0;
  text.split("\n").forEach((line, index) => {
    const header = line.trim().match(PART_HEADER_RE);
    if (header) {
      part = Number(header[1]) - 1;
      return;
    }
    let entry = parts.get(part);
    if (!entry) parts.set(part, (entry = { words: [], stamps: [] }));
    for (const m of line.matchAll(TIMESTAMP_GLOBAL_RE)) {
      entry.stamps.push({ pos: index * 1e6 + m.index!, seconds: stampToSeconds(m[1]!, m[2]!, m[3]) });
    }
    for (const m of cleanLine(line).matchAll(WORD)) {
      const prev = entry.words.at(-1)?.folded ?? "";
      entry.words.push({ line: index, start: m.index!, end: m.index! + m[0].length, folded: fold(m[0]), prev, before: -Infinity, after: Infinity });
    }
  });
  // The last time written before each word and the next one after it (which sentence it can be in).
  for (const { words, stamps } of parts.values()) {
    let s = 0;
    let last = -Infinity;
    for (const w of words) {
      const pos = w.line * 1e6 + w.start;
      while (s < stamps.length && stamps[s]!.pos < pos) last = stamps[s++]!.seconds;
      w.before = last;
      w.after = s < stamps.length ? stamps[s]!.seconds : Infinity;
    }
  }

  const found: Located[] = [];
  const byPart = new Map<number, PlacedDoubt[]>();
  for (const d of doubts) byPart.set(d.part, [...(byPart.get(d.part) ?? []), d]);
  for (const [p, list] of byPart) {
    const words = parts.get(p)?.words ?? [];
    let pointer = 0;
    for (const d of [...list].sort((a, b) => a.seconds - b.seconds)) {
      const target = fold(d.word);
      const before = fold(d.before);
      const fits = (w: W) => w.before <= d.seconds + SLACK && w.after >= d.seconds - SLACK && w.folded === target;
      let hit = -1;
      for (const strict of [true, false]) {
        for (let k = pointer; k < words.length && words[k]!.before <= d.seconds + SLACK; k++) {
          const w = words[k]!;
          if (fits(w) && (!strict || !before || w.prev === before)) {
            hit = k;
            break;
          }
        }
        if (hit >= 0) break;
      }
      if (hit < 0) continue;
      const w = words[hit]!;
      found.push({ line: w.line, start: w.start, end: w.end, doubt: d });
      pointer = hit + 1;
    }
  }
  return found.sort((a, b) => a.line - b.line || a.start - b.start);
}

/** Every word to check in the text, in order. `spell` = dictionary answers for its words. */
export function buildMarks(
  text: string,
  doubts: PlacedDoubt[],
  spell: Map<string, SpellResult>,
  protectedTerms: string[],
): Mark[] {
  const lines = text.split("\n");
  const marks = new Map<string, Mark>();
  const real = (w: string) => spell.get(w)?.ok ?? spell.get(w.toLowerCase())?.ok ?? false;
  for (const { line, start, end, doubt } of locateDoubts(text, doubts)) {
    const word = lines[line]!.slice(start, end);
    marks.set(`${line}:${start}`, {
      line,
      start,
      end,
      word,
      kind: "incerta",
      part: doubt.part,
      seconds: listenAt(doubt),
      prob: doubt.prob,
      options: doubt.alts
        .map((a) => a.word)
        .filter((a) => a.length >= 2 && fold(a) !== fold(word) && real(a))
        .slice(0, 3),
      snippet: snippetAround(cleanLine(lines[line]!), start, end),
    });
  }
  for (const w of reviewableWords(text, protectedTerms, true)) {
    const answer = spell.get(w.word);
    if (!answer || answer.ok) continue;
    // A capitalized word may be a name (not in the dictionary): marked only if it looks like a
    // common word misheard ("a Senhora Confidma" → "confirma").
    if (w.name && !answer.suggestions.length) continue;
    const key = `${w.line}:${w.start}`;
    const doubt = marks.get(key);
    marks.set(key, {
      line: w.line,
      start: w.start,
      end: w.end,
      word: w.word,
      kind: "inexistente",
      part: doubt?.part ?? w.part,
      seconds: doubt?.seconds ?? w.seconds,
      prob: doubt?.prob ?? null,
      options: [...new Set([...(doubt?.options ?? []), ...answer.suggestions])].slice(0, 4),
      snippet: snippetAround(w.clean, w.start, w.end),
    });
  }
  return [...marks.values()].sort((a, b) => a.line - b.line || a.start - b.start);
}

/** The words to ask the dictionary about: those of the text and the AI's other options. */
export function wordsToCheck(text: string, doubts: PlacedDoubt[], protectedTerms: string[]): string[] {
  const out = new Set<string>();
  for (const w of reviewableWords(text, protectedTerms, true)) out.add(w.word);
  for (const d of doubts) for (const a of d.alts) out.add(a.word);
  return [...out];
}

/** The AI's doubts in the text, as the word review needs them. */
export function doubtsForReview(text: string, doubts: PlacedDoubt[]): ReviewDoubt[] {
  const lines = text.split("\n");
  return locateDoubts(text, doubts).map(({ line, start, end, doubt }) => ({
    line,
    start,
    end,
    word: lines[line]!.slice(start, end),
    logprob: doubt.logprob,
    alts: doubt.alts,
  }));
}
