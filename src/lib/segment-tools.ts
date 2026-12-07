/**
 * Pure helpers that turn the AI's raw output into clean, correctly attributed sentences.
 * No imports, so they run in the worker and can be unit-tested in Node.
 */

export type RawSegment = { start: number; end: number; text: string };
export type SpeakerTurn = { start: number; end: number; speaker: number };
export type AttributedSegment = RawSegment & { speaker?: number };

/* ------------------------------------------------------------------ */
/* Whisper tokens → timed sentences                                    */
/* ------------------------------------------------------------------ */

/**
 * Whisper writes `<|0.00|> text <|2.40|><|2.40|> more text <|5.00|>`.
 * Turns that into segments; `decode` converts text tokens into a string.
 */
export function parseTimestampedTokens(
  tokens: number[],
  timestampBegin: number,
  eos: number,
  decode: (ids: number[]) => string,
  timePrecision = 0.02,
): RawSegment[] {
  const segments: RawSegment[] = [];
  let start: number | null = null;
  let text: number[] = [];
  for (const t of tokens) {
    if (t === eos) break;
    if (t >= timestampBegin) {
      const time = (t - timestampBegin) * timePrecision;
      if (start === null || text.length === 0) {
        start = time;
      } else {
        segments.push({ start, end: time, text: decode(text) });
        start = null;
        text = [];
      }
    } else {
      text.push(t);
    }
  }
  if (text.length > 0) segments.push({ start: start ?? 0, end: Number.NaN, text: decode(text) });
  return segments.map((s) => ({ ...s, text: s.text.trim() })).filter((s) => s.text.length > 0);
}

/**
 * Decides how much of a 30-second chunk Whisper really finished (same rule as OpenAI's Whisper).
 *
 * - If the text ends with a closed sentence (`… texto<|9.00|>`), the whole chunk is done.
 * - If the last sentence was cut off (`<|5.00|><|5.00|> B C D` with no closing time), only the
 *   audio up to the last complete sentence (5.00 s) is done: the rest must be heard again, from
 *   that point, so the cut-off sentence is recognized with all of its audio.
 *
 * Returns the tokens to keep and where the finished part ends (null = the whole chunk).
 */
export function finishedPart(
  tokens: number[],
  timestampBegin: number,
  timePrecision = 0.02,
): { keep: number[]; seconds: number | null } {
  const n = tokens.length;
  const isTime = tokens.map((t) => t >= timestampBegin);
  const closedEnding = n >= 2 && isTime[n - 1]! && !isTime[n - 2]!;
  let lastBoundary = -1;
  for (let i = 1; i < n; i++) if (isTime[i - 1] && isTime[i]) lastBoundary = i;
  if (lastBoundary < 0 || closedEnding) return { keep: tokens, seconds: null };
  return {
    keep: tokens.slice(0, lastBoundary),
    seconds: (tokens[lastBoundary - 1]! - timestampBegin) * timePrecision,
  };
}

/* ------------------------------------------------------------------ */
/* Clean-up of common recognition glitches                             */
/* ------------------------------------------------------------------ */

/** Phrases Whisper is known to "hear" in silence or music (they come from subtitle credits). */
export const HALLUCINATIONS = [
  /amara\.org/i,
  /legendas?\s+(?:pela|da)\s+comunidade/i,
  /adriana\s+zanotto/i,
  /subt[ií]tulos\s+(?:realizados|por)/i,
  /sous-titres\s+r[ée]alis[ée]s/i,
  /^\s*[[(]?\s*(?:m[úu]sica|music|aplausos|risos)\s*[\])]?\s*$/i,
  /^[\s.♪…-]*$/,
];

const normalizeWords = (s: string) =>
  s
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();

/**
 * How many times in a row a group of `n` words must repeat to be treated as a loop of the AI.
 * People do repeat themselves ("não, não, não"), so short groups need many repetitions;
 * a whole phrase said three times in a row is almost always the AI stuck in a loop.
 */
const LOOP_REPEATS = (n: number) => (n === 1 ? 6 : n === 2 ? 4 : 3);

/** Collapses runaway loops like "e aí e aí e aí e aí e aí". */
export function collapseRepeats(text: string): string {
  let words = text.split(/\s+/).filter(Boolean);
  if (words.length < 8) return text;
  const norm = (w: string) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  for (let n = 1; n <= 8; n++) {
    const out: string[] = [];
    let i = 0;
    while (i < words.length) {
      let reps = 1;
      while (i + (reps + 1) * n <= words.length) {
        let same = true;
        for (let k = 0; k < n; k++) {
          if (norm(words[i + k]!) !== norm(words[i + reps * n + k]!)) {
            same = false;
            break;
          }
        }
        if (!same) break;
        reps++;
      }
      if (reps >= LOOP_REPEATS(n)) {
        out.push(...words.slice(i, i + n));
        i += reps * n;
      } else {
        out.push(words[i]!);
        i++;
      }
    }
    words = out;
  }
  return words.join(" ");
}

/**
 * True when the AI just repeated the hint it was given instead of listening. People DO repeat
 * what was just said ("O Onze que ia sair para a faculdade?" — "O Onze que ia sair para a
 * faculdade."), so only a copy of the list of names/terms typed by the user, or a long copy
 * (12+ words) of the previous text, is treated as an echo.
 */
export function isHintEcho(text: string, vocabulary: string, context: string): boolean {
  const t = normalizeWords(text);
  if (t.length < 12) return false;
  if (vocabulary && normalizeWords(vocabulary).includes(t)) return true;
  return t.split(" ").length >= 12 && !!context && normalizeWords(context).includes(t);
}

/** Same sentence, ignoring case, accents and punctuation. */
export function sameSentence(a: string, b: string): boolean {
  return normalizeWords(a) === normalizeWords(b);
}

/** Number of letters/digits (used to tell a real repeated sentence from a short "Sim."). */
export function sentenceLength(text: string): number {
  return normalizeWords(text).replace(/ /g, "").length;
}

/** Share of the text that is repeated (similar to Whisper's "compression ratio" check). */
export function repetitionScore(text: string): number {
  const words = normalizeWords(text).split(" ").filter(Boolean);
  if (words.length < 12) return 0;
  const seen = new Set<string>();
  let repeated = 0;
  for (let i = 0; i + 3 <= words.length; i++) {
    const gram = words.slice(i, i + 3).join(" ");
    if (seen.has(gram)) repeated++;
    seen.add(gram);
  }
  return repeated / Math.max(1, words.length - 2);
}

/* ------------------------------------------------------------------ */
/* Who said it                                                         */
/* ------------------------------------------------------------------ */

function speakerTimes(turns: SpeakerTurn[], start: number, end: number) {
  const times = new Map<number, { total: number; first: number; last: number }>();
  for (const t of turns) {
    const a = Math.max(start, t.start);
    const b = Math.min(end, t.end);
    if (b <= a) continue;
    const cur = times.get(t.speaker) ?? { total: 0, first: a, last: b };
    cur.total += b - a;
    cur.first = Math.min(cur.first, a);
    cur.last = Math.max(cur.last, b);
    times.set(t.speaker, cur);
  }
  return times;
}

/** Speaker who talks the most during [start, end]; the nearest one (≤ 1 s away) if nobody does. */
export function dominantSpeaker(turns: SpeakerTurn[], start: number, end: number): number | undefined {
  let best: number | undefined;
  let bestTime = 0;
  for (const [speaker, t] of speakerTimes(turns, start, end)) {
    if (t.total > bestTime) {
      best = speaker;
      bestTime = t.total;
    }
  }
  if (best !== undefined) return best;
  let distance = 1;
  for (const t of turns) {
    const d = Math.max(t.start - end, start - t.end);
    if (d < distance) {
      distance = d;
      best = t.speaker;
    }
  }
  return best;
}

/** Position in `text` (index after a punctuation mark + space) closest to `target`, or -1. */
function findBreak(text: string, target: number, pattern: RegExp, tolerance: number): number {
  let best = -1;
  let bestDistance = Infinity;
  for (const m of text.matchAll(pattern)) {
    const pos = m.index! + m[0].length;
    if (pos <= 0 || pos >= text.length) continue;
    const d = Math.abs(pos - target);
    if (d < bestDistance && d <= tolerance) {
      best = pos;
      bestDistance = d;
    }
  }
  return best;
}

/**
 * Gives each sentence to the person who said it. When two people speak inside one segment
 * ("Tudo bem? — Tudo ótimo."), the text is split at the punctuation closest to the moment
 * the voice changes.
 */
export function attributeSpeakers(segment: RawSegment, turns: SpeakerTurn[], depth = 0): AttributedSegment[] {
  const { start, end, text } = segment;
  const duration = end - start;
  const times = speakerTimes(turns, start, end);
  const ranked = [...times.entries()].sort((a, b) => b[1].total - a[1].total);

  if (ranked.length >= 2 && depth < 3 && duration > 1.5) {
    const [, a] = ranked[0]!;
    const [, b] = ranked[1]!;
    const minor = Math.min(a.total, b.total);
    if (minor >= 0.8 && minor / duration >= 0.25) {
      // The change happens where the second voice starts (or where the first one stops).
      const firstSpeaker = a.first <= b.first ? ranked[0]! : ranked[1]!;
      const secondSpeaker = firstSpeaker === ranked[0] ? ranked[1]! : ranked[0]!;
      const change = Math.max(start, Math.min(end, (firstSpeaker[1].last + secondSpeaker[1].first) / 2));
      const target = Math.round(((change - start) / duration) * text.length);
      let pos = findBreak(text, target, /[.!?…]["”')\]]*\s+/g, text.length * 0.3);
      if (pos < 0) pos = findBreak(text, target, /[,;:—–-]\s+/g, text.length * 0.2);
      if (pos > 0) {
        const cut = start + (pos / text.length) * duration;
        const left = { start, end: cut, text: text.slice(0, pos).trim() };
        const right = { start: cut, end, text: text.slice(pos).trim() };
        if (left.text && right.text) {
          return [...attributeSpeakers(left, turns, depth + 1), ...attributeSpeakers(right, turns, depth + 1)];
        }
      }
    }
  }
  return [{ start, end, text, speaker: dominantSpeaker(turns, start, Math.max(start + 0.2, end)) }];
}

/* ------------------------------------------------------------------ */
/* A time for every sentence                                           */
/* ------------------------------------------------------------------ */

/** Sentence boundaries: after . ! ? … when the next sentence starts with a capital, digit or quote. */
const SENTENCE_BREAK = /[.!?…]["”')\]]*\s+(?=["“(]?[\p{Lu}\d])/gu;

/**
 * Whisper sometimes returns one long chunk with several sentences (more often when given a
 * hint). Splits it into sentences and estimates when each one starts: in proportion to its
 * length, then moved to the nearest moment the voice starts again after a pause (`onsets`,
 * seconds, same clock as the segment) when one is within 1.2 s.
 */
export function splitSentences(segment: RawSegment, onsets: number[] = []): RawSegment[] {
  const { start, end, text } = segment;
  const duration = end - start;
  if (!(duration >= 5)) return [segment];
  const cuts = [0];
  for (const m of text.matchAll(SENTENCE_BREAK)) cuts.push(m.index! + m[0].length);
  // Merge very short pieces ("Sim." "Não.") into the previous sentence.
  const pieces: { from: number; text: string }[] = [];
  for (let i = 0; i < cuts.length; i++) {
    const piece = text.slice(cuts[i], cuts[i + 1] ?? text.length);
    const last = pieces.at(-1);
    if (last && piece.trim().length < 12) last.text += piece;
    else pieces.push({ from: cuts[i]!, text: piece });
  }
  if (pieces.length < 2) return [segment];

  const starts = pieces.map((p, i) => {
    if (i === 0) return start;
    const guess = start + (p.from / text.length) * duration;
    let best = guess;
    let distance = 1.2;
    for (const t of onsets) {
      const d = Math.abs(t - guess);
      if (d <= distance && t > start + 0.5 && t < end - 0.5) {
        distance = d;
        best = t;
      }
    }
    return best;
  });
  // Keep times in order and inside the segment.
  for (let i = 1; i < starts.length; i++) {
    starts[i] = Math.min(end - 0.3, Math.max(starts[i]!, starts[i - 1]! + 0.5));
  }
  return pieces.map((p, i) => ({
    start: starts[i]!,
    end: i + 1 < pieces.length ? starts[i + 1]! : end,
    text: p.text.trim(),
  }));
}
