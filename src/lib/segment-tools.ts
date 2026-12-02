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
      if (reps >= 4) {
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

/** True when the AI just repeated the hint it was given instead of listening. */
export function isPromptEcho(text: string, prompt: string): boolean {
  const t = normalizeWords(text);
  if (t.length < 12 || !prompt) return false;
  return normalizeWords(prompt).includes(t);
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
