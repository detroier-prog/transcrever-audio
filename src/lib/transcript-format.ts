import type { Doubt } from "./segment-tools";
/** A piece of transcribed speech, with times in seconds from the start of its audio. */
export type Segment = {
  start: number;
  end: number;
  text: string;
  /** 1-based speaker number, when speaker identification is on. */
  speaker?: number;
  /** Words of this text the AI was unsure of (to be checked against the audio). */
  doubts?: Doubt[];
};

/** "[mm:ss]" or, for audio longer than an hour, "[h:mm:ss]". */
export function formatStamp(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `[${h}:${mm}:${ss}]` : `[${mm}:${ss}]`;
}

const SENTENCE_END = /[.!?…]["”')\]]*$/;

/** Each new sentence inside a paragraph gets its own time, if it starts at least this much later. */
const INLINE_STAMP_GAP = 2.5;

/**
 * Groups segments into readable paragraphs, each starting with a clickable timestamp — and
 * with the speaker name when speakers were identified. Sentences inside a paragraph also get
 * their own time, so every phrase leads to the exact second of the audio.
 */
export function segmentsToText(segments: Segment[], withSpeakers: boolean): string {
  type Paragraph = { start: number; end: number; speaker?: number; pieces: { start: number; text: string }[] };
  const paragraphs: Paragraph[] = [];

  for (const seg of segments) {
    const text = seg.text.trim();
    if (!text) continue;
    const current = paragraphs.at(-1);
    let startNew = !current;
    if (current) {
      const gap = seg.start - current.end;
      const length = seg.start - current.start;
      const lastText = current.pieces.at(-1)?.text ?? "";
      if (withSpeakers && seg.speaker !== current.speaker) startNew = true;
      else if (gap > 2.5) startNew = true;
      else if (length >= (withSpeakers ? 50 : 25) && SENTENCE_END.test(lastText)) startNew = true;
      else if (length >= 75) startNew = true;
    }
    if (startNew) {
      paragraphs.push({ start: seg.start, end: seg.end, speaker: seg.speaker, pieces: [{ start: seg.start, text }] });
    } else {
      current!.pieces.push({ start: seg.start, text });
      current!.end = Math.max(current!.end, seg.end);
    }
  }

  return paragraphs
    .map((p) => {
      const who = withSpeakers && p.speaker ? `Falante ${p.speaker}: ` : "";
      let marked = p.start;
      const body = p.pieces
        .map((piece, k) => {
          if (k > 0 && piece.start - marked >= INLINE_STAMP_GAP) {
            marked = piece.start;
            return `${formatStamp(piece.start)} ${piece.text}`;
          }
          return piece.text;
        })
        .join(" ");
      return `${formatStamp(p.start)} ${who}${body}`;
    })
    .join("\n\n");
}

/* ------------------------------------------------------------------ */
/* Reading the transcript text back                                    */
/* ------------------------------------------------------------------ */

export const PART_HEADER_RE = /^[—–-]\s*Parte\s+(\d+)\s*[—–-]\s*$/;
export const TIMESTAMP_RE = /\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]/;
/** "[00:12] Falante 2: text" → groups: 1 = "[00:12] ", 2 = "2". */
const SPEAKER_LINE_RE = /^(\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s+)Falante (\d+):/;

export function stampToSeconds(h: string, m: string, s?: string) {
  return s ? Number(h) * 3600 + Number(m) * 60 + Number(s) : Number(h) * 60 + Number(m);
}

/** Speaker numbers that appear in the transcript, in order. */
export function speakersIn(text: string): number[] {
  const found = new Set<number>();
  for (const line of text.split("\n")) {
    const m = line.match(SPEAKER_LINE_RE);
    if (m) found.add(Number(m[2]));
  }
  return [...found].sort((a, b) => a - b);
}

/** Number of paragraphs each speaker has. */
export function paragraphsPerSpeaker(text: string): Record<number, number> {
  const counts: Record<number, number> = {};
  for (const line of text.split("\n")) {
    const m = line.match(SPEAKER_LINE_RE);
    if (m) counts[Number(m[2])] = (counts[Number(m[2])] ?? 0) + 1;
  }
  return counts;
}

/** Keeps a name usable as a label: one line, no colon. */
export function cleanSpeakerName(name: string) {
  return name.replace(/[\r\n:]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 40);
}

export function speakerLabel(n: number, names: Record<number, string>) {
  return cleanSpeakerName(names[n] ?? "") || `Falante ${n}`;
}

/** Replaces "Falante N:" with the names the user gave. */
export function applySpeakerNames(text: string, names: Record<number, string>): string {
  if (!Object.values(names).some((n) => cleanSpeakerName(n))) return text;
  return text
    .split("\n")
    .map((line) => line.replace(SPEAKER_LINE_RE, (_, stamp: string, n: string) => `${stamp}${speakerLabel(Number(n), names)}:`))
    .join("\n");
}

/** After a manual edit of the named text, turns the names back into "Falante N:" labels. */
export function restoreSpeakerLabels(text: string, names: Record<number, string>): string {
  const byName = new Map<string, number>();
  for (const [n, name] of Object.entries(names)) {
    const clean = cleanSpeakerName(name);
    if (clean && !byName.has(clean)) byName.set(clean, Number(n));
  }
  if (byName.size === 0) return text;
  return text
    .split("\n")
    .map((line) => {
      const m = line.match(/^(\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s+)([^:\n]{1,40}):/);
      if (!m) return line;
      const n = byName.get(m[2]!.trim());
      return n ? `${m[1]}Falante ${n}:${line.slice(m[0].length)}` : line;
    })
    .join("\n");
}

/** Gives one paragraph (line) to another speaker. */
export function setLineSpeaker(text: string, lineIndex: number, speaker: number): string {
  const lines = text.split("\n");
  const line = lines[lineIndex];
  if (line === undefined) return text;
  lines[lineIndex] = SPEAKER_LINE_RE.test(line)
    ? line.replace(SPEAKER_LINE_RE, (_, stamp: string) => `${stamp}Falante ${speaker}:`)
    : line.replace(/^(\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s+)/, `$1Falante ${speaker}: `);
  return lines.join("\n");
}

/** Where a speaker first talks: part index and seconds (to play a sample of the voice). */
export function firstAppearance(text: string, speaker: number): { part: number; seconds: number } | null {
  let part = 0;
  for (const line of text.split("\n")) {
    const header = line.trim().match(PART_HEADER_RE);
    if (header) {
      part = Number(header[1]) - 1;
      continue;
    }
    const m = line.match(SPEAKER_LINE_RE);
    if (m && Number(m[2]) === speaker) {
      const t = line.match(TIMESTAMP_RE)!;
      return { part, seconds: stampToSeconds(t[1]!, t[2]!, t[3]) };
    }
  }
  return null;
}

/** Text without timestamps or speaker labels (used as context for the next part). */
export function plainText(segments: Segment[]) {
  return segments.map((s) => s.text).join(" ");
}

export const TIMESTAMP_GLOBAL_RE = /\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]/g;

/** A paragraph of the transcript, read back from the text. */
export type ParsedParagraph = {
  /** Index of the line in the text. */
  line: number;
  /** Audio part this paragraph belongs to (0-based). */
  part: number;
  speaker?: number;
  /** Text pieces, each with the second where it starts (relative to its part), or null. */
  pieces: { seconds: number | null; text: string }[];
};

/** Reads the transcript text back into paragraphs with times (works after manual edits). */
export function parseTranscript(text: string): ParsedParagraph[] {
  const out: ParsedParagraph[] = [];
  let part = 0;
  text.split("\n").forEach((line, index) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const header = trimmed.match(PART_HEADER_RE);
    if (header) {
      part = Number(header[1]) - 1;
      return;
    }
    let speaker: number | undefined;
    let rest = line;
    const sp = line.match(SPEAKER_LINE_RE);
    if (sp) {
      speaker = Number(sp[2]);
      rest = sp[1] + line.slice(sp[0].length);
    }
    const pieces: ParsedParagraph["pieces"] = [];
    let last = 0;
    let seconds: number | null = null;
    for (const m of rest.matchAll(TIMESTAMP_GLOBAL_RE)) {
      const before = rest.slice(last, m.index).trim();
      if (before) pieces.push({ seconds, text: before });
      seconds = stampToSeconds(m[1]!, m[2]!, m[3]);
      last = m.index! + m[0].length;
    }
    const tail = rest.slice(last).trim();
    if (tail) pieces.push({ seconds, text: tail });
    if (pieces.length) out.push({ line: index, part, speaker, pieces });
  });
  return out;
}
