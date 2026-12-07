/**
 * Automatic correction of words the speech AI got wrong, using the context of the hearing:
 * the participants' names, the terms the user typed and the user's own "wrong → right" rules.
 *
 * It is deliberately conservative — a hearing record must not change meaning — and every
 * correction is reported so the user can review and undo it. Timestamps, part headers and
 * speaker labels are never touched. Pure code: runs anywhere and is unit-tested in Node.
 */

export type Rule = { from: string; to: string };
export type CorrectionKind = "nome" | "termo" | "regra";
export type Correction = {
  /** Stable id of this kind of change (used to undo it). */
  key: string;
  from: string;
  to: string;
  count: number;
  kind: CorrectionKind;
};
export type Term = { term: string; kind: "nome" | "termo" };

/** "errado → certo" (also accepts ->, => or =), one per line. Lines starting with # are notes. */
export function parseRules(text: string): Rule[] {
  const rules: Rule[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^(.+?)\s*(?:→|->|=>|=)\s*(.+)$/);
    if (!m) continue;
    const from = m[1]!.trim();
    const to = m[2]!.trim();
    if (from && to && from !== to) rules.push({ from, to });
  }
  return rules;
}

/** Lower case, no accents: how two spellings are compared. */
export function fold(s: string) {
  return s
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

const hasUpper = (s: string) => s !== s.toLowerCase();

/** Names and terms to look for, taken from the participants and the user's term list. */
export function contextTerms(names: string[], vocabulary: string): Term[] {
  const out = new Map<string, Term>();
  const add = (term: string, kind: Term["kind"]) => {
    const t = term.replace(/\s+/g, " ").trim();
    if (t.length < 3 || /^\d+$/.test(t)) return;
    if (!out.has(fold(t))) out.set(fold(t), { term: t, kind });
  };
  for (const name of names) {
    const clean = name.replace(/\s+/g, " ").trim();
    if (!clean) continue;
    add(clean, "nome");
    // People are often called by the surname alone ("a senhora Souza").
    const words = clean.split(" ");
    const last = words.at(-1) ?? "";
    if (words.length > 1 && last.length >= 5 && hasUpper(last[0]!)) add(last, "nome");
  }
  for (const item of vocabulary.split(/[,;\n]/)) add(item, hasUpper(item.trim()[0] ?? "") ? "nome" : "termo");
  return [...out.values()];
}

/** The "hint" given to the speech AI: who is speaking and what about (names first). */
export function buildHint({
  names,
  vocabulary,
  subject,
  process,
  notes,
}: {
  names: string[];
  vocabulary: string;
  subject: string;
  process: string;
  notes: string;
}): string {
  const parts: string[] = [];
  const people = names.map((n) => n.trim()).filter(Boolean);
  if (people.length) parts.push(`Participantes: ${people.join(", ")}.`);
  const terms = vocabulary
    .split(/[,;\n]/)
    .map((t) => t.trim())
    .filter(Boolean);
  if (terms.length) parts.push(`Termos: ${terms.join(", ")}.`);
  const about = [subject.trim() ? `Audiência de ${subject.trim()}` : "", process.trim()].filter(Boolean).join(", ");
  if (about) parts.push(`${about}.`);
  if (notes.trim()) parts.push(notes.trim().replace(/\s+/g, " "));
  return parts.join(" ");
}

/* ------------------------------------------------------------------ */
/* Matching                                                            */
/* ------------------------------------------------------------------ */

function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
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

const similarity = (a: string, b: string) => 1 - levenshtein(a, b) / Math.max(a.length, b.length, 1);

/** Parts of the transcript that must never change: times, part headers, speaker labels. */
export const PROTECTED = /\[\d{1,2}:\d{2}(?::\d{2})?\]|^[ \t]*[—–-][ \t]*Parte[ \t]+\d+[ \t]*[—–-][ \t]*$|Falante \d+:/gm;
export const WORD = /[\p{L}\p{N}][\p{L}\p{N}'’]*(?:-[\p{L}\p{N}]+)*/gu;

type Token = { start: number; end: number; folded: string };

function escapeRegExp(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Keeps the capital letter at the start of a sentence when the right term is in lower case. */
function matchCase(found: string, term: string): string {
  if (hasUpper(term)) return term;
  return hasUpper(found[0] ?? "") ? term[0]!.toUpperCase() + term.slice(1) : term;
}

/** Is `candidate` (as written) a misheard version of `term`? */
function looksLike(candidate: string, term: string): boolean {
  const a = fold(candidate);
  const b = fold(term);
  const singleName = !b.includes(" ") && hasUpper(term);
  // A lone lower-case word is probably a common word ("rosa", "lima", "morais"), not the name.
  if (singleName && !hasUpper(candidate[0] ?? "")) return false;
  if (a === b) return candidate !== term && (hasUpper(term) || candidate !== matchCase(candidate, term));
  if (a[0] !== b[0] || Math.abs(a.length - b.length) > Math.max(2, b.length * 0.25)) return false;
  const aw = a.split(" ");
  const bw = b.split(" ");
  if (aw.length !== bw.length) return false;
  if (bw.length === 1) {
    // One word: only longer words, very close spelling, same beginning.
    const min = hasUpper(term) ? 0.8 : 0.85;
    return b.length >= 5 && a.slice(0, 2) === b.slice(0, 2) && similarity(a, b) >= min;
  }
  // Several words: same initials and at least one word exactly right.
  if (aw.some((w, i) => w[0] !== bw[i]![0])) return false;
  if (!aw.some((w, i) => w === bw[i])) return false;
  return similarity(a, b) >= 0.8;
}

type Edit = { start: number; end: number; to: string; from: string; kind: CorrectionKind };

function correctFree(
  text: string,
  terms: Term[],
  rules: Rule[],
  disabled: Set<string>,
): { text: string; edits: Edit[] } {
  const edits: Edit[] = [];
  const taken: [number, number][] = [];
  const free = (s: number, e: number) => !taken.some(([a, b]) => s < b && e > a);

  // 1. The user's own rules (exact words, any case).
  for (const rule of rules) {
    const pattern = new RegExp(
      `(?<![\\p{L}\\p{N}])${escapeRegExp(rule.from).replace(/\s+/g, "\\s+")}(?![\\p{L}\\p{N}])`,
      "giu",
    );
    for (const m of text.matchAll(pattern)) {
      const start = m.index!;
      const end = start + m[0].length;
      const to = matchCase(m[0], rule.to);
      if (m[0] === to || !free(start, end)) continue;
      if (disabled.has(correctionKey(m[0], to))) continue;
      edits.push({ start, end, to, from: m[0], kind: "regra" });
      taken.push([start, end]);
    }
  }

  // 2. Names and terms from the context (longest first, never across punctuation).
  const tokens: Token[] = [];
  for (const m of text.matchAll(WORD)) tokens.push({ start: m.index!, end: m.index! + m[0].length, folded: fold(m[0]) });
  const ordered = [...terms].sort((x, y) => y.term.split(" ").length - x.term.split(" ").length || y.term.length - x.term.length);
  for (const { term, kind } of ordered) {
    const n = term.split(" ").length;
    const first = fold(term)[0];
    for (let i = 0; i + n <= tokens.length; i++) {
      if (tokens[i]!.folded[0] !== first) continue;
      const start = tokens[i]!.start;
      const end = tokens[i + n - 1]!.end;
      const candidate = text.slice(start, end);
      if (/[^\p{L}\p{N}'’\s-]/u.test(candidate)) continue; // crosses punctuation
      if (!free(start, end)) continue;
      if (candidate === term) {
        taken.push([start, end]); // already right: protect it from shorter terms
        continue;
      }
      if (!looksLike(candidate, term)) continue;
      const to = matchCase(candidate, term);
      if (candidate === to) continue;
      if (disabled.has(correctionKey(candidate, to))) continue;
      edits.push({ start, end, to, from: candidate, kind: kind === "nome" ? "nome" : "termo" });
      taken.push([start, end]);
    }
  }

  edits.sort((a, b) => a.start - b.start);
  let out = "";
  let last = 0;
  for (const e of edits) {
    out += text.slice(last, e.start) + e.to;
    last = e.end;
  }
  return { text: out + text.slice(last), edits };
}

export function correctionKey(from: string, to: string) {
  return `${fold(from)}→${to}`;
}

/**
 * Corrects the transcript text. `disabled` holds keys of corrections the user undid.
 * Returns the corrected text and one entry per kind of change, with how many times it happened.
 */
export function autoCorrect(
  text: string,
  terms: Term[],
  rules: Rule[],
  disabled: Set<string> = new Set(),
): { text: string; corrections: Correction[] } {
  if (!terms.length && !rules.length) return { text, corrections: [] };
  const found = new Map<string, Correction>();
  let out = "";
  let last = 0;
  const run = (chunk: string) => {
    const { text: fixed, edits } = correctFree(chunk, terms, rules, disabled);
    for (const e of edits) {
      const key = correctionKey(e.from, e.to);
      const c = found.get(key);
      if (c) c.count++;
      else found.set(key, { key, from: e.from, to: e.to, count: 1, kind: e.kind });
    }
    return fixed;
  };
  for (const m of text.matchAll(PROTECTED)) {
    out += run(text.slice(last, m.index)) + m[0];
    last = m.index! + m[0].length;
  }
  out += run(text.slice(last));
  return { text: out, corrections: [...found.values()].sort((a, b) => b.count - a.count) };
}
