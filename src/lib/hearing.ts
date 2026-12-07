import { emptyAtaInfo, type AtaInfo } from "./ata";

const STORAGE_KEY = "transcrever.ata";
/** Kept between visits: the commission, place and case are usually the same across hearings. */
const KEPT: (keyof AtaInfo)[] = ["organ", "title", "place", "members", "present", "secretary", "subject", "process"];

export function loadHearing(): AtaInfo {
  const base = emptyAtaInfo();
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}") as Partial<AtaInfo>;
    for (const key of KEPT) {
      if (saved[key] !== undefined) (base as Record<string, unknown>)[key] = saved[key];
    }
  } catch {
    /* ignore */
  }
  return base;
}

export function saveHearing(info: AtaInfo) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(Object.fromEntries(KEPT.map((k) => [k, info[k]]))));
  } catch {
    /* ignore */
  }
}

/** Names of everyone listed (commission and others), without blanks or repeats. */
export function participantNames(info: AtaInfo): string[] {
  const seen = new Set<string>();
  return [...info.members, ...info.present]
    .map((p) => p.name.replace(/\s+/g, " ").trim())
    .filter((n) => n && !seen.has(n.toLowerCase()) && seen.add(n.toLowerCase()));
}
