/**
 * Turns a transcript into a hearing record ("ata de audiência"): opening with date, time,
 * commission and people present; the transcript with the exact second of every sentence in
 * the recording; and the closing (read aloud, agreement, signatures).
 */
import { cleanSpeakerName, parseTranscript } from "./transcript-format";

export type Person = { name: string; role: string };
export type Agreement = "all" | "reservations" | "none";

export type AtaInfo = {
  organ: string;
  title: string;
  process: string;
  subject: string;
  /** yyyy-mm-dd */
  date: string;
  /** HH:MM */
  startTime: string;
  /** HH:MM (empty = start + length of the recording) */
  endTime: string;
  place: string;
  members: Person[];
  present: Person[];
  readAloud: boolean;
  agreement: Agreement;
  reservations: string;
  /** Who wrote the minutes (name of a member). */
  secretary: string;
  notes: string;
};

export const MEMBER_ROLES = ["Presidente", "Membro", "Secretário(a)", "Relator(a)", "Vogal"];
export const PRESENT_ROLES = [
  "Testemunha",
  "Servidor(a) processado(a)",
  "Defensor(a)",
  "Advogado(a)",
  "Procurador(a)",
  "Interessado(a)",
  "Denunciante",
  "Perito(a)",
  "Intérprete",
];

export function emptyAtaInfo(): AtaInfo {
  return {
    organ: "",
    title: "ATA DE AUDIÊNCIA",
    process: "",
    subject: "",
    date: new Date().toISOString().slice(0, 10),
    startTime: "",
    endTime: "",
    place: "",
    members: [
      { name: "", role: "Presidente" },
      { name: "", role: "Membro" },
      { name: "", role: "Secretário(a)" },
    ],
    present: [{ name: "", role: "Testemunha" }],
    readAloud: true,
    agreement: "all",
    reservations: "",
    secretary: "",
    notes: "",
  };
}

/* ------------------------------------------------------------------ */
/* Portuguese wording                                                  */
/* ------------------------------------------------------------------ */

const UNITS = [
  "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez",
  "onze", "doze", "treze", "quatorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove",
];
const TENS = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
const HUNDREDS = [
  "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos",
];
const MONTHS = [
  "janeiro", "fevereiro", "março", "abril", "maio", "junho",
  "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
];

function below1000(n: number): string {
  if (n < 20) return UNITS[n]!;
  if (n < 100) {
    const t = Math.floor(n / 10);
    const u = n % 10;
    return u ? `${TENS[t]} e ${UNITS[u]}` : TENS[t]!;
  }
  if (n === 100) return "cem";
  const h = Math.floor(n / 100);
  const rest = n % 100;
  return rest ? `${HUNDREDS[h]} e ${below1000(rest)}` : HUNDREDS[h]!;
}

/** 0–999 999 written in words ("dois mil e vinte e seis"). */
export function numberInWords(n: number): string {
  n = Math.floor(Math.abs(n));
  if (n < 1000) return below1000(n);
  const thousands = Math.floor(n / 1000);
  const rest = n % 1000;
  const head = thousands === 1 ? "mil" : `${below1000(thousands)} mil`;
  if (!rest) return head;
  // "e" when the rest is below 100 or a round hundred: "dois mil e vinte", "dois mil e trezentos".
  const joiner = rest < 100 || rest % 100 === 0 ? " e " : " ";
  return `${head}${joiner}${below1000(rest)}`;
}

/** "Ao primeiro dia do mês de dezembro do ano de dois mil e vinte e seis" */
export function dateInWords(isoDate: string): string {
  const m = isoDate.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return "";
  const [year, month, day] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const dayText = day === 1 ? "Ao primeiro dia" : `Aos ${numberInWords(day)} dias`;
  return `${dayText} do mês de ${MONTHS[month - 1]} do ano de ${numberInWords(year)}`;
}

/** "14:30" → "14h30min"; "09:00" → "9h". */
export function timeText(hhmm: string): string {
  const m = hhmm.match(/^(\d{1,2}):(\d{2})/);
  if (!m) return "";
  const h = Number(m[1]);
  const min = Number(m[2]);
  return min ? `${h}h${String(min).padStart(2, "0")}min` : `${h}h`;
}

/** Start time plus the length of the recording, rounded up to the minute. */
export function addSeconds(hhmm: string, seconds: number): string {
  const m = hhmm.match(/^(\d{1,2}):(\d{2})/);
  if (!m || !Number.isFinite(seconds)) return "";
  const total = Number(m[1]) * 60 + Number(m[2]) + Math.ceil(seconds / 60);
  return `${String(Math.floor(total / 60) % 24).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}

export function joinList(items: string[]): string {
  const list = items.filter(Boolean);
  if (list.length <= 1) return list[0] ?? "";
  return `${list.slice(0, -1).join(", ")} e ${list.at(-1)}`;
}

const personText = (p: Person) => (p.role.trim() ? `${p.name.trim()} (${p.role.trim()})` : p.name.trim());
const filled = (people: Person[]) => people.filter((p) => p.name.trim());

/** "01:02:03" — always hours, minutes and seconds, as usual in minutes. */
export function clockStamp(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

export type Recording = { name: string; duration: number };

/** Opening paragraphs, generated from the form (the user may edit them afterwards). */
export function ataOpening(info: AtaInfo, recording: Recording): string {
  const members = filled(info.members);
  const present = filled(info.present);
  const president = members.find((p) => /presiden/i.test(p.role));

  const when = [dateInWords(info.date), info.startTime ? `às ${timeText(info.startTime)}` : ""].filter(Boolean).join(", ");
  const subject = midSentence(info.subject.trim());
  const hearing = subject ? `audiência de ${subject}` : "audiência";
  const process = info.process.trim() ? `, nos autos do ${info.process.trim()}` : "";
  const intro = [when, info.place.trim()].filter(Boolean).join(", ");
  // "…, reuniu-se a Comissão composta por …, para a realização de audiência de …" or, without a
  // commission, "…, realizou-se audiência de …".
  const first = members.length
    ? `${intro ? `${intro}, ` : ""}reuniu-se a Comissão composta por ${joinList(members.map(personText))}, para a realização de ${hearing}${process}.`
    : `${intro ? `${intro}, ` : ""}realizou-se ${hearing}${process}.`;
  const paragraphs = [first];

  if (present.length) {
    const who = joinList(present.map(personText));
    paragraphs.push(members.length ? `Presentes, além dos membros da Comissão: ${who}.` : `Presentes: ${who}.`);
  }
  const opener = president ? `Aberta a audiência pelo(a) Presidente, ${president.name.trim()}, ` : "Aberta a audiência, ";
  const file = recording.name ? ` (arquivo “${recording.name}”)` : "";
  paragraphs.push(
    `${opener}os trabalhos foram integralmente gravados${file} e transcritos a seguir. ` +
      "Os horários entre colchetes indicam o momento exato de cada fala na gravação.",
  );
  return paragraphs.map(capitalize).join("\n\n");
}

/** Closing paragraphs, generated from the form (the user may edit them afterwards). */
export function ataClosing(info: AtaInfo, recording: Recording): string {
  const paragraphs: string[] = [];
  const end = info.endTime || (info.startTime ? addSeconds(info.startTime, recording.duration) : "");
  paragraphs.push(`Nada mais havendo a tratar, a audiência foi encerrada${end ? ` às ${timeText(end)}` : ""}.`);

  if (info.readAloud) {
    let read = "A presente ata foi lida em voz alta a todos os presentes";
    if (info.agreement === "all") read += ", que concordaram integralmente com o seu teor e com a transcrição dos depoimentos.";
    else if (info.agreement === "reservations")
      read += `, tendo sido registradas as seguintes ressalvas: ${info.reservations.trim() || "(descrever)"}.`;
    else read += ".";
    paragraphs.push(read);
  } else if (info.agreement === "all") {
    paragraphs.push("Todos os presentes concordaram integralmente com o teor desta ata e com a transcrição dos depoimentos.");
  } else if (info.agreement === "reservations") {
    paragraphs.push(`Foram registradas as seguintes ressalvas: ${info.reservations.trim() || "(descrever)"}.`);
  }

  if (recording.name || recording.duration) {
    const length = recording.duration ? `, com duração de ${clockStamp(recording.duration)}` : "";
    paragraphs.push(
      `A gravação integral da audiência${recording.name ? ` (arquivo “${recording.name}”${length})` : length} é parte integrante desta ata.`,
    );
  }
  if (info.notes.trim()) paragraphs.push(info.notes.trim());

  const secretary = filled(info.members).find((p) => p.name.trim() === info.secretary.trim()) ??
    filled(info.members).find((p) => /secret/i.test(p.role));
  const signers = filled(info.members).length ? "pelos membros da Comissão e pelos presentes" : "pelos presentes";
  paragraphs.push(
    secretary
      ? `E, para constar, eu, ${secretary.name.trim()}, ${secretary.role.trim() || "Secretário(a)"}, lavrei a presente ata, que vai assinada ${signers}.`
      : `E, para constar, foi lavrada a presente ata, que vai assinada ${signers}.`,
  );
  return paragraphs.join("\n\n");
}

/** "Oitiva de testemunhas" inside a sentence becomes "oitiva de testemunhas" (acronyms such as "PAD" are kept). */
function midSentence(s: string) {
  return s.length > 1 && s[0] !== s[0]!.toLowerCase() && s[1] === s[1]!.toLowerCase() ? s[0]!.toLowerCase() + s.slice(1) : s;
}

function capitalize(s: string) {
  return s ? s[0]!.toUpperCase() + s.slice(1) : s;
}

export function ataSignatures(info: AtaInfo): Person[] {
  return [...filled(info.members), ...filled(info.present)];
}

/* ------------------------------------------------------------------ */
/* Transcript → body of the minutes                                    */
/* ------------------------------------------------------------------ */

export type AtaParagraph = {
  /** Speaker label ("Ana Souza (Presidente)"), when known. */
  speaker?: string;
  /** Pieces of text, each with the second in the FULL recording where it is said. */
  pieces: { seconds: number | null; text: string }[];
};

/**
 * Reads the transcript and converts every time to the position in the whole recording
 * (part offset + time within the part), so the minutes point to the original file.
 */
export function ataBody(
  transcript: string,
  names: Record<number, string>,
  offsets: number[],
  people: Person[],
): AtaParagraph[] {
  const roles = new Map(filled(people).map((p) => [p.name.trim().toLowerCase(), p.role.trim()]));
  return parseTranscript(transcript).map((p) => {
    const offset = offsets[p.part] ?? 0;
    let speaker: string | undefined;
    if (p.speaker) {
      const name = cleanSpeakerName(names[p.speaker] ?? "") || `Falante ${p.speaker}`;
      const role = roles.get(name.toLowerCase());
      speaker = role ? `${name} (${role})` : name;
    }
    return {
      speaker,
      pieces: p.pieces.map((piece) => ({
        seconds: piece.seconds === null ? null : piece.seconds + offset,
        text: piece.text,
      })),
    };
  });
}

/* ------------------------------------------------------------------ */
/* Interactive document                                                */
/* ------------------------------------------------------------------ */

function escapeHtml(s: string) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function scriptJson(value: unknown) {
  return JSON.stringify(value).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

const paragraphsHtml = (text: string) =>
  text
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => `<p>${escapeHtml(p).replace(/\n/g, "<br>")}</p>`)
    .join("\n");

/** The minutes as HTML (no page chrome): used for the in-app preview and the files. */
export function ataDocumentHtml(info: AtaInfo, opening: string, body: AtaParagraph[], closing: string): string {
  const stamp = (s: number) =>
    `<a class="ts" href="#t=${Math.floor(s)}" data-t="${s}" title="Ouvir este trecho da gravação">[${clockStamp(s)}]</a>`;
  const bodyHtml = body
    .map((p) => {
      const pieces = p.pieces
        .map((piece, k) => {
          const text = escapeHtml(piece.text);
          if (piece.seconds === null) return text;
          // The first time of a paragraph comes before the speaker's name.
          return k === 0 ? text : `${stamp(piece.seconds)} ${text}`;
        })
        .join(" ");
      const first = p.pieces[0]?.seconds;
      const lead = first !== null && first !== undefined ? `${stamp(first)} ` : "";
      const who = p.speaker ? `<b class="who">${escapeHtml(p.speaker)}:</b> ` : "";
      return `<p class="fala">${lead}${who}${pieces}</p>`;
    })
    .join("\n");
  const signatures = ataSignatures(info)
    .map(
      (p) =>
        `<div class="sig"><div class="line"></div><div class="name">${escapeHtml(p.name.trim())}</div><div class="role">${escapeHtml(p.role.trim())}</div></div>`,
    )
    .join("\n");

  return `<article class="ata">
  ${info.organ.trim() ? `<p class="organ">${escapeHtml(info.organ.trim())}</p>` : ""}
  <h1>${escapeHtml(info.title.trim() || "ATA DE AUDIÊNCIA")}</h1>
  ${info.process.trim() ? `<p class="ref">${escapeHtml(info.process.trim())}</p>` : ""}
  <section class="opening">${paragraphsHtml(opening)}</section>
  <section class="body">${bodyHtml}</section>
  <section class="closing">${paragraphsHtml(closing)}</section>
  ${signatures ? `<section class="sigs">${signatures}</section>` : ""}
</article>`;
}

export const ATA_CSS = `
.ata { font-family: "Times New Roman", Times, Georgia, serif; font-size: 12pt; line-height: 1.6; color: #111; }
.ata .organ { text-align: center; font-weight: bold; text-transform: uppercase; margin: 0 0 4px; }
.ata h1 { text-align: center; font-size: 14pt; margin: 8px 0 4px; letter-spacing: .02em; }
.ata .ref { text-align: center; margin: 0 0 18px; }
.ata p { text-align: justify; margin: 0 0 10px; }
.ata .opening, .ata .closing { margin: 16px 0; }
.ata .body { margin: 16px 0; }
.ata .fala { text-indent: 0; }
.ata .who { font-weight: bold; }
.ata .ts { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 9pt; color: #8a3a17; text-decoration: none; white-space: nowrap; border-radius: 3px; padding: 0 2px; }
.ata .ts:hover { background: #f3e3d8; }
.ata .fala.playing { background: #fff4d6; outline: 2px solid #f0c36a; outline-offset: 2px; border-radius: 2px; }
.ata .sigs { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 36px 32px; margin-top: 48px; break-inside: avoid; }
.ata .sig { text-align: center; font-size: 11pt; break-inside: avoid; }
.ata .sig .line { border-top: 1px solid #111; margin: 0 8px 4px; height: 0; }
.ata .sig .role { color: #444; font-size: 10pt; }
`;

/**
 * A single HTML file with the minutes and the recording inside. Every [hh:mm:ss] plays that
 * moment; links like "ata.html#t=754" open the file at that second (used by the Word version).
 */
export async function buildAtaHtml({
  info,
  opening,
  body,
  closing,
  sources,
}: {
  info: AtaInfo;
  opening: string;
  body: AtaParagraph[];
  closing: string;
  /** Audio of the recording, in order, with where each piece starts in the full recording. */
  sources: { label: string; blob: Blob; offset: number }[];
}): Promise<string> {
  const audio = await Promise.all(
    sources.map(async (s) => ({ label: s.label, offset: s.offset, src: await blobToDataUrl(s.blob) })),
  );
  const title = `${info.title.trim() || "Ata de audiência"}${info.date ? ` — ${info.date.split("-").reverse().join("/")}` : ""}`;

  return `<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #ece7df; }
  .bar { position: sticky; top: 0; z-index: 2; background: #fffaf3; border-bottom: 1px solid #d9cfc1; padding: 10px 16px; font: 14px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #3b332b; }
  .bar .row { max-width: 860px; margin: 0 auto; display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
  .bar audio { flex: 1 1 320px; min-width: 0; height: 36px; }
  .bar #pos { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 13px; white-space: nowrap; }
  .bar button { font: inherit; border: 1px solid #d9cfc1; background: #fff; border-radius: 8px; padding: 6px 12px; cursor: pointer; }
  .bar .hint { flex-basis: 100%; font-size: 12px; color: #6f6458; }
  .page { max-width: 860px; margin: 24px auto 64px; background: #fff; padding: 56px 64px; box-shadow: 0 1px 4px rgba(0,0,0,.12); }
  @media (max-width: 640px) { .page { padding: 28px 18px; margin: 12px auto 40px; } }
  ${ATA_CSS}
  @media print {
    body { background: #fff; }
    .bar { display: none; }
    .page { box-shadow: none; margin: 0; padding: 0; max-width: none; }
    .ata .ts { color: #555; }
    .ata .fala.playing { background: none; outline: none; }
    @page { size: A4; margin: 2.5cm 2cm; }
  }
</style>
</head>
<body>
<div class="bar">
  <div class="row">
    <audio id="player" controls preload="metadata"></audio>
    <span id="pos" title="Posição na gravação completa"></span>
    <button type="button" onclick="window.print()">Imprimir / PDF</button>
    <span class="hint">Clique em qualquer horário [hh:mm:ss] para ouvir esse momento da gravação.</span>
  </div>
</div>
<main class="page">
${ataDocumentHtml(info, opening, body, closing)}
</main>
<script>
(function () {
  var SOURCES = ${scriptJson(audio)};
  var player = document.getElementById("player");
  var pos = document.getElementById("pos");
  function fmt(t) {
    t = Math.max(0, Math.floor(t));
    var h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    return [h, m, s].map(function (v) { return (v < 10 ? "0" : "") + v; }).join(":");
  }
  function showPos() {
    if (current < 0) return;
    pos.textContent = "Na gravação: " + fmt(SOURCES[current].offset + player.currentTime);
  }
  player.addEventListener("timeupdate", showPos);
  var current = -1, pending = null, playingEl = null;
  if (!SOURCES.length) { document.querySelector(".bar audio").style.display = "none"; }
  function sourceFor(t) {
    var idx = 0;
    for (var i = 0; i < SOURCES.length; i++) if (SOURCES[i].offset <= t + 0.001) idx = i;
    return idx;
  }
  function play(t, autoplay) {
    if (!SOURCES.length) return;
    var i = sourceFor(t), local = Math.max(0, t - SOURCES[i].offset);
    if (i !== current) {
      current = i; pending = { t: local, autoplay: autoplay };
      player.src = SOURCES[i].src;
      return;
    }
    player.currentTime = local;
    if (autoplay) player.play();
  }
  player.addEventListener("loadedmetadata", function () {
    if (pending) { var p = pending; pending = null; player.currentTime = p.t; if (p.autoplay) player.play(); }
    showPos();
  });
  player.addEventListener("ended", function () {
    if (current >= 0 && current < SOURCES.length - 1) play(SOURCES[current + 1].offset, true);
  });
  function mark(el) {
    var fala = el && el.closest ? el.closest(".fala") : null;
    if (playingEl) playingEl.classList.remove("playing");
    if (fala) { fala.classList.add("playing"); playingEl = fala; }
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a.ts");
    if (!a) return;
    e.preventDefault();
    mark(a);
    history.replaceState(null, "", "#t=" + Math.floor(Number(a.dataset.t)));
    play(Number(a.dataset.t), true);
  });
  // Opened from a link such as ata.html#t=754 (e.g. from the Word version).
  var m = location.hash.match(/t=(\\d+(?:\\.\\d+)?)/);
  if (m) {
    var t = Number(m[1]), best = null, bestT = -1;
    document.querySelectorAll("a.ts").forEach(function (a) {
      var v = Number(a.dataset.t);
      if (v <= t + 0.5 && v > bestT) { best = a; bestT = v; }
    });
    if (best) { mark(best); best.scrollIntoView({ block: "center" }); }
    play(t, false);
  } else if (SOURCES.length) {
    play(0, false);
  }
})();
</script>
</body>
</html>
`;
}
