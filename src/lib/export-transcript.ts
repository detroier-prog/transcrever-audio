/**
 * Builds a single, self-contained HTML file with the transcript and the audio embedded,
 * where every [mm:ss] timestamp plays that moment. It opens offline in any browser.
 */

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

function escapeHtml(s: string) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** JSON that is safe inside a <script> tag. */
function scriptJson(value: unknown) {
  return JSON.stringify(value).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
}

/** A word to check, shown in red: its line and columns in the transcript, and where to listen. */
export type ExportMark = { line: number; start: number; end: number; part: number; seconds: number | null; title: string };

export async function buildTranscriptHtml({
  title,
  transcript,
  parts,
  marks = [],
}: {
  title: string;
  transcript: string;
  parts: { label: string; blob: Blob }[];
  marks?: ExportMark[];
}): Promise<string> {
  const sources = await Promise.all(
    parts.map(async (p) => ({ label: p.label, src: await blobToDataUrl(p.blob) })),
  );

  return `<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>
  :root { --bg:#f6f1e9; --fg:#241d17; --card:#fffcf7; --muted:#6f6458; --border:#e0d5c6; --primary:#b4532a; --soft:#f3e3d8; --red:#c0352b; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#191512; --fg:#f2ebe2; --card:#221d19; --muted:#b3a797; --border:#3a322b; --primary:#e0794a; --soft:#3a2a20; --red:#ef6b5f; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  main { max-width:760px; margin:0 auto; padding:32px 16px 64px; }
  h1 { font-family:Georgia,"Times New Roman",serif; font-weight:400; font-size:2rem; margin:0 0 4px; }
  .hint { color:var(--muted); font-size:.85rem; margin:0 0 16px; }
  .player { position:sticky; top:0; z-index:1; background:var(--bg); padding:12px 0; border-bottom:1px solid var(--border); margin-bottom:20px; }
  audio { width:100%; }
  .parts { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .parts button { border:1px solid var(--border); background:var(--card); color:var(--muted); border-radius:999px; padding:3px 12px; font-size:.8rem; cursor:pointer; }
  .parts button.on { border-color:var(--primary); color:var(--primary); background:var(--soft); }
  .text { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:20px 24px; }
  .text p { margin:0 0 10px; white-space:pre-wrap; }
  .text .header { margin-top:18px; font-size:.75rem; font-weight:600; letter-spacing:.05em; text-transform:uppercase; color:var(--muted); }
  .ts { font:500 .8em ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--primary); background:var(--soft); border:0; border-radius:6px; padding:2px 6px; margin:0 2px; cursor:pointer; }
  .ts:hover { filter:brightness(.95); }
  .ts.small { font-size:.7em; background:none; opacity:.75; padding:0 2px; }
  p.playing { outline:2px solid var(--primary); outline-offset:4px; border-radius:4px; }
  .check { font:inherit; font-weight:600; color:var(--red); background:none; border:0; padding:0; cursor:pointer; text-decoration:underline wavy; text-decoration-thickness:1px; text-underline-offset:3px; }
  .legend { color:var(--muted); font-size:.85rem; margin:0 0 16px; }
  .legend b { color:var(--red); }
  @media print { .check { color:inherit; text-decoration:none; font-weight:inherit; } .legend, .player { display:none; } }
</style>
</head>
<body>
<main>
  <h1>${escapeHtml(title)}</h1>
  <p class="hint">Clique em um horário como [00:12] para ouvir esse trecho.</p>
  ${
    marks.length
      ? `<p class="legend">As <b>${marks.length} palavras em vermelho</b> não existem no dicionário ou não foram ouvidas com clareza pela IA: clique numa delas para ouvir o trecho e conferir.</p>`
      : ""
  }
  <div class="player">
    <audio id="player" controls preload="metadata"></audio>
    <div class="parts" id="parts"></div>
  </div>
  <div class="text" id="text"></div>
</main>
<script>
(function () {
  var SOURCES = ${scriptJson(sources)};
  var TRANSCRIPT = ${scriptJson(transcript)};
  var MARKS = ${scriptJson(marks)};
  var HEADER = /^[\\u2014\\u2013-]\\s*Parte\\s+(\\d+)\\s*[\\u2014\\u2013-]\\s*$/;
  var STAMP = /\\[(\\d{1,2}):(\\d{2})(?::(\\d{2}))?\\]/;
  var player = document.getElementById("player");
  var partsEl = document.getElementById("parts");
  var textEl = document.getElementById("text");
  var current = -1;
  var pending = null;
  var lastPlaying = null;

  function select(i, seconds) {
    if (!SOURCES[i]) i = 0;
    if (!SOURCES[i]) return;
    if (i !== current) {
      current = i;
      pending = seconds;
      player.src = SOURCES[i].src;
      Array.prototype.forEach.call(partsEl.children, function (b, j) { b.className = j === i ? "on" : ""; });
      return;
    }
    if (seconds != null) { player.currentTime = seconds; player.play(); }
  }
  player.addEventListener("loadedmetadata", function () {
    if (pending != null) { var s = pending; pending = null; player.currentTime = s; player.play(); }
  });

  if (SOURCES.length > 1) {
    SOURCES.forEach(function (s, i) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = s.label;
      b.onclick = function () { select(i, 0); };
      partsEl.appendChild(b);
    });
  }

  var marksByLine = {};
  MARKS.forEach(function (m) { (marksByLine[m.line] = marksByLine[m.line] || []).push(m); });
  /* Text of a line from column "from", with the words to check in red (click = listen). */
  function addText(p, index, text, from) {
    var at = 0;
    (marksByLine[index] || []).forEach(function (m) {
      if (m.start < from + at || m.end > from + text.length) return;
      p.appendChild(document.createTextNode(text.slice(at, m.start - from)));
      var w = document.createElement(m.seconds == null ? "span" : "button");
      w.className = "check";
      w.title = m.title;
      w.textContent = text.slice(m.start - from, m.end - from);
      if (m.seconds != null) {
        w.type = "button";
        w.onclick = function () {
          if (lastPlaying) lastPlaying.className = "";
          p.className = "playing";
          lastPlaying = p;
          select(m.part, m.seconds);
        };
      }
      p.appendChild(w);
      at = m.end - from;
    });
    p.appendChild(document.createTextNode(text.slice(at)));
  }

  var part = 0;
  TRANSCRIPT.split("\\n").forEach(function (line, index) {
    var trimmed = line.trim();
    var header = trimmed.match(HEADER);
    var p = document.createElement("p");
    if (header) {
      part = Number(header[1]) - 1;
      p.className = "header";
      p.textContent = trimmed;
      textEl.appendChild(p);
      return;
    }
    if (!trimmed) return;
    var re = new RegExp(STAMP.source, "g");
    var last = 0, m, thisPart = part, first = true;
    while ((m = re.exec(line))) {
      addText(p, index, line.slice(last, m.index), last);
      var seconds = m[3] ? Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) : Number(m[1]) * 60 + Number(m[2]);
      var b = document.createElement("button");
      b.type = "button";
      b.className = first ? "ts" : "ts small";
      b.title = "Ouvir a partir deste trecho";
      b.textContent = m[0];
      b.onclick = (function (at) {
        return function () {
          if (lastPlaying) lastPlaying.className = "";
          p.className = "playing";
          lastPlaying = p;
          select(thisPart, at);
        };
      })(seconds);
      p.appendChild(b);
      last = m.index + m[0].length;
      first = false;
    }
    addText(p, index, line.slice(last), last);
    textEl.appendChild(p);
  });

  select(0, null);
})();
</script>
</body>
</html>
`;
}
