import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  ATA_CSS,
  MEMBER_ROLES,
  PRESENT_ROLES,
  addSeconds,
  ataBody,
  ataClosing,
  ataDocumentHtml,
  ataOpening,
  buildAtaHtml,
  emptyAtaInfo,
  type Agreement,
  type AtaInfo,
  type Person,
  type Recording,
} from "@/lib/ata";
import { compressSpeech } from "@/lib/audio-compress";
import { speakersIn } from "@/lib/transcript-format";

const STORAGE_KEY = "transcrever.ata";
/** Fields kept between hearings (the commission is usually the same). */
const KEPT: (keyof AtaInfo)[] = ["organ", "title", "place", "members", "present", "secretary"];

function loadInfo(): AtaInfo {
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

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function AtaPanel({
  transcript,
  names,
  onName,
  sources,
  recording,
  onSeek,
  onListenSpeaker,
}: {
  transcript: string;
  names: Record<number, string>;
  onName: (speaker: number, name: string) => void;
  /** Audio of the recording, with where each piece starts in the full recording. */
  sources: { label: string; blob: Blob; offset: number }[];
  recording: Recording;
  /** Plays the recording at this second of the FULL recording. */
  onSeek: (seconds: number) => void;
  onListenSpeaker: (speaker: number) => void;
}) {
  const [info, setInfo] = useState<AtaInfo>(loadInfo);
  const [opening, setOpening] = useState<string | null>(null);
  const [closing, setClosing] = useState<string | null>(null);
  const [working, setWorking] = useState<string | null>(null);
  /** Optional web address where the interactive minutes will be published (for the Word links). */
  const [publishedUrl, setPublishedUrl] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    try {
      const kept = Object.fromEntries(KEPT.map((k) => [k, info[k]]));
      localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
    } catch {
      /* ignore */
    }
  }, [info]);

  const set = <K extends keyof AtaInfo>(key: K, value: AtaInfo[K]) => setInfo((prev) => ({ ...prev, [key]: value }));
  const people = [...info.members, ...info.present].filter((p) => p.name.trim());
  const speakers = speakersIn(transcript);

  const autoOpening = ataOpening(info, recording);
  const autoClosing = ataClosing(info, recording);
  const openingText = opening ?? autoOpening;
  const closingText = closing ?? autoClosing;
  const body = useMemo(
    () => ataBody(transcript, names, sources.map((s) => s.offset), people),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [transcript, names, sources, JSON.stringify(people)],
  );
  const previewHtml = useMemo(
    () => ataDocumentHtml(info, openingText, body, closingText),
    [info, openingText, body, closingText],
  );

  const baseName = `ata-audiencia-${info.date || new Date().toISOString().slice(0, 10)}`;

  const exportHtml = async () => {
    setError(null);
    setWorking("Compactando o áudio para caber no arquivo…");
    try {
      const audio = [];
      for (const s of sources) audio.push({ ...s, blob: await compressSpeech(s.blob) });
      setWorking("Montando a ata…");
      const html = await buildAtaHtml({ info, opening: openingText, body, closing: closingText, sources: audio });
      download(new Blob([html], { type: "text/html;charset=utf-8" }), `${baseName}.html`);
    } catch {
      setError("Não foi possível gerar a ata interativa.");
    } finally {
      setWorking(null);
    }
  };

  const exportDocx = async () => {
    setError(null);
    setWorking("Montando o documento do Word…");
    try {
      const { buildAtaDocx } = await import("@/lib/ata-docx");
      const blob = await buildAtaDocx({
        info,
        opening: openingText,
        body,
        closing: closingText,
        htmlFileName: /^https?:\/\//i.test(publishedUrl.trim()) ? publishedUrl.trim() : `${baseName}.html`,
      });
      download(blob, `${baseName}.docx`);
    } catch {
      setError("Não foi possível gerar o arquivo do Word.");
    } finally {
      setWorking(null);
    }
  };

  const printAta = async () => {
    const html = await buildAtaHtml({ info, opening: openingText, body, closing: closingText, sources: [] });
    const frame = document.createElement("iframe");
    frame.style.cssText = "position:fixed;right:0;bottom:0;width:0;height:0;border:0";
    frame.srcdoc = html;
    frame.onload = () => {
      frame.contentWindow?.focus();
      frame.contentWindow?.print();
      setTimeout(() => frame.remove(), 60000);
    };
    document.body.appendChild(frame);
  };

  const suggestedEnd = info.startTime && recording.duration ? addSeconds(info.startTime, recording.duration) : "";

  return (
    <section className="mt-8 space-y-6 rounded-2xl border border-primary/30 bg-card/80 p-5 shadow-sm sm:p-8" aria-label="Ata de audiência">
      <div>
        <h2 className="font-serif text-3xl text-foreground">Ata de audiência</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Preencha os dados abaixo. A transcrição entra no corpo da ata com o horário de cada frase na gravação —
          clique em qualquer horário da prévia para ouvir.
        </p>
      </div>

      <Group title="Cabeçalho">
        <Field label="Órgão / entidade" className="sm:col-span-2">
          <input className={inputClass} value={info.organ} onChange={(e) => set("organ", e.target.value)} placeholder="Ex.: Prefeitura Municipal de …" />
        </Field>
        <Field label="Título">
          <input className={inputClass} value={info.title} onChange={(e) => set("title", e.target.value)} />
        </Field>
        <Field label="Processo / procedimento">
          <input
            className={inputClass}
            value={info.process}
            onChange={(e) => set("process", e.target.value)}
            placeholder="Ex.: Processo Administrativo Disciplinar nº 12/2026"
          />
        </Field>
        <Field label="Finalidade da audiência" className="sm:col-span-2">
          <input
            className={inputClass}
            value={info.subject}
            onChange={(e) => set("subject", e.target.value)}
            placeholder="Ex.: oitiva de testemunhas; interrogatório"
          />
        </Field>
      </Group>

      <Group title="Data, horário e local">
        <Field label="Data">
          <input type="date" className={inputClass} value={info.date} onChange={(e) => set("date", e.target.value)} />
        </Field>
        <Field label="Início">
          <input type="time" className={inputClass} value={info.startTime} onChange={(e) => set("startTime", e.target.value)} />
        </Field>
        <Field label="Encerramento" hint={!info.endTime && suggestedEnd ? `Automático: ${suggestedEnd} (início + duração da gravação)` : undefined}>
          <input type="time" className={inputClass} value={info.endTime} onChange={(e) => set("endTime", e.target.value)} />
        </Field>
        <Field label="Local">
          <input
            className={inputClass}
            value={info.place}
            onChange={(e) => set("place", e.target.value)}
            placeholder="Ex.: na sala de reuniões da Procuradoria"
          />
        </Field>
      </Group>

      <PeopleEditor
        title="Membros da comissão"
        people={info.members}
        roles={MEMBER_ROLES}
        listId="ata-member-roles"
        addLabel="Adicionar membro"
        onChange={(v) => set("members", v)}
      />
      <PeopleEditor
        title="Presentes"
        people={info.present}
        roles={PRESENT_ROLES}
        listId="ata-present-roles"
        addLabel="Adicionar pessoa"
        onChange={(v) => set("present", v)}
      />

      {speakers.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Quem é cada falante</h3>
          <datalist id="ata-people">
            {people.map((p) => (
              <option key={`${p.name}|${p.role}`} value={p.name.trim()}>
                {p.role}
              </option>
            ))}
          </datalist>
          <div className="grid gap-2 sm:grid-cols-2">
            {speakers.map((n) => (
              <div key={n} className="flex min-w-0 items-center gap-2 rounded-xl border border-border bg-background/60 px-2 py-1.5">
                <button
                  type="button"
                  onClick={() => onListenSpeaker(n)}
                  aria-label={`Ouvir a voz do Falante ${n}`}
                  className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary hover:bg-primary/20"
                >
                  <svg className="size-3.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5Z" />
                  </svg>
                </button>
                <span className="w-[4.5rem] shrink-0 text-xs font-semibold text-muted-foreground">Falante {n}</span>
                <input
                  list="ata-people"
                  value={names[n] ?? ""}
                  onChange={(e) => onName(n, e.target.value)}
                  placeholder="Escolha ou escreva o nome"
                  aria-label={`Quem é o Falante ${n}`}
                  className={`${inputClass} h-8 w-0 min-w-0 flex-1`}
                />
              </div>
            ))}
          </div>
          <p className="text-xs text-muted-foreground">
            Escolha nomes da lista acima para que a função (ex.: Presidente, Testemunha) apareça ao lado do nome na ata.
          </p>
        </div>
      )}

      <Group title="Encerramento">
        <label className="flex items-start gap-2.5 text-sm sm:col-span-2">
          <input
            type="checkbox"
            checked={info.readAloud}
            onChange={(e) => set("readAloud", e.target.checked)}
            className="mt-0.5 size-4 accent-primary"
          />
          <span className="text-foreground">A ata foi lida em voz alta para os presentes</span>
        </label>
        <fieldset className="space-y-2 sm:col-span-2">
          <legend className="mb-1 text-xs text-muted-foreground">Concordância com a transcrição</legend>
          {(
            [
              ["all", "Todos concordaram com o teor da ata e com a transcrição"],
              ["reservations", "Houve ressalvas"],
              ["none", "Não registrar"],
            ] as [Agreement, string][]
          ).map(([value, label]) => (
            <label key={value} className="flex items-center gap-2.5 text-sm text-foreground">
              <input
                type="radio"
                name="ata-agreement"
                checked={info.agreement === value}
                onChange={() => set("agreement", value)}
                className="size-4 accent-primary"
              />
              {label}
            </label>
          ))}
        </fieldset>
        {info.agreement === "reservations" && (
          <Field label="Ressalvas" className="sm:col-span-2">
            <textarea
              className={`${inputClass} min-h-20 py-2`}
              value={info.reservations}
              onChange={(e) => set("reservations", e.target.value)}
              placeholder="Descreva as ressalvas apresentadas"
            />
          </Field>
        )}
        <Field label="Quem lavrou a ata">
          <select className={inputClass} value={info.secretary} onChange={(e) => set("secretary", e.target.value)}>
            <option value="">Automático (membro com função de secretário)</option>
            {info.members
              .filter((m) => m.name.trim())
              .map((m) => (
                <option key={m.name} value={m.name.trim()}>
                  {m.name.trim()}
                  {m.role ? ` — ${m.role}` : ""}
                </option>
              ))}
          </select>
        </Field>
        <Field label="Observações finais (opcional)" className="sm:col-span-2">
          <textarea className={`${inputClass} min-h-20 py-2`} value={info.notes} onChange={(e) => set("notes", e.target.value)} />
        </Field>
      </Group>

      <div className="grid gap-4">
        <EditableText
          label="Texto de abertura"
          value={openingText}
          edited={opening !== null}
          onChange={setOpening}
          onReset={() => setOpening(null)}
        />
        <EditableText
          label="Texto de encerramento"
          value={closingText}
          edited={closing !== null}
          onChange={setClosing}
          onReset={() => setClosing(null)}
        />
      </div>

      <div className="space-y-3">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Prévia da ata</h3>
        <style>{ATA_CSS}</style>
        <div
          className="max-h-[70vh] overflow-auto rounded-xl border border-border bg-white p-6 shadow-inner sm:p-10"
          onClick={(e) => {
            const a = (e.target as HTMLElement).closest?.("a.ts") as HTMLAnchorElement | null;
            if (!a) return;
            e.preventDefault();
            onSeek(Number(a.dataset.t));
          }}
          dangerouslySetInnerHTML={{ __html: previewHtml }}
        />
      </div>

      <div className="space-y-3">
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => void exportHtml()} disabled={!!working}>
            Baixar ata interativa (com áudio)
          </Button>
          <Button variant="outline" onClick={() => void exportDocx()} disabled={!!working}>
            Baixar para Word (.docx)
          </Button>
          <Button variant="outline" onClick={() => void printAta()} disabled={!!working}>
            Imprimir / PDF
          </Button>
        </div>
        {working && <p className="text-sm text-muted-foreground" aria-live="polite">{working}</p>}
        {error && <p className="text-sm text-destructive">{error}</p>}
        <label className="block">
          <span className="mb-1 block text-xs text-muted-foreground">
            Endereço da ata interativa na internet (opcional, para os links do Word)
          </span>
          <input
            type="url"
            className={inputClass}
            value={publishedUrl}
            onChange={(e) => setPublishedUrl(e.target.value)}
            placeholder={`Ex.: https://intranet.exemplo.gov.br/atas/${baseName}.html`}
          />
        </label>
        <p className="text-xs leading-relaxed text-muted-foreground">
          A <b>ata interativa</b> é um único arquivo com a gravação dentro: abre em qualquer navegador, sem internet, e
          cada horário toca o trecho exato. No <b>Word</b>, cada horário é um link para aquele segundo da ata
          interativa: deixe os dois arquivos na mesma pasta ou, melhor, publique a ata interativa (intranet, site, nuvem
          com link público) e informe o endereço acima — assim o link abre exatamente no trecho em qualquer computador. Na versão impressa, os horários indicam o momento de cada fala na gravação
          original ({recording.name || "arquivo da audiência"}).
        </p>
      </div>
    </section>
  );
}

const inputClass =
  "h-10 w-full rounded-xl border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground/70 focus:outline-none focus-visible:ring-4 focus-visible:ring-ring/30";

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{title}</h3>
      <div className="grid gap-3 sm:grid-cols-2">{children}</div>
    </div>
  );
}

function Field({
  label,
  hint,
  className = "",
  children,
}: {
  label: string;
  hint?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <label className={`block min-w-0 ${className}`}>
      <span className="mb-1 block text-xs text-muted-foreground">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted-foreground">{hint}</span>}
    </label>
  );
}

function PeopleEditor({
  title,
  people,
  roles,
  listId,
  addLabel,
  onChange,
}: {
  title: string;
  people: Person[];
  roles: string[];
  listId: string;
  addLabel: string;
  onChange: (people: Person[]) => void;
}) {
  const update = (i: number, patch: Partial<Person>) => onChange(people.map((p, k) => (k === i ? { ...p, ...patch } : p)));
  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{title}</h3>
      <datalist id={listId}>
        {roles.map((r) => (
          <option key={r} value={r} />
        ))}
      </datalist>
      <div className="space-y-2">
        {people.map((p, i) => (
          <div key={i} className="flex min-w-0 flex-wrap items-center gap-2 sm:flex-nowrap">
            <input
              className={`${inputClass} min-w-0 flex-[2_1_12rem]`}
              value={p.name}
              onChange={(e) => update(i, { name: e.target.value })}
              placeholder="Nome completo"
              aria-label={`${title}: nome ${i + 1}`}
            />
            <input
              className={`${inputClass} min-w-0 flex-[1_1_9rem]`}
              list={listId}
              value={p.role}
              onChange={(e) => update(i, { role: e.target.value })}
              placeholder="Função / qualidade"
              aria-label={`${title}: função ${i + 1}`}
            />
            <button
              type="button"
              onClick={() => onChange(people.filter((_, k) => k !== i))}
              aria-label={`Remover ${p.name || "linha"}`}
              className="h-10 shrink-0 rounded-xl px-3 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              Remover
            </button>
          </div>
        ))}
      </div>
      <button
        type="button"
        onClick={() => onChange([...people, { name: "", role: "" }])}
        className="text-sm text-primary underline-offset-2 hover:underline"
      >
        + {addLabel}
      </button>
    </div>
  );
}

function EditableText({
  label,
  value,
  edited,
  onChange,
  onReset,
}: {
  label: string;
  value: string;
  edited: boolean;
  onChange: (v: string) => void;
  onReset: () => void;
}) {
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{label}</span>
        {edited ? (
          <button type="button" onClick={onReset} className="text-xs text-primary underline-offset-2 hover:underline">
            Refazer a partir dos campos
          </button>
        ) : (
          <span className="text-xs text-muted-foreground">gerado a partir dos campos — pode editar</span>
        )}
      </div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-label={label}
        className={`${inputClass} min-h-32 py-2 font-serif text-[15px] leading-relaxed`}
      />
    </div>
  );
}
