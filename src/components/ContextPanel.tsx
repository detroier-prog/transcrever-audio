import { Field, PeopleEditor, inputClass } from "@/components/form";
import { MEMBER_ROLES, PRESENT_ROLES, type AtaInfo } from "@/lib/ata";
import { parseRules } from "@/lib/autocorrect";
import { participantNames } from "@/lib/hearing";

/**
 * What the hearing is about and who takes part — filled in BEFORE transcribing. It guides the
 * speech AI (names, terms, subject), feeds the automatic corrections and pre-fills the minutes.
 */
export function ContextPanel({
  info,
  onInfo,
  notes,
  onNotes,
  vocabulary,
  onVocabulary,
  autoCorrect,
  onAutoCorrect,
  review,
  onReview,
  rules,
  onRules,
  disabled,
}: {
  info: AtaInfo;
  onInfo: (update: (prev: AtaInfo) => AtaInfo) => void;
  notes: string;
  onNotes: (v: string) => void;
  vocabulary: string;
  onVocabulary: (v: string) => void;
  autoCorrect: boolean;
  onAutoCorrect: (v: boolean) => void;
  /** Also fix words that do not exist or do not make sense (language model). */
  review: boolean;
  onReview: (v: boolean) => void;
  rules: string;
  onRules: (v: string) => void;
  disabled: boolean;
}) {
  const set = <K extends keyof AtaInfo>(key: K, value: AtaInfo[K]) => onInfo((prev) => ({ ...prev, [key]: value }));
  const people = participantNames(info).length;
  const ruleCount = parseRules(rules).length;
  const summary = [
    people ? `${people} participante${people > 1 ? "s" : ""}` : "",
    info.subject.trim() ? "assunto informado" : "",
    autoCorrect ? "correção automática ligada" : "",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <details className="group mb-6 rounded-2xl border border-border bg-card/70 p-4 sm:p-5" aria-label="Contexto da audiência">
      <summary className="flex cursor-pointer list-none items-start justify-between gap-3">
        <span>
          <span className="block text-sm font-medium text-foreground">Contexto da audiência (opcional)</span>
          <span className="block text-xs text-muted-foreground">
            {summary ||
              "Quem participa e qual o assunto: a IA acerta mais nomes e termos, e a ata já sai preenchida."}
          </span>
        </span>
        <span className="mt-0.5 shrink-0 text-xs text-primary group-open:hidden">Preencher</span>
        <span className="mt-0.5 hidden shrink-0 text-xs text-primary group-open:inline">Fechar</span>
      </summary>

      <fieldset disabled={disabled} className="mt-5 space-y-5 disabled:opacity-60">
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Finalidade da audiência">
            <input
              className={inputClass}
              value={info.subject}
              onChange={(e) => set("subject", e.target.value)}
              placeholder="Ex.: oitiva de testemunhas"
            />
          </Field>
          <Field label="Processo / procedimento">
            <input
              className={inputClass}
              value={info.process}
              onChange={(e) => set("process", e.target.value)}
              placeholder="Ex.: Processo Administrativo Disciplinar nº 12/2026"
            />
          </Field>
        </div>

        <PeopleEditor
          title="Membros da comissão"
          people={info.members}
          roles={MEMBER_ROLES}
          listId="ctx-member-roles"
          addLabel="Adicionar membro"
          onChange={(v) => set("members", v)}
        />
        <PeopleEditor
          title="Demais participantes"
          people={info.present}
          roles={PRESENT_ROLES}
          listId="ctx-present-roles"
          addLabel="Adicionar pessoa"
          onChange={(v) => set("present", v)}
        />

        <Field label="Assunto da conversa">
          <textarea
            className={`${inputClass} min-h-20 py-2`}
            value={notes}
            maxLength={600}
            onChange={(e) => onNotes(e.target.value)}
            placeholder="Ex.: Apuração de suposta irregularidade no contrato de transporte escolar de 2025. Serão ouvidas duas testemunhas sobre a entrega dos veículos."
          />
        </Field>

        <Field
          label="Outros nomes e termos que aparecem no áudio"
          hint="Separados por vírgula: siglas, empresas, lugares, palavras técnicas."
        >
          <input
            type="text"
            className={inputClass}
            value={vocabulary}
            maxLength={300}
            onChange={(e) => onVocabulary(e.target.value)}
            placeholder="Ex.: CNPJ, Transportes Silva Ltda., bairro Jardim Primavera, pregão eletrônico"
          />
        </Field>

        <div className="space-y-3 rounded-xl border border-border bg-muted/40 p-4">
          <label className="flex items-start gap-2.5 text-sm">
            <input
              type="checkbox"
              checked={autoCorrect}
              onChange={(e) => onAutoCorrect(e.target.checked)}
              className="mt-0.5 size-4 accent-primary"
            />
            <span>
              <span className="font-medium text-foreground">Autorizo corrigir palavras automaticamente</span>
              <span className="block text-xs text-muted-foreground">
                Corrige a grafia dos nomes dos participantes e dos termos acima (ex.: “Paulo da Faria” → “Paulo de
                Faria”, “joao” → “João”) e aplica as suas regras. Nada muda o sentido do que foi dito; cada correção
                fica listada abaixo da transcrição e pode ser desfeita.
              </span>
            </span>
          </label>
          {autoCorrect && (
            <label className="flex items-start gap-2.5 border-t border-border pt-3 text-sm">
              <input
                type="checkbox"
                checked={review}
                onChange={(e) => onReview(e.target.checked)}
                className="mt-0.5 size-4 accent-primary"
              />
              <span>
                <span className="font-medium text-foreground">
                  Também corrigir palavras que não existem ou não fazem sentido na frase
                </span>
                <span className="block text-xs text-muted-foreground">
                  Ex.: “depoimeto” → “depoimento”, “a seção da Câmara” → “a sessão da Câmara”, “mandato de busca” →
                  “mandado de busca”. Nas palavras que a IA não ouviu com clareza, ela compara as outras palavras que
                  ouviu naquele som (“encerra a oitiva” → “encerro a oitiva”). Uma IA de linguagem confere cada caso
                  pelo sentido da frase e só troca quando tem segurança; o que não dá para corrigir com segurança fica
                  em vermelho. Tudo vai para o relatório, com o horário, para conferência. Baixa ≈ 280 MB na primeira
                  vez e roda depois da transcrição.
                </span>
              </span>
            </label>
          )}
          {autoCorrect && (
            <Field
              label={`Regras de correção${ruleCount ? ` (${ruleCount})` : ""} — uma por linha: errado → certo`}
              hint="Ficam salvas para as próximas audiências. Ex.: um nome que a IA sempre ouve errado."
            >
              <textarea
                className={`${inputClass} min-h-20 py-2 font-mono text-xs`}
                value={rules}
                onChange={(e) => onRules(e.target.value)}
                placeholder={"CNPG → CNPJ\nprefeitura de exemplo → Prefeitura de Exemplo"}
                spellCheck={false}
              />
            </Field>
          )}
        </div>
      </fieldset>
    </details>
  );
}
