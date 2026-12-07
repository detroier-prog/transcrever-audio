/**
 * Words that sound (almost) the same in Brazilian Portuguese and that a speech AI can swap.
 * Each group lists the forms that can replace each other; the language model picks the one
 * that makes sense in the sentence. Kept short and specific: every group is checked on every
 * occurrence, so only real, common confusions belong here.
 */
const GROUPS: string[][] = [
  ["sessão", "seção", "cessão"],
  ["sessões", "seções", "cessões"],
  ["conserto", "concerto"],
  ["consertos", "concertos"],
  ["consertar", "concertar"],
  ["consertou", "concertou"],
  ["mandado", "mandato"],
  ["mandados", "mandatos"],
  ["cassado", "caçado"],
  ["cassada", "caçada"],
  ["cassados", "caçados"],
  ["cassar", "caçar"],
  ["cassou", "caçou"],
  ["tráfego", "tráfico"],
  ["censo", "senso"],
  ["mas", "mais"],
  ["acento", "assento"],
  ["acentos", "assentos"],
  ["cela", "sela"],
  ["celas", "selas"],
  ["deferido", "diferido"],
  ["deferida", "diferida"],
  ["deferir", "diferir"],
  ["deferiu", "diferiu"],
  ["deferimento", "diferimento"],
  ["ratificar", "retificar"],
  ["ratificou", "retificou"],
  ["ratificação", "retificação"],
  ["mal", "mau"],
  ["traz", "trás"],
  ["comprimento", "cumprimento"],
  ["comprimentos", "cumprimentos"],
  ["descrição", "discrição"],
  ["discriminar", "descriminar"],
  ["eminente", "iminente"],
  ["infringir", "infligir"],
  ["infringiu", "infligiu"],
  ["despensa", "dispensa"],
  ["flagrante", "fragrante"],
  ["vultoso", "vultuoso"],
  ["conselho", "concelho"],
  ["acender", "ascender"],
  ["extrato", "estrato"],
  ["extratos", "estratos"],
  ["sede", "cede"],
  ["absolver", "absorver"],
  ["absolvido", "absorvido"],
  ["absolvida", "absorvida"],
  ["absolveu", "absorveu"],
  ["auto", "alto"],
  ["autos", "altos"],
  ["houve", "ouve"],
  ["sem", "cem"],
];

const BY_WORD = new Map<string, string[]>();
for (const group of GROUPS) for (const word of group) BY_WORD.set(word, group);

/** The words this one can be confused with (including itself), or null. */
export function confusableWith(word: string): string[] | null {
  return BY_WORD.get(word.toLowerCase()) ?? null;
}
