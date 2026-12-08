# Transcrever Áudio

**Acesse o app:** https://detroier-prog.github.io/transcrever-audio/

Extrai o áudio de vídeos, divide em partes e transcreve em texto, com horários clicáveis e
identificação de falantes. **A inteligência artificial roda no próprio navegador**, então:

- não há créditos, assinatura nem limite de uso;
- nenhum arquivo é enviado para servidor (o áudio não sai do computador);
- não depende de nenhuma plataforma: é um site estático que pode ser hospedado de graça.

O modelo de transcrição (Whisper, da OpenAI, em versão aberta) é baixado na primeira vez que você
transcreve e fica salvo no navegador. As próximas transcrições começam na hora.

| Qualidade   | Modelo                 | Download na 1ª vez | Observação                              |
| ----------- | ---------------------- | ------------------ | --------------------------------------- |
| Rápida      | whisper-base           | ≈ 80–210 MB        | áudios limpos                           |
| Equilibrada | whisper-small          | ≈ 250–410 MB       | recomendada para português              |
| Máxima      | whisper-large-v3-turbo | ≈ 1,6 GB           | exige placa de vídeo compatível (WebGPU) |

A opção **Identificar falantes** baixa mais dois modelos pequenos (≈ 35 MB no total): um detector de
vozes (pyannote) e um gerador de "impressão de voz" (WeSpeaker).

## Identificação de falantes

1. O app escuta todas as partes, em janelas de 10 segundos, e tira uma "impressão de voz" de cada
   pessoa que fala em cada janela.
2. Junta as impressões de voz de **todas as partes** e agrupa as que são da mesma pessoa.
3. Só então transcreve. Assim, o "Falante 1" é a mesma pessoa do começo ao fim do vídeo, e quem
   fala primeiro é sempre o Falante 1.

Se você souber quantas pessoas falam, escolha o número em **Quantas pessoas falam?**: a separação
fica mais precisa, principalmente com vozes parecidas. Transcrever depois uma parte sozinha mantém os
números já usados no mesmo vídeo.

Quando duas pessoas falam dentro da mesma frase reconhecida ("Tudo bem? — Tudo ótimo."), o texto é
dividido na pontuação mais próxima do momento em que a voz muda.

### Nomes e correções

- **Nomes dos falantes:** depois da transcrição, aparece um quadro com cada falante. Toque em ▶ para
  ouvir a primeira fala daquela voz e escreva o nome (ex.: "Ana"). O nome vale no texto, no "Copiar",
  no .txt e na transcrição interativa. Dar o mesmo nome a dois falantes junta os dois.
- **Corrigir quem disse:** clique no nome do falante em qualquer parágrafo e escolha outra pessoa
  (ou "Novo falante").
- **Corrigir o texto:** o botão "Corrigir texto" abre o texto para edição.

## Contexto da audiência e correção automática

Antes de transcrever, abra **"Contexto da audiência (opcional)"** e informe:

- **Finalidade e processo** (ex.: "oitiva de testemunhas", "PAD nº 12/2026");
- **Participantes**: membros da comissão e demais pessoas, com a função de cada um;
- **Assunto da conversa**, em uma ou duas frases;
- **Outros nomes e termos** (siglas, empresas, lugares, palavras técnicas).

Esse contexto é passado à IA como dica: ela passa a escrever certo os nomes e os termos e a
pontuar melhor. Em reuniões técnicas vale listar os termos da área: numa reunião de instituto de
previdência, informar "Pró-Gestão, IPCA, política de investimentos, atuário" fez a IA escrever
"Pró-Gestão" onde, sem a dica, até o modelo maior ouvia "projeção". Os mesmos dados já preenchem a ata (comissão, presentes, finalidade) e sugerem o
número de pessoas para a identificação de falantes.

**Correção automática (só com a sua autorização):** marcando "Autorizo corrigir palavras
automaticamente", o app corrige a grafia dos nomes dos participantes e dos termos informados
(ex.: "Paulo da Faria" → "Paulo de Faria", "joao" → "João", "licitacao" → "licitação") e aplica
as suas **regras** "errado → certo", que ficam salvas para as próximas audiências. É
conservadora de propósito — numa ata, o sentido do que foi dito não pode mudar: não mexe em
palavras comuns parecidas (ex.: "oitava" não vira "oitiva"), nem em horários e falantes. Cada
correção aparece numa lista abaixo da transcrição e pode ser desfeita (ou refeita).

**Revisão de palavras (opcional, dentro da mesma autorização):** marcando também "Também corrigir
palavras que não existem ou não fazem sentido na frase", depois da transcrição o app confere:

- **palavras que não existem** em português (ex.: "depoimeto" → "depoimento", "Voce" → "Você"),
  usando o corretor ortográfico Hunspell com o dicionário VERO (o mesmo do LibreOffice);
- **palavras que existem mas não fazem sentido ali**, entre pares que soam iguais ou quase
  (ex.: "a seção da Câmara" → "sessão", "mandato de busca" → "mandado", "concerto do carro" →
  "conserto", "foi caçado pelo tribunal" → "cassado");
- **palavras que a IA de transcrição não ouviu com clareza**: ela informa quais outras palavras
  considerou para aquele som, e a IA de linguagem escolhe a que faz sentido na frase, somando a
  certeza do som e a do sentido (ex.: "encerra a oitiva" → "encerro a oitiva"). Só troca por
  palavras de tamanho parecido, e não mexe quando várias palavras seguidas saíram pouco claras —
  nesse caso a IA ouviu mal uma frase inteira, e o trecho fica em vermelho para conferência.

Uma IA de linguagem (XLM-RoBERTa, ≈ 280 MB na primeira vez, roda no navegador) avalia qual palavra
cabe na frase e só troca quando tem segurança: num conjunto de teste com frases de audiência, acertou
os erros e não alterou nenhuma frase correta (ex.: "o tráfico de drogas", "a seção de protocolo"
ficam como estão). Palavras que não existem e não têm substituta segura são só **apontadas** para
conferência. O relatório lista cada caso com o horário (clique para ouvir), o trecho, a palavra
original e a corrigida, com "Desfazer"; dá para baixar o relatório em .txt. A revisão começa
sozinha ao fim da transcrição; o botão "Parar" mantém o que já foi conferido (palavras inexistentes e
trocas menos comuns vêm primeiro). No processador leva cerca de 1 a 2 segundos por palavra
suspeita.

**Palavras em vermelho para conferir (sempre, sem precisar autorizar nada):** ao fim da
transcrição, ficam em vermelho no texto:

- palavras que **não existem no dicionário** (ex.: "Confidma", "Transpóvide"). Palavras com
  inicial maiúscula no meio da frase costumam ser nomes e só são marcadas quando parecem uma
  palavra comum mal ouvida ("a Senhora Confidma" → "confirma"); nomes informados no contexto
  nunca são marcados;
- palavras que a **IA não ouviu com clareza** (menos de 40% de certeza naquele som), com as outras
  palavras que ela considerou.

Clique numa palavra vermelha para ouvir o áudio a partir de pouco antes dela; passe o mouse para ver
o motivo e as sugestões. O painel "palavras a conferir" lista todas com horário e trecho, e a lista
pode ser baixada em .txt. Ao corrigir uma palavra, a marcação some. A transcrição interativa (HTML)
também sai com as palavras em vermelho e clicáveis; a ata sai sem marcações. A conferência do
dicionário baixa ≈ 2 MB na primeira vez e roda à parte, sem atrasar a transcrição. Nos testes com
fala sintetizada difícil, a marcação apontou a maioria das palavras erradas; algumas palavras
certas também ficam vermelhas quando o som está ruim — é só ouvir e seguir.

Quando mais de 15% das palavras ficam vermelhas, o painel avisa que o áudio é difícil para a
qualidade usada e recomenda a **Máxima**. Em testes com gravações reais (audiência com fala
espontânea e sotaque regional; reunião gravada baixo, com várias pessoas), o texto da Equilibrada
diferiu de uma transcrição de referência (feita com o maior modelo do Whisper) em cerca de 1 de cada
3 palavras, e o da Máxima em cerca de 1 de cada 5. Gravações baixas
são ouvidas por inteiro (o app procura a fala pela voz, não pelo volume); aumentar o volume antes
de transcrever não melhorou o resultado nos testes.

**Horário de cada frase:** quando a IA devolve um trecho longo com várias frases, o app separa as
frases e estima o início de cada uma pelo momento em que a voz recomeça depois de uma pausa — em
geral com diferença de menos de 1 segundo.

## Ata de audiência

Ao final da transcrição, o botão **"Transformar em ata de audiência"** abre um formulário:

- **Cabeçalho:** órgão/entidade, título, processo e finalidade da audiência.
- **Data, horário e local:** o encerramento é calculado sozinho (início + duração da gravação), mas pode ser ajustado.
- **Membros da comissão e presentes**, com função/qualidade (Presidente, Secretário(a), Testemunha,
  Advogado(a)…). Esses dados ficam salvos no navegador para a próxima audiência.
- **Quem é cada falante:** ligue "Falante 1, 2…" às pessoas listadas; a ata mostra "Nome (Função):".
- **Encerramento:** se a ata foi lida em voz alta, se todos concordaram com a transcrição ou se houve
  ressalvas, quem lavrou a ata e observações. Assinaturas de todos ao final.
- Os textos de abertura e de encerramento são gerados automaticamente (com a data por extenso) e
  podem ser editados livremente.

**Cada frase continua ligada ao segundo exato da gravação.** Na ata, os horários são os da gravação
completa (ex.: `[01:12:03]`), não os de cada parte — assim batem com o arquivo original do vídeo.

Formatos:

- **Ata interativa (.html):** um único arquivo com a gravação dentro (compactada, ~3 MB a cada 10 min).
  Abre em qualquer navegador, sem internet; clicar em um horário toca aquele trecho; tem botão
  "Imprimir / PDF". Um link como `ata.html#t=754` abre direto no segundo 754.
- **Word (.docx):** A4, margens 3/2 cm. Cada horário é um link para aquele segundo da ata interativa.
  Deixe os dois arquivos na mesma pasta ou — melhor — publique a ata interativa (intranet, site ou
  nuvem com link) e informe o endereço no campo próprio: assim o link abre no trecho certo em
  qualquer computador.
- **Imprimir / PDF:** versão para papel; os horários indicam o momento de cada fala na gravação.

## Como a precisão foi melhorada

- **Nomes e termos do áudio:** o campo opcional (ex.: "Ana Souza, licitação, CNPJ") é passado à IA
  como dica, para ela escrever corretamente nomes próprios, siglas e termos técnicos.
- **Continuidade:** nas qualidades Rápida e Equilibrada, o fim do trecho anterior (e da parte
  anterior) é passado como contexto para o próximo trecho — nos testes, isso evitou que esses
  modelos pulassem frases. Na Máxima, cada trecho é ouvido sem o texto anterior: nos testes com fala
  espontânea, o contexto deixava esse modelo um pouco menos fiel.
- **Detector de voz:** trechos sem fala (música, silêncio, ruído) são pulados ou neutralizados; é aí
  que a IA costuma "inventar" frases. O detector analisa blocos de 10 s que se sobrepõem pela
  metade (uma palavra na borda de um bloco fica no meio de outro), e trechos claramente mais altos
  que o ruído de fundo nunca são descartados, mesmo que o detector não reconheça a voz (pessoa
  longe do microfone). Os cortes de 30 s são feitos em pausas da fala.
- **Nada fica sem ser ouvido:** se a IA para no meio de uma frase, ou dá o trecho por encerrado
  enquanto o detector ainda ouve alguém falando, o restante é ouvido de novo a partir da última
  frase completa, com o texto já reconhecido como contexto.
- **Regras de tempo do Whisper original (OpenAI):** os horários não podem voltar para trás e a
  primeira frase de cada trecho começa no primeiro segundo — evita pular o início de um trecho.
- **Nova tentativa automática:** a IA informa o quanto tem certeza de cada palavra. Se um trecho
  sai repetido em loop, denso demais (texto inventado), vazio apesar de haver fala ou com certeza
  baixa, ele é refeito sem o contexto e, se ainda parecer errado, com configurações mais livres;
  o melhor resultado é usado.
- **Certeza de cada palavra:** durante a transcrição, a IA registra o quanto teve certeza de cada
  palavra e quais outras palavras considerou para aquele som. Isso alimenta as marcações em
  vermelho e a revisão de palavras (que escolhe, pelo sentido da frase, entre as palavras ouvidas).
- **Limpeza cuidadosa:** remove frases típicas de "alucinação" (créditos de legenda), repetições em
  loop e ecos da dica, sem apagar repetições reais de quem fala ("não, não, não"; uma pergunta
  repetida pela testemunha; "Sim." dito por duas pessoas seguidas).

### Como foi testado

As mudanças foram medidas com áudios em português que têm transcrição oficial (entrevistas
espontâneas do corpus CORAA/MUPE e frases do FLEURS com ruído e volumes variados, simulando
pessoas perto e longe do microfone), comparando a taxa de erro de palavras antes e depois.

## Publicar na internet (grátis)

Você só precisa da pasta `dist` (já vem pronta no arquivo `transcrever-audio-site.zip`).

**Netlify Drop (mais fácil):**
1. Descompacte `transcrever-audio-site.zip`.
2. Acesse https://app.netlify.com/drop e arraste a pasta descompactada para a página.
3. Pronto: o Netlify gera um endereço `https://….netlify.app`. Crie uma conta grátis para manter o site no ar.

**Vercel:** importe o projeto (código-fonte) a partir do GitHub; o `vercel.json` já está configurado.

**GitHub Pages:** também funciona, mas o GitHub Pages não permite os cabeçalhos de isolamento
(`_headers`), então, sem placa de vídeo compatível, a transcrição usa só 1 núcleo do processador e fica mais lenta.

## Rodar no seu computador

Requer [Node.js](https://nodejs.org) 20 ou mais recente.

```bash
npm install
npm run dev        # abre em http://localhost:5173
npm run build      # gera a pasta dist/ para publicar
npm run preview    # testa a pasta dist/ em http://localhost:4173
```

## Navegador recomendado

Google Chrome ou Microsoft Edge no computador. Com placa de vídeo compatível (WebGPU), a transcrição é
bem mais rápida que o tempo do áudio. Sem ela, o app usa o processador — funciona, mas pode levar
mais ou menos o tempo do próprio áudio na qualidade Equilibrada. No celular funciona, porém mais devagar.

## Como funciona

- `src/lib/extract-audio.ts` — lê o áudio de qualquer vídeo/áudio. Usa o decodificador do navegador
  para arquivos comuns e o FFmpeg (WebAssembly) para arquivos grandes ou formatos como AVI, WMV e MKV.
  Divide o áudio em partes cortando nas pausas da fala.
- `src/lib/transcriber.worker.ts` — roda o Whisper (via Transformers.js) em segundo plano, em
  trechos de até 30 s cortados nas pausas, ignora silêncio, detecta o idioma e reconhece as vozes.
- `src/lib/speakers.ts` — agrupa as impressões de voz de todas as partes em falantes.
- `src/lib/segment-tools.ts` — lê a saída da IA, limpa erros comuns e divide frases entre falantes.
- `src/lib/autocorrect.ts` — correção de nomes e termos do contexto e regras do usuário.
- `src/lib/word-review.ts`, `src/lib/masked-scorer.ts`, `src/lib/confusions.ts` — revisão de palavras
  inexistentes, fora de contexto ou pouco claras no áudio.
- `src/lib/marks.ts`, `src/lib/spell.worker.ts`, `src/lib/spell-checker.ts` — palavras em vermelho
  para conferir (dicionário e certeza da IA).
- `scripts/gerar-lexico.py` — gera o léxico em `public/lexico/` (veja os créditos abaixo).
- `src/lib/transcript-format.ts` — organiza o texto em parágrafos com `[mm:ss]` e `Falante N:`.
- `src/lib/export-transcript.ts` — gera a transcrição interativa (um único arquivo HTML com o áudio dentro).
- `src/lib/ata.ts`, `src/lib/ata-docx.ts`, `src/components/AtaPanel.tsx` — a ata de audiência (texto, HTML e Word).
- `src/lib/audio-compress.ts` — compacta o áudio (Opus) para caber nos arquivos interativos.
- `src/App.tsx` — a interface.

## Limitações

- A identificação de falantes funciona bem em conversas com vozes distintas, mas pode errar com vozes
  muito parecidas, falas muito curtas (“sim”, “aham”) ou pessoas falando ao mesmo tempo.
- O primeiro uso precisa de internet para baixar o modelo (de huggingface.co).
- Arquivos muito longos usam bastante memória; se o navegador travar, use partes menores ou a qualidade Rápida.

## Créditos e licenças dos dados

- **Dicionário VERO** (Verificador Ortográfico Livre, Raimundo Santos Moura) — LGPL-3.0 / MPL-2.0,
  via pacote `dictionary-pt` (wooorm/dictionaries). Arquivos `public/lexico/pt_BR.*.gz`.
- **Frequências de palavras**: wordfreq (Robyn Speer), dados sob CC BY-SA 4.0. Arquivo
  `public/lexico/palavras-pt.tsv.gz` (palavras confirmadas pelo VERO, com a frequência).
- **Hunspell no navegador**: `hunspell-asm` (MIT).
- **Modelos de IA** (baixados do Hugging Face no primeiro uso): Whisper (OpenAI, MIT), pyannote
  segmentation 3.0 (MIT), WeSpeaker ResNet34 (Apache-2.0), XLM-RoBERTa base (MIT).
