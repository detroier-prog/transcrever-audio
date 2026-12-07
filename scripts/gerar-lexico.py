#!/usr/bin/env python3
"""
Gera o léxico usado pela revisão de palavras (public/lexico/):

- palavras-pt.tsv.gz  palavras do português realmente usadas, com a frequência (escala Zipf),
                      confirmadas pelo corretor ortográfico (Hunspell + dicionário VERO), mais
                      estrangeirismos comuns ("ok", "online", "e-mail"…).
- pt_BR.aff.gz / pt_BR.dic.gz  o dicionário VERO, para o Hunspell que roda no navegador.

Requisitos: `pip install wordfreq`, o programa `hunspell` (apt install hunspell) e
`npm install` (traz o pacote dictionary-pt).

Fontes e licenças:
- Frequências: wordfreq (Robyn Speer), dados sob CC BY-SA 4.0.
- Dicionário: VERO – Verificador Ortográfico Livre (Raimundo Santos Moura), LGPL-3.0 / MPL-2.0,
  via pacote dictionary-pt (wooorm/dictionaries).
"""
import gzip
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata

from wordfreq import top_n_list, zipf_frequency

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, "public", "lexico")
DIC = os.path.join(RAIZ, "node_modules", "dictionary-pt")
LETRAS = re.compile(r"^[a-záàâãéêíóôõúüç]+$")


def sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def main() -> None:
    os.makedirs(SAIDA, exist_ok=True)
    freq = {}
    for w in top_n_list("pt", 400000, wordlist="large"):
        if LETRAS.match(w):
            freq[w] = zipf_frequency(w, "pt", wordlist="large")

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(DIC, "index.aff"), os.path.join(tmp, "pt_BR.aff"))
        shutil.copy(os.path.join(DIC, "index.dic"), os.path.join(tmp, "pt_BR.dic"))
        saida = subprocess.run(
            ["hunspell", "-i", "utf-8", "-d", os.path.join(tmp, "pt_BR"), "-G"],
            input="\n".join(freq), capture_output=True, text=True, check=True,
            env={**os.environ, "LC_ALL": "C.UTF-8"},
        ).stdout
    validas = {w for w in saida.split() if w in freq}

    # Estrangeirismos frequentes que o VERO não tem — mas não a versão sem acento de uma palavra
    # correta ("voce", "nao"), que é erro de digitação.
    validas_sem_acento = {sem_acento(w) for w in validas}
    emprestadas = {
        w for w, z in freq.items()
        if w not in validas and z >= 3.5 and not (w == sem_acento(w) and w in validas_sem_acento)
    }

    linhas = sorted(((w, freq[w], "v") for w in validas), key=lambda x: -x[1])
    linhas += sorted(((w, freq[w], "e") for w in emprestadas), key=lambda x: -x[1])
    with gzip.open(os.path.join(SAIDA, "palavras-pt.tsv.gz"), "wt", encoding="utf-8", compresslevel=9) as f:
        f.write("# palavra\tfrequencia_zipf\tv=verificada pelo VERO, e=estrangeirismo comum\n")
        for w, z, tipo in linhas:
            f.write(f"{w}\t{z:.2f}\t{tipo}\n")

    for nome in ("aff", "dic"):
        with open(os.path.join(DIC, f"index.{nome}"), "rb") as src, gzip.open(
            os.path.join(SAIDA, f"pt_BR.{nome}.gz"), "wb", compresslevel=9
        ) as dst:
            shutil.copyfileobj(src, dst)

    print(f"{len(validas)} palavras verificadas + {len(emprestadas)} estrangeirismos")


if __name__ == "__main__":
    main()
