"""Confere o registro de comentários da revisão por pares (`article/revisao_pares.md`, WP-14).

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\conferir_revisao_pares.py

Regras conferidas (Seção 2 do registro e WP-14 do plano):

- cada linha da tabela entre ``<!-- REGISTRO -->`` e ``<!-- /REGISTRO -->`` tem os 9 campos
  preenchidos, ID único e data no formato AAAA-MM-DD;
- "Altera protocolo?" é ``sim`` ou ``não``;
- se ``sim``, a coluna DEC cita um DEC **novo** (DEC-020 em diante) que já existe em
  ``docs/diario_decisoes.md``; DEC-013 a DEC-019 não autorizam mudança de protocolo.

Devolve 0 se não houver problemas (inclusive com a tabela vazia) e 1 caso contrário.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQ_REGISTRO = Path("article") / "revisao_pares.md"
ARQ_DIARIO = Path("docs") / "diario_decisoes.md"
COLUNAS = ["ID", "Data", "Revisor", "Comentário", "Resposta", "Alteração feita", "Onde", "Altera protocolo?", "DEC"]
PRIMEIRO_DEC_NOVO = 20


def ler_registro(texto: str) -> list[dict[str, str]]:
    """Lê as linhas da tabela entre os marcadores ``REGISTRO``; exige o cabeçalho de ``COLUNAS``.

    Levanta ``ValueError`` se os marcadores ou o cabeçalho estiverem ausentes ou diferentes.
    Devolve uma lista de dicionários (coluna → texto sem espaços nas pontas).
    """
    m = re.search(r"<!-- REGISTRO -->\n(.*?)<!-- /REGISTRO -->", texto, re.DOTALL)
    if not m:
        raise ValueError("Marcadores <!-- REGISTRO --> e <!-- /REGISTRO --> ausentes.")
    linhas = [l.strip() for l in m.group(1).splitlines() if l.strip()]
    if len(linhas) < 2:
        raise ValueError("Tabela do registro sem cabeçalho.")
    celulas = lambda l: [c.strip() for c in l.strip("|").split("|")]  # noqa: E731
    if celulas(linhas[0]) != COLUNAS:
        raise ValueError(f"Cabeçalho do registro diferente de {COLUNAS}.")
    registros = []
    for l in linhas[2:]:
        valores = celulas(l)
        if len(valores) != len(COLUNAS):
            raise ValueError(f"Linha com {len(valores)} colunas (esperadas {len(COLUNAS)}): {l}")
        registros.append(dict(zip(COLUNAS, valores)))
    return registros


def decs_do_diario(texto: str) -> set[int]:
    """Números dos DECs registrados no diário (títulos ``### DEC-NNN`` ou linhas ``| DEC-NNN |`` do índice)."""
    return {int(n) for n in re.findall(r"(?:^### DEC-|^\| DEC-)(\d{3})", texto, re.MULTILINE)}


def conferir_registro(registros: list[dict[str, str]], decs_existentes: set[int]) -> list[str]:
    """Lista os problemas do registro (vazia se estiver conforme as regras do WP-14)."""
    problemas, ids = [], set()
    for r in registros:
        rid = r["ID"] or "?"
        vazios = [c for c in COLUNAS if not r[c]]
        if vazios:
            problemas.append(f"{rid}: campos vazios {vazios}")
        if r["ID"] in ids:
            problemas.append(f"{rid}: ID repetido")
        ids.add(r["ID"])
        if r["Data"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["Data"]):
            problemas.append(f"{rid}: data fora do formato AAAA-MM-DD")
        altera = r["Altera protocolo?"].lower()
        if altera not in ("sim", "não"):
            problemas.append(f"{rid}: 'Altera protocolo?' deve ser 'sim' ou 'não'")
        if altera == "sim":
            citados = [int(n) for n in re.findall(r"DEC-(\d{3})", r["DEC"])]
            novos = [n for n in citados if n >= PRIMEIRO_DEC_NOVO]
            if not novos:
                problemas.append(f"{rid}: altera o protocolo sem DEC novo (DEC-{PRIMEIRO_DEC_NOVO:03d} em diante)")
            for n in novos:
                if n not in decs_existentes:
                    problemas.append(f"{rid}: DEC-{n:03d} não está registrado em docs/diario_decisoes.md")
    return problemas


def main(raiz: Path = RAIZ, informar=print) -> int:
    """Confere o registro do repositório e imprime o resultado; devolve 0 (conforme) ou 1 (com problemas)."""
    registros = ler_registro((raiz / ARQ_REGISTRO).read_text(encoding="utf-8"))
    problemas = conferir_registro(registros, decs_do_diario((raiz / ARQ_DIARIO).read_text(encoding="utf-8")))
    for p in problemas:
        informar(f"[falha] {p}")
    informar(f"[info] {len(registros)} comentário(s) registrado(s); {len(problemas)} problema(s).")
    return 1 if problemas else 0


if __name__ == "__main__":
    sys.exit(main())
