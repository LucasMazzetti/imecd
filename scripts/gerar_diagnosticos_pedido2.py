"""Gera as três tabelas descritivas do Pedido 2 (especificação v1.2): ``e3_t08``, ``e3_t09`` e ``e3_t10``.

Uso (PowerShell, na raiz do repositório)::

    .\\.venv\\Scripts\\python.exe scripts\\gerar_diagnosticos_pedido2.py

Lê somente a série congelada de ``data/raw/`` (com conferência de SHA-256),
``results/predictions/e3_previsoes.csv`` e ``results/semana10/t02_teste_sazonalidade.csv``.
Grava apenas os três arquivos novos em ``results/tables/``; nenhum arquivo existente de
``results/`` é alterado (``assert`` por hash antes e depois).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from imecd.dados import carregar_ipca  # noqa: E402
from imecd.diagnosticos import (  # noqa: E402
    COLUNAS_T08,
    COLUNAS_T09,
    COLUNAS_T10,
    calcular_distribuicao_erros,
    calcular_exemplo_origem,
    calcular_sazonalidade,
    conferir_r2_semana10,
)

PASTA_TABELAS = Path("results") / "tables"
ARQ_PREVISOES = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_T02_SEMANA10 = Path("results") / "semana10" / "t02_teste_sazonalidade.csv"
ARQ_T08 = PASTA_TABELAS / "e3_t08_exemplo_origem_h6.csv"
ARQ_T09 = PASTA_TABELAS / "e3_t09_sazonalidade.csv"
ARQ_T10 = PASTA_TABELAS / "e3_t10_distribuicao_erros.csv"
COLUNAS = {ARQ_T08: COLUNAS_T08, ARQ_T09: COLUNAS_T09, ARQ_T10: COLUNAS_T10}
DTYPES = {"origem_m_t": str, "alvo": str, "parametros": str}


def hashes_results(raiz: Path, ignorar: set[Path]) -> dict[str, str]:
    """Devolve o SHA-256 de cada arquivo de ``results/`` (exceto os caminhos em ``ignorar``), por caminho relativo."""
    pasta = raiz / "results"
    return {
        p.relative_to(raiz).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(pasta.rglob("*"))
        if p.is_file() and p.relative_to(raiz) not in ignorar
    }


def gerar(raiz: Path = RAIZ, informar=print) -> dict[str, pd.DataFrame]:
    """Calcula e grava ``e3_t08``, ``e3_t09`` e ``e3_t10``; devolve os DataFrames por nome de arquivo.

    Asserts: os R² de 2005-2012 e 2013-2025 batem com o ``t02`` da Semana 10; os n de
    treino batem com ``e3_previsoes.csv``; colunas na ordem da Seção 9 da especificação; e
    nenhum outro arquivo de ``results/`` muda.
    """
    raiz = Path(raiz)
    antes = hashes_results(raiz, set(COLUNAS))
    serie = carregar_ipca(raiz)
    prev = pd.read_csv(raiz / ARQ_PREVISOES, dtype=DTYPES)
    t09 = calcular_sazonalidade(serie)
    conferir_r2_semana10(t09, raiz / ARQ_T02_SEMANA10)
    tabelas = {ARQ_T08: calcular_exemplo_origem(serie, prev), ARQ_T09: t09, ARQ_T10: calcular_distribuicao_erros(prev)}
    (raiz / PASTA_TABELAS).mkdir(parents=True, exist_ok=True)
    for arq, df in tabelas.items():
        assert list(df.columns) == COLUNAS[arq]
        df.to_csv(raiz / arq, index=False, lineterminator="\n")
        informar(f"[gravado] {arq.as_posix()}: {len(df)} linhas")
    assert hashes_results(raiz, set(COLUNAS)) == antes, "Um arquivo existente de results/ mudou"
    return {arq.name: df for arq, df in tabelas.items()}


def main() -> int:
    """Ponto de entrada: gera as três tabelas na raiz do repositório e devolve 0."""
    gerar(RAIZ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
