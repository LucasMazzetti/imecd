"""Gera as tabelas da Etapa 3 a partir das previsões gravadas (WP-08); as figuras ficam para o WP-10.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\gerar_tabelas_figuras.py

Lê **somente** ``results/predictions/e3_previsoes.csv`` (P3: alvos 2014-01 a 2025-12,
N = 144) e ``results/predictions/e3_ancora_h1_2013_2025.csv`` (âncora h = 1, alvos
2013-01 a 2025-12, N = 156) — nenhuma previsão é recalculada — e grava:

- ``results/tables/e3_t01_metricas.csv`` e ``results/tables/e3_t02_dm.csv`` (Seção 6.5);
- ``results/tables/e3_t01_ancora_h1.csv`` e ``results/tables/e3_t02_ancora_h1.csv``
  (mesmos esquemas, só para a âncora, nunca misturados ao recorte principal).

Divisor das autocovariâncias: todas as variantes do DM (principal, Bartlett h − 1,
Newey-West e perda absoluta), inclusive as da âncora (h = 1, N = 156), usam o divisor
``T`` da DEC-018. A tabela histórica ``results/semana10/t10_dm_sensibilidade.csv`` da
Semana 10 usou divisor ``T − k`` nas colunas HAC; por isso os p-valores de Bartlett e
Newey-West da âncora não precisam coincidir com os de ``t10`` (o DM principal coincide,
porque em h = 1 não há autocovariâncias e os dois divisores dão o mesmo resultado).

Imprime o enquadramento literal da DEC-016 (ridge e rf × ar_sazonal, recorte completo)
e a contagem de ``variancia_fallback``. ``--apenas-tabelas`` é o comportamento atual;
o gancho ``gerar_figuras`` será preenchido no WP-10.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402

from imecd.avaliacao import (  # noqa: E402
    COLUNAS_DM,
    COLUNAS_METRICAS,
    RECORTE_ANCORA,
    calcular_dm,
    calcular_metricas,
    veredito_dec016,
)
from imecd.protocolo import COLUNAS_PREVISOES  # noqa: E402

ARQ_PREVISOES = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_ANCORA = Path("results") / "predictions" / "e3_ancora_h1_2013_2025.csv"
PASTA_TABELAS = Path("results") / "tables"
ARQ_T01 = PASTA_TABELAS / "e3_t01_metricas.csv"
ARQ_T02 = PASTA_TABELAS / "e3_t02_dm.csv"
ARQ_T01_ANCORA = PASTA_TABELAS / "e3_t01_ancora_h1.csv"
ARQ_T02_ANCORA = PASTA_TABELAS / "e3_t02_ancora_h1.csv"
DTYPES = {"protocolo": str, "janela": str, "h": int, "modelo": str, "origem_m_t": str, "alvo": str,
          "n_treino": int, "parametros": str}


def ler_previsoes(caminho: Path, protocolo: str) -> pd.DataFrame:
    """Lê um arquivo de previsões e confere colunas da Seção 6.5 e rótulo de protocolo."""
    df = pd.read_csv(caminho, dtype=DTYPES)
    assert list(df.columns) == COLUNAS_PREVISOES, f"Colunas fora da Seção 6.5 em {caminho.name}"
    assert (df["protocolo"] == protocolo).all(), f"Protocolo diferente de {protocolo!r} em {caminho.name}"
    return df


def gerar_tabelas(raiz: Path = RAIZ, informar=print) -> dict[str, pd.DataFrame]:
    """Calcula e grava as quatro tabelas da Etapa 3 a partir das previsões; devolve os DataFrames por nome de arquivo."""
    prev = ler_previsoes(raiz / ARQ_PREVISOES, "P3")
    tabelas = {
        ARQ_T01: calcular_metricas(prev),
        ARQ_T02: calcular_dm(prev),
    }
    if (raiz / ARQ_ANCORA).exists():
        ancora = ler_previsoes(raiz / ARQ_ANCORA, "semana10")
        tabelas[ARQ_T01_ANCORA] = calcular_metricas(ancora, recortes=[RECORTE_ANCORA])
        tabelas[ARQ_T02_ANCORA] = calcular_dm(ancora)
    (raiz / PASTA_TABELAS).mkdir(parents=True, exist_ok=True)
    for arq, df in tabelas.items():
        colunas = COLUNAS_METRICAS if "t01" in arq.name else COLUNAS_DM
        assert list(df.columns) == colunas
        df.to_csv(raiz / arq, index=False, lineterminator="\n")
        informar(f"[gravado] {arq.as_posix()}: {len(df)} linhas")
    return {arq.name: df for arq, df in tabelas.items()}


def resumir(tabelas: dict[str, pd.DataFrame], informar=print) -> pd.DataFrame:
    """Imprime a contagem de ``variancia_fallback`` e o enquadramento da DEC-016; devolve a tabela de vereditos."""
    dm = tabelas[ARQ_T02.name]
    fallbacks = dm[dm["variancia_fallback"]]
    informar(f"[info] variancia_fallback == True: {len(fallbacks)} de {len(dm)} linhas de {ARQ_T02.name}")
    for _, r in fallbacks.iterrows():
        informar(f"       {r['janela']} h={r['h']} {r['familia']}: {r['modelo_A']} × {r['modelo_B']}")
    vered = veredito_dec016(tabelas[ARQ_T01.name], dm)
    informar("[info] DEC-016 (família primária, recorte completo):")
    for _, r in vered.iterrows():
        informar(
            f"       {r['janela']:12s} h={r['h']:2d} {r['modelo']:5s} RMSE_rel={r['RMSE_rel_ar']:.4f} "
            f"MAE_rel={r['MAE_rel_ar']:.4f} p_holm={r['p_holm']:.4f} → {r['veredito']}"
        )
    return vered


def gerar_figuras(raiz: Path = RAIZ, informar=print) -> None:
    """Gancho para as figuras do artigo (WP-10): ainda não implementado."""
    informar("[info] figuras: pertencem ao WP-10 (ainda não implementadas)")


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada: gera as tabelas (e, no WP-10, as figuras); devolve 0 em caso de sucesso."""
    p = argparse.ArgumentParser(description="Tabelas (WP-08) e figuras (WP-10) da Etapa 3 a partir das previsões.")
    p.add_argument("--apenas-tabelas", action="store_true", help="gera só as tabelas (comportamento atual)")
    args = p.parse_args(argv)
    tabelas = gerar_tabelas(RAIZ)
    resumir(tabelas)
    if not args.apenas_tabelas:
        gerar_figuras(RAIZ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
