"""Gera as tabelas (WP-08 e WP-09) e as figuras (WP-10) da Etapa 3 a partir das previsões gravadas.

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
e a contagem de ``variancia_fallback``.

Diagnósticos do WP-09 (``gerar_diagnosticos``; também lê ``data/raw/``): grava
``e3_t03_vies_regime.csv``, ``e3_t04_coef_ridge.csv``, ``e3_t05_importancia_rf.csv``
(permutação no treino da origem, nunca no teste), ``e3_t06_extrapolacao_rf.csv`` e a
sensibilidade opcional ``e3_t07_ar_vs_ml_amostra84.csv``. Leva cerca de 12 min, quase
todo no RF; ``--sem-diagnosticos`` gera só as tabelas do WP-08.

Figuras do WP-10 (``gerar_figuras``): as 6 figuras do artigo em ``results/figures/``
(PNG de 200 dpi, 11,5 cm; ver ``imecd.figuras``), lidas das tabelas já gravadas.
``--apenas-tabelas`` não gera figuras; ``--apenas-figuras`` gera só as figuras, sem
recalcular nenhuma tabela.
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
    COLUNAS_T03,
    COLUNAS_T04,
    COLUNAS_T05,
    COLUNAS_T06,
    COLUNAS_T07,
    N_REPETICOES_PERMUTACAO,
    RECORTE_ANCORA,
    calcular_ar_vs_ml_amostra_ml,
    calcular_coef_ridge,
    calcular_dm,
    calcular_extrapolacao_rf,
    calcular_importancia_rf,
    calcular_metricas,
    calcular_vies_regime,
    veredito_dec016,
)
from imecd.dados import carregar_ipca  # noqa: E402
from imecd.figuras import gerar_figuras as _gerar_figuras_pacote  # noqa: E402
from imecd.ml import N_ARVORES_RF  # noqa: E402
from imecd.protocolo import COLUNAS_PREVISOES  # noqa: E402

ARQ_PREVISOES = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_ANCORA = Path("results") / "predictions" / "e3_ancora_h1_2013_2025.csv"
PASTA_TABELAS = Path("results") / "tables"
ARQ_T01 = PASTA_TABELAS / "e3_t01_metricas.csv"
ARQ_T02 = PASTA_TABELAS / "e3_t02_dm.csv"
ARQ_T01_ANCORA = PASTA_TABELAS / "e3_t01_ancora_h1.csv"
ARQ_T02_ANCORA = PASTA_TABELAS / "e3_t02_ancora_h1.csv"
ARQ_T03 = PASTA_TABELAS / "e3_t03_vies_regime.csv"
ARQ_T04 = PASTA_TABELAS / "e3_t04_coef_ridge.csv"
ARQ_T05 = PASTA_TABELAS / "e3_t05_importancia_rf.csv"
ARQ_T06 = PASTA_TABELAS / "e3_t06_extrapolacao_rf.csv"
ARQ_T07 = PASTA_TABELAS / "e3_t07_ar_vs_ml_amostra84.csv"
COLUNAS_DIAGNOSTICOS = {ARQ_T03: COLUNAS_T03, ARQ_T04: COLUNAS_T04, ARQ_T05: COLUNAS_T05,
                        ARQ_T06: COLUNAS_T06, ARQ_T07: COLUNAS_T07}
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


def gerar_diagnosticos(
    raiz: Path = RAIZ,
    informar=print,
    n_estimators_rf: int = N_ARVORES_RF,
    n_repeats: int = N_REPETICOES_PERMUTACAO,
) -> dict[str, pd.DataFrame]:
    """Calcula e grava as tabelas diagnósticas do WP-09 (``e3_t03`` a ``e3_t07``); devolve os DataFrames por nome de arquivo.

    Lê ``e3_previsoes.csv`` e a série congelada de ``data/raw/`` (com conferência de
    SHA-256 em ``carregar_ipca``); nenhuma previsão do P3 é recalculada ou regravada.
    Ridge e RF são reajustados só nas origens de janeiro, com os hiperparâmetros
    gravados, e com o número oficial de árvores (500) a previsão reajustada precisa
    reproduzir a gravada (|dif| ≤ 1e-9). A importância por permutação usa só o treino da
    origem. ``n_estimators_rf`` e ``n_repeats`` menores só em testes. ``e3_t07`` é a
    sensibilidade opcional do AR-sazonal desde 2005-12 (h = 1, ``expansiva``).
    """
    prev = ler_previsoes(raiz / ARQ_PREVISOES, "P3")
    serie = carregar_ipca(raiz)
    tabelas = {
        ARQ_T03: calcular_vies_regime(prev),
        ARQ_T04: calcular_coef_ridge(serie, prev),
        ARQ_T05: calcular_importancia_rf(serie, prev, n_estimators=n_estimators_rf, n_repeats=n_repeats),
        ARQ_T06: calcular_extrapolacao_rf(serie, prev),
        ARQ_T07: calcular_ar_vs_ml_amostra_ml(serie, prev),
    }
    (raiz / PASTA_TABELAS).mkdir(parents=True, exist_ok=True)
    for arq, df in tabelas.items():
        assert list(df.columns) == COLUNAS_DIAGNOSTICOS[arq]
        df.to_csv(raiz / arq, index=False, lineterminator="\n")
        informar(f"[gravado] {arq.as_posix()}: {len(df)} linhas")
    return {arq.name: df for arq, df in tabelas.items()}


def resumir_diagnosticos(tabelas: dict[str, pd.DataFrame], informar=print) -> None:
    """Imprime, para rf e ar_sazonal, N, RMSE e RMSE_rel_ar dentro e fora do intervalo de treino (``e3_t06``)."""
    t06 = tabelas[ARQ_T06.name]
    informar("[info] e3_t06 (rf × ar_sazonal; fora = observado fora de [mín., máx.] dos rótulos de treino):")
    sel = t06[t06["modelo"] == "rf"]
    for _, r in sel.iterrows():
        informar(
            f"       {r['janela']:12s} h={r['h']:2d} fora={str(r['fora_intervalo_treino']):5s} N={r['N']:3d} "
            f"RMSE_rf={r['RMSE']:.4f} RMSE_rel_ar={r['RMSE_rel_ar']:.4f}"
        )


def gerar_figuras(raiz: Path = RAIZ, informar=print, pasta_saida: Path | None = None) -> dict[str, Path]:
    """Grava as 6 figuras do artigo (WP-10) em ``results/figures/`` a partir das tabelas e previsões já gravadas.

    Usa ``imecd.figuras.gerar_figuras`` (PNG de 200 dpi, 11,5 cm de largura). Não
    recalcula tabelas nem diagnósticos: exige ``e3_previsoes.csv``, ``e3_t01``, ``e3_t02``
    e ``e3_t06`` já existentes. Devolve ``{"fig1": caminho, …}``.
    """
    caminhos = _gerar_figuras_pacote(raiz, pasta_saida)
    for caminho in caminhos.values():
        rel = caminho.relative_to(raiz).as_posix() if caminho.is_relative_to(raiz) else caminho.name
        informar(f"[gravado] {rel}")
    return caminhos


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada: gera tabelas, diagnósticos e figuras conforme as opções; devolve 0 em caso de sucesso."""
    p = argparse.ArgumentParser(description="Tabelas (WP-08), diagnósticos (WP-09) e figuras (WP-10) da Etapa 3.")
    grupo = p.add_mutually_exclusive_group()
    grupo.add_argument("--apenas-tabelas", action="store_true", help="gera só as tabelas (WP-08 e WP-09), sem figuras")
    grupo.add_argument("--apenas-figuras", action="store_true",
                       help="gera só as 6 figuras, a partir das tabelas já gravadas (segundos)")
    p.add_argument("--sem-diagnosticos", action="store_true",
                   help="não recalcula as tabelas do WP-09 (e3_t03 a e3_t07)")
    args = p.parse_args(argv)
    if not args.apenas_figuras:
        tabelas = gerar_tabelas(RAIZ)
        resumir(tabelas)
        if not args.sem_diagnosticos:
            resumir_diagnosticos(gerar_diagnosticos(RAIZ))
    if not args.apenas_tabelas:
        gerar_figuras(RAIZ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
