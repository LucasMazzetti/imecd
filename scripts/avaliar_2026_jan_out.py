"""Avaliação adicional de jan–out/2026 (DEC-027 a; Pedido EXT-1a). Caráter estritamente DESCRITIVO.

Uso (PowerShell, na raiz do repositório):
    .\\.venv\\Scripts\\python.exe scripts\\avaliar_2026_jan_out.py

O que faz:

1. Lê a extração já versionada em ``data/raw_extensao/`` (SHA-256 conferido contra
   ``SHA256SUMS.txt`` e travas do Pedido 6: série 2005-01 a 2026-10, 2005–2025 idêntico a
   ``data/raw/``). Não baixa nada e não altera ``data/raw_extensao/``.
2. Prevê os 10 alvos mensais já publicados de 2026-01 a 2026-10 com os 7 modelos
   CONGELADOS do P3 (ingenuo, media12, sazonal, ar_sazonal, sarima, ridge, rf), nas 2
   janelas (expansiva e deslizante96, W = 96) e nos 5 horizontes (1, 2, 3, 6, 12): 700
   previsões. Em cada h, a origem é m(t) = alvo − h, e a série entregue aos modelos é
   cortada em m(t) (DEC-014: nada posterior à origem entra na estimação).
3. Grava ``results/predictions/ext_avaliacao_2026_jan_out.csv`` (esquema da Seção 9,
   ``protocolo = "P3_avaliacao_2026"``, ``observado`` e ``erro`` preenchidos) e
   ``results/tables/ext_t01_avaliacao_2026_jan_out.csv`` (por janela, h e modelo:
   ``n_alvos``, RMSE, MAE e razão RMSE sobre o ingênuo). Recusa sobrescrever.

Caráter descritivo (DEC-027 a): esta avaliação adicional de jan–out/2026, fora do recorte
2005–2025, é DESCRITIVA e NÃO mede o viés pseudo-fora-da-amostra, porque jan–set/2026
estavam no período de avaliação do V6 e todos esses meses foram publicados antes do
desenho de 25/11/2026. Não há teste de Diebold-Mariano, correção de Holm nem veredito
estatístico (DEC-016): o resumo traz só medidas de erro, sem p-valor.

Continuidade do P3 (DEC-019 e DEC-028): nenhum modelo, variável, grade ou hiperparâmetro
novo. As funções de origem única são as de ``scripts/prever_prospectiva_2026.py`` (que
chamam ``src/imecd`` com os asserts da DEC-014). Calendários:

- SARIMA: a contagem segue a sequência do P3 (2013-01 = índice 0). As origens
  necessárias vão de 2025-01 (índice 144, revisão da grade completa) a 2026-09, com nova
  revisão em 2026-01 (índice 156); nas demais, só a ordem vigente é reestimada. Nas
  origens 2025-01 a 2025-11, que já existem no P3, o script exige a mesma ordem e as
  mesmas previsões gravadas em ``e3_previsoes.csv`` (diferença < 1e-9).
- RF: busca a cada 12 origens da sequência de cada h (``origem_busca_rf``). Para os alvos
  2026-01 a 2026-10, as 10 origens de cada h caem numa só busca, feita na origem do alvo
  2026-01 (2025-12 em h=1, 2025-11 em h=2, 2025-10 em h=3, 2025-07 em h=6 e 2025-01 em
  h=12), com o treino daquela origem.
- Ridge (α) e AR-sazonal (p e dummies) selecionam na própria origem.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from imecd.atributos import COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos  # noqa: E402
from imecd.econometria import GRADE_SARIMA, PERIODO_SELECAO_SARIMA, sequencia_origens  # noqa: E402
from imecd.ml import escolher_params_rf  # noqa: E402
from imecd.protocolo import (  # noqa: E402
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    JANELAS,
    W_DESLIZANTE,
    linha_teste,
    recortar_serie_origem,
    treino_ml,
)


def _importar_prospectiva():
    """Importa ``scripts/prever_prospectiva_2026.py`` pelo caminho (sem executar o ``main``)."""
    spec = importlib.util.spec_from_file_location(
        "prever_prospectiva_2026", RAIZ / "scripts" / "prever_prospectiva_2026.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pp = _importar_prospectiva()

ARQ_P3 = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_PREVISOES = Path("results") / "predictions" / "ext_avaliacao_2026_jan_out.csv"
ARQ_TABELA = Path("results") / "tables" / "ext_t01_avaliacao_2026_jan_out.csv"
PROTOCOLO = "P3_avaliacao_2026"
ALVOS = pd.date_range("2026-01-01", "2026-10-01", freq="MS")
ULTIMO_MES = pd.Timestamp("2026-10-01")
MODELOS = pp.MODELOS
BENCHMARKS = pp.BENCHMARKS
COLUNAS_TABELA = ["janela", "h", "modelo", "n_alvos", "RMSE", "MAE", "razao_RMSE_ingenuo"]
IDX_P3_2025_01 = 144  # posição de 2025-01 na sequência de origens do P3 (2013-01 = 0)


# ================================================================ origens e anti-vazamento
def origens_alvos(h: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Pares (origem m(t), alvo) do horizonte h para os alvos 2026-01 a 2026-10, com m(t) = alvo − h."""
    pares = [(alvo - pd.DateOffset(months=h), alvo) for alvo in ALVOS]
    assert len(pares) == 10 and all(m + pd.DateOffset(months=h) == a for m, a in pares)
    return pares


def serie_na_origem(serie: pd.Series, m_t: pd.Timestamp) -> pd.Series:
    """Informação publicada na origem: ``serie`` cortada em ``m_t`` (DEC-014, regra 1).

    Asserts: a série cortada termina exatamente em ``m_t`` e não tem nenhum mês posterior.
    """
    ate = serie.loc[:m_t]
    assert len(ate) > 0 and ate.index[-1] == m_t, f"Série não termina na origem {m_t:%Y-%m}"
    assert not (ate.index > m_t).any(), "Mês posterior à origem na série da origem"
    return ate


def conferir_origem(ate: pd.Series, m_t: pd.Timestamp, h: int, janela: str) -> None:
    """Asserts da DEC-014 numa origem: alvo fora da série, janela de 96 meses e treino do ML até m(t).

    Confere que o alvo m(t) + h não está na série da origem; que, na ``deslizante96``, o
    recorte tem 96 meses e nada antes de m(t) − 95; e que o treino do ML tem
    ``max(m(s)) + h ≤ m(t)`` (data do último rótulo ≤ m(t)) e a linha de teste é m(t).
    """
    assert ate.index[-1] == m_t and (m_t + pd.DateOffset(months=h)) not in ate.index, "Alvo dentro da série: vazamento"
    info = recortar_serie_origem(ate, m_t, janela=janela)
    assert info.index[-1] == m_t
    if janela == "deslizante96":
        assert len(info) == W_DESLIZANTE and info.index[0] == m_t - pd.DateOffset(months=W_DESLIZANTE - 1)
    base = construir_atributos(ate, h=h)
    tr = treino_ml(base, m_t, h=h, janela=janela)
    te = linha_teste(base, m_t, h=h)
    assert tr[COLUNA_DATA_ALVO].max() <= m_t and tr.index.max() + pd.DateOffset(months=h) <= m_t
    assert te.index[0] == m_t and COLUNA_ALVO not in te.columns


# ================================================================ SARIMA (calendário do P3)
def ordem_sarima_gravada(prev_p3: pd.DataFrame, janela: str, m_t: pd.Timestamp) -> tuple[tuple, tuple] | None:
    """Ordem SARIMA gravada no P3 numa origem (``None`` se a origem não está no P3)."""
    import json
    g = prev_p3[(prev_p3["janela"] == janela) & (prev_p3["modelo"] == "sarima")
                & (prev_p3["origem_m_t"] == f"{m_t:%Y-%m}")]
    if g.empty:
        return None
    ordens = {(tuple(p["order"]), tuple(p["seasonal_order"])) for p in map(json.loads, g["parametros"])}
    assert len(ordens) == 1, "Ordens diferentes na mesma origem do P3"
    return ordens.pop()


def sarima_calendario(serie: pd.Series, janela: str, prev_p3: pd.DataFrame) -> dict:
    """SARIMA de 2025-01 a 2026-09 no calendário do P3; devolve ``{origem: (previsões por h, n_treino, parametros)}``.

    Índice 144 (2025-01) e 156 (2026-01): grade completa; demais origens: só a ordem
    vigente. Cada origem usa a série cortada nela. Nas origens 2025-01 a 2025-11 (que
    existem no P3) exige a mesma ordem e as mesmas previsões gravadas (< 1e-9).
    """
    seq = sequencia_origens("P3")
    assert f"{seq[IDX_P3_2025_01]:%Y-%m}" == "2025-01" and IDX_P3_2025_01 % PERIODO_SELECAO_SARIMA == 0
    inicio, fim = seq[IDX_P3_2025_01], ULTIMO_MES - pd.DateOffset(months=1)
    saida, vigente = {}, None
    for idx, m_t in enumerate(pd.date_range(inicio, fim, freq="MS"), start=IDX_P3_2025_01):
        grade = GRADE_SARIMA if (vigente is None or idx % PERIODO_SELECAO_SARIMA == 0) else (vigente,)
        r, n, par = pp.prever_sarima(serie_na_origem(serie, m_t), m_t, janela, HORIZONTES_P3, grade)
        vigente = (r.order, r.seasonal_order)
        gravada = ordem_sarima_gravada(prev_p3, janela, m_t)
        if m_t <= seq[-1]:
            assert gravada == vigente, f"SARIMA {janela} {m_t:%Y-%m}: ordem diferente da gravada no P3"
            g = prev_p3[(prev_p3["janela"] == janela) & (prev_p3["modelo"] == "sarima")
                        & (prev_p3["origem_m_t"] == f"{m_t:%Y-%m}")]
            for linha in g.itertuples():
                assert abs(r.previsoes[int(linha.h)] - linha.previsto) < 1e-9 and n == linha.n_treino
        else:
            assert gravada is None
        saida[m_t] = (r.previsoes, n, par)
    return saida


# ================================================================ RF (busca periódica)
def params_rf(serie: pd.Series, janela: str, h: int, m_t: pd.Timestamp, cache: dict) -> dict:
    """Hiperparâmetros do RF vigentes em ``m_t``: busca na origem ``origem_busca_rf(h, m_t)``, só com o treino dela.

    ``cache`` guarda uma busca por (janela, h, origem da busca), como no P3.
    """
    m_b = pp.origem_busca_rf(h, m_t)
    assert m_b <= m_t
    chave = (janela, h, m_b)
    if chave not in cache:
        ate = serie_na_origem(serie, m_b)
        tr = treino_ml(construir_atributos(ate, h=h), m_b, h=h, janela=janela)
        assert tr[COLUNA_DATA_ALVO].max() <= m_b
        cache[chave] = escolher_params_rf(tr, h=h, janela=janela, modo="P3")
    return cache[chave]


# ================================================================ montagem e conferência
def _linha(janela: str, h: int, modelo: str, m_t: pd.Timestamp, alvo: pd.Timestamp, observado: float,
           previsto: float, n_treino: int, parametros: str) -> dict:
    """Uma linha do esquema da Seção 9, com ``erro = observado − previsto`` (convenção do P3)."""
    return {"protocolo": PROTOCOLO, "janela": janela, "h": int(h), "modelo": modelo,
            "origem_m_t": f"{m_t:%Y-%m}", "alvo": f"{alvo:%Y-%m}", "observado": float(observado),
            "previsto": float(previsto), "erro": float(observado) - float(previsto),
            "n_treino": int(n_treino), "parametros": parametros}


def montar_avaliacao(serie: pd.Series, prev_p3: pd.DataFrame) -> pd.DataFrame:
    """Previsões dos 7 modelos congelados × 2 janelas × 5 horizontes × 10 alvos (700 linhas, esquema da Seção 9)."""
    assert serie.index[-1] == ULTIMO_MES and not (serie.index > ULTIMO_MES).any(), "Série com mês posterior a 2026-10"
    linhas, cache_rf = [], {}
    for janela in JANELAS:
        sarima = sarima_calendario(serie, janela, prev_p3)
        for h in HORIZONTES_P3:
            for m_t, alvo in origens_alvos(h):
                ate = serie_na_origem(serie, m_t)
                conferir_origem(ate, m_t, h, janela)
                obs = serie.loc[alvo]
                for modelo in BENCHMARKS:
                    linhas.append(_linha(janela, h, modelo, m_t, alvo, obs, *pp.prever_benchmark(ate, m_t, janela, modelo, h)))
                prev, n, par = pp.prever_ar_sazonal(ate, m_t, janela, HORIZONTES_P3)
                linhas.append(_linha(janela, h, "ar_sazonal", m_t, alvo, obs, prev[h], n, par))
                prev, n, par = sarima[m_t]
                linhas.append(_linha(janela, h, "sarima", m_t, alvo, obs, prev[h], n, par))
                linhas.append(_linha(janela, h, "ridge", m_t, alvo, obs, *pp.prever_ml(ate, m_t, janela, "ridge", h)))
                p_rf = params_rf(serie, janela, h, m_t, cache_rf)
                linhas.append(_linha(janela, h, "rf", m_t, alvo, obs,
                                     *pp.prever_ml(ate, m_t, janela, "rf", h, params_rf=p_rf)))
    df = pd.DataFrame(linhas, columns=COLUNAS_PREVISOES)
    ordem_m = {m: i for i, m in enumerate(MODELOS)}
    ordem_j = {j: i for i, j in enumerate(JANELAS)}
    df = df.sort_values(["janela", "modelo", "h", "alvo"],
                        key=lambda s: s.map(ordem_m) if s.name == "modelo" else (s.map(ordem_j) if s.name == "janela" else s),
                        kind="mergesort").reset_index(drop=True)
    conferir_avaliacao(df, serie)
    return df


def conferir_avaliacao(df: pd.DataFrame, serie: pd.Series) -> None:
    """Asserts de ``ext_avaliacao_2026_jan_out.csv``.

    700 linhas no esquema da Seção 9, sem NaN; chaves únicas; alvos exatamente 2026-01 a
    2026-10 em cada (janela, h, modelo); ``origem_m_t = alvo − h``; ``observado`` igual à
    série; ``erro = observado − previsto``; na ``deslizante96``, treino do ML com 85 − h linhas.
    """
    assert list(df.columns) == COLUNAS_PREVISOES
    assert len(df) == len(MODELOS) * len(JANELAS) * len(HORIZONTES_P3) * len(ALVOS) == 700
    assert not df.isna().any().any(), "NaN nas previsões"
    assert (df["protocolo"] == PROTOCOLO).all()
    assert not df.duplicated(["janela", "h", "modelo", "alvo"]).any()
    assert set(df["modelo"]) == set(MODELOS) and set(df["janela"]) == set(JANELAS) and set(df["h"]) == set(HORIZONTES_P3)
    alvos = [f"{a:%Y-%m}" for a in ALVOS]
    for _, g in df.groupby(["janela", "h", "modelo"]):
        assert sorted(g["alvo"]) == alvos
    origem = df.apply(lambda r: f"{pd.Timestamp(r.alvo + '-01') - pd.DateOffset(months=int(r.h)):%Y-%m}", axis=1)
    assert (df["origem_m_t"] == origem).all(), "origem_m_t diferente de alvo − h"
    assert (df["origem_m_t"] < df["alvo"]).all()
    obs = df["alvo"].map(lambda a: float(serie.loc[pd.Timestamp(a + "-01")]))
    assert (df["observado"].to_numpy() == obs.to_numpy()).all()
    assert np.allclose(df["erro"], df["observado"] - df["previsto"], rtol=0, atol=1e-12)
    assert np.isfinite(df[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all() and (df["n_treino"] > 0).all()
    ml_desl = df[(df["janela"] == "deslizante96") & df["modelo"].isin(["ridge", "rf"])]
    assert (ml_desl["n_treino"] == 85 - ml_desl["h"]).all()


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    """Resumo descritivo por janela, h e modelo: ``n_alvos``, RMSE, MAE e razão RMSE sobre o ingênuo.

    Sem teste de Diebold-Mariano, sem p-valor e sem correção de Holm (DEC-027 a: descritivo).
    """
    linhas = []
    for (janela, h, modelo), g in df.groupby(["janela", "h", "modelo"], sort=False):
        e = g["erro"].to_numpy(dtype=float)
        linhas.append({"janela": janela, "h": int(h), "modelo": modelo, "n_alvos": len(e),
                       "RMSE": math.sqrt(float(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e)))})
    tab = pd.DataFrame(linhas)
    ref = tab[tab["modelo"] == "ingenuo"].set_index(["janela", "h"])["RMSE"]
    tab["razao_RMSE_ingenuo"] = [r / ref.loc[(j, h)] for j, h, r in zip(tab["janela"], tab["h"], tab["RMSE"])]
    tab = tab[COLUNAS_TABELA]
    conferir_resumo(tab, df)
    return tab


def conferir_resumo(tab: pd.DataFrame, df: pd.DataFrame) -> None:
    """Asserts do resumo: 70 linhas, ``n_alvos = 10``, métricas recalculadas dos erros e nenhuma coluna de DM/Holm."""
    assert list(tab.columns) == COLUNAS_TABELA
    assert not any(t in c.lower() for c in tab.columns for t in ("dm", "holm", "p_", "pvalor", "p_valor"))
    assert len(tab) == 70 and (tab["n_alvos"] == 10).all() and not tab.isna().any().any()
    for r in tab.itertuples():
        e = df[(df["janela"] == r.janela) & (df["h"] == r.h) & (df["modelo"] == r.modelo)]["erro"].to_numpy(dtype=float)
        assert len(e) == r.n_alvos
        assert abs(r.RMSE - math.sqrt(float(np.mean(e ** 2)))) < 1e-12 and abs(r.MAE - float(np.mean(np.abs(e)))) < 1e-12
    assert np.allclose(tab.loc[tab["modelo"] == "ingenuo", "razao_RMSE_ingenuo"], 1.0, rtol=0, atol=1e-15)


def main(argv=None) -> int:
    """Ponto de entrada: grava as previsões e o resumo descritivo de jan–out/2026 (recusa sobrescrever)."""
    for arq in (ARQ_PREVISOES, ARQ_TABELA):
        if (RAIZ / arq).exists():
            raise FileExistsError(f"{arq.as_posix()} já existe; a avaliação adicional é congelada.")
    serie = pp.carregar_serie_extensao(RAIZ)
    prev_p3 = pd.read_csv(RAIZ / ARQ_P3, dtype={"origem_m_t": str, "alvo": str})
    df = montar_avaliacao(serie, prev_p3)
    tab = resumir(df)
    df.to_csv(RAIZ / ARQ_PREVISOES, index=False, lineterminator="\n")
    tab.to_csv(RAIZ / ARQ_TABELA, index=False, lineterminator="\n")
    print(f"[gravado] {ARQ_PREVISOES.as_posix()}: {len(df)} previsões, alvos {df['alvo'].min()} a {df['alvo'].max()}")
    print(f"[gravado] {ARQ_TABELA.as_posix()}: {len(tab)} linhas (descritivo; sem DM, p-valor ou Holm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
