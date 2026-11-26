"""Teste de regressão do WP-02: o modo ``semana10`` reproduz exatamente t05, t06, t07 e o Holm de t10 da Semana 10."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imecd.avaliacao import (
    MODELOS_SEMANA10,
    calcular_mae,
    calcular_rmse,
    executar_modo_semana10,
)
from imecd.inferencia import ajustar_holm, dm_hln, dm_hln_detalhado

RAIZ = Path(__file__).resolve().parent.parent
PASTA_S10 = RAIZ / "results" / "semana10"
TOLERANCIA_PREVISOES = 1e-9  # NÃO afrouxar (WP-02, critério de aceite)


@pytest.fixture(scope="module")
def previsoes() -> pd.DataFrame:
    """Executa o modo de compatibilidade semana10 uma única vez para todo o módulo (~4 min)."""
    return executar_modo_semana10()


@pytest.fixture(scope="module")
def t05() -> pd.DataFrame:
    """Lê as 156 previsões congeladas da Semana 10."""
    return pd.read_csv(
        PASTA_S10 / "t05_previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True
    )


def _erros(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Erros e = observado − previsto por modelo."""
    return {m: df["observado"] - df[m] for m in MODELOS_SEMANA10}


def test_indices_e_observado(previsoes: pd.DataFrame, t05: pd.DataFrame) -> None:
    """Mesmos 156 alvos, mesmas origens e mesmo observado da Semana 10."""
    assert len(previsoes) == 156
    assert (previsoes.index == t05.index).all()
    origens_ref = pd.to_datetime(t05["origem_m_t"])
    assert (pd.DatetimeIndex(previsoes["origem_m_t"]) == pd.DatetimeIndex(origens_ref)).all()
    assert np.array_equal(previsoes["observado"].values, t05["observado"].values)


@pytest.mark.parametrize("modelo", MODELOS_SEMANA10)
def test_previsoes_reproduzem_t05(
    previsoes: pd.DataFrame, t05: pd.DataFrame, modelo: str
) -> None:
    """Previsões finitas (zero NaN/inf) e diferença absoluta máxima < 1e-9 em cada coluna de t05."""
    assert len(previsoes[modelo]) == len(t05[modelo]) == 156
    assert np.isfinite(previsoes[modelo].to_numpy(dtype=float)).all(), f"{modelo}: previsão não finita"
    assert np.isfinite(t05[modelo].to_numpy(dtype=float)).all()
    dif = float((previsoes[modelo] - t05[modelo]).abs().max())
    print(f"\n[regressao semana10] max|diff| {modelo}: {dif!r}")
    assert dif < TOLERANCIA_PREVISOES, f"{modelo}: max|diff| = {dif!r}"


def test_escolhas_internas_reproduzem_t05(previsoes: pd.DataFrame, t05: pd.DataFrame) -> None:
    """p e dummies do AR, α da Ridge, folha do RF e tamanhos de treino idênticos à Semana 10."""
    for col in ["ar_p", "rf_min_samples_leaf", "n_treino_ml", "n_treino_arima"]:
        assert np.array_equal(previsoes[col].astype(int).values, t05[col].astype(int).values), col
    assert np.array_equal(previsoes["ar_sazonal"].astype(bool).values, t05["ar_sazonal"].astype(bool).values)
    assert np.array_equal(previsoes["ridge_alpha"].values, t05["ridge_alpha"].values)
    assert np.array_equal(
        previsoes["rf_max_features"].astype(float).values,
        t05["rf_max_features"].astype(float).values,
    )


def test_metricas_reproduzem_t06(previsoes: pd.DataFrame) -> None:
    """MAE, RMSE e RMSE/ARIMA recalculados conferem com t06 (arredondado a 4 casas)."""
    t06 = pd.read_csv(PASTA_S10 / "t06_metricas_2013_2025.csv", index_col=0)
    rmse_arima = calcular_rmse(previsoes["observado"], previsoes["ARIMA"])
    for m in MODELOS_SEMANA10:
        mae = calcular_mae(previsoes["observado"], previsoes[m])
        rmse = calcular_rmse(previsoes["observado"], previsoes[m])
        assert round(mae, 4) == pytest.approx(t06.loc[m, "MAE (p.p.)"], abs=1e-12), m
        assert round(rmse, 4) == pytest.approx(t06.loc[m, "RMSE (p.p.)"], abs=1e-12), m
        assert round(rmse / rmse_arima, 4) == pytest.approx(
            t06.loc[m, "RMSE / ARIMA"], abs=1e-12
        ), m


def test_dm_hln_reproduz_t07(previsoes: pd.DataFrame) -> None:
    """Δ perda, estatística DM-HLN e p-valor bilateral conferem com t07 (4 casas).

    Usa o divisor congelado da Semana 10 (``"T-k"``) e confirma que, em h = 1, o divisor
    ``"T"`` da DEC-018 dá exatamente o mesmo resultado.
    """
    t07 = pd.read_csv(PASTA_S10 / "t07_diebold_mariano.csv", index_col=[0, 1])
    err = _erros(previsoes)
    assert len(t07) == 6
    for (a, b), linha in t07.iterrows():
        estat, p = dm_hln(err[a], err[b], h=1, divisor="T-k")
        assert (estat, p) == dm_hln(err[a], err[b], h=1, divisor="T")
        assert dm_hln_detalhado(err[a], err[b], h=1).situacao == "ok"
        delta = float((err[a] ** 2 - err[b] ** 2).mean())
        assert round(delta, 4) == pytest.approx(linha.iloc[0], abs=1e-12), (a, b)
        assert round(estat, 4) == pytest.approx(linha["DM-HLN"], abs=1e-12), (a, b)
        assert round(p, 4) == pytest.approx(linha["p-valor (bilateral)"], abs=1e-12), (a, b)


def test_holm_reproduz_t10(previsoes: pd.DataFrame) -> None:
    """O ajuste de Holm das seis comparações confere com t10 (só ARIMA × Ingênuo < 0,05)."""
    t10 = pd.read_csv(PASTA_S10 / "t10_dm_sensibilidade.csv", index_col=[0, 1])
    err = _erros(previsoes)
    p = pd.Series({(a, b): dm_hln(err[a], err[b], divisor="T-k")[1] for a, b in t10.index})
    p_holm = ajustar_holm(p)
    for par in t10.index:
        assert round(float(p_holm[par]), 4) == pytest.approx(
            t10.loc[par, "p principal, ajuste de Holm"], abs=1e-12
        ), par
    assert list(p_holm[p_holm < 0.05].index) == [("ARIMA", "Ingênuo")]
