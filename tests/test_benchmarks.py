"""Testes do WP-03: benchmarks ingenuo, media12 e sazonal para h ∈ {1, 2, 3, 6, 12} e janelas expansiva e deslizante96."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imecd.benchmarks import (
    COLUNAS_PREVISOES,
    MODELOS_BENCHMARK,
    executar_benchmarks_p3,
    parametros_benchmark,
    prever_benchmark_origem,
    prever_ingenuo,
    prever_media12,
    prever_sazonal,
)
from imecd.dados import carregar_ipca
from imecd.protocolo import HORIZONTES_P3, JANELAS, gerar_origens_alvos, recortar_serie_origem

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = ["ingenuo", "media12", "sazonal"]


def _serie_sintetica() -> pd.Series:
    """Série de 36 meses (2020-01 a 2022-12) com y(m) = 10·(ano − 2020) + mês: 2020-01 = 1, 2021-03 = 13, 2022-12 = 32."""
    idx = pd.date_range("2020-01-01", "2022-12-01", freq="MS")
    return pd.Series([10.0 * (d.year - 2020) + d.month for d in idx], index=idx, name="y")


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


@pytest.fixture(scope="module")
def previsoes(y: pd.Series) -> dict[str, pd.DataFrame]:
    """Previsões dos benchmarks no P3 para as duas janelas."""
    return {j: executar_benchmarks_p3(y, janela=j) for j in JANELAS}


# --------------------------------------------------------- série sintética (contas à mão)
# Origem m(t) = 2022-06, y(m(t)) = 26.
# media12: 2021-07..2021-12 = 17..22 (soma 117) e 2022-01..2022-06 = 21..26 (soma 141) → 258/12 = 21,5.
# sazonal: y(m(t) + h − 12) → h=1: 2021-07 = 17; h=2: 2021-08 = 18; h=3: 2021-09 = 19;
#          h=6: 2021-12 = 22; h=12: 2022-06 = 26.
ESPERADO_SINTETICO = {
    "ingenuo": {1: 26.0, 2: 26.0, 3: 26.0, 6: 26.0, 12: 26.0},
    "media12": {1: 21.5, 2: 21.5, 3: 21.5, 6: 21.5, 12: 21.5},
    "sazonal": {1: 17.0, 2: 18.0, 3: 19.0, 6: 22.0, 12: 26.0},
}


@pytest.mark.parametrize("h", HORIZONTES_P3)
@pytest.mark.parametrize("modelo", MODELOS)
def test_valores_sinteticos(modelo: str, h: int) -> None:
    """ingenuo, media12 e sazonal reproduzem exatamente as contas feitas à mão na série sintética."""
    info = _serie_sintetica().loc[:"2022-06-01"]
    assert info.index[-1] == pd.Timestamp("2022-06-01") and info.iloc[-1] == 26.0
    assert prever_benchmark_origem(info, modelo, h) == ESPERADO_SINTETICO[modelo][h]
    assert MODELOS_BENCHMARK[modelo](info, h) == ESPERADO_SINTETICO[modelo][h]


def test_media12_soma_exata() -> None:
    """media12 é a média aritmética exata dos 12 últimos meses (valores não inteiros incluídos)."""
    idx = pd.date_range("2010-01-01", periods=15, freq="MS")
    s = pd.Series([9.0] * 3 + [0.25, 0.5, 0.75] * 4, index=idx)
    assert prever_media12(s) == 0.5  # (0,25 + 0,5 + 0,75)·4 / 12; os 3 primeiros (9,0) ficam fora
    assert prever_media12(s) == pytest.approx(float(np.mean(s.iloc[-12:])), rel=1e-15)


@pytest.mark.parametrize("fim", ["2021-01-01", "2021-12-01", "2022-06-01", "2022-12-01"])
def test_sazonal_h12_igual_ingenuo(fim: str) -> None:
    """Em h = 12, sazonal = y(m(t)) = ingenuo, exatamente."""
    info = _serie_sintetica().loc[:fim]
    assert prever_sazonal(info, h=12) == float(info.iloc[-1]) == prever_ingenuo(info, h=12)


def test_sazonal_mesmo_mes_do_ano_anterior_ao_alvo() -> None:
    """O mês usado pelo sazonal tem o mesmo mês-calendário do alvo m(t) + h, um ano antes."""
    s = _serie_sintetica()
    info = s.loc[:"2022-03-01"]
    for h in range(1, 13):
        alvo = pd.Timestamp("2022-03-01") + pd.DateOffset(months=h)
        ref = alvo - pd.DateOffset(months=12)
        assert ref.month == alvo.month and ref <= info.index[-1]
        assert prever_sazonal(info, h) == s.loc[ref]


# ------------------------------------------------------------------------- negativos
@pytest.mark.parametrize("h", [0, -1, 13, 24])
def test_sazonal_h_fora_do_intervalo(h: int) -> None:
    """sazonal só vale para 1 ≤ h ≤ 12."""
    with pytest.raises(ValueError, match="horizonte"):
        prever_sazonal(_serie_sintetica(), h)


@pytest.mark.parametrize("func", [prever_ingenuo, prever_media12, prever_sazonal])
@pytest.mark.parametrize("h", [0, -3, 1.5, True])
def test_h_invalido_em_todos(func, h) -> None:
    """h não inteiro, booleano ou ≤ 0 é rejeitado por todos os benchmarks."""
    with pytest.raises(ValueError):
        func(_serie_sintetica(), h)


def test_ingenuo_e_media12_aceitam_h_maior_que_12() -> None:
    """ingenuo e media12 não dependem de h e aceitam h > 12."""
    info = _serie_sintetica().loc[:"2022-06-01"]
    assert prever_ingenuo(info, 24) == 26.0 and prever_media12(info, 24) == 21.5


@pytest.mark.parametrize("func", [prever_media12, prever_sazonal])
@pytest.mark.parametrize("n", [1, 6, 11])
def test_menos_de_12_meses(func, n: int) -> None:
    """media12 e sazonal exigem pelo menos 12 observações (em qualquer h)."""
    curta = _serie_sintetica().iloc[:n]
    for h in (1, 12):
        with pytest.raises(ValueError, match="ao menos 12"):
            func(curta, h)


def test_ingenuo_serie_vazia_ou_invalida() -> None:
    """ingenuo rejeita série vazia, objeto que não é Series e índice não mensal."""
    with pytest.raises(ValueError):
        prever_ingenuo(pd.Series([], index=pd.DatetimeIndex([]), dtype=float))
    with pytest.raises(ValueError):
        prever_ingenuo(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        prever_ingenuo(pd.Series([1.0, 2.0]))


@pytest.mark.parametrize("func", [prever_ingenuo, prever_media12, prever_sazonal])
def test_serie_com_lacuna(func) -> None:
    """Série com mês faltando é rejeitada por todos os benchmarks."""
    s = _serie_sintetica().drop(index=pd.Timestamp("2021-05-01"))
    with pytest.raises(ValueError, match="lacunas"):
        func(s, 1)


@pytest.mark.parametrize("valor", [np.nan, np.inf, -np.inf])
def test_valor_nao_finito_usado(valor: float) -> None:
    """NaN ou ±inf em um valor usado na previsão é rejeitado."""
    s = _serie_sintetica().loc[:"2022-06-01"].copy()
    ult = s.copy()
    ult.iloc[-1] = valor
    with pytest.raises(ValueError, match="não finito"):
        prever_ingenuo(ult)
    with pytest.raises(ValueError, match="não finito"):
        prever_sazonal(ult, 12)
    meio = s.copy()
    meio.loc["2021-09-01"] = valor  # dentro dos 12 últimos e data do sazonal em h = 3
    with pytest.raises(ValueError, match="não finito"):
        prever_media12(meio)
    with pytest.raises(ValueError, match="não finito"):
        prever_sazonal(meio, 3)
    assert prever_ingenuo(meio) == 26.0  # valor não usado não interfere


def test_modelo_desconhecido() -> None:
    """Nomes fora da Seção 6.4 (ingenuo, media12, sazonal) são rejeitados."""
    with pytest.raises(ValueError):
        prever_benchmark_origem(_serie_sintetica(), "sarima", 1)
    with pytest.raises(ValueError):
        parametros_benchmark("Ingênuo")


def test_parametros_json() -> None:
    """A coluna parametros é JSON curto e válido para cada benchmark."""
    assert parametros_benchmark("ingenuo") == "{}"
    assert json.loads(parametros_benchmark("media12")) == {"janela_media": 12}
    assert json.loads(parametros_benchmark("sazonal")) == {"defasagem_sazonal": 12}


# ---------------------------------------------------------------------- anti-vazamento
@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("h", HORIZONTES_P3)
def test_perturbacao_futuro_nao_altera_benchmarks(y: pd.Series, h: int, janela: str) -> None:
    """Alterar todos os y(m) com m > m(t) não muda nenhum benchmark em nenhuma origem do P3."""
    for m_t in gerar_origens_alvos("P3", h)["origem_m_t"]:
        y_pert = y.copy()
        futuro = y_pert.index > m_t
        y_pert.loc[futuro] = y_pert.loc[futuro] * -7.0 + 50.0
        info = recortar_serie_origem(y, m_t, janela)
        info_pert = recortar_serie_origem(y_pert, m_t, janela)
        for modelo in MODELOS:
            assert prever_benchmark_origem(info, modelo, h) == prever_benchmark_origem(
                info_pert, modelo, h
            )


# ------------------------------------------------------------------ integração com o IPCA
@pytest.mark.parametrize("janela", JANELAS)
def test_esquema_secao_6_5(previsoes: dict[str, pd.DataFrame], janela: str) -> None:
    """Colunas exatas da Seção 6.5, 144 linhas por (h, modelo), erro = observado − previsto e números finitos."""
    df = previsoes[janela]
    assert list(df.columns) == COLUNAS_PREVISOES
    assert (df["protocolo"] == "P3").all() and (df["janela"] == janela).all()
    assert set(df["modelo"]) == set(MODELOS)
    assert sorted(df["h"].unique()) == list(HORIZONTES_P3)
    contagem = df.groupby(["h", "modelo"]).size()
    assert len(contagem) == 15 and (contagem == 144).all()
    assert len(df) == 5 * 3 * 144
    for _, g in df.groupby(["h", "modelo"]):
        assert g["alvo"].iloc[0] == "2014-01" and g["alvo"].iloc[-1] == "2025-12"
        assert g["alvo"].is_unique
    assert df["origem_m_t"].str.fullmatch(r"\d{4}-\d{2}").all()
    assert df["alvo"].str.fullmatch(r"\d{4}-\d{2}").all()
    num = df[["observado", "previsto", "erro"]].to_numpy(dtype=float)
    assert np.isfinite(num).all()
    assert (df["erro"] == df["observado"] - df["previsto"]).all()
    origem = pd.to_datetime(df["origem_m_t"], format="%Y-%m")
    alvo = pd.to_datetime(df["alvo"], format="%Y-%m")
    assert ((alvo.dt.year - origem.dt.year) * 12 + alvo.dt.month - origem.dt.month == df["h"]).all()
    for p in df["parametros"].unique():
        json.loads(p)


def test_observado_confere_com_ipca(y: pd.Series, previsoes: dict[str, pd.DataFrame]) -> None:
    """A coluna observado é y(alvo) da extração congelada."""
    df = previsoes["expansiva"]
    alvo = pd.to_datetime(df["alvo"], format="%Y-%m")
    assert np.array_equal(df["observado"].to_numpy(), y.loc[alvo].to_numpy())


def test_n_treino_por_janela(previsoes: dict[str, pd.DataFrame]) -> None:
    """n_treino = observações da série recortada: 2005-01..m(t) na expansiva e sempre 96 na deslizante."""
    exp, desl = previsoes["expansiva"], previsoes["deslizante96"]
    assert (desl["n_treino"] == 96).all()
    origem = pd.to_datetime(exp["origem_m_t"], format="%Y-%m")
    esperado = (origem.dt.year - 2005) * 12 + origem.dt.month
    assert (exp["n_treino"] == esperado).all()
    primeiras = exp.groupby("h")["n_treino"].first().to_dict()
    assert primeiras == {1: 108, 2: 107, 3: 106, 6: 103, 12: 97}  # Seção 6.6, AR expansiva


def test_expansiva_e_deslizante_identicas(previsoes: dict[str, pd.DataFrame]) -> None:
    """As previsões dos 3 benchmarks são idênticas nas duas janelas (max|diff| = 0,0); só janela e n_treino diferem."""
    exp, desl = previsoes["expansiva"], previsoes["deslizante96"]
    chaves = ["h", "modelo", "origem_m_t", "alvo"]
    assert exp[chaves].equals(desl[chaves])
    for col in ["observado", "previsto", "erro"]:
        assert float((exp[col] - desl[col]).abs().max()) == 0.0
    assert exp["parametros"].equals(desl["parametros"])
    assert exp["protocolo"].equals(desl["protocolo"])
    assert (exp["janela"] != desl["janela"]).all()


def test_sazonal_h12_igual_ingenuo_no_ipca(previsoes: dict[str, pd.DataFrame]) -> None:
    """Em h = 12, as 144 previsões do sazonal são exatamente iguais às do ingênuo, nas duas janelas."""
    for df in previsoes.values():
        h12 = df[df["h"] == 12]
        saz = h12[h12["modelo"] == "sazonal"].reset_index(drop=True)
        ing = h12[h12["modelo"] == "ingenuo"].reset_index(drop=True)
        assert len(saz) == len(ing) == 144
        assert saz["alvo"].equals(ing["alvo"])
        assert np.array_equal(saz["previsto"].to_numpy(), ing["previsto"].to_numpy())
        for h in (1, 2, 3, 6):  # nos demais h o sazonal difere do ingênuo
            bloco = df[df["h"] == h]
            assert not np.array_equal(
                bloco.loc[bloco["modelo"] == "sazonal", "previsto"].to_numpy(),
                bloco.loc[bloco["modelo"] == "ingenuo", "previsto"].to_numpy(),
            )


def test_ingenuo_h1_confere_com_semana10(previsoes: dict[str, pd.DataFrame]) -> None:
    """Em h = 1, o ingenuo do P3 é igual à coluna Ingênuo de t05 nos 144 alvos comuns (2014–2025)."""
    t05 = pd.read_csv(
        RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv",
        index_col=0,
        parse_dates=True,
    )
    df = previsoes["expansiva"]
    ing = df[(df["h"] == 1) & (df["modelo"] == "ingenuo")]
    alvos = pd.to_datetime(ing["alvo"], format="%Y-%m")
    assert np.array_equal(ing["previsto"].to_numpy(), t05.loc[alvos, "Ingênuo"].to_numpy())


def test_executar_rejeita_entradas_invalidas(y: pd.Series) -> None:
    """Janela desconhecida, h fora do P3 e série com lacuna são rejeitados."""
    with pytest.raises(ValueError):
        executar_benchmarks_p3(y, janela="deslizante60")
    with pytest.raises(ValueError):
        executar_benchmarks_p3(y, horizontes=(4,))
    with pytest.raises(ValueError):
        executar_benchmarks_p3(y.drop(index=pd.Timestamp("2010-06-01")))


def test_benchmarks_modo_semana10(y: pd.Series) -> None:
    """modo="semana10" (âncora): 156 alvos 2013-01 a 2025-12, rótulo semana10 e ingenuo igual à coluna Ingênuo de t05."""
    df = executar_benchmarks_p3(y, (1,), "expansiva", "semana10")
    assert list(df.columns) == COLUNAS_PREVISOES and (df["protocolo"] == "semana10").all()
    assert (df.groupby("modelo").size() == 156).all()
    t05 = pd.read_csv(RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True)
    ing = df[df["modelo"] == "ingenuo"]
    assert np.array_equal(pd.to_datetime(ing["alvo"], format="%Y-%m"), t05.index)
    assert np.array_equal(ing["previsto"].to_numpy(), t05["Ingênuo"].to_numpy())
    with pytest.raises(ValueError):
        executar_benchmarks_p3(y, (2,), "expansiva", "semana10")


@pytest.mark.parametrize("janela", JANELAS)
def test_executar_rejeita_dados_de_2004(y: pd.Series, janela: str) -> None:
    """Acrescentar 12 meses de 2004 à série oficial faz executar_benchmarks_p3 levantar ValueError (amostra da DEC-013)."""
    idx_2004 = pd.date_range("2004-01-01", "2004-12-01", freq="MS")
    com_2004 = pd.concat([pd.Series(y.iloc[:12].to_numpy(), index=idx_2004, name=y.name), y])
    with pytest.raises(ValueError, match="2005-01"):
        executar_benchmarks_p3(com_2004, janela=janela)
    # as funções de origem única seguem aceitando a série (flexíveis para testes unitários)
    info = recortar_serie_origem(com_2004, pd.Timestamp("2016-05-01"), janela)
    for modelo in MODELOS:
        assert np.isfinite(prever_benchmark_origem(info, modelo, 1))
