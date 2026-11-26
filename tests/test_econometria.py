"""Testes do WP-04: ar_sazonal e sarima no mesmo protocolo P3 (h ∈ {1, 2, 3, 6, 12}, janelas expansiva e deslizante96)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX

import imecd.econometria as eco
from imecd.dados import carregar_ipca
from imecd.econometria import (
    GRADE_SARIMA,
    ORDEM_FALLBACK,
    AjusteSARIMA,
    ajustar_especificacao_sarima,
    estimar_ar_sazonal_origem,
    executar_ar_sazonal_p3,
    executar_econometria_janela_h,
    executar_sarima_p3,
    prever_arima,
    selecionar_e_ajustar_sarima_origem,
    sequencia_origens,
    validar_serie_econometria,
)
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    JANELAS,
    meses,
    recortar_serie_origem,
    validar_amostra_oficial,
)

RAIZ = Path(__file__).resolve().parent.parent
TOLERANCIA_SEMANA10 = 1e-9  # NÃO afrouxar

# Cópia literal de GRADE_SARIMA e ORDEM_FALLBACK do V6 (src/modelos_econometricos.py)
GRADE_V6 = (
    ((1, 0, 0), (0, 0, 0, 12)),
    ((2, 0, 0), (0, 0, 0, 12)),
    ((1, 0, 1), (0, 0, 0, 12)),
    ((1, 0, 0), (1, 0, 0, 12)),
    ((1, 0, 0), (0, 0, 1, 12)),
    ((1, 0, 1), (0, 0, 1, 12)),
)
FALLBACK_V6 = ((1, 0, 0), (0, 0, 0, 12))

# Sanidade do SARIMA em h = 1 (janela expansiva). Três coisas diferentes, que não devem
# ser confundidas:
# - FAIXA_SANIDADE_RMSE (0,30–0,36): faixa AMPLA verificada automaticamente; serve só
#   para pegar erro grosseiro de implementação, não é resultado nem meta;
# - referência qualitativa do WP-04 (~0,32–0,33): ordem de grandeza esperada pelo plano
#   para o SARIMA em h = 1, NÃO testada como assert (seria escolher tolerância pelo
#   resultado);
# - recortes: a âncora com a Semana 10 usa alvos 2013-01 a 2025-12 (N = 156, modo
#   "semana10"); o recorte P3 usa alvos 2014-01 a 2025-12 (N = 144). São amostras
#   diferentes e os RMSE não são comparáveis entre si como se fossem o mesmo número.
FAIXA_SANIDADE_RMSE = (0.30, 0.36)
N_ANCORA_SEMANA10 = 156  # alvos 2013-01 a 2025-12
N_RECORTE_P3 = 144  # alvos 2014-01 a 2025-12


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


@pytest.fixture(scope="module")
def t05() -> pd.DataFrame:
    """Previsões congeladas da Semana 10."""
    return pd.read_csv(
        RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv",
        index_col=0,
        parse_dates=True,
    )


def _executar_com_tempo(func, *args):
    """Executa ``func(*args)`` e devolve ``(resultado, segundos)``."""
    t0 = time.perf_counter()
    r = func(*args)
    return r, time.perf_counter() - t0


@pytest.fixture(scope="module")
def sarima_h1_semana10(y: pd.Series):
    """SARIMA em h = 1, alvos 2013-01 a 2025-12 (N = 156), janela expansiva."""
    return _executar_com_tempo(executar_sarima_p3, y, (1,), "expansiva", "semana10")


@pytest.fixture(scope="module")
def sarima_p3_expansiva(y: pd.Series):
    """SARIMA no P3 completo (5 horizontes), janela expansiva."""
    return _executar_com_tempo(executar_sarima_p3, y, HORIZONTES_P3, "expansiva", "P3")


@pytest.fixture(scope="module")
def sarima_p3_deslizante(y: pd.Series):
    """SARIMA no P3 completo (5 horizontes), janela deslizante96."""
    return _executar_com_tempo(executar_sarima_p3, y, HORIZONTES_P3, "deslizante96", "P3")


def _rmse(df: pd.DataFrame) -> float:
    """RMSE da coluna erro."""
    return float(np.sqrt((df["erro"] ** 2).mean()))


def _conferir_esquema(df: pd.DataFrame, janela: str, modelo: str, protocolo: str = "P3") -> None:
    """Esquema exato da Seção 6.5, erro = observado − previsto e números finitos."""
    assert list(df.columns) == COLUNAS_PREVISOES
    assert (df["protocolo"] == protocolo).all() and (df["janela"] == janela).all()
    assert (df["modelo"] == modelo).all()
    assert np.isfinite(df[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all()
    assert (df["erro"] == df["observado"] - df["previsto"]).all()
    assert df["origem_m_t"].str.fullmatch(r"\d{4}-\d{2}").all()
    assert df["alvo"].str.fullmatch(r"\d{4}-\d{2}").all()
    origem = pd.to_datetime(df["origem_m_t"], format="%Y-%m")
    alvo = pd.to_datetime(df["alvo"], format="%Y-%m")
    assert ((alvo.dt.year - origem.dt.year) * 12 + alvo.dt.month - origem.dt.month == df["h"]).all()
    for p in df["parametros"].unique():
        json.loads(p)


# ============================================================= ar_sazonal: Semana 10
def test_ar_sazonal_reproduz_arima_t05(y: pd.Series, t05: pd.DataFrame) -> None:
    """h = 1, alvos 2013–2025, expansiva: ar_sazonal reproduz ARIMA de t05 (< 1e-9) com previsões finitas."""
    df, diag = executar_ar_sazonal_p3(y, (1,), "expansiva", "semana10")
    _conferir_esquema(df, "expansiva", "ar_sazonal", protocolo="semana10")
    assert len(df) == 156
    assert np.array_equal(pd.to_datetime(df["alvo"], format="%Y-%m"), t05.index)
    assert np.isfinite(df["previsto"]).all()
    dif = float(np.abs(df["previsto"].to_numpy() - t05["ARIMA"].to_numpy()).max())
    print(f"\n[ar_sazonal vs t05 ARIMA] max|diff| = {dif!r}")
    assert dif < TOLERANCIA_SEMANA10
    par = df["parametros"].map(json.loads)
    assert (par.map(lambda d: d["p"]).to_numpy() == t05["ar_p"].to_numpy()).all()
    assert (par.map(lambda d: d["sazonal"]).to_numpy() == t05["ar_sazonal"].astype(bool).to_numpy()).all()
    assert (df["n_treino"].to_numpy() == t05["n_treino_arima"].to_numpy()).all()
    assert int(diag["n_fallbacks"].sum()) == 0


# ======================================================= ar_sazonal: multi-horizonte
@pytest.mark.parametrize("m_t,janela", [("2013-01-01", "expansiva"), ("2018-07-01", "deslizante96"), ("2025-11-01", "expansiva")])
def test_ar_sazonal_uma_estimacao_atende_todos_h(y: pd.Series, m_t: str, janela: str) -> None:
    """Estimar uma vez e extrair h ∈ {1, 2, 3, 6, 12} = prever_arima passo a passo = trajetória iterada manual."""
    info = recortar_serie_origem(y, pd.Timestamp(m_t), janela)
    r = estimar_ar_sazonal_origem(info, HORIZONTES_P3)
    for h in HORIZONTES_P3:
        prev, p, sazonal = prever_arima(info, h)
        assert r.previsoes[h] == prev and (r.p, r.sazonal) == (p, sazonal)
        assert estimar_ar_sazonal_origem(info, (h,)).previsoes[h] == prev
    params = AutoReg(info, lags=r.p, trend="c", seasonal=r.sazonal).fit().params
    hist, n = list(info.values), len(info)
    for passo in range(12):
        pos = n + passo
        v = params["const"]
        if r.sazonal:
            for j in range(2, 13):
                v += params[f"s({j},12)"] * (pos % 12 == j - 1)
        for k in range(1, r.p + 1):
            v += params[f"{info.name}.L{k}"] * hist[-k]
        hist.append(v)
    for h in HORIZONTES_P3:
        assert r.previsoes[h] == pytest.approx(hist[n + h - 1], abs=1e-12)


@pytest.mark.parametrize("janela", JANELAS)
def test_ar_sazonal_p3_esquema_e_cobertura(y: pd.Series, janela: str) -> None:
    """ar_sazonal no P3: 144 linhas por h, esquema da Seção 6.5 e n_treino da série recortada."""
    df, diag = executar_ar_sazonal_p3(y, HORIZONTES_P3, janela)
    _conferir_esquema(df, janela, "ar_sazonal")
    assert (df.groupby("h").size() == 144).all() and sorted(df["h"].unique()) == list(HORIZONTES_P3)
    for _, g in df.groupby("h"):
        assert g["alvo"].iloc[0] == "2014-01" and g["alvo"].iloc[-1] == "2025-12"
    if janela == "deslizante96":
        assert (df["n_treino"] == 96).all()
    else:
        assert df.groupby("h")["n_treino"].first().to_dict() == {1: 108, 2: 107, 3: 106, 6: 103, 12: 97}
    assert list(diag["h"]) == list(HORIZONTES_P3) and (diag["n_origens"] == 144).all()
    # mesma origem → mesma estimação: (p, sazonal) não depende de h
    par = df.set_index(["origem_m_t", "h"])["parametros"]
    for _, g in par.groupby(level=0):
        assert g.nunique() == 1


# ============================================================ sarima: grade e fallback
def test_grade_sarima_portada_do_v6() -> None:
    """GRADE_SARIMA tem as 6 especificações do V6 (d = D = 0, s = 12) e o fallback é AR(1)."""
    assert GRADE_SARIMA == GRADE_V6 and len(GRADE_SARIMA) == 6
    assert ORDEM_FALLBACK == FALLBACK_V6 == ((1, 0, 0), (0, 0, 0, 12))
    for (p, d, q), (P, D, Q, s) in GRADE_SARIMA:
        assert d == 0 and D == 0 and s == 12
    assert eco.MAXITER_GRADE == 100 and eco.MAXITER_FALLBACK == 200
    assert eco.LIMITE_ABS_PREVISAO == 50.0 and eco.MIN_OBS_SARIMA == 24


def test_fallback_ar1_acionado(y: pd.Series, monkeypatch) -> None:
    """Se todas as especificações da grade falham, o fallback AR(1) (maxiter = 200) é usado e registrado."""
    original = eco.ajustar_especificacao_sarima

    def falha_na_grade(serie, order, seasonal_order, maxiter=eco.MAXITER_GRADE):
        """Simula falha de todo ajuste com maxiter da grade; o fallback (maxiter 200) roda de verdade."""
        if maxiter == eco.MAXITER_GRADE:
            return AjusteSARIMA(None, 1, False)
        return original(serie, order, seasonal_order, maxiter)

    monkeypatch.setattr(eco, "ajustar_especificacao_sarima", falha_na_grade)
    info = recortar_serie_origem(y, pd.Timestamp("2016-05-01"), "expansiva")
    r = selecionar_e_ajustar_sarima_origem(info, horizontes=HORIZONTES_P3)
    assert r.fallback is True
    assert (r.order, r.seasonal_order) == ORDEM_FALLBACK
    assert all(np.isfinite(v) for v in r.previsoes.values())
    assert r.n_avisos_convergencia >= len(GRADE_SARIMA)  # avisos simulados somados
    esperado = SARIMAX(
        info, order=(1, 0, 0), seasonal_order=(0, 0, 0, 12), trend="c",
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200).forecast(12)
    for h in HORIZONTES_P3:
        assert r.previsoes[h] == pytest.approx(float(esperado.iloc[h - 1]), abs=1e-10)


def test_fallback_tambem_falha_levanta_erro(y: pd.Series, monkeypatch) -> None:
    """Se até o fallback AR(1) falhar, a origem levanta RuntimeError (como no V6)."""
    monkeypatch.setattr(eco, "ajustar_especificacao_sarima", lambda *a, **k: AjusteSARIMA(None, 0, False))
    with pytest.raises(RuntimeError, match="fallback"):
        selecionar_e_ajustar_sarima_origem(recortar_serie_origem(y, pd.Timestamp("2016-05-01")))


def test_regra_v6_previsao_acima_de_50_invalida(y: pd.Series) -> None:
    """Regra do V6: previsão com |ŷ| > 50 invalida o ajuste; com a série × 1000 nada é válido e a origem falha."""
    info = recortar_serie_origem(y, pd.Timestamp("2016-05-01"))
    escalada = info * 1000.0
    assert ajustar_especificacao_sarima(escalada, (1, 0, 0), (0, 0, 0, 12)).resultado is None
    assert ajustar_especificacao_sarima(info, (1, 0, 0), (0, 0, 0, 12)).resultado is not None
    with pytest.raises(RuntimeError):
        selecionar_e_ajustar_sarima_origem(escalada)


def test_excecao_no_ajuste_torna_invalido(y: pd.Series, monkeypatch) -> None:
    """Uma exceção dentro do SARIMAX torna o ajuste inválido (resultado None), sem propagar o erro."""

    def explode(*args, **kwargs):
        """Simula erro numérico do statsmodels."""
        raise np.linalg.LinAlgError("simulado")

    monkeypatch.setattr(eco, "SARIMAX", explode)
    ajuste = ajustar_especificacao_sarima(recortar_serie_origem(y, pd.Timestamp("2016-05-01")), (1, 0, 0), (0, 0, 0, 12))
    assert ajuste.resultado is None and ajuste.convergiu is False


@pytest.mark.parametrize("janela,n_esperado", [("deslizante96", 96), ("expansiva", 151)])
def test_sarima_iterado_todos_h_numa_origem(y: pd.Series, janela: str, n_esperado: int) -> None:
    """Previsão iterada do sarima em h ∈ {1, 2, 3, 6, 12}: igual ao forecast(12) da ordem escolhida e igual por h isolado."""
    info = recortar_serie_origem(y, pd.Timestamp("2017-07-01"), janela)
    assert len(info) == n_esperado
    r = selecionar_e_ajustar_sarima_origem(info, horizontes=HORIZONTES_P3)
    assert (r.order, r.seasonal_order) in GRADE_SARIMA
    trajetoria = SARIMAX(
        info, order=r.order, seasonal_order=r.seasonal_order, trend="c",
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=100).forecast(12)
    for h in HORIZONTES_P3:
        assert np.isfinite(r.previsoes[h])
        assert r.previsoes[h] == pytest.approx(float(trajetoria.iloc[h - 1]), abs=1e-10)
        assert selecionar_e_ajustar_sarima_origem(info, horizontes=(h,)).previsoes[h] == r.previsoes[h]


# ===================================================================== sarima: sanidade
def test_sarima_h1_sanidade_2013_2025(sarima_h1_semana10) -> None:
    """Âncora com a Semana 10 (alvos 2013–2025, N = 156): esquema, finitude e RMSE na faixa ampla de sanidade 0,30–0,36.

    A faixa é só verificação automatizada de sanidade; a referência qualitativa do
    WP-04 (~0,32–0,33) não é testada como assert. Este recorte (N = 156) é distinto do
    recorte P3 (N = 144) do teste seguinte.
    """
    (df, diag), segundos = sarima_h1_semana10
    _conferir_esquema(df, "expansiva", "sarima", protocolo="semana10")
    assert len(df) == N_ANCORA_SEMANA10 and df["alvo"].iloc[0] == "2013-01" and df["alvo"].iloc[-1] == "2025-12"
    rmse = _rmse(df)
    print(
        f"\n[sarima h=1 2013–2025] RMSE = {rmse:.4f}; fallbacks = {int(diag['n_fallbacks'].sum())}; "
        f"ajustes finais não convergidos = {int(diag['n_nao_convergidas'].sum())}; "
        f"avisos ConvergenceWarning = {int(diag['n_avisos_convergencia'].sum())}; tempo = {segundos:.1f} s"
    )
    assert FAIXA_SANIDADE_RMSE[0] <= rmse <= FAIXA_SANIDADE_RMSE[1]
    assert int(diag["n_origens"].sum()) == N_ANCORA_SEMANA10


def test_sarima_h1_sanidade_2014_2025(sarima_p3_expansiva) -> None:
    """Recorte P3 (alvos 2014–2025, N = 144): RMSE na faixa ampla de sanidade 0,30–0,36 e diagnósticos registrados.

    Mesma faixa ampla do teste da âncora; a referência qualitativa (~0,32–0,33) não é
    assert. Não comparar diretamente com o RMSE da âncora (N = 156): amostras distintas.
    """
    (df, diag), segundos = sarima_p3_expansiva
    h1 = df[df["h"] == 1]
    assert len(h1) == N_RECORTE_P3 and h1["alvo"].iloc[0] == "2014-01" and h1["alvo"].iloc[-1] == "2025-12"
    rmse = _rmse(h1)
    d1 = diag[diag["h"] == 1].iloc[0]
    print(
        f"\n[sarima h=1 2014–2025] RMSE = {rmse:.4f}; fallbacks = {int(d1['n_fallbacks'])}; "
        f"ajustes finais não convergidos = {int(d1['n_nao_convergidas'])}; "
        f"avisos ConvergenceWarning = {int(d1['n_avisos_convergencia'])}; "
        f"tempo do P3 completo (5 h, 155 origens) = {segundos:.1f} s"
    )
    assert FAIXA_SANIDADE_RMSE[0] <= rmse <= FAIXA_SANIDADE_RMSE[1]


@pytest.mark.parametrize("fixture", ["sarima_p3_expansiva", "sarima_p3_deslizante"])
def test_sarima_p3_esquema_e_cobertura(request, fixture: str) -> None:
    """sarima no P3: 144 linhas por h, esquema da Seção 6.5, parametros completos e diagnóstico por (janela, h)."""
    (df, diag), _ = request.getfixturevalue(fixture)
    janela = df["janela"].iloc[0]
    _conferir_esquema(df, janela, "sarima")
    assert (df.groupby("h").size() == 144).all()
    par = df["parametros"].map(json.loads)
    assert set(par.iloc[0]) == {"order", "seasonal_order", "fallback", "convergiu"}
    ordens = par.map(lambda d: (tuple(d["order"]), tuple(d["seasonal_order"])))
    assert ordens.isin(list(GRADE_SARIMA)).all()
    assert list(diag.columns) == ["janela", "h", "modelo", "n_origens", "n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"]
    assert (diag["n_origens"] == 144).all() and (diag["janela"] == janela).all()
    assert (diag["n_fallbacks"] == df.groupby("h")["parametros"].apply(lambda s: s.map(json.loads).map(lambda d: d["fallback"]).sum()).to_numpy()).all()
    if janela == "deslizante96":
        assert (df["n_treino"] == 96).all()
    for h, g in df.groupby("h"):
        print(f"[sarima {janela} h={h}] RMSE = {_rmse(g):.4f}; diag = {diag[diag['h'] == h].iloc[0, 3:].to_dict()}")


def test_sarima_h_isolado_igual_ao_conjunto(y: pd.Series, sarima_p3_expansiva) -> None:
    """A especificação de cada origem não depende dos horizontes pedidos: h = 12 isolado = h = 12 do conjunto."""
    (df, _), _ = sarima_p3_expansiva
    isolado, _ = executar_econometria_janela_h(y, "sarima", "expansiva", 12)
    conjunto = df[df["h"] == 12].reset_index(drop=True)
    pd.testing.assert_frame_equal(isolado, conjunto)


@pytest.mark.parametrize("fixture", ["sarima_p3_expansiva", "sarima_p3_deslizante"])
def test_sarima_h1_isolado_igual_ao_conjunto_duas_janelas(request, y: pd.Series, fixture: str) -> None:
    """DEC-019: sarima em h = 1 isolado = h = 1 da execução com (1, 2, 3, 6, 12): previsões, parametros e diagnósticos idênticos.

    Exercita as 11 origens de inicialização (2013-01 a 2013-11), anteriores ao primeiro
    alvo de h = 1 (origem 2013-12): elas são estimadas e mantêm a ordem vigente, mas não
    publicam previsão de h = 1 nem entram nos diagnósticos de h = 1.
    """
    (df, diag), _ = request.getfixturevalue(fixture)
    janela = df["janela"].iloc[0]
    isolado, diag_isolado = executar_sarima_p3(y, (1,), janela, "P3")
    conjunto = df[df["h"] == 1].reset_index(drop=True)
    pd.testing.assert_frame_equal(isolado, conjunto)
    assert isolado["parametros"].equals(conjunto["parametros"])
    pd.testing.assert_frame_equal(diag_isolado, diag[diag["h"] == 1].reset_index(drop=True))
    origens = sequencia_origens("P3")
    inicializacao = origens[origens < pd.Timestamp("2013-12-01")]
    assert (len(inicializacao), f"{inicializacao[0]:%Y-%m}", f"{inicializacao[-1]:%Y-%m}") == (11, "2013-01", "2013-11")
    assert isolado["origem_m_t"].iloc[0] == "2013-12" and len(isolado) == N_RECORTE_P3
    assert int(diag_isolado["n_origens"].iloc[0]) == N_RECORTE_P3  # inicialização fora dos totais


class _ResultadoFalso:
    """Resultado SARIMAX falso (AIC fixo e previsão constante) para testar só a lógica de estado do orquestrador."""

    def __init__(self, aic: float) -> None:
        """Guarda o AIC simulado."""
        self.aic = aic
        self.mle_retvals = {"converged": True}

    def forecast(self, steps: int) -> np.ndarray:
        """Previsão constante e finita de ``steps`` passos."""
        return np.full(steps, 0.4)


def test_fallback_persiste_como_ordem_vigente(y: pd.Series, monkeypatch) -> None:
    """Fallback numa origem de revisão (2014-01, idx 12): AR(1) vira a ordem vigente e é a única reestimada em 2014-02.

    Ajustes simulados: fora da falha, a grade prefere SARMA(1,0,0)(1,0,0)_12 (menor AIC).
    Na revisão de 2014-01 toda a grade falha e entra ``ORDEM_FALLBACK``; nas 11 origens
    seguintes (2014-02 a 2014-12) só AR(1) é ajustado; na revisão de 2015-01 a grade
    volta a ser percorrida.
    """
    preferida = GRADE_SARIMA[3]
    revisao = pd.Timestamp("2014-01-01")
    chamadas: list[tuple[pd.Timestamp, tuple, int]] = []

    def ajuste_simulado(serie, order, seasonal_order, maxiter=eco.MAXITER_GRADE):
        """Registra a chamada; falha toda a grade na origem de revisão; AIC menor para a especificação preferida."""
        m_t = pd.Timestamp(serie.index[-1])
        chamadas.append((m_t, (tuple(order), tuple(seasonal_order)), maxiter))
        if m_t == revisao and maxiter == eco.MAXITER_GRADE:
            return AjusteSARIMA(None, 0, False)
        aic = 1.0 if (tuple(order), tuple(seasonal_order)) == preferida else 2.0
        return AjusteSARIMA(_ResultadoFalso(aic), 0, True)

    monkeypatch.setattr(eco, "ajustar_especificacao_sarima", ajuste_simulado)
    df, diag = executar_sarima_p3(y, (1,), "expansiva", "P3")
    par = df.set_index("origem_m_t")["parametros"].map(json.loads)
    ordem = par.map(lambda d: (tuple(d["order"]), tuple(d["seasonal_order"])))

    assert sequencia_origens("P3").get_loc(revisao) % eco.PERIODO_SELECAO_SARIMA == 0
    assert ordem["2013-12"] == preferida and par["2013-12"]["fallback"] is False
    assert ordem["2014-01"] == ORDEM_FALLBACK and par["2014-01"]["fallback"] is True
    # origem imediatamente seguinte: AR(1) persiste como ordem vigente, sem novo fallback
    assert ordem["2014-02"] == ORDEM_FALLBACK and par["2014-02"]["fallback"] is False
    em_0214 = [(o, it) for m, o, it in chamadas if m == pd.Timestamp("2014-02-01")]
    assert em_0214 == [(ORDEM_FALLBACK, eco.MAXITER_GRADE)]
    assert all(ordem[f"2014-{mes:02d}"] == ORDEM_FALLBACK for mes in range(2, 13))
    # na revisão seguinte (2015-01) a grade inteira volta a ser avaliada
    em_1501 = [o for m, o, _ in chamadas if m == pd.Timestamp("2015-01-01")]
    assert em_1501 == list(GRADE_SARIMA) and ordem["2015-01"] == preferida
    assert int(diag["n_fallbacks"].iloc[0]) == 1


def test_sequencia_origens() -> None:
    """Sequência fixa de origens: P3 de 2013-01 a 2025-11 (155) e semana10 de 2012-12 a 2025-11 (156)."""
    p3, s10 = sequencia_origens("P3"), sequencia_origens("semana10")
    assert (len(p3), f"{p3[0]:%Y-%m}", f"{p3[-1]:%Y-%m}") == (155, "2013-01", "2025-11")
    assert (len(s10), f"{s10[0]:%Y-%m}", f"{s10[-1]:%Y-%m}") == (156, "2012-12", "2025-11")


# ========================================================================= anti-vazamento
def _perturbar(serie: pd.Series, mascara: np.ndarray) -> pd.Series:
    """Cópia da série com os valores da máscara alterados drasticamente."""
    s = serie.copy()
    s.loc[mascara] = s.loc[mascara] * -7.0 + 5.0
    return s


@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("m_t", ["2013-01-01", "2019-06-01", "2024-12-01"])
def test_futuro_nao_altera_ar_nem_sarima(y: pd.Series, janela: str, m_t: str) -> None:
    """Alterar todos os y(m) com m > m(t) não muda ar_sazonal nem sarima em h = 1…12."""
    m_t = pd.Timestamp(m_t)
    y_pert = _perturbar(y, (y.index > m_t))
    info, info_pert = recortar_serie_origem(y, m_t, janela), recortar_serie_origem(y_pert, m_t, janela)
    assert estimar_ar_sazonal_origem(info, HORIZONTES_P3) == estimar_ar_sazonal_origem(info_pert, HORIZONTES_P3)
    assert selecionar_e_ajustar_sarima_origem(info, horizontes=HORIZONTES_P3) == selecionar_e_ajustar_sarima_origem(
        info_pert, horizontes=HORIZONTES_P3
    )


@pytest.mark.parametrize("m_t", ["2013-01-01", "2019-06-01", "2025-11-01"])
def test_deslizante_ignora_dados_antes_da_janela(y: pd.Series, m_t: str) -> None:
    """Na deslizante96, alterar y(m) com m < m(t) − 95 não muda ar_sazonal nem sarima; na expansiva muda."""
    m_t = pd.Timestamp(m_t)
    y_pert = _perturbar(y, (y.index < m_t - meses(95)))
    d, d_pert = recortar_serie_origem(y, m_t, "deslizante96"), recortar_serie_origem(y_pert, m_t, "deslizante96")
    pd.testing.assert_series_equal(d, d_pert)
    assert estimar_ar_sazonal_origem(d, HORIZONTES_P3) == estimar_ar_sazonal_origem(d_pert, HORIZONTES_P3)
    assert selecionar_e_ajustar_sarima_origem(d, horizontes=HORIZONTES_P3) == selecionar_e_ajustar_sarima_origem(
        d_pert, horizontes=HORIZONTES_P3
    )
    # controle: na expansiva, os mesmos dados antigos entram e a previsão muda
    e, e_pert = recortar_serie_origem(y, m_t), recortar_serie_origem(y_pert, m_t)
    assert estimar_ar_sazonal_origem(e, (1,)).previsoes[1] != estimar_ar_sazonal_origem(e_pert, (1,)).previsoes[1]


def test_orquestrador_ignora_futuro_ar(y: pd.Series) -> None:
    """No orquestrador do ar_sazonal, perturbar o período após a última origem só muda a coluna observado."""
    corte = pd.Timestamp("2025-11-01")
    y_pert = _perturbar(y, (y.index > corte))
    a, _ = executar_ar_sazonal_p3(y, (1,), "expansiva")
    b, _ = executar_ar_sazonal_p3(y_pert, (1,), "expansiva")
    assert np.array_equal(a["previsto"].to_numpy(), b["previsto"].to_numpy())
    assert a["observado"].iloc[-1] != b["observado"].iloc[-1]


# ============================================================================= negativos
def _com_2004(serie: pd.Series) -> pd.Series:
    """Série oficial acrescida de 12 meses de 2004 (valores copiados de 2005) no início."""
    idx_2004 = pd.date_range("2004-01-01", "2004-12-01", freq="MS")
    extra = pd.Series(serie.iloc[:12].to_numpy(), index=idx_2004, name=serie.name)
    return pd.concat([extra, serie])


def test_validar_amostra_oficial(y: pd.Series) -> None:
    """Aceita exatamente 2005-01 a 2025-12; rejeita 2004, 2026, início tardio, lacuna, não-Series e modo inválido."""
    for modo in ("P3", "semana10"):
        validar_amostra_oficial(y, modo)
    com_2004 = _com_2004(y)
    assert f"{com_2004.index[0]:%Y-%m}" == "2004-01" and len(com_2004) == 264
    with pytest.raises(ValueError, match="2005-01"):
        validar_amostra_oficial(com_2004)
    with pytest.raises(ValueError, match="2005-01"):
        validar_amostra_oficial(y.iloc[1:])
    mais_2026 = pd.concat([y, pd.Series([0.3], index=pd.DatetimeIndex(["2026-01-01"]), name=y.name)])
    with pytest.raises(ValueError, match="2025-12"):
        validar_amostra_oficial(mais_2026)
    with pytest.raises(ValueError):
        validar_amostra_oficial(y.drop(index=pd.Timestamp("2010-03-01")))
    with pytest.raises(ValueError):
        validar_amostra_oficial(y.to_numpy())
    with pytest.raises(ValueError):
        validar_amostra_oficial(y, "P4")


@pytest.mark.parametrize(
    "executar",
    [
        lambda s: executar_ar_sazonal_p3(s, (1,), "expansiva", "P3"),
        lambda s: executar_ar_sazonal_p3(s, (1,), "expansiva", "semana10"),
        lambda s: executar_sarima_p3(s, (1,), "expansiva", "P3"),
        lambda s: executar_sarima_p3(s, (1,), "deslizante96", "semana10"),
        lambda s: executar_econometria_janela_h(s, "ar_sazonal", "deslizante96", 12),
        lambda s: executar_econometria_janela_h(s, "sarima", "expansiva", 1),
    ],
    ids=["ar_P3", "ar_semana10", "sarima_P3", "sarima_semana10", "janela_h_ar", "janela_h_sarima"],
)
def test_orquestradores_rejeitam_dados_de_2004(y: pd.Series, executar) -> None:
    """Acrescentar 2004 à série oficial faz os orquestradores econométricos levantarem ValueError antes de estimar."""
    with pytest.raises(ValueError, match="2005-01"):
        executar(_com_2004(y))


def test_funcoes_de_origem_aceitam_serie_fora_da_amostra_oficial(y: pd.Series) -> None:
    """As funções de origem única continuam flexíveis: aceitam série que começa em 2004 (uso em testes unitários)."""
    info = recortar_serie_origem(_com_2004(y), pd.Timestamp("2016-05-01"))
    assert f"{info.index[0]:%Y-%m}" == "2004-01"
    assert np.isfinite(estimar_ar_sazonal_origem(info, (1,)).previsoes[1])
    assert np.isfinite(prever_arima(info, 1)[0])
    assert np.isfinite(selecionar_e_ajustar_sarima_origem(info, horizontes=(1,)).previsoes[1])


@pytest.mark.parametrize("alteracao", ["lacuna", "nan", "inf"])
def test_serie_invalida(y: pd.Series, alteracao: str) -> None:
    """Série com lacuna mensal, NaN ou inf é rejeitada por ar_sazonal, sarima e orquestradores."""
    info = recortar_serie_origem(y, pd.Timestamp("2016-05-01")).copy()
    if alteracao == "lacuna":
        ruim = info.drop(index=pd.Timestamp("2010-03-01"))
    else:
        ruim = info.copy()
        ruim.iloc[40] = np.nan if alteracao == "nan" else np.inf
    with pytest.raises(ValueError):
        estimar_ar_sazonal_origem(ruim)
    with pytest.raises(ValueError):
        selecionar_e_ajustar_sarima_origem(ruim)
    if alteracao == "lacuna":
        serie_ruim = y.drop(index=pd.Timestamp("2010-03-01"))
        with pytest.raises(ValueError):
            executar_ar_sazonal_p3(serie_ruim, (1,))
        with pytest.raises(ValueError):
            executar_sarima_p3(serie_ruim, (1,))


@pytest.mark.parametrize("h", [0, -1, 1.5, True])
def test_h_invalido(y: pd.Series, h) -> None:
    """h ≤ 0, não inteiro ou booleano é rejeitado."""
    info = recortar_serie_origem(y, pd.Timestamp("2016-05-01"))
    with pytest.raises(ValueError):
        estimar_ar_sazonal_origem(info, (h,))
    with pytest.raises(ValueError):
        selecionar_e_ajustar_sarima_origem(info, horizontes=(h,))
    with pytest.raises(ValueError):
        executar_ar_sazonal_p3(y, (h,))


def test_janela_modelo_e_horizonte_invalidos(y: pd.Series) -> None:
    """Janela desconhecida, modelo desconhecido, h fora do P3 e série curta são rejeitados."""
    with pytest.raises(ValueError):
        executar_ar_sazonal_p3(y, (1,), janela="deslizante60")
    with pytest.raises(ValueError):
        executar_sarima_p3(y, (1,), janela="rolante")
    with pytest.raises(ValueError):
        executar_econometria_janela_h(y, "arima", "expansiva", 1)
    with pytest.raises(ValueError):
        executar_ar_sazonal_p3(y, (4,))
    with pytest.raises(ValueError):
        executar_sarima_p3(y, (2,), modo="semana10")
    with pytest.raises(ValueError, match="ao menos 24"):
        selecionar_e_ajustar_sarima_origem(y.iloc[:23])
    with pytest.raises(ValueError):
        selecionar_e_ajustar_sarima_origem(recortar_serie_origem(y, pd.Timestamp("2016-05-01")), grade=())
    with pytest.raises(ValueError):
        validar_serie_econometria(np.arange(30.0))
