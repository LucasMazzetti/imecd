"""Testes unitários das funções públicas dos módulos do WP-02 (dados, atributos, benchmarks, econometria, ml, inferência e avaliação)."""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.tsa.ar_model import AutoReg

from imecd.atributos import (
    ATRIBUTOS,
    COLUNA_ALVO,
    COLUNA_DATA_ALVO,
    construir_atributos,
    validar_calendario_mensal,
)
from imecd.benchmarks import prever_ingenuo
from imecd.dados import ARQ_BRUTO, ARQ_META, calcular_sha256, carregar_ipca, ler_bruto_verificado, tabela_larga
from imecd.econometria import prever_arima, selecionar_ar
from imecd.inferencia import (
    ajustar_holm,
    dm_hln,
    dm_hln_detalhado,
    diferencial_constante,
    validar_pareamento,
    variancia_bartlett,
)
from imecd.avaliacao import calcular_erros, calcular_mae, calcular_rmse
from imecd.ml import GRADE_ALPHA_RIDGE, GRADE_RF, escolher_params_rf, prever_rf, prever_ridge
from imecd.protocolo import (
    gerar_origens_alvos,
    linha_teste,
    recortar_serie_origem,
    treino_ml,
    validar_horizonte_vinculado,
    validar_linha_teste,
    validar_matriz_atributos,
)

RAIZ = Path(__file__).resolve().parent.parent
T05 = RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv"


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


# --------------------------------------------------------------------------- dados
def test_carregar_ipca(y: pd.Series) -> None:
    """252 meses de 2005-01 a 2025-12, frequência mensal e sem ausentes."""
    assert len(y) == 252 and y.isna().sum() == 0
    assert f"{y.index.min():%Y-%m}" == "2005-01" and f"{y.index.max():%Y-%m}" == "2025-12"
    assert y.index.freqstr == "MS"
    t05 = pd.read_csv(T05, index_col=0, parse_dates=True)
    assert np.array_equal(y.loc[t05.index].values, t05["observado"].values)


def test_sha256_e_tabela_larga() -> None:
    """O hash dos bytes lidos confere com os metadados e a tabela larga tem as duas variáveis."""
    conteudo = ler_bruto_verificado()
    meta = json.loads((RAIZ / ARQ_META).read_text(encoding="utf-8"))
    assert calcular_sha256(conteudo) == meta["sha256_bruto"].lower()
    largo = tabela_larga(conteudo)
    assert {"var_mensal_pct", "numero_indice"} <= set(largo.columns)


def test_bruto_alterado_e_rejeitado(tmp_path: Path) -> None:
    """Uma cópia adulterada da extração bruta é rejeitada pela conferência de SHA-256."""
    (tmp_path / ARQ_BRUTO).parent.mkdir(parents=True)
    shutil.copy(RAIZ / ARQ_META, tmp_path / ARQ_META)
    bruto = (RAIZ / ARQ_BRUTO).read_bytes()
    (tmp_path / ARQ_BRUTO).write_bytes(bruto + b" ")
    with pytest.raises(ValueError):
        carregar_ipca(tmp_path)


# ---------------------------------------------------------------------- atributos
def test_atributos_semana10(y: pd.Series) -> None:
    """Verificações da seção 7.1 do notebook da Semana 10 em m(s) = 2016-06, h = 1."""
    base = construir_atributos(y, h=1)
    assert list(base.columns) == ATRIBUTOS + [COLUNA_ALVO, COLUNA_DATA_ALVO] and len(ATRIBUTOS) == 26
    assert base.attrs["h"] == 1
    ms = pd.Timestamp("2016-06-01")
    assert base.loc[ms, "lag_1"] == y[ms]
    assert base.loc[ms, "lag_12"] == y[ms - pd.DateOffset(months=11)]
    assert np.isclose(base.loc[ms, "mm_12"], y[ms - pd.DateOffset(months=11): ms].mean())
    assert base.loc[ms, COLUNA_ALVO] == y[ms + pd.DateOffset(months=1)]
    assert base.loc[ms, "mes_alvo_07"] == 1
    assert f"{base.dropna().index.min():%Y-%m}" == "2005-12"


@pytest.mark.parametrize("h", [1, 2, 3, 6, 12])
def test_atributos_dependem_de_h(y: pd.Series, h: int) -> None:
    """Dummies do mês de m(s) + h e alvo y(m(s) + h); janeiro é a referência."""
    base = construir_atributos(y, h=h)
    ms = pd.Timestamp("2016-06-01")
    mes_alvo = (ms + pd.DateOffset(months=h)).month
    dummies = base.loc[ms, [f"mes_alvo_{m:02d}" for m in range(2, 13)]]
    assert dummies.sum() == (0 if mes_alvo == 1 else 1)
    if mes_alvo != 1:
        assert dummies[f"mes_alvo_{mes_alvo:02d}"] == 1
    assert base.loc[ms, COLUNA_ALVO] == y[ms + pd.DateOffset(months=h)]
    with pytest.raises(ValueError):
        construir_atributos(y, h=0)


@pytest.mark.parametrize("h,ms", [(1, "2015-12-01"), (2, "2015-11-01"), (6, "2015-07-01"), (12, "2015-01-01")])
def test_mes_alvo_janeiro_todas_dummies_zero(y: pd.Series, h: int, ms: str) -> None:
    """Quando m(s) + h cai em janeiro (referência), as 11 dummies mes_alvo_02..12 valem 0."""
    base = construir_atributos(y, h=h)
    colunas = [f"mes_alvo_{m:02d}" for m in range(2, 13)]
    linha = base.loc[pd.Timestamp(ms)]
    assert pd.Timestamp(linha[COLUNA_DATA_ALVO]).month == 1
    dummies = linha[colunas]
    assert len(dummies) == 11 and (dummies == 0).all()
    jan = pd.DatetimeIndex(base[COLUNA_DATA_ALVO]).month == 1
    assert jan.sum() > 0 and (base.loc[jan, colunas] == 0).all(axis=None)
    assert (base.loc[~jan, colunas].sum(axis=1) == 1).all()


def test_validar_calendario_mensal(y: pd.Series) -> None:
    """Índice mensal contíguo é aceito; não-DatetimeIndex, vazio e lacunas são rejeitados."""
    validar_calendario_mensal(y.index)
    with pytest.raises(ValueError):
        validar_calendario_mensal(pd.RangeIndex(5))
    with pytest.raises(ValueError):
        validar_calendario_mensal(pd.DatetimeIndex([]))
    with pytest.raises(ValueError, match="lacunas"):
        validar_calendario_mensal(y.index.delete(30))


def test_validar_matriz_atributos(y: pd.Series) -> None:
    """A matriz é aceita para o seu próprio h e rejeitada para outro h ou sem colunas obrigatórias."""
    base = construir_atributos(y, h=6)
    validar_matriz_atributos(base, 6)
    with pytest.raises(ValueError):
        validar_matriz_atributos(base, 1)
    with pytest.raises(ValueError, match="ausentes"):
        validar_matriz_atributos(base.drop(columns=[COLUNA_DATA_ALVO]), 6)


def test_validar_horizonte_e_linha_teste(y: pd.Series) -> None:
    """validar_horizonte_vinculado e validar_linha_teste aceitam o h correto e rejeitam divergências."""
    base = construir_atributos(y, h=2)
    validar_horizonte_vinculado(base, 2)
    with pytest.raises(ValueError, match="h = 2"):
        validar_horizonte_vinculado(base, 3)
    te = linha_teste(base, pd.Timestamp("2014-06-01"), h=2)
    validar_linha_teste(te, 2)
    with pytest.raises(ValueError):
        validar_linha_teste(te, 1)
    com_alvo = base.loc[[pd.Timestamp("2014-06-01")]]
    with pytest.raises(ValueError, match="26 colunas"):
        validar_linha_teste(com_alvo, 2)
    duas = base.loc[pd.Timestamp("2014-06-01"):pd.Timestamp("2014-07-01"), ATRIBUTOS]
    with pytest.raises(ValueError, match="1 linha"):
        validar_linha_teste(duas, 2)
    com_nan = te.copy()
    com_nan.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="ausentes"):
        validar_linha_teste(com_nan, 2)


# --------------------------------------------------------------------- benchmarks
def test_prever_ingenuo(y: pd.Series) -> None:
    """O ingênuo repete y(m(t)) para qualquer h."""
    info = y.loc[:"2013-12-01"]
    for h in (1, 2, 3, 6, 12):
        assert prever_ingenuo(info, h) == y["2013-12-01"]
    with pytest.raises(ValueError):
        prever_ingenuo(info, 0)


# -------------------------------------------------------------------- econometria
def test_prever_arima_primeira_origem_semana10(y: pd.Series) -> None:
    """Na 1ª origem da Semana 10 (2012-12), AR(p) e previsão conferem com t05."""
    t05 = pd.read_csv(T05, index_col=0, parse_dates=True)
    prev, p, sazonal = prever_arima(recortar_serie_origem(y, pd.Timestamp("2012-12-01")), h=1)
    assert prev == t05["ARIMA"].iloc[0]
    assert p == t05["ar_p"].iloc[0] and sazonal == bool(t05["ar_sazonal"].iloc[0])


@pytest.mark.parametrize("janela", ["expansiva", "deslizante96"])
def test_prever_arima_iterado(y: pd.Series, janela: str) -> None:
    """Para h > 1 a previsão é o h-ésimo passo iterado e a seleção (p, sazonal) não depende de h."""
    info = recortar_serie_origem(y, pd.Timestamp("2013-01-01"), janela)
    p, sazonal = selecionar_ar(info)
    assert 1 <= p <= 6
    prevs = [prever_arima(info, h) for h in (1, 2, 3, 6, 12)]
    assert all((pi, si) == (p, sazonal) for _, pi, si in prevs)
    assert all(np.isfinite(v) for v, _, _ in prevs)
    assert prevs[0][0] != prevs[-1][0]


@pytest.mark.parametrize("m_t,janela", [("2013-10-01", "expansiva"), ("2019-05-01", "deslizante96")])
def test_prever_arima_h3_trajetoria_manual(y: pd.Series, m_t: str, janela: str) -> None:
    """Para h = 3, prever_arima é igual à iteração manual passo a passo dos coeficientes ajustados."""
    h = 3
    info = recortar_serie_origem(y, pd.Timestamp(m_t), janela)
    prev, p, sazonal = prever_arima(info, h=h)
    params = AutoReg(info, lags=p, trend="c", seasonal=sazonal).fit().params
    hist, n = list(info.values), len(info)
    for passo in range(h):
        pos = n + passo  # posição na amostra; as dummies sazonais contam a partir da 1ª observação
        v = params["const"]
        if sazonal:
            for j in range(2, 13):
                v += params[f"s({j},12)"] * (pos % 12 == j - 1)
        for k in range(1, p + 1):
            v += params[f"{info.name}.L{k}"] * hist[-k]
        hist.append(v)
    assert prev == pytest.approx(hist[-1], abs=1e-12)
    assert prever_arima(info, h=1)[0] == pytest.approx(hist[n], abs=1e-12)


# ----------------------------------------------------------------------------- ml
@pytest.mark.parametrize(
    "h,janela",
    [(h, j) for h in (1, 2, 3, 6, 12) for j in ("expansiva", "deslizante96")],
)
def test_ridge_e_rf_p3(y: pd.Series, h: int, janela: str) -> None:
    """Ridge e RF ajustam no modo P3 em várias combinações (h, janela), com escolhas dentro das grades."""
    m_t = gerar_origens_alvos("P3", h)["origem_m_t"].iloc[0]
    base = construir_atributos(y, h=h)
    tr, te = treino_ml(base, m_t, h, janela), linha_teste(base, m_t, h)
    prev, alpha = prever_ridge(tr, te, h=h, janela=janela, modo="P3")
    assert np.isfinite(prev) and alpha in GRADE_ALPHA_RIDGE
    params = escolher_params_rf(tr, h=h, janela=janela, modo="P3")
    assert params["min_samples_leaf"] in GRADE_RF["min_samples_leaf"]
    assert params["max_features"] in GRADE_RF["max_features"]
    prev_rf = prever_rf(tr, te, params, h=h, janela=janela)
    assert np.isfinite(prev_rf)
    # a previsão do RF é média de folhas: fica no intervalo dos rótulos de treino
    assert tr[COLUNA_ALVO].min() <= prev_rf <= tr[COLUNA_ALVO].max()


def test_ml_deslizante_h12_e_conferencia_de_janela(y: pd.Series) -> None:
    """Na deslizante (h = 12) os modelos rodam com 73 linhas; treino incompatível com a janela é rejeitado."""
    h, m_t = 12, gerar_origens_alvos("P3", 12)["origem_m_t"].iloc[0]
    base = construir_atributos(y, h=h)
    tr, te = treino_ml(base, m_t, h, "deslizante96"), linha_teste(base, m_t, h)
    assert len(tr) == 73
    prev, _ = prever_ridge(tr, te, h=h, janela="deslizante96", modo="P3")
    assert np.isfinite(prev)
    tr_exp = treino_ml(base, m_t, h, "expansiva")
    with pytest.raises(AssertionError):
        prever_ridge(tr_exp, te, h=h, janela="deslizante96", modo="P3")
    with pytest.raises(AssertionError):
        prever_rf(tr_exp, te, {"min_samples_leaf": 5, "max_features": 0.5}, h=h, janela="deslizante96")
    with pytest.raises(ValueError):
        prever_ridge(tr, te, h=h, modo="semana10")


# ---------------------------------------------------------------------- inferência
def _erros_de_d(d: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Constrói erros (e_a, e_b) tais que e_a² − e_b² ≈ d."""
    return pd.Series(np.sqrt(np.clip(d, 0, None))), pd.Series(np.sqrt(np.clip(-d, 0, None)))


@pytest.mark.parametrize("divisor", ["T", "T-k"])
def test_dm_hln_h1_formula_semana10(divisor: str) -> None:
    """Em h = 1 o DM-HLN coincide com a fórmula de verificar_resultados.py, nos dois divisores."""
    rng = np.random.default_rng(0)
    e_a, e_b = pd.Series(rng.normal(size=144)), pd.Series(rng.normal(size=144) * 1.1)
    d = (e_a ** 2 - e_b ** 2).values
    T = len(d)
    estat_ref = np.sqrt((T - 1) / T) * d.mean() / np.sqrt(((d - d.mean()) ** 2).mean() / T)
    estat, p = dm_hln(e_a, e_b, h=1, divisor=divisor)
    assert estat == pytest.approx(estat_ref, rel=1e-12)
    assert p == pytest.approx(2 * stats.t.sf(abs(estat_ref), df=T - 1), rel=1e-12)
    r = dm_hln_detalhado(e_a, e_b, 1, divisor)
    assert r.variancia_fallback is False and r.situacao == "ok"


@pytest.mark.parametrize("divisor", ["T", "T-k"])
def test_dm_hln_h_maior_que_1(divisor: str) -> None:
    """Para h > 1 soma h − 1 autocovariâncias sem ponderação (divisor T ou T − k) e aplica HLN com h."""
    rng = np.random.default_rng(1)
    e_a, e_b = pd.Series(rng.normal(size=144)), pd.Series(rng.normal(size=144))
    h = 3
    d = (e_a ** 2 - e_b ** 2).values
    T, u = len(d), d - d.mean()
    def den(k: int) -> int:
        """Divisor da autocovariância de ordem k: T ou T − k."""
        return T if divisor == "T" else T - k
    var = (u ** 2).mean() + 2 * sum((u[k:] * u[:-k]).sum() / den(k) for k in range(1, h))
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    estat, _ = dm_hln(e_a, e_b, h=h, divisor=divisor)
    assert estat == pytest.approx(corr * d.mean() / np.sqrt(var / T), rel=1e-12)


def test_dm_divisor_invalido() -> None:
    """Divisores fora de {"T", "T-k"} são rejeitados."""
    a, b = pd.Series([1.0, 2.0, 3.0]), pd.Series([1.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        dm_hln(a, b, divisor="T-1")


@pytest.mark.parametrize("h", [1, 2, 12])
def test_dec018_erros_identicos_dao_nan(h: int) -> None:
    """DEC-018: erros idênticos (d ≡ 0, p. ex. sazonal × ingênuo em h = 12) → DM e p-valor NaN."""
    e = pd.Series(np.random.default_rng(4).normal(size=144))
    r = dm_hln_detalhado(e, e.copy(), h=h)
    assert np.isnan(r.estatistica) and np.isnan(r.p_valor)
    assert r.variancia_fallback is False and r.situacao == "diferenca_nula"
    estat, p = dm_hln(e, -e, h=h)  # mesmo erro absoluto: perda quadrática idêntica
    assert np.isnan(estat) and np.isnan(p)


def test_dec018_diferenca_constante_nao_nula() -> None:
    """d constante não nulo tem variância nula: devolve NaN com situação explícita, sem dividir por zero."""
    e_a, e_b = pd.Series(np.full(30, 2.0)), pd.Series(np.full(30, 1.0))
    for divisor in ("T", "T-k"):
        r = dm_hln_detalhado(e_a, e_b, h=2, divisor=divisor)
        assert np.isnan(r.estatistica) and np.isnan(r.p_valor)
        assert r.situacao == "variancia_nula" and r.variancia_fallback is False


@pytest.mark.parametrize("divisor", ["T", "T-k"])
def test_contraprova_b3_erros_constantes_h12(divisor: str) -> None:
    """Contraprova B3: 144 erros 0,2 vs 0,1 em h = 12 → DM e p-valor NaN, situação variancia_nula, nunca p = 0."""
    e_a, e_b = pd.Series(np.full(144, 0.2)), pd.Series(np.full(144, 0.1))
    d = (e_a ** 2 - e_b ** 2).values
    assert np.all(d == d[0]) and d[0] != 0
    r = dm_hln_detalhado(e_a, e_b, h=12, divisor=divisor)
    assert np.isnan(r.estatistica) and np.isnan(r.p_valor)
    assert r.situacao == "variancia_nula" and r.variancia_fallback is False
    estat, p = dm_hln(e_a, e_b, h=12, divisor=divisor)
    assert np.isnan(estat) and np.isnan(p)
    assert not p == 0.0


def test_diferencial_constante() -> None:
    """Detecta constância exata e dentro do ruído de máquina; séries com variação real não são constantes."""
    assert diferencial_constante(np.full(10, 0.03))
    assert diferencial_constante(np.array([0.03, np.nextafter(0.03, 1.0), 0.03]))  # 1 ulp
    assert not diferencial_constante(np.array([0.03, 0.031, 0.03]))
    assert not diferencial_constante(np.array([0.0, 1e-3]))


def test_dec018_fallback_bartlett_divisor_t_nao_negativo() -> None:
    """Série alternante não constante: variância sem pesos ≤ 0 aciona Bartlett com divisor T, que fica > 0."""
    rng = np.random.default_rng(2)
    t = np.arange(144)
    d = 0.3 + (-1.0) ** t + 0.3 * rng.normal(size=144)
    e_a, e_b = _erros_de_d(d)
    d_efetivo = (e_a ** 2 - e_b ** 2).values
    h, T = 2, len(d_efetivo)
    u = d_efetivo - d_efetivo.mean()
    assert (u ** 2).mean() + 2 * (u[1:] * u[:-1]).sum() / T <= 0  # caso realmente degenerado
    r = dm_hln_detalhado(e_a, e_b, h=h)
    assert r.variancia_fallback is True and r.situacao == "fallback_bartlett"
    var_b = (u ** 2).mean() + 2 * 0.5 * (u[1:] * u[:-1]).sum() / T
    assert var_b > 0
    assert variancia_bartlett(u, 1, "T") == pytest.approx(var_b, rel=1e-10)
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    assert r.estatistica == pytest.approx(corr * d_efetivo.mean() / np.sqrt(var_b / T), rel=1e-10)
    assert 0 <= r.p_valor <= 1


def test_fallback_bartlett_divisor_t_menos_k() -> None:
    """Divisor T − k (Semana 10): variância sem pesos ≤ 0 aciona Bartlett com médias dos T − k produtos."""
    rng = np.random.default_rng(2)
    t = np.arange(144)
    d = 0.3 + (-1.0) ** t + 0.3 * rng.normal(size=144)
    e_a, e_b = _erros_de_d(d)
    d_efetivo = (e_a ** 2 - e_b ** 2).values
    h, T = 2, len(d_efetivo)
    u = d_efetivo - d_efetivo.mean()
    assert (u ** 2).mean() + 2 * (u[1:] * u[:-1]).mean() <= 0  # caso realmente degenerado
    r = dm_hln_detalhado(e_a, e_b, h=h, divisor="T-k")
    assert r.variancia_fallback is True and r.situacao == "fallback_bartlett"
    var_b = (u ** 2).mean() + 2 * 0.5 * (u[1:] * u[:-1]).mean()
    assert var_b > 0
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    assert r.estatistica == pytest.approx(corr * d_efetivo.mean() / np.sqrt(var_b / T), rel=1e-12)


def test_dec018_bartlett_divisor_t_sempre_nao_negativo() -> None:
    """A variância de Bartlett com divisor T é ≥ 0 em séries alternantes puras e aleatórias, para L = 0…11."""
    rng = np.random.default_rng(5)
    alternante = (-1.0) ** np.arange(144)
    for u in [alternante] + [rng.normal(size=n) for n in (13, 50, 144)]:
        u = u - u.mean()
        for L in range(0, 12):
            assert variancia_bartlett(u, L, "T") >= 0


def test_ajustar_holm() -> None:
    """Holm: multiplica o i-ésimo menor p por (m − i), máximo acumulado, teto em 1, índice original."""
    p = pd.Series({"a": 0.04, "b": 0.01, "c": 0.03, "d": 0.9})
    adj = ajustar_holm(p)
    assert list(adj.index) == ["a", "b", "c", "d"]
    assert adj.to_dict() == pytest.approx({"a": 0.09, "b": 0.04, "c": 0.09, "d": 0.9})
    assert ajustar_holm(pd.Series({"x": 0.6, "y": 0.7})).to_dict() == {"x": 1.0, "y": 1.0}


def test_dec018_holm_preserva_nan() -> None:
    """NaN fica NaN na mesma posição e a família efetiva tem só os m p-valores válidos."""
    p = pd.Series({"a": 0.04, "nulo": np.nan, "b": 0.01, "c": 0.03})
    adj = ajustar_holm(p)
    assert list(adj.index) == ["a", "nulo", "b", "c"]
    assert np.isnan(adj["nulo"])
    # m = 3: b 0,01·3 = 0,03; c 0,03·2 = 0,06; a max(0,06; 0,04·1) = 0,06
    assert adj.drop("nulo").to_dict() == pytest.approx({"a": 0.06, "b": 0.03, "c": 0.06})
    assert np.isfinite(adj.drop("nulo")).all()
    assert ajustar_holm(pd.Series([np.nan, np.nan])).isna().all()


@pytest.mark.parametrize("ruim", [1.2, -0.1, np.inf])
def test_holm_rejeita_p_invalido(ruim: float) -> None:
    """p-valores fora de [0, 1] ou infinitos são rejeitados."""
    with pytest.raises(ValueError):
        ajustar_holm(pd.Series([0.01, ruim]))


def test_validar_pareamento_arrays() -> None:
    """Arrays numpy são aceitos com mesmo tamanho; tamanhos diferentes, vazios ou 2-D são rejeitados."""
    xa, xb = validar_pareamento(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert xa.dtype == float and np.array_equal(xb, [3.0, 4.0])
    with pytest.raises(ValueError):
        validar_pareamento(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        validar_pareamento(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        validar_pareamento(np.ones((2, 2)), np.ones((2, 2)))


# ----------------------------------------------------------------------- avaliação
def test_mae_rmse() -> None:
    """MAE e RMSE de e = observado − previsto em um caso conhecido."""
    obs, prev = pd.Series([1.0, 2.0, 3.0]), pd.Series([0.0, 2.0, 5.0])
    assert calcular_mae(obs, prev) == pytest.approx(1.0)
    assert calcular_rmse(obs, prev) == pytest.approx(np.sqrt(5 / 3))


def test_calcular_erros_pareamento() -> None:
    """calcular_erros devolve observado − previsto e rejeita índices diferentes."""
    idx = pd.date_range("2014-01-01", periods=3, freq="MS")
    obs, prev = pd.Series([1.0, 2.0, 3.0], index=idx), pd.Series([0.5, 2.0, 4.0], index=idx)
    assert np.array_equal(calcular_erros(obs, prev), [0.5, 0.0, -1.0])
    with pytest.raises(ValueError):
        calcular_erros(obs, prev.reset_index(drop=True))


# ------------------------------------------------------------------- dependências
def _requisitos() -> list[str]:
    """Requisitos de requirements.txt e de [project.dependencies] do pyproject.toml."""
    linhas = [
        linha.strip()
        for linha in (RAIZ / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if linha.strip() and not linha.strip().startswith("#")
    ]
    with (RAIZ / "pyproject.toml").open("rb") as f:
        pyproj = tomllib.load(f)
    return linhas + list(pyproj["project"]["dependencies"])


def test_dependencias_marcadores_pep508() -> None:
    """Marcadores PEP 508 válidos, um piso por arquivo em 3.11, 3.13 e 3.15, e o .venv atual satisfeito."""
    from importlib.metadata import version

    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.version import Version

    reqs = [Requirement(r) for r in _requisitos()]
    nucleo = {"pandas", "numpy", "scipy", "statsmodels", "scikit-learn", "matplotlib"}
    for nome in nucleo:
        do_pacote = [r for r in reqs if r.name == nome]
        assert len(do_pacote) == 4, nome  # 2 linhas em cada arquivo
        for py in ("3.11", "3.13", "3.15"):
            env = default_environment() | {"python_version": py, "python_full_version": py + ".0"}
            aplicaveis = [r for r in do_pacote if r.marker is None or r.marker.evaluate(env)]
            assert len(aplicaveis) == 2, (nome, py)  # exatamente um piso por arquivo
    for r in reqs:
        if r.name in nucleo and (r.marker is None or r.marker.evaluate()):
            assert r.specifier.contains(Version(version(r.name)), prereleases=True), r
    with (RAIZ / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["requires-python"] == ">=3.11"

