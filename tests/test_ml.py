"""Testes do WP-05: Ridge e Random Forest diretos por horizonte no protocolo P3 (h ∈ {1, 2, 3, 6, 12}, janelas expansiva e deslizante96)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

import imecd.ml as ml
from imecd.atributos import COLUNA_DATA_ALVO, construir_atributos
from imecd.benchmarks import executar_benchmarks_p3
from imecd.dados import carregar_ipca
from imecd.econometria import executar_ar_sazonal_p3
from imecd.ml import (
    GRADE_ALPHA_RIDGE,
    GRADE_RF,
    conferir_dobras_internas,
    escolher_params_rf,
    executar_ml_janela_h,
    executar_rf_p3,
    executar_ridge_p3,
    parametros_rf_json,
    prever_rf,
    prever_ridge,
)
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    JANELAS,
    gerar_origens_alvos,
    linha_teste,
    meses,
    treino_ml,
)

RAIZ = Path(__file__).resolve().parent.parent
TOLERANCIA_SEMANA10 = 1e-9  # NÃO afrouxar

# Seção 6.6: linhas de treino do ML na primeira origem (alvo 2014-01)
N_TREINO_PRIMEIRA = {
    "expansiva": {1: 96, 2: 94, 3: 92, 6: 86, 12: 74},
    "deslizante96": {1: 84, 2: 83, 3: 82, 6: 79, 12: 73},
}
# Seção 6.6: 1º sub-treino da validação interna na primeira origem (expansiva)
SUBTREINO_PRIMEIRA_EXPANSIVA = {1: 60, 2: 57, 3: 54, 6: 45, 12: 27}

# Árvores reduzidas: SOMENTE para testar a mecânica de orquestração (o padrão é 200/500)
N_BUSCA_TESTE = 20
N_FINAL_TESTE = 10

COMBINACOES_RF = [
    {"max_features": mf, "min_samples_leaf": leaf}
    for leaf in GRADE_RF["min_samples_leaf"]
    for mf in GRADE_RF["max_features"]
]


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


@pytest.fixture(scope="module")
def ridge_p3(y: pd.Series) -> dict[str, pd.DataFrame]:
    """Ridge no P3 completo (5 horizontes) nas duas janelas."""
    return {j: executar_ridge_p3(y, HORIZONTES_P3, j) for j in JANELAS}


def _origem(h: int, posicao: str) -> pd.Timestamp:
    """Origem m(t) do P3 para h na posição ``primeira``, ``central`` (índice 72) ou ``ultima``."""
    origens = gerar_origens_alvos("P3", h)["origem_m_t"]
    return pd.Timestamp(origens.iloc[{"primeira": 0, "central": 72, "ultima": -1}[posicao]])


def _tr_te(serie: pd.Series, m_t: pd.Timestamp, h: int, janela: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treino (DEC-014) e linha de teste da origem a partir da série dada."""
    base = construir_atributos(serie, h)
    return treino_ml(base, m_t, h, janela), linha_teste(base, m_t, h)


def _perturbar(serie: pd.Series, mascara: np.ndarray) -> pd.Series:
    """Cópia da série com os valores da máscara alterados drasticamente."""
    s = serie.copy()
    s.loc[mascara] = s.loc[mascara] * -7.0 + 5.0
    return s


def _conferir_esquema(df: pd.DataFrame, janela: str, modelo: str, protocolo: str = "P3") -> None:
    """Esquema exato da Seção 6.5, erro = observado − previsto, números finitos e datas AAAA-MM."""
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


# ============================================================ validação interna (DEC-014)
@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("h", HORIZONTES_P3)
def test_validacao_interna_sem_rotulo_futuro(y: pd.Series, h: int, janela: str) -> None:
    """Em todas as dobras de TimeSeriesSplit(3, 12, gap = h − 1): max(data_alvo[sub-treino]) <= min(m(s)[validação]) e sub-treino >= 24.

    Conferido nas origens primeira, central e última, com dobras recalculadas de forma
    independente e comparadas às do validador devolvido por ``conferir_dobras_internas``.
    Pela conta da DEC-014, a última linha do sub-treino é m(s_va,0) − h, logo o rótulo
    mais recente do sub-treino é exatamente m(s_va,0) (igualdade, nunca posterior).
    """
    base = construir_atributos(y, h)
    for posicao in ("primeira", "central", "ultima"):
        m_t = _origem(h, posicao)
        tr = treino_ml(base, m_t, h, janela)
        datas_alvo = pd.DatetimeIndex(tr[COLUNA_DATA_ALVO])
        independente = list(TimeSeriesSplit(n_splits=3, test_size=12, gap=h - 1).split(np.arange(len(tr))))
        validador = conferir_dobras_internas(tr, h, "P3")
        do_validador = list(validador.split(np.arange(len(tr))))
        assert len(independente) == len(do_validador) == 3
        for (a_tr, a_va), (b_tr, b_va) in zip(independente, do_validador):
            assert np.array_equal(a_tr, b_tr) and np.array_equal(a_va, b_va)
            ultimo_rotulo, inicio_validacao = datas_alvo[a_tr].max(), tr.index[a_va].min()
            assert ultimo_rotulo <= inicio_validacao
            assert ultimo_rotulo == inicio_validacao  # igualdade exata pela conta com gap = h − 1
            assert len(a_tr) >= 24 and len(a_va) == 12
            assert a_va[0] - a_tr[-1] - 1 == h - 1
        primeiro_subtreino = len(independente[0][0])
        if posicao == "primeira":
            assert len(tr) == N_TREINO_PRIMEIRA[janela][h]
            if janela == "expansiva":
                assert primeiro_subtreino == SUBTREINO_PRIMEIRA_EXPANSIVA[h]
            else:
                assert primeiro_subtreino == 85 - h - 36 - (h - 1)


def test_conferir_dobras_detecta_gap_errado(y: pd.Series, monkeypatch) -> None:
    """Se o validador não descartar h − 1 linhas (gap = 0 com h = 6), conferir_dobras_internas levanta AssertionError."""
    h = 6
    tr, _ = _tr_te(y, _origem(h, "primeira"), h, "expansiva")
    monkeypatch.setattr(ml, "criar_validador_interno", lambda n, h=1, modo="P3": TimeSeriesSplit(3, test_size=12, gap=0))
    with pytest.raises(AssertionError, match="posterior"):
        conferir_dobras_internas(tr, h, "P3")


def test_conferir_dobras_modo_semana10(y: pd.Series) -> None:
    """No modo semana10 (TimeSeriesSplit(5), h = 1) a regra de rótulos também vale e o validador é o da Etapa 2."""
    tr, _ = _tr_te(y, pd.Timestamp("2012-12-01"), 1, "expansiva")
    validador = conferir_dobras_internas(tr, 1, "semana10")
    assert validador.n_splits == 5 and validador.test_size is None and validador.gap == 0


# ========================================================================= anti-vazamento
@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("h", [1, 6, 12])
def test_futuro_nao_altera_ridge_nem_rf(y: pd.Series, h: int, janela: str) -> None:
    """Alterar todos os y(m) com m > m(t) não muda treino, linha de teste, α, previsão do Ridge, hiperparâmetros nem previsão do RF."""
    m_t = _origem(h, "central")
    y_pert = _perturbar(y, (y.index > m_t))
    tr, te = _tr_te(y, m_t, h, janela)
    tr_p, te_p = _tr_te(y_pert, m_t, h, janela)
    pd.testing.assert_frame_equal(tr, tr_p)
    pd.testing.assert_frame_equal(te, te_p)
    assert prever_ridge(tr, te, h, janela) == prever_ridge(tr_p, te_p, h, janela)
    params = escolher_params_rf(tr, h, janela, n_estimators=N_BUSCA_TESTE)
    assert params == escolher_params_rf(tr_p, h, janela, n_estimators=N_BUSCA_TESTE)
    assert prever_rf(tr, te, params, h, janela, n_estimators=N_FINAL_TESTE) == prever_rf(
        tr_p, te_p, params, h, janela, n_estimators=N_FINAL_TESTE
    )


@pytest.mark.parametrize("h", [1, 6, 12])
def test_deslizante_ignora_dados_antes_da_janela(y: pd.Series, h: int) -> None:
    """Na deslizante96, alterar y(m) com m < m(t) − 95 não muda treino (85 − h linhas), Ridge nem busca/ajuste do RF; na expansiva muda."""
    m_t = _origem(h, "central")
    y_pert = _perturbar(y, (y.index < m_t - meses(95)))
    tr, te = _tr_te(y, m_t, h, "deslizante96")
    tr_p, te_p = _tr_te(y_pert, m_t, h, "deslizante96")
    assert len(tr) == 85 - h
    assert tr.index.min() - meses(11) >= m_t - meses(95)
    pd.testing.assert_frame_equal(tr, tr_p)
    pd.testing.assert_frame_equal(te, te_p)
    assert prever_ridge(tr, te, h, "deslizante96") == prever_ridge(tr_p, te_p, h, "deslizante96")
    params = escolher_params_rf(tr, h, "deslizante96", n_estimators=N_BUSCA_TESTE)
    assert params == escolher_params_rf(tr_p, h, "deslizante96", n_estimators=N_BUSCA_TESTE)
    assert prever_rf(tr, te, params, h, "deslizante96", n_estimators=N_FINAL_TESTE) == prever_rf(
        tr_p, te_p, params, h, "deslizante96", n_estimators=N_FINAL_TESTE
    )
    # controle: na expansiva os dados antigos entram no treino e o Ridge muda
    e, e_te = _tr_te(y, m_t, h, "expansiva")
    e_p, e_te_p = _tr_te(y_pert, m_t, h, "expansiva")
    assert prever_ridge(e, e_te, h)[0] != prever_ridge(e_p, e_te_p, h)[0]


# ======================================================================== Ridge P3 completo
@pytest.mark.parametrize("janela", JANELAS)
def test_ridge_p3_esquema_e_tamanhos(ridge_p3: dict[str, pd.DataFrame], janela: str) -> None:
    """Ridge P3: 144 linhas por h, esquema da Seção 6.5, α da grade em JSON e n_treino da Seção 6.6 na primeira origem."""
    df = ridge_p3[janela]
    _conferir_esquema(df, janela, "ridge")
    assert sorted(df["h"].unique()) == list(HORIZONTES_P3)
    assert (df.groupby("h").size() == 144).all()
    par = df["parametros"].map(json.loads)
    assert (par.map(set) == {"alpha"}).all()
    alphas = par.map(lambda d: d["alpha"]).to_numpy()
    assert np.isin(alphas, GRADE_ALPHA_RIDGE).all()
    primeira = df.groupby("h").first()
    assert primeira["alvo"].eq("2014-01").all()
    assert primeira["n_treino"].to_dict() == N_TREINO_PRIMEIRA[janela]
    if janela == "deslizante96":
        assert (df["n_treino"] == 85 - df["h"]).all()
    else:
        # expansiva: o treino cresce uma linha por origem
        for _, g in df.groupby("h"):
            assert (np.diff(g["n_treino"].to_numpy()) == 1).all()


@pytest.mark.parametrize("janela", JANELAS)
def test_ridge_mesmas_origens_que_benchmarks_e_econometria(y: pd.Series, ridge_p3: dict[str, pd.DataFrame], janela: str) -> None:
    """Origens e alvos do Ridge idênticos aos dos benchmarks e do ar_sazonal em cada (janela, h) (Seção 6.3, regra 6)."""
    chave = ["h", "origem_m_t", "alvo"]
    ridge = ridge_p3[janela][chave].reset_index(drop=True)
    bench = executar_benchmarks_p3(y, janela=janela)
    for modelo, g in bench.groupby("modelo"):
        pd.testing.assert_frame_equal(ridge, g[chave].reset_index(drop=True))
    ar, _ = executar_ar_sazonal_p3(y, HORIZONTES_P3, janela)
    pd.testing.assert_frame_equal(ridge, ar[chave].reset_index(drop=True))


def test_ridge_modo_semana10_reproduz_t05(y: pd.Series) -> None:
    """executar_ridge_p3 no modo semana10 (h = 1, alvos 2013–2025) reproduz Ridge e α de t05 (< 1e-9)."""
    t05 = pd.read_csv(RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True)
    df = executar_ridge_p3(y, (1,), "expansiva", "semana10")
    _conferir_esquema(df, "expansiva", "ridge", protocolo="semana10")
    assert len(df) == 156
    assert np.array_equal(pd.to_datetime(df["alvo"], format="%Y-%m"), t05.index)
    dif = float(np.abs(df["previsto"].to_numpy() - t05["Ridge"].to_numpy()).max())
    print(f"\n[ridge semana10 vs t05] max|diff| = {dif!r}")
    assert dif < TOLERANCIA_SEMANA10
    alphas = df["parametros"].map(lambda p: json.loads(p)["alpha"]).to_numpy()
    assert np.allclose(alphas, t05["ridge_alpha"].to_numpy(), rtol=0, atol=1e-12)
    assert (df["n_treino"].to_numpy() == t05["n_treino_ml"].to_numpy()).all()


# ================================================================================ RF P3
@pytest.mark.parametrize("h,janela", [(1, "expansiva"), (12, "deslizante96")])
def test_rf_cadencia_da_busca(y: pd.Series, monkeypatch, h: int, janela: str) -> None:
    """escolher_params_rf é chamado só nas origens de índice 0, 12, …, 132 (12 vezes em 144) e os hiperparâmetros são herdados nas 11 seguintes.

    A busca é substituída por um espião que devolve uma combinação diferente a cada
    chamada; o RF final roda de verdade com árvores reduzidas.
    """
    chamadas: list[dict] = []

    def espiao(tr, h=1, janela="expansiva", modo="P3", n_estimators=ml.N_ARVORES_RF_BUSCA):
        """Registra a origem implícita do treino e devolve a próxima combinação da grade."""
        conferir_dobras_internas(tr, h, modo)
        origem = tr.index.max() + meses(h)  # última linha m(s) = m(t) − h
        chamadas.append({"origem": origem, "n_treino": len(tr), "n_estimators": n_estimators})
        return dict(COMBINACOES_RF[(len(chamadas) - 1) % len(COMBINACOES_RF)])

    monkeypatch.setattr(ml, "escolher_params_rf", espiao)
    df = executar_rf_p3(y, (h,), janela, n_estimators_busca=N_BUSCA_TESTE, n_estimators_final=N_FINAL_TESTE)
    origens = list(gerar_origens_alvos("P3", h)["origem_m_t"])
    assert len(df) == 144 and len(chamadas) == 12
    assert [c["origem"] for c in chamadas] == [origens[i] for i in range(0, 144, 12)]
    assert all(c["n_estimators"] == N_BUSCA_TESTE for c in chamadas)
    par = df["parametros"].to_numpy()
    for idx in range(144):
        vigente = COMBINACOES_RF[(idx // 12) % len(COMBINACOES_RF)]
        assert par[idx] == parametros_rf_json(vigente), f"origem {idx}"


def test_rf_padrao_oficial_200_e_500_arvores(y: pd.Series, monkeypatch) -> None:
    """Sem argumentos opcionais, executar_rf_p3 e executar_ml_janela_h usam 200 árvores na busca e 500 no ajuste final."""
    for func in (executar_rf_p3, executar_ml_janela_h):
        assinatura = inspect.signature(func).parameters
        assert assinatura["n_estimators_busca"].default == 200
        assert assinatura["n_estimators_final"].default == 500
    assert inspect.signature(escolher_params_rf).parameters["n_estimators"].default == 200
    assert inspect.signature(prever_rf).parameters["n_estimators"].default == 500
    usados = {"busca": set(), "final": set()}

    def busca_falsa(tr, h=1, janela="expansiva", modo="P3", n_estimators=None):
        """Registra o número de árvores da busca."""
        usados["busca"].add(n_estimators)
        return {"max_features": "sqrt", "min_samples_leaf": 5}

    def final_falso(tr, te, params, h=1, janela="expansiva", n_estimators=None):
        """Registra o número de árvores do ajuste final."""
        usados["final"].add(n_estimators)
        return 0.4

    monkeypatch.setattr(ml, "escolher_params_rf", busca_falsa)
    monkeypatch.setattr(ml, "prever_rf", final_falso)
    executar_rf_p3(y, (1,), "expansiva")
    executar_ml_janela_h(y, "deslizante96", 12, modelos=("rf",))
    assert usados == {"busca": {200}, "final": {500}}


@pytest.mark.parametrize("h,janela", [(1, "expansiva"), (12, "deslizante96")])
def test_rf_p3_reduzido_esquema_e_determinismo(y: pd.Series, h: int, janela: str) -> None:
    """RF P3 com árvores reduzidas: esquema da Seção 6.5, 144 linhas, n_treino da Seção 6.6, finitude e duas execuções idênticas."""
    a = executar_rf_p3(y, (h,), janela, n_estimators_busca=N_BUSCA_TESTE, n_estimators_final=N_FINAL_TESTE)
    b = executar_rf_p3(y, (h,), janela, n_estimators_busca=N_BUSCA_TESTE, n_estimators_final=N_FINAL_TESTE)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    _conferir_esquema(a, janela, "rf")
    assert len(a) == 144 and a["alvo"].iloc[0] == "2014-01" and a["alvo"].iloc[-1] == "2025-12"
    assert int(a["n_treino"].iloc[0]) == N_TREINO_PRIMEIRA[janela][h]
    if janela == "deslizante96":
        assert (a["n_treino"] == 85 - h).all()
    par = a["parametros"].map(json.loads)
    assert (par.map(set) == {"max_features", "min_samples_leaf"}).all()
    assert par.map(lambda d: d in COMBINACOES_RF).all()
    # hiperparâmetros constantes dentro de cada bloco de 12 origens
    for inicio in range(0, 144, 12):
        assert a["parametros"].iloc[inicio:inicio + 12].nunique() == 1


@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("h", [1, 12])
def test_rf_oficial_200_500_reprodutivel(y: pd.Series, h: int, janela: str) -> None:
    """Na primeira origem de h, busca oficial (200 árvores) e RF final (500) com random_state = 42 dão o mesmo resultado em duas execuções."""
    tr, te = _tr_te(y, _origem(h, "primeira"), h, janela)
    assert len(tr) == N_TREINO_PRIMEIRA[janela][h]
    p1, p2 = escolher_params_rf(tr, h, janela), escolher_params_rf(tr, h, janela)
    assert p1 == p2 and p1 in COMBINACOES_RF
    v1, v2 = prever_rf(tr, te, p1, h, janela), prever_rf(tr, te, p1, h, janela)
    assert np.isfinite(v1) and v1 == v2


def test_parametros_rf_json() -> None:
    """JSON curto do RF com chaves ordenadas; max_features "sqrt" como texto e 0,5 como número."""
    assert parametros_rf_json({"min_samples_leaf": 5, "max_features": "sqrt"}) == '{"max_features":"sqrt","min_samples_leaf":5}'
    assert parametros_rf_json({"min_samples_leaf": np.int64(10), "max_features": 0.5}) == '{"max_features":0.5,"min_samples_leaf":10}'


# ================================================================== executar_ml_janela_h
def test_ml_janela_h_dois_modelos(y: pd.Series, ridge_p3: dict[str, pd.DataFrame]) -> None:
    """executar_ml_janela_h com ridge e rf: mesmas origens e alvos, ridge idêntico ao do orquestrador P3 e 2 × 144 linhas."""
    df = executar_ml_janela_h(
        y, "deslizante96", 6, n_estimators_busca=N_BUSCA_TESTE, n_estimators_final=N_FINAL_TESTE
    )
    assert list(df.columns) == COLUNAS_PREVISOES and len(df) == 288
    assert list(df["modelo"].unique()) == ["ridge", "rf"]
    r, f = df[df["modelo"] == "ridge"], df[df["modelo"] == "rf"]
    assert list(r["origem_m_t"]) == list(f["origem_m_t"]) and list(r["alvo"]) == list(f["alvo"])
    esperado = ridge_p3["deslizante96"]
    esperado = esperado[esperado["h"] == 6].reset_index(drop=True)
    pd.testing.assert_frame_equal(r.reset_index(drop=True), esperado)


# ============================================================================= negativos
def _com_2004(serie: pd.Series) -> pd.Series:
    """Série oficial acrescida de 12 meses de 2004 (valores copiados de 2005) no início."""
    idx = pd.date_range("2004-01-01", "2004-12-01", freq="MS")
    return pd.concat([pd.Series(serie.iloc[:12].to_numpy(), index=idx, name=serie.name), serie])


def _com_2026(serie: pd.Series) -> pd.Series:
    """Série oficial acrescida de 2026-01 no fim."""
    return pd.concat([serie, pd.Series([0.3], index=pd.DatetimeIndex(["2026-01-01"]), name=serie.name)])


@pytest.mark.parametrize("alterar", [_com_2004, _com_2026], ids=["2004", "2026"])
@pytest.mark.parametrize(
    "executar",
    [
        lambda s: executar_ridge_p3(s, (1,), "expansiva"),
        lambda s: executar_ridge_p3(s, (1,), "expansiva", "semana10"),
        lambda s: executar_rf_p3(s, (12,), "deslizante96"),
        lambda s: executar_ml_janela_h(s, "expansiva", 3),
    ],
    ids=["ridge_P3", "ridge_semana10", "rf_P3", "janela_h"],
)
def test_orquestradores_rejeitam_amostra_fora_da_dec013(y: pd.Series, executar, alterar) -> None:
    """Séries com dados de 2004 ou de 2026 são rejeitadas com ValueError antes de qualquer estimação."""
    with pytest.raises(ValueError, match="amostra oficial"):
        executar(alterar(y))


def test_entradas_invalidas(y: pd.Series) -> None:
    """Janela, horizonte, modelo e número de árvores inválidos são rejeitados com ValueError."""
    with pytest.raises(ValueError):
        executar_ridge_p3(y, (1,), "deslizante60")
    with pytest.raises(ValueError):
        executar_rf_p3(y, (1,), "rolante", n_estimators_busca=N_BUSCA_TESTE, n_estimators_final=N_FINAL_TESTE)
    for hs in [(4,), (0,), (True,), (1.5,), ()]:
        with pytest.raises(ValueError):
            executar_ridge_p3(y, hs)
    with pytest.raises(ValueError):
        executar_ridge_p3(y, (2,), "expansiva", "semana10")
    with pytest.raises(ValueError):
        executar_ridge_p3(y, (1,), "expansiva", "P4")
    with pytest.raises(ValueError):
        executar_ml_janela_h(y, "expansiva", 1, modelos=("svm",))
    with pytest.raises(ValueError):
        executar_ml_janela_h(y, "expansiva", 1, modelos=())
    with pytest.raises(ValueError):
        executar_ml_janela_h(y, "expansiva", 1, modelos=("ridge", "ridge"))
    with pytest.raises(ValueError):
        executar_ml_janela_h(y, "expansiva", 5)
    with pytest.raises(ValueError):
        executar_rf_p3(y, (1,), n_estimators_busca=0)
    with pytest.raises(ValueError):
        executar_rf_p3(y, (1,), n_estimators_final=True)
    with pytest.raises(ValueError):
        executar_ml_janela_h(y, "rolante", 1)
