"""Testes anti-vazamento do WP-02 (Seção 6.3 do plano) para h ∈ {1, 2, 3, 6, 12} e janelas expansiva e deslizante96."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from imecd.atributos import ATRIBUTOS, COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos
from imecd.avaliacao import calcular_mae, calcular_rmse
from imecd.benchmarks import prever_ingenuo
from imecd.dados import carregar_ipca
from imecd.econometria import prever_arima
from imecd.inferencia import dm_hln, dm_hln_detalhado
from imecd.ml import escolher_params_rf, prever_rf, prever_ridge
from imecd.protocolo import (
    HORIZONTES_P3,
    JANELAS,
    criar_validador_interno,
    gerar_origens_alvos,
    linha_teste,
    meses,
    recortar_serie_origem,
    treino_ml,
)

CASOS = [(h, j) for h in HORIZONTES_P3 for j in JANELAS]


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


def _origens(h: int) -> pd.Series:
    """Origens m(t) do protocolo P3 para o horizonte h."""
    return gerar_origens_alvos(modo="P3", h=h)["origem_m_t"]


def _origens_amostra(h: int) -> list[pd.Timestamp]:
    """Primeira, central e última origem do P3 (amostra para os testes de perturbação)."""
    o = _origens(h)
    return [o.iloc[0], o.iloc[len(o) // 2], o.iloc[-1]]


def _perturbar_futuro(serie: pd.Series, m_t: pd.Timestamp) -> pd.Series:
    """Copia a série e altera drasticamente todos os valores com m > m(t)."""
    s = serie.copy()
    futuro = s.index > m_t
    assert futuro.any()
    s.loc[futuro] = s.loc[futuro] * -7.0 + 50.0
    return s


def test_origens_e_alvos_comuns() -> None:
    """Regra 6: todos os horizontes do P3 usam os mesmos 144 alvos; origem = alvo − h."""
    alvos_ref = gerar_origens_alvos(modo="P3", h=1)["alvo"]
    for h in HORIZONTES_P3:
        tab = gerar_origens_alvos(modo="P3", h=h)
        assert len(tab) == 144
        assert (tab["alvo"].values == alvos_ref.values).all()
        assert (tab["origem_m_t"] + meses(h) == tab["alvo"]).all()
        assert f"{tab['alvo'].iloc[0]:%Y-%m}" == "2014-01"
        assert f"{tab['alvo'].iloc[-1]:%Y-%m}" == "2025-12"
    s10 = gerar_origens_alvos(modo="semana10", h=1)
    assert len(s10) == 156 and f"{s10['alvo'].iloc[0]:%Y-%m}" == "2013-01"
    with pytest.raises(ValueError):
        gerar_origens_alvos(modo="semana10", h=2)
    with pytest.raises(ValueError):
        gerar_origens_alvos(modo="P3", h=4)


@pytest.mark.parametrize("h,janela", CASOS)
def test_regras_em_todas_as_origens(y: pd.Series, h: int, janela: str) -> None:
    """Regras 1, 2, 3 e 7 verificadas nas 144 origens de cada (h, janela)."""
    base = construir_atributos(y, h=h)
    for m_t in _origens(h):
        info = recortar_serie_origem(y, m_t, janela=janela)
        assert info.index.max() == m_t
        tr = treino_ml(base, m_t, h=h, janela=janela)
        assert (tr.index + meses(h)).max() <= m_t
        assert tr.index.min() >= pd.Timestamp("2005-12-01")
        te = linha_teste(base, m_t, h=h)
        assert te.index[0] == m_t and list(te.columns) == ATRIBUTOS
        assert not te.isna().any(axis=None)
        if janela == "deslizante96":
            limite = m_t - meses(95)
            assert len(info) == 96 and info.index.min() == limite
            assert tr.index.min() == m_t - meses(84)
            assert len(tr) == 85 - h
            # lag_12 da linha mais antiga = y(m(s) − 11) ≥ m(t) − 95
            assert tr.index.min() - meses(11) >= limite
        else:
            assert info.index.min() == pd.Timestamp("2005-01-01")


@pytest.mark.parametrize("h,janela", CASOS)
def test_perturbacao_futuro_nao_altera_nada(y: pd.Series, h: int, janela: str) -> None:
    """Perturbar y(m) para m > m(t) não altera série da origem, treino, linha de teste nem atributos em m(t)."""
    base = construir_atributos(y, h=h)
    for m_t in _origens_amostra(h):
        y_pert = _perturbar_futuro(y, m_t)
        base_pert = construir_atributos(y_pert, h=h)

        pd.testing.assert_series_equal(
            recortar_serie_origem(y, m_t, janela), recortar_serie_origem(y_pert, m_t, janela)
        )
        pd.testing.assert_frame_equal(
            treino_ml(base, m_t, h, janela), treino_ml(base_pert, m_t, h, janela)
        )
        pd.testing.assert_frame_equal(linha_teste(base, m_t, h), linha_teste(base_pert, m_t, h))

        # Atributos na origem calculados só com y[:m(t)] são idênticos aos da série completa
        base_trunc = construir_atributos(y.loc[:m_t], h=h)
        pd.testing.assert_frame_equal(
            linha_teste(base_trunc, m_t, h), linha_teste(base, m_t, h)
        )

        # Sanidade: a perturbação de fato mudou rótulos posteriores a m(t)
        assert not np.allclose(
            base.loc[m_t:, COLUNA_ALVO].dropna().values,
            base_pert.loc[m_t:, COLUNA_ALVO].dropna().values,
        )


@pytest.mark.parametrize("janela", JANELAS)
def test_perturbacao_futuro_benchmarks_e_ar(y: pd.Series, janela: str) -> None:
    """Ingênuo e AR-sazonal na origem não mudam quando valores futuros são perturbados."""
    m_t = _origens(1).iloc[0]
    y_pert = _perturbar_futuro(y, m_t)
    for h in (1, 12):
        info = recortar_serie_origem(y, m_t, janela)
        info_pert = recortar_serie_origem(y_pert, m_t, janela)
        assert prever_ingenuo(info, h) == prever_ingenuo(info_pert, h)
        assert prever_arima(info, h) == prever_arima(info_pert, h)


@pytest.mark.parametrize("h,janela", CASOS)
def test_gap_validacao_interna(y: pd.Series, h: int, janela: str) -> None:
    """Regra 5: com gap = h − 1, nenhum rótulo do sub-treino cai no bloco de validação ou depois do seu início."""
    base = construir_atributos(y, h=h)
    for m_t in _origens(h):
        tr = treino_ml(base, m_t, h=h, janela=janela)
        validador = criar_validador_interno(len(tr), h=h, modo="P3")
        assert validador.gap == h - 1 and validador.n_splits == 3 and validador.test_size == 12
        dobras = list(validador.split(np.arange(len(tr))))
        assert len(dobras) == 3
        for idx_tr, idx_val in dobras:
            assert len(idx_val) == 12 and len(idx_tr) >= 24
            assert idx_tr.max() < idx_val.min()  # cronológico, sem embaralhar
            ms_tr, ms_val = tr.index[idx_tr], tr.index[idx_val]
            rotulo_max_tr = ms_tr.max() + meses(h)
            # Rótulo do sub-treino não é posterior ao início do bloco de validação ...
            assert rotulo_max_tr <= ms_val.min()
            # ... e é anterior a todos os rótulos do bloco de validação
            assert rotulo_max_tr < ms_val.min() + meses(h)


def test_sem_gap_haveria_vazamento(y: pd.Series) -> None:
    """Controle negativo: com gap = 0 em h = 12, rótulos do sub-treino invadiriam o bloco de validação."""
    from sklearn.model_selection import TimeSeriesSplit

    h = 12
    base = construir_atributos(y, h=h)
    m_t = _origens(h).iloc[0]
    tr = treino_ml(base, m_t, h=h)
    idx_tr, idx_val = next(iter(TimeSeriesSplit(3, test_size=12, gap=0).split(np.arange(len(tr)))))
    assert tr.index[idx_tr].max() + meses(h) > tr.index[idx_val].min()


def test_validador_semana10_e_limite_minimo() -> None:
    """Modo semana10 usa TimeSeriesSplit(5); no P3 o assert de sub-treino ≥ 24 dispara quando violado."""
    v = criar_validador_interno(84, h=1, modo="semana10")
    assert v.n_splits == 5 and v.test_size is None and v.gap == 0
    criar_validador_interno(60, h=1, modo="P3")  # 60 − 36 = 24: no limite, aceito
    with pytest.raises(AssertionError):
        criar_validador_interno(59, h=1, modo="P3")


def test_janela_invalida(y: pd.Series) -> None:
    """Janelas fora de {expansiva, deslizante96} são rejeitadas."""
    base = construir_atributos(y, h=1)
    m_t = _origens(1).iloc[0]
    with pytest.raises(ValueError):
        recortar_serie_origem(y, m_t, janela="deslizante60")
    with pytest.raises(ValueError):
        treino_ml(base, m_t, h=1, janela="rolante")


def test_deslizante_sem_96_meses_falha(y: pd.Series) -> None:
    """Regra 7: origem sem 96 meses de histórico dispara o assert da janela deslizante."""
    with pytest.raises(AssertionError):
        recortar_serie_origem(y, pd.Timestamp("2012-11-01"), janela="deslizante96")


# ------------------------------------------- Bloqueante 1: horizonte e calendário
@pytest.mark.parametrize("h_matriz,h_pedido", [(12, 1), (1, 12), (3, 2)])
def test_matriz_de_outro_horizonte_falha(y: pd.Series, h_matriz: int, h_pedido: int) -> None:
    """Matriz construída com um h e usada com outro h falha em treino_ml e em linha_teste."""
    base = construir_atributos(y, h=h_matriz)
    m_t = _origens(max(h_matriz, h_pedido)).iloc[0]
    with pytest.raises(ValueError, match="h ="):
        treino_ml(base, m_t, h=h_pedido)
    with pytest.raises(ValueError, match="h ="):
        treino_ml(base, m_t, h=h_pedido, janela="deslizante96")
    with pytest.raises(ValueError, match="h ="):
        linha_teste(base, m_t, h=h_pedido)


def test_matriz_sem_horizonte_vinculado_falha(y: pd.Series) -> None:
    """Uma matriz sem attrs['h'] (p. ex. reconstruída à mão) é rejeitada."""
    base = construir_atributos(y, h=1)
    sem_meta = pd.DataFrame(base.to_dict(orient="series"), index=base.index)
    sem_meta.attrs.clear()
    m_t = _origens(1).iloc[0]
    with pytest.raises(ValueError, match="horizonte vinculado"):
        treino_ml(sem_meta, m_t, h=1)
    with pytest.raises(ValueError, match="horizonte vinculado"):
        linha_teste(sem_meta, m_t, h=1)


def test_data_alvo_adulterada_falha(y: pd.Series) -> None:
    """Coluna data_alvo incoerente com m(s) + h é rejeitada."""
    base = construir_atributos(y, h=3).copy()
    base.loc[base.index[10], COLUNA_DATA_ALVO] = base.index[10]
    with pytest.raises(ValueError, match="data_alvo"):
        treino_ml(base, _origens(3).iloc[0], h=3)


def test_matriz_com_lacuna_falha(y: pd.Series) -> None:
    """Remover uma linha da matriz (calendário com lacuna) faz treino_ml falhar."""
    base = construir_atributos(y, h=1)
    com_lacuna = base.drop(index=pd.Timestamp("2010-06-01"))
    with pytest.raises(ValueError, match="lacunas"):
        treino_ml(com_lacuna, _origens(1).iloc[0], h=1)


@pytest.mark.parametrize(
    "alteracao",
    ["lacuna", "duplicata", "fora_de_ordem", "dia_15"],
)
def test_serie_irregular_falha_em_construir_atributos(y: pd.Series, alteracao: str) -> None:
    """Série com lacuna mensal, data duplicada, fora de ordem ou fora do dia 1 é rejeitada."""
    if alteracao == "lacuna":
        s = y.drop(index=pd.Timestamp("2015-03-01"))
    elif alteracao == "duplicata":
        s = pd.concat([y.iloc[:50], y.iloc[49:]])
    elif alteracao == "fora_de_ordem":
        s = y.iloc[list(range(10)) + [11, 10] + list(range(12, len(y)))]
    else:
        s = y.copy()
        s.index = s.index + pd.Timedelta(days=14)
    with pytest.raises(ValueError):
        construir_atributos(s, h=1)


def test_rotulo_alinhado_pela_data_efetiva(y: pd.Series) -> None:
    """y_alvo é y(data_alvo) e data_alvo = m(s) + h em todas as linhas, para todo h."""
    for h in HORIZONTES_P3:
        base = construir_atributos(y, h=h)
        assert base.attrs["h"] == h
        assert (pd.DatetimeIndex(base[COLUNA_DATA_ALVO]) == base.index + meses(h)).all()
        validos = base[COLUNA_ALVO].notna()
        assert validos.sum() == len(y) - h
        datas = pd.DatetimeIndex(base.loc[validos, COLUNA_DATA_ALVO])
        assert np.array_equal(base.loc[validos, COLUNA_ALVO].values, y.loc[datas].values)


@pytest.mark.parametrize("h,janela", CASOS)
def test_linha_teste_sem_alvo_e_data_alvo(y: pd.Series, h: int, janela: str) -> None:
    """linha_teste devolve exatamente as 26 colunas de atributos e treino tem data_alvo <= m(t)."""
    base = construir_atributos(y, h=h)
    for m_t in _origens_amostra(h):
        te = linha_teste(base, m_t, h=h)
        assert list(te.columns) == ATRIBUTOS and len(te.columns) == 26
        assert COLUNA_ALVO not in te.columns and COLUNA_DATA_ALVO not in te.columns
        tr = treino_ml(base, m_t, h=h, janela=janela)
        assert tr[COLUNA_DATA_ALVO].max() == m_t


# ------------------------------------ Bloqueante 2: pareamento estrito em métricas e DM
def _par_valido() -> tuple[pd.Series, pd.Series]:
    """Dois vetores pareados com o mesmo índice mensal."""
    idx = pd.date_range("2014-01-01", periods=24, freq="MS")
    rng = np.random.default_rng(3)
    return pd.Series(rng.normal(size=24), index=idx), pd.Series(rng.normal(size=24), index=idx)


def _funcoes_pareadas():
    """MAE, RMSE, DM-HLN (tupla) e DM-HLN detalhado, todos com a mesma assinatura (a, b)."""
    return [calcular_mae, calcular_rmse, dm_hln, dm_hln_detalhado]


@pytest.mark.parametrize("func", _funcoes_pareadas())
def test_pareamento_indices_diferentes_falha(func) -> None:
    """Índices diferentes (deslocados ou em outra ordem) são rejeitados, sem alinhamento silencioso."""
    a, b = _par_valido()
    func(a, b)  # caso válido passa
    b_desloc = b.copy()
    b_desloc.index = b.index + meses(1)
    with pytest.raises(ValueError, match="diferem"):
        func(a, b_desloc)
    with pytest.raises(ValueError, match="diferem"):
        func(a, b.iloc[::-1])
    with pytest.raises(ValueError):
        func(a, b.iloc[:-1])


@pytest.mark.parametrize("func", _funcoes_pareadas())
def test_pareamento_indices_duplicados_falha(func) -> None:
    """Índices duplicados são rejeitados mesmo quando iguais nos dois vetores."""
    a, b = _par_valido()
    idx_dup = a.index[:-1].append(a.index[-2:-1])
    a_dup, b_dup = pd.Series(a.values, index=idx_dup), pd.Series(b.values, index=idx_dup)
    with pytest.raises(ValueError, match="duplicados"):
        func(a_dup, b_dup)


@pytest.mark.parametrize("func", _funcoes_pareadas())
@pytest.mark.parametrize("valor", [np.nan, np.inf, -np.inf])
def test_pareamento_nao_finito_falha(func, valor: float) -> None:
    """NaN e ±inf em qualquer dos vetores são rejeitados."""
    a, b = _par_valido()
    a_ruim = a.copy()
    a_ruim.iloc[5] = valor
    with pytest.raises(ValueError, match="não finitos"):
        func(a_ruim, b)
    with pytest.raises(ValueError, match="não finitos"):
        func(a, a_ruim)


# ------------------------- Contraprova B1: horizonte conferido também em ml.py
def test_contraprova_b1_ml_rejeita_treino_teste_de_outro_h(y: pd.Series) -> None:
    """Treino e teste montados com h = 12 e usados com h = 1 (padrão) falham antes das dobras."""
    h = 12
    base = construir_atributos(y, h=h)
    m_t = _origens(h).iloc[0]
    tr, te = treino_ml(base, m_t, h=h), linha_teste(base, m_t, h=h)
    assert tr.attrs["h"] == 12 and te.attrs["h"] == 12
    with pytest.raises(ValueError, match="h = 12"):
        prever_ridge(tr, te)
    with pytest.raises(ValueError, match="h = 12"):
        escolher_params_rf(tr, h=1)
    params = {"min_samples_leaf": 5, "max_features": 0.5}
    with pytest.raises(ValueError, match="h = 12"):
        prever_rf(tr, te, params, h=1)


def test_contraprova_b1_ml_rejeita_teste_de_outro_h(y: pd.Series) -> None:
    """Treino correto com teste de outro h (ou sem metadado) também é rejeitado."""
    m_t = _origens(12).iloc[0]
    base1, base12 = construir_atributos(y, h=1), construir_atributos(y, h=12)
    tr1 = treino_ml(base1, m_t, h=1)
    te12 = linha_teste(base12, m_t, h=12)
    with pytest.raises(ValueError, match="Linha de teste"):
        prever_ridge(tr1, te12, h=1)
    with pytest.raises(ValueError, match="Linha de teste"):
        prever_rf(tr1, te12, {"min_samples_leaf": 5, "max_features": 0.5}, h=1)
    te_sem = linha_teste(base1, m_t, h=1).copy()
    te_sem.attrs.clear()
    with pytest.raises(ValueError, match="horizonte vinculado"):
        prever_ridge(tr1, te_sem, h=1)
    tr_sem = tr1.copy()
    tr_sem.attrs.clear()
    with pytest.raises(ValueError, match="horizonte vinculado"):
        escolher_params_rf(tr_sem, h=1)


@pytest.mark.parametrize("h,janela", CASOS)
def test_treino_e_teste_preservam_attrs_h(y: pd.Series, h: int, janela: str) -> None:
    """treino_ml e linha_teste devolvem DataFrames com attrs['h'] = h (linha só com 26 colunas)."""
    base = construir_atributos(y, h=h)
    m_t = _origens(h).iloc[0]
    tr, te = treino_ml(base, m_t, h=h, janela=janela), linha_teste(base, m_t, h=h)
    assert tr.attrs["h"] == h and te.attrs["h"] == h
    assert list(te.columns) == ATRIBUTOS
    tr.attrs["h"] = 99  # alterar a cópia devolvida não contamina a matriz original
    assert base.attrs["h"] == h


# ------------------------- Contraprova B2: entrada mista Series + ndarray
@pytest.mark.parametrize("func", _funcoes_pareadas())
def test_contraprova_b2_entrada_mista_falha(func) -> None:
    """Series + ndarray (em qualquer ordem, inclusive Series com índice duplicado) é rejeitada."""
    a, b = _par_valido()
    with pytest.raises(TypeError, match="Entrada mista"):
        func(a, b.to_numpy())
    with pytest.raises(TypeError, match="Entrada mista"):
        func(a.to_numpy(), b)
    idx_dup = a.index[:-1].append(a.index[-2:-1])
    a_dup = pd.Series(a.values, index=idx_dup)
    with pytest.raises(TypeError, match="Entrada mista"):
        func(a_dup, b.to_numpy())
    with pytest.raises(TypeError, match="Entrada mista"):
        func(list(a.values), b)
    func(a.to_numpy(), b.to_numpy())  # dois arrays: pareamento posicional explícito



# ============================================ revisão WP-05..08: Bloqueante 2 (origem treino × teste)
@pytest.mark.parametrize("janela", JANELAS)
@pytest.mark.parametrize("h", [1, 6, 12])
def test_ml_rejeita_treino_de_origem_posterior_a_linha_de_teste(y: pd.Series, h: int, janela: str) -> None:
    """prever_ridge e prever_rf rejeitam (ValueError) treino montado numa origem 1 ou 6 meses posterior à da linha de teste."""
    from imecd.ml import conferir_origem_treino_teste

    base = construir_atributos(y, h)
    m_t = _origens(h).iloc[40]
    te = linha_teste(base, m_t, h)
    tr_ok = treino_ml(base, m_t, h, janela)
    conferir_origem_treino_teste(tr_ok, te, h)  # contraprova válida: rótulo mais recente = m(t)
    assert pd.DatetimeIndex(tr_ok[COLUNA_DATA_ALVO]).max() == m_t
    params = {"min_samples_leaf": 5, "max_features": "sqrt"}
    assert np.isfinite(prever_ridge(tr_ok, te, h, janela)[0])
    assert np.isfinite(prever_rf(tr_ok, te, params, h, janela, n_estimators=5))
    for avanco in (1, 6):
        tr_futuro = treino_ml(base, m_t + meses(avanco), h, janela)
        assert pd.DatetimeIndex(tr_futuro[COLUNA_DATA_ALVO]).max() > m_t
        with pytest.raises(ValueError, match="posterior"):
            prever_ridge(tr_futuro, te, h, janela)
        with pytest.raises(ValueError, match="posterior"):
            prever_rf(tr_futuro, te, params, h, janela, n_estimators=5)
        with pytest.raises(ValueError, match="posterior"):
            conferir_origem_treino_teste(tr_futuro, te, h)


def test_conferir_origem_treino_teste_casos_limite(y: pd.Series) -> None:
    """Linha de teste com 2 linhas é rejeitada; treino com m(s) + h > m(t) é rejeitado mesmo com data_alvo adulterada."""
    from imecd.ml import conferir_origem_treino_teste

    h = 3
    base = construir_atributos(y, h)
    m_t = _origens(h).iloc[10]
    tr = treino_ml(base, m_t, h, "expansiva")
    te2 = base.loc[[m_t, m_t + meses(1)], ATRIBUTOS]
    with pytest.raises(ValueError, match="1 linha"):
        conferir_origem_treino_teste(tr, te2, h)
    te = linha_teste(base, m_t, h)
    # treino com uma linha a mais (m(s) = m(t) − h + 1) e data_alvo falsamente "recuada" para m(t)
    tr_mais = base.loc[: m_t - meses(h - 1)].dropna().copy()
    tr_mais[COLUNA_DATA_ALVO] = tr_mais[COLUNA_DATA_ALVO].where(tr_mais.index != tr_mais.index.max(), m_t)
    with pytest.raises(ValueError, match="ultrapassa"):
        conferir_origem_treino_teste(tr_mais, te, h)
