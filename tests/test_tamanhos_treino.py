"""Testes dos tamanhos de treino na primeira origem de cada horizonte (Seção 6.6 do plano)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from imecd.atributos import construir_atributos
from imecd.dados import carregar_ipca
from imecd.protocolo import (
    criar_validador_interno,
    gerar_origens_alvos,
    recortar_serie_origem,
    treino_ml,
)

# h: (1ª origem, ML expansiva, AR expansiva, ML deslizante, 1º sub-treino expansiva)
TABELA_6_6 = {
    1: ("2013-12", 96, 108, 84, 60),
    2: ("2013-11", 94, 107, 83, 57),
    3: ("2013-10", 92, 106, 82, 54),
    6: ("2013-07", 86, 103, 79, 45),
    12: ("2013-01", 74, 97, 73, 27),
}


@pytest.fixture(scope="module")
def y() -> pd.Series:
    """Série do IPCA 2005–2025 lida com conferência de SHA-256."""
    return carregar_ipca()


def _primeiro_subtreino(n: int, h: int) -> int:
    """Tamanho do primeiro sub-treino efetivamente gerado pelo validador P3."""
    validador = criar_validador_interno(n, h=h, modo="P3")
    idx_treino, _ = next(iter(validador.split(np.arange(n))))
    return len(idx_treino)


@pytest.mark.parametrize("h", sorted(TABELA_6_6))
def test_tamanhos_primeira_origem(y: pd.Series, h: int) -> None:
    """Confere exatamente cada número da tabela da Seção 6.6 para o horizonte h."""
    origem_esp, n_ml_exp, n_ar_exp, n_ml_desl, n_sub_exp = TABELA_6_6[h]
    m_t = gerar_origens_alvos(modo="P3", h=h)["origem_m_t"].iloc[0]
    assert f"{m_t:%Y-%m}" == origem_esp

    base = construir_atributos(y, h=h)
    tr_exp = treino_ml(base, m_t, h=h, janela="expansiva")
    tr_desl = treino_ml(base, m_t, h=h, janela="deslizante96")

    assert len(tr_exp) == n_ml_exp
    assert len(recortar_serie_origem(y, m_t, janela="expansiva")) == n_ar_exp
    assert len(tr_desl) == n_ml_desl == 85 - h
    assert _primeiro_subtreino(len(tr_exp), h) == n_sub_exp


def test_subtreino_deslizante_h12(y: pd.Series) -> None:
    """Na janela deslizante, h = 12, o primeiro sub-treino tem 26 linhas (≥ 24)."""
    h = 12
    m_t = gerar_origens_alvos(modo="P3", h=h)["origem_m_t"].iloc[0]
    tr = treino_ml(construir_atributos(y, h=h), m_t, h=h, janela="deslizante96")
    n_sub = _primeiro_subtreino(len(tr), h)
    assert n_sub == 26 == 85 - h - 36 - (h - 1)
    assert n_sub >= 24


@pytest.mark.parametrize("h", sorted(TABELA_6_6))
def test_subtreino_deslizante_todos_h(y: pd.Series, h: int) -> None:
    """Sub-treino deslizante segue 85 − h − 36 − (h − 1) e respeita o mínimo de 24."""
    m_t = gerar_origens_alvos(modo="P3", h=h)["origem_m_t"].iloc[0]
    tr = treino_ml(construir_atributos(y, h=h), m_t, h=h, janela="deslizante96")
    assert _primeiro_subtreino(len(tr), h) == 85 - h - 36 - (h - 1) >= 24


def test_semana10_primeira_origem(y: pd.Series) -> None:
    """Modo semana10: 1ª origem 2012-12 com 84 exemplos de ML e 96 observações do AR."""
    m_t = gerar_origens_alvos(modo="semana10", h=1)["origem_m_t"].iloc[0]
    assert f"{m_t:%Y-%m}" == "2012-12"
    assert len(treino_ml(construir_atributos(y, h=1), m_t, h=1)) == 84
    assert len(recortar_serie_origem(y, m_t)) == 96


def test_alvos_2013_h12_inviavel(y: pd.Series) -> None:
    """Com alvos desde 2013-01, h = 12 teria 62 exemplos e sub-treino de 15 (motivo da DEC-013)."""
    h = 12
    m_t = pd.Timestamp("2012-01-01")
    tr = treino_ml(construir_atributos(y, h=h), m_t, h=h)
    assert len(tr) == 62
    assert len(tr) - 36 - (h - 1) == 15
    with pytest.raises(AssertionError):
        criar_validador_interno(len(tr), h=h, modo="P3")
