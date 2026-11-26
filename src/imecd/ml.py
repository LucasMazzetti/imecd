"""Modelos de machine learning com previsão direta por horizonte h: regressão Ridge e Random Forest com validação temporal interna.

Reproduz as seções 11.1 e 12.1 do notebook da Semana 10. O validador interno vem de
``imecd.protocolo.criar_validador_interno``: ``TimeSeriesSplit(5)`` no modo
``"semana10"`` e ``TimeSeriesSplit(3, test_size=12, gap=h − 1)`` no modo ``"P3"``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imecd.atributos import ATRIBUTOS, COLUNA_ALVO
from imecd.protocolo import (
    _validar_janela,
    criar_validador_interno,
    validar_linha_teste,
    validar_matriz_atributos,
)

SEMENTE = 42
GRADE_ALPHA_RIDGE = np.logspace(-3, 3, 13)
GRADE_RF = {"min_samples_leaf": [3, 5, 10], "max_features": ["sqrt", 0.5]}
N_ARVORES_RF = 500
N_ARVORES_RF_BUSCA = 200
PERIODO_BUSCA_RF = 12


def _conferir_treino(
    tr: pd.DataFrame, h: int, janela: str, te: pd.DataFrame | None = None
) -> None:
    """Confere treino (e teste) antes de qualquer dobra: horizonte vinculado, coerência e janela.

    Exige ``tr.attrs["h"] == h`` com ``data_alvo`` coerente e calendário mensal
    (``validar_matriz_atributos``); se ``te`` for dado, ``te.attrs["h"] == h`` e só as
    26 colunas de atributos (``validar_linha_teste``). Na deslizante, exige 85 − h
    linhas de treino (DEC-014). Levanta ``ValueError``/``AssertionError`` na divergência.
    """
    _validar_janela(janela)
    validar_matriz_atributos(tr, h)
    if te is not None:
        validar_linha_teste(te, h)
    if janela == "deslizante96":
        assert len(tr) == 85 - h, "Treino deslizante sem 85 − h linhas"


def prever_ridge(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    h: int = 1,
    janela: str = "expansiva",
    modo: str = "P3",
) -> tuple[float, float]:
    """Ajusta ``StandardScaler + Ridge`` com α escolhido por validação temporal e prevê a linha de teste.

    α ∈ ``logspace(−3, 3, 13)``, critério de erro quadrático médio; a padronização é
    ajustada dentro de cada dobra e o refit final usa todo o treino da origem.
    Antes de criar as dobras, exige ``attrs["h"] == h`` em ``tr`` e ``te``
    (``_conferir_treino``). Retorna ``(previsão, α escolhido)``.
    """
    _conferir_treino(tr, h, janela, te)
    busca = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": GRADE_ALPHA_RIDGE},
        cv=criar_validador_interno(len(tr), h=h, modo=modo),
        scoring="neg_mean_squared_error",
    )
    busca.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    previsao = float(busca.predict(te[ATRIBUTOS].values)[0])
    return previsao, float(busca.best_params_["ridge__alpha"])


def escolher_params_rf(
    tr: pd.DataFrame, h: int = 1, janela: str = "expansiva", modo: str = "P3"
) -> dict:
    """Escolhe ``min_samples_leaf`` e ``max_features`` do Random Forest por validação temporal.

    Busca em grade com 200 árvores e ``random_state = 42`` usando só o treino da
    origem. No protocolo, é chamada na primeira origem e a cada 12 origens. Antes de
    criar as dobras, exige ``attrs["h"] == h`` em ``tr`` (``_conferir_treino``).
    """
    _conferir_treino(tr, h, janela)
    busca = GridSearchCV(
        RandomForestRegressor(
            n_estimators=N_ARVORES_RF_BUSCA, random_state=SEMENTE, n_jobs=-1
        ),
        GRADE_RF,
        cv=criar_validador_interno(len(tr), h=h, modo=modo),
        scoring="neg_mean_squared_error",
    )
    busca.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    return busca.best_params_


def prever_rf(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    params: dict,
    h: int = 1,
    janela: str = "expansiva",
) -> float:
    """Ajusta o Random Forest final (500 árvores, ``random_state = 42``) e prevê a linha de teste.

    Exige ``attrs["h"] == h`` em ``tr`` e ``te`` antes do ajuste (``_conferir_treino``).
    """
    _conferir_treino(tr, h, janela, te)
    rf = RandomForestRegressor(
        n_estimators=N_ARVORES_RF, random_state=SEMENTE, n_jobs=-1, **params
    )
    rf.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    return float(rf.predict(te[ATRIBUTOS].values)[0])
