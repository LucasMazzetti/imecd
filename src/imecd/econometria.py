"""Modelos econométricos univariados para o IPCA: AR-sazonal (``AutoReg`` com dummies e seleção por AIC).

Reproduz a seção 10.1 do notebook da Semana 10 ("ARIMA" = AR(p) com intercepto e,
se o AIC preferir, dummies sazonais), já com previsão iterada h passos (DEC-013).
O SARIMA por máxima verossimilhança exata fica para o WP-04.
"""

from __future__ import annotations

import warnings

import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

P_MAX_AR = 6


def selecionar_ar(serie_origem: pd.Series) -> tuple[int, bool]:
    """Escolhe (p, sazonal) por AIC numa amostra efetiva comum (``hold_back = 6``).

    Grade: dummies sazonais sim/não × p ∈ {1, …, 6}, na ordem da Semana 10
    (primeiro sem dummies); em empate prevalece a primeira especificação.
    """
    melhor = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sazonal in (False, True):
            for p in range(1, P_MAX_AR + 1):
                r = AutoReg(
                    serie_origem, lags=p, trend="c", seasonal=sazonal, hold_back=P_MAX_AR
                ).fit()
                if melhor is None or r.aic < melhor[0]:
                    melhor = (r.aic, p, sazonal)
    _, p, sazonal = melhor
    return p, sazonal


def prever_arima(serie_origem: pd.Series, h: int = 1) -> tuple[float, int, bool]:
    """Prevê y(m(t) + h) com o AR-sazonal da Semana 10 e devolve ``(previsão, p, sazonal)``.

    Seleciona (p, sazonal) por AIC com ``selecionar_ar`` e reestima ``AutoReg`` com toda
    a informação até m(t) (mínimos quadrados condicionais). A previsão é iterada:
    ``forecast(h)`` e guarda-se o h-ésimo valor.
    """
    if h < 1:
        raise ValueError("O horizonte h deve ser >= 1.")
    p, sazonal = selecionar_ar(serie_origem)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajuste = AutoReg(serie_origem, lags=p, trend="c", seasonal=sazonal).fit()
        previsoes = ajuste.forecast(h)
    return float(previsoes.iloc[h - 1]), p, sazonal
