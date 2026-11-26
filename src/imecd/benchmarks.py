"""Modelos de referência (benchmarks simples) para previsão do IPCA.

WP-02: apenas o ingênuo (seção 9.1 do notebook da Semana 10). A média de 12 meses
(``media12``) e o sazonal (``sazonal``) entram no WP-03.
"""

from __future__ import annotations

import pandas as pd


def prever_ingenuo(serie_origem: pd.Series, h: int = 1) -> float:
    """Previsão ingênua: repete o último valor publicado, ŷ(m(t) + h) = y(m(t)), para qualquer h ≥ 1."""
    if h < 1:
        raise ValueError("O horizonte h deve ser >= 1.")
    return float(serie_origem.iloc[-1])
