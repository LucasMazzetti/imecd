"""Engenharia de atributos do IPCA mensal: defasagens lag_1 a lag_12, médias móveis de 3, 6 e 12 meses e dummies sazonais do mês-alvo m(s) + h.

Reproduz a seção 7.1 do notebook da Semana 10, generalizada para o horizonte h
(Seção 6.2 do plano). Com ``h = 1`` os valores são idênticos aos da Semana 10.

A matriz devolvida carrega o horizonte vinculado em ``df.attrs["h"]`` e a data
efetiva do rótulo na coluna ``data_alvo`` (= m(s) + h), que o protocolo confere
antes de montar treino e teste.
"""

from __future__ import annotations

import numbers

import pandas as pd

N_DEFASAGENS = 12
JANELAS_MEDIA = (3, 6, 12)
COLUNA_ALVO = "y_alvo"
COLUNA_DATA_ALVO = "data_alvo"
CHAVE_H = "h"

ATRIBUTOS: list[str] = (
    [f"lag_{k}" for k in range(1, N_DEFASAGENS + 1)]
    + [f"mm_{w}" for w in JANELAS_MEDIA]
    + [f"mes_alvo_{m:02d}" for m in range(2, 13)]
)
COLUNAS_MATRIZ: list[str] = ATRIBUTOS + [COLUNA_ALVO, COLUNA_DATA_ALVO]


def validar_calendario_mensal(indice: pd.Index) -> None:
    """Exige um índice de datas no início do mês, estritamente crescente, sem duplicatas e sem lacunas.

    Levanta ``ValueError`` se o índice não for ``DatetimeIndex``, estiver vazio, tiver
    datas repetidas, fora de ordem, fora do dia 1 ou se faltar qualquer mês entre o
    primeiro e o último.
    """
    if not isinstance(indice, pd.DatetimeIndex):
        raise ValueError("O índice da série deve ser um DatetimeIndex mensal.")
    if len(indice) == 0:
        raise ValueError("Série vazia.")
    if not indice.is_unique:
        raise ValueError("O índice mensal tem datas duplicadas.")
    if not indice.is_monotonic_increasing:
        raise ValueError("O índice mensal não é estritamente crescente.")
    esperado = pd.date_range(indice[0], indice[-1], freq="MS")
    if len(esperado) != len(indice) or not (esperado == indice).all():
        raise ValueError(
            "Calendário mensal com lacunas ou datas fora do início do mês "
            f"({len(indice)} datas; esperadas {len(esperado)})."
        )


def construir_atributos(serie: pd.Series, h: int = 1) -> pd.DataFrame:
    """Constrói a matriz de atributos indexada pelo mês-base m(s) para previsão direta h passos à frente.

    Colunas, na ordem da Semana 10:

    - ``lag_k = y(m(s) − k + 1)`` para k = 1…12 (``lag_1`` é o próprio m(s));
    - ``mm_w``: média de y nos w meses encerrados em m(s), w ∈ {3, 6, 12};
    - ``mes_alvo_02``…``mes_alvo_12``: dummies do mês de m(s) + h (janeiro é a referência);
    - ``y_alvo = y(m(s) + h)``, alinhado pela data efetiva (``NaN`` se m(s) + h não existe);
    - ``data_alvo = m(s) + h``.

    A série precisa ter calendário mensal contíguo (``validar_calendario_mensal``).
    O horizonte fica registrado em ``attrs["h"]``. Os atributos usam apenas y até m(s);
    somente ``y_alvo`` olha para frente.
    """
    if not isinstance(h, numbers.Integral) or isinstance(h, bool) or h < 1:
        raise ValueError("O horizonte h deve ser um inteiro >= 1.")
    h = int(h)
    validar_calendario_mensal(serie.index)
    X = pd.DataFrame(index=serie.index)
    for k in range(1, N_DEFASAGENS + 1):
        X[f"lag_{k}"] = serie.shift(k - 1)
    for w in JANELAS_MEDIA:
        X[f"mm_{w}"] = serie.rolling(w).mean()
    data_alvo = serie.index + pd.DateOffset(months=h)
    mes_alvo = data_alvo.month
    for m in range(2, 13):
        X[f"mes_alvo_{m:02d}"] = (mes_alvo == m).astype(int)
    X[COLUNA_ALVO] = serie.reindex(data_alvo).to_numpy()
    X[COLUNA_DATA_ALVO] = data_alvo
    X.attrs[CHAVE_H] = h
    assert list(X.columns) == COLUNAS_MATRIZ
    return X
