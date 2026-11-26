"""Modelos de referência (benchmarks simples) para previsão do IPCA: ingênuo, média de 12 meses e sazonal.

Definições da DEC-013 (nomes da Seção 6.4), todas calculadas só com ``y[:m(t)]``:

- ``ingenuo``: ŷ(m(t) + h) = y(m(t)), para qualquer h ≥ 1 (seção 9.1 do notebook da
  Semana 10; usado pelo modo de compatibilidade ``semana10``);
- ``media12``: ŷ(m(t) + h) = média de y(m(t) − 11) a y(m(t)), para qualquer h ≥ 1;
- ``sazonal``: ŷ(m(t) + h) = y(m(t) + h − 12), válido para 1 ≤ h ≤ 12; em h = 12 é y(m(t)).

Nenhum benchmark depende da janela: na ``deslizante96`` as previsões são idênticas às da
``expansiva`` (os 12 meses usados estão sempre dentro dos 96), mas a janela é registrada
na saída. ``executar_benchmarks_p3`` devolve o formato longo da Seção 6.5.
"""

from __future__ import annotations

import json
import math
import numbers

import numpy as np
import pandas as pd

from imecd.atributos import validar_calendario_mensal
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    _validar_janela,
    gerar_origens_alvos,
    meses,
    recortar_serie_origem,
    validar_amostra_oficial,
)

JANELA_MEDIA = 12
DEFASAGEM_SAZONAL = 12
H_MAX_SAZONAL = 12

def _validar_h(h: int, h_max: int | None = None) -> int:
    """Exige h inteiro ≥ 1 (e ≤ ``h_max``, se dado) e o devolve como ``int``; levanta ``ValueError``."""
    if not isinstance(h, numbers.Integral) or isinstance(h, bool) or h < 1:
        raise ValueError("O horizonte h deve ser um inteiro >= 1.")
    if h_max is not None and h > h_max:
        raise ValueError(f"O horizonte h deve estar entre 1 e {h_max} (recebido h = {h}).")
    return int(h)


def _validar_serie_origem(serie_origem: pd.Series, minimo: int = 1) -> None:
    """Exige ``pd.Series`` com calendário mensal contíguo e pelo menos ``minimo`` observações."""
    if not isinstance(serie_origem, pd.Series):
        raise ValueError("serie_origem deve ser uma pd.Series mensal.")
    validar_calendario_mensal(serie_origem.index)
    if len(serie_origem) < minimo:
        raise ValueError(
            f"serie_origem tem {len(serie_origem)} observações; são necessárias ao menos {minimo}."
        )


def _exigir_finitos(valores: np.ndarray, contexto: str) -> None:
    """Levanta ``ValueError`` se algum dos valores usados na previsão for ``NaN`` ou infinito."""
    if not np.isfinite(np.asarray(valores, dtype=float)).all():
        raise ValueError(f"Valor não finito (NaN ou inf) usado em {contexto}.")


def prever_ingenuo(serie_origem: pd.Series, h: int = 1) -> float:
    """Previsão ingênua: repete o último valor publicado, ŷ(m(t) + h) = y(m(t)), para qualquer h ≥ 1.

    ``serie_origem`` é a informação publicada na origem (termina em m(t)). Valida h,
    calendário mensal contíguo, série não vazia e valor finito. Compatível com o modo
    ``semana10`` (mesmo valor da seção 9.1 do notebook da Semana 10).
    """
    _validar_h(h)
    _validar_serie_origem(serie_origem, minimo=1)
    valor = serie_origem.iloc[-1]
    _exigir_finitos(np.array([valor]), "ingenuo")
    return float(valor)


def prever_media12(serie_origem: pd.Series, h: int = 1) -> float:
    """Média de 12 meses: ŷ(m(t) + h) = média aritmética de y(m(t) − 11) a y(m(t)), para qualquer h ≥ 1.

    A soma usa ``math.fsum`` (arredondamento correto, independente da ordem) dividida
    por 12. Valida h, calendário mensal contíguo, pelo menos 12 observações e finitude
    dos 12 valores usados.
    """
    _validar_h(h)
    _validar_serie_origem(serie_origem, minimo=JANELA_MEDIA)
    ultimos = serie_origem.iloc[-JANELA_MEDIA:].to_numpy(dtype=float)
    assert len(ultimos) == JANELA_MEDIA
    _exigir_finitos(ultimos, "media12")
    return math.fsum(ultimos) / JANELA_MEDIA


def prever_sazonal(serie_origem: pd.Series, h: int = 1) -> float:
    """Sazonal: ŷ(m(t) + h) = y(m(t) + h − 12), o mesmo mês-calendário do ano anterior ao alvo.

    Válido só para 1 ≤ h ≤ 12 (``ValueError`` fora disso). Exige calendário mensal
    contíguo, pelo menos 12 observações (mínimo comum com ``media12``), que a data
    m(t) + h − 12 exista em ``serie_origem`` — nunca posterior a m(t) — e valor finito.
    Em h = 12 a data é o próprio m(t), logo o resultado é exatamente y(m(t)).
    """
    h = _validar_h(h, h_max=H_MAX_SAZONAL)
    _validar_serie_origem(serie_origem, minimo=DEFASAGEM_SAZONAL)
    m_t = serie_origem.index[-1]
    data_ref = m_t + meses(h - DEFASAGEM_SAZONAL)
    assert data_ref <= m_t, "O sazonal não pode usar dado posterior a m(t)"
    if data_ref not in serie_origem.index:
        raise ValueError(f"Data {data_ref:%Y-%m} ausente em serie_origem.")
    valor = serie_origem.loc[data_ref]
    _exigir_finitos(np.array([valor]), "sazonal")
    return float(valor)


MODELOS_BENCHMARK = {
    "ingenuo": prever_ingenuo,
    "media12": prever_media12,
    "sazonal": prever_sazonal,
}

PARAMETROS_BENCHMARK = {
    "ingenuo": {},
    "media12": {"janela_media": JANELA_MEDIA},
    "sazonal": {"defasagem_sazonal": DEFASAGEM_SAZONAL},
}


def parametros_benchmark(modelo: str) -> str:
    """Devolve o JSON curto da coluna ``parametros`` do benchmark (``"{}"`` para o ingênuo)."""
    if modelo not in PARAMETROS_BENCHMARK:
        raise ValueError(f"Benchmark desconhecido: {modelo!r}; use um de {list(MODELOS_BENCHMARK)}.")
    return json.dumps(PARAMETROS_BENCHMARK[modelo], sort_keys=True, separators=(",", ":"))


def prever_benchmark_origem(serie_origem: pd.Series, modelo: str, h: int = 1) -> float:
    """Prevê y(m(t) + h) com o benchmark ``modelo`` ∈ {``ingenuo``, ``media12``, ``sazonal``}.

    ``serie_origem`` deve ser a série já recortada na origem (``recortar_serie_origem``).
    Levanta ``ValueError`` para nome de modelo desconhecido.
    """
    if modelo not in MODELOS_BENCHMARK:
        raise ValueError(f"Benchmark desconhecido: {modelo!r}; use um de {list(MODELOS_BENCHMARK)}.")
    return MODELOS_BENCHMARK[modelo](serie_origem, h)


def executar_benchmarks_p3(
    serie: pd.Series,
    horizontes: tuple[int, ...] = HORIZONTES_P3,
    janela: str = "expansiva",
    modo: str = "P3",
) -> pd.DataFrame:
    """Executa ``ingenuo``, ``media12`` e ``sazonal`` no protocolo P3 e devolve o formato longo da Seção 6.5.

    Para cada h, as origens e alvos são os de ``gerar_origens_alvos(modo, h)`` (no P3,
    alvos 2014-01 a 2025-12, N = 144; ``modo="semana10"``, só h = 1, alvos 2013-01 a
    2025-12, N = 156, usado na âncora com a Semana 10 e rotulado ``protocolo =
    "semana10"``). Em cada origem a informação é ``recortar_serie_origem``
    (``y[:m(t)]`` ou os 96 meses da ``deslizante96``). Colunas, nesta ordem:
    ``protocolo`` ("P3" ou o modo), ``janela``, ``h``, ``modelo``, ``origem_m_t`` e ``alvo``
    ("AAAA-MM"), ``observado``, ``previsto``, ``erro`` (observado − previsto),
    ``n_treino`` (observações da série recortada na origem) e ``parametros`` (JSON curto).

    A série de entrada deve ser exatamente a amostra oficial da DEC-013 (2005-01 a
    2025-12, ``validar_amostra_oficial``); séries com dados de 2004, por exemplo, são
    rejeitadas com ``ValueError``. Assert (Seção 6.3, regra 6): todos os modelos de um
    mesmo h usam as mesmas origens e alvos. Não grava arquivos.
    """
    _validar_janela(janela)
    validar_amostra_oficial(serie, modo=modo)
    registros = []
    for h in horizontes:
        tabela = gerar_origens_alvos(modo=modo, h=h)
        for m_t, alvo in zip(tabela["origem_m_t"], tabela["alvo"]):
            info = recortar_serie_origem(serie, m_t, janela=janela)
            observado = float(serie.loc[alvo])
            for modelo in MODELOS_BENCHMARK:
                previsto = prever_benchmark_origem(info, modelo, h)
                registros.append(
                    {
                        "protocolo": "P3" if modo == "P3" else modo,
                        "janela": janela,
                        "h": int(h),
                        "modelo": modelo,
                        "origem_m_t": f"{m_t:%Y-%m}",
                        "alvo": f"{alvo:%Y-%m}",
                        "observado": observado,
                        "previsto": previsto,
                        "erro": observado - previsto,
                        "n_treino": len(info),
                        "parametros": parametros_benchmark(modelo),
                    }
                )
    df = pd.DataFrame(registros, columns=COLUNAS_PREVISOES)
    for h, bloco in df.groupby("h"):
        alvos_por_modelo = [tuple(g["alvo"]) for _, g in bloco.groupby("modelo")]
        assert all(a == alvos_por_modelo[0] for a in alvos_por_modelo), f"Alvos diferentes em h = {h}"
        origens_por_modelo = [tuple(g["origem_m_t"]) for _, g in bloco.groupby("modelo")]
        assert all(o == origens_por_modelo[0] for o in origens_por_modelo)
    assert np.isfinite(df[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all()
    return df
