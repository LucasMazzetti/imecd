"""Modelos econométricos univariados para o IPCA: AR-sazonal (``AutoReg``) e SARIMA por máxima verossimilhança exata (``SARIMAX``).

``ar_sazonal`` (DEC-013, referência primária) reproduz a seção 10.1 do notebook da
Semana 10 ("ARIMA" = AR(p) com intercepto e, se o AIC preferir, dummies sazonais;
p ∈ {1, …, 6}; ``hold_back = 6``; mínimos quadrados condicionais), com seleção por AIC
em toda origem e previsão iterada: uma estimação por origem atende todos os h.

``sarima`` (DEC-013, robustez) porta do V6 (``src/modelos_econometricos.py``):

- ``GRADE_SARIMA`` com 6 especificações (d = D = 0, s = 12) e ``ORDEM_FALLBACK`` = AR(1);
- ``SARIMAX(endog, exog=None, order, seasonal_order, trend="c",
  enforce_stationarity=False, enforce_invertibility=False)`` e
  ``fit(disp=False, maxiter=100)``; o fallback usa ``maxiter=200``;
- um ajuste é válido só se o AIC for finito e a previsão de 1 a 12 passos for finita
  com ``|ŷ| ≤ 50``; exceções tornam o ajuste inválido;
- menor AIC válido na grade (o primeiro vence empates); sem nenhum válido, fallback
  AR(1); se até o fallback falhar, ``RuntimeError``;
- grade completa na primeira origem e a cada 12 origens; nas demais, reestimação só da
  ordem vigente (se ela falhar, entra o fallback, que passa a ser a ordem vigente);
- calendário fixo de revisões e alcance da janela deslizante conforme a DEC-019.

Diferenças em relação ao V6, todas do protocolo P3: amostra desde 2005-01 (não 2004),
janelas ``expansiva``/``deslizante96`` via ``recortar_serie_origem`` e avisos de não
convergência contados (no V6 eram silenciados), sem alterar nenhuma estimativa.
"""

from __future__ import annotations

import json
import numbers
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX

from imecd.atributos import validar_calendario_mensal
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    _validar_janela,
    _validar_modo_h,
    gerar_origens_alvos,
    meses,
    recortar_serie_origem,
    validar_amostra_oficial,
)

P_MAX_AR = 6

# --- Portado literalmente do V6 (src/modelos_econometricos.py) ---------------------------
GRADE_SARIMA = (
    ((1, 0, 0), (0, 0, 0, 12)),  # AR(1)
    ((2, 0, 0), (0, 0, 0, 12)),  # AR(2)
    ((1, 0, 1), (0, 0, 0, 12)),  # ARMA(1,1)
    ((1, 0, 0), (1, 0, 0, 12)),  # SARMA(1,0,0)(1,0,0)_12
    ((1, 0, 0), (0, 0, 1, 12)),  # SARMA(1,0,0)(0,0,1)_12
    ((1, 0, 1), (0, 0, 1, 12)),  # SARMA(1,0,1)(0,0,1)_12
)
ORDEM_FALLBACK = ((1, 0, 0), (0, 0, 0, 12))
MAXITER_GRADE = 100
MAXITER_FALLBACK = 200
PASSOS_VALIDACAO = 12
LIMITE_ABS_PREVISAO = 50.0
MIN_OBS_SARIMA = 24
PERIODO_SELECAO_SARIMA = 12
# -------------------------------------------------------------------------------------------


# ===================================================================== validações comuns
def _validar_h(h: int) -> int:
    """Exige h inteiro ≥ 1 e o devolve como ``int``; levanta ``ValueError``."""
    if not isinstance(h, numbers.Integral) or isinstance(h, bool) or h < 1:
        raise ValueError("O horizonte h deve ser um inteiro >= 1.")
    return int(h)


def _validar_horizontes(horizontes) -> tuple[int, ...]:
    """Valida uma coleção não vazia de horizontes inteiros ≥ 1 e a devolve ordenada e sem repetições."""
    hs = tuple(sorted({_validar_h(h) for h in horizontes}))
    if not hs:
        raise ValueError("Informe pelo menos um horizonte.")
    return hs


def validar_serie_econometria(serie_origem: pd.Series, minimo: int = 1) -> pd.Series:
    """Valida a série da origem e a devolve com índice mensal ``MS`` explícito e valores ``float``.

    Exige ``pd.Series``, calendário mensal contíguo, pelo menos ``minimo`` observações e
    todos os valores finitos (rejeita ``NaN`` e ``inf``). Levanta ``ValueError``.
    """
    if not isinstance(serie_origem, pd.Series):
        raise ValueError("A série da origem deve ser uma pd.Series mensal.")
    validar_calendario_mensal(serie_origem.index)
    if len(serie_origem) < minimo:
        raise ValueError(
            f"Série com {len(serie_origem)} observações; são necessárias ao menos {minimo}."
        )
    valores = serie_origem.to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError("Série da origem com valores não finitos (NaN ou inf).")
    indice = pd.DatetimeIndex(serie_origem.index, freq="MS")
    return pd.Series(valores, index=indice, name=serie_origem.name)


# ============================================================================ ar_sazonal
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
    ``forecast(h)`` e guarda-se o h-ésimo valor. Usada pelo modo ``semana10``.
    """
    if h < 1:
        raise ValueError("O horizonte h deve ser >= 1.")
    p, sazonal = selecionar_ar(serie_origem)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajuste = AutoReg(serie_origem, lags=p, trend="c", seasonal=sazonal).fit()
        previsoes = ajuste.forecast(h)
    return float(previsoes.iloc[h - 1]), p, sazonal


class ResultadoARSazonal(NamedTuple):
    """Estimação do AR-sazonal numa origem: previsões por h, ordem p e uso de dummies sazonais."""

    previsoes: dict[int, float]
    p: int
    sazonal: bool


def estimar_ar_sazonal_origem(
    serie_origem: pd.Series, horizontes=HORIZONTES_P3
) -> ResultadoARSazonal:
    """Seleciona (p, sazonal) por AIC uma única vez na origem e prevê todos os horizontes pedidos.

    Valida a série (calendário mensal contíguo, valores finitos) e os horizontes
    (inteiros ≥ 1); ajusta ``AutoReg`` uma vez e usa ``forecast(max(h))``, guardando o
    h-ésimo passo de cada horizonte. Em h = 1 é idêntico a ``prever_arima``.
    """
    hs = _validar_horizontes(horizontes)
    serie = validar_serie_econometria(serie_origem, minimo=P_MAX_AR + 2)
    p, sazonal = selecionar_ar(serie)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajuste = AutoReg(serie, lags=p, trend="c", seasonal=sazonal).fit()
        trajetoria = np.asarray(ajuste.forecast(max(hs)), dtype=float)
    previsoes = {h: float(trajetoria[h - 1]) for h in hs}
    if not all(np.isfinite(v) for v in previsoes.values()):
        raise ValueError("Previsão não finita do AR-sazonal.")
    return ResultadoARSazonal(previsoes, int(p), bool(sazonal))


# ================================================================================ sarima
class AjusteSARIMA(NamedTuple):
    """Ajuste de uma especificação SARIMAX: resultado (``None`` se inválido), avisos de não convergência e convergência."""

    resultado: object | None
    n_avisos_convergencia: int
    convergiu: bool


def ajustar_especificacao_sarima(
    serie: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    maxiter: int = MAXITER_GRADE,
) -> AjusteSARIMA:
    """Ajusta uma especificação SARIMAX univariada por MV exata e confere a estabilidade numérica (porte do V6).

    ``SARIMAX(exog=None, trend="c", enforce_stationarity=False,
    enforce_invertibility=False).fit(disp=False, maxiter=maxiter)``. O resultado é
    ``None`` (ajuste inválido) se houver exceção, AIC não finito ou previsão de 1 a 12
    passos não finita ou com ``|ŷ| > 50``. Os ``ConvergenceWarning`` são contados (não
    alteram a estimativa); ``convergiu`` combina ``mle_retvals["converged"]`` e a
    ausência desses avisos.
    """
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        try:
            modelo = SARIMAX(
                endog=serie,
                exog=None,
                order=order,
                seasonal_order=seasonal_order,
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            resultado = modelo.fit(disp=False, maxiter=maxiter)
            valido = bool(np.isfinite(resultado.aic))
            if valido:
                prev = np.asarray(resultado.forecast(steps=PASSOS_VALIDACAO), dtype=float)
                valido = bool(np.all(np.isfinite(prev)) and np.all(np.abs(prev) <= LIMITE_ABS_PREVISAO))
        except Exception:
            resultado, valido = None, False
    n_avisos = sum(1 for a in avisos if issubclass(a.category, ConvergenceWarning))
    if not valido:
        return AjusteSARIMA(None, n_avisos, False)
    convergiu = bool(resultado.mle_retvals.get("converged", True)) and n_avisos == 0
    return AjusteSARIMA(resultado, n_avisos, convergiu)


class ResultadoSARIMA(NamedTuple):
    """Estimação do SARIMA numa origem: previsões por h, ordem, AIC e diagnósticos de fallback e convergência."""

    previsoes: dict[int, float]
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aic: float
    fallback: bool
    convergiu: bool
    n_avisos_convergencia: int


def selecionar_e_ajustar_sarima_origem(
    serie_origem: pd.Series,
    grade: tuple = GRADE_SARIMA,
    horizontes=HORIZONTES_P3,
) -> ResultadoSARIMA:
    """Escolhe a especificação de menor AIC válido em ``grade`` e prevê os horizontes pedidos (porte do V6).

    Usa só a série da origem (≥ 24 observações, calendário mensal contíguo, valores
    finitos). Sem nenhuma especificação válida, aplica ``ORDEM_FALLBACK`` com
    ``maxiter = 200`` e marca ``fallback = True``; se até ele falhar, levanta
    ``RuntimeError``. A previsão é iterada (``forecast(steps)``), guardando o h-ésimo
    passo. ``n_avisos_convergencia`` soma os avisos de todos os ajustes feitos na origem.
    """
    hs = _validar_horizontes(horizontes)
    serie = validar_serie_econometria(serie_origem, minimo=MIN_OBS_SARIMA)
    if len(grade) == 0:
        raise ValueError("Grade SARIMA vazia.")

    melhor, melhor_ordem, melhor_aic, n_avisos = None, None, float("inf"), 0
    for order, s_order in grade:
        ajuste = ajustar_especificacao_sarima(serie, order, s_order, MAXITER_GRADE)
        n_avisos += ajuste.n_avisos_convergencia
        if ajuste.resultado is not None and float(ajuste.resultado.aic) < melhor_aic:
            melhor, melhor_ordem, melhor_aic = ajuste, (order, s_order), float(ajuste.resultado.aic)

    fallback = melhor is None
    if fallback:
        order, s_order = ORDEM_FALLBACK
        ajuste = ajustar_especificacao_sarima(serie, order, s_order, MAXITER_FALLBACK)
        n_avisos += ajuste.n_avisos_convergencia
        if ajuste.resultado is None:
            raise RuntimeError("Falha de convergência até mesmo no modelo de fallback AR(1).")
        melhor, melhor_ordem, melhor_aic = ajuste, ORDEM_FALLBACK, float(ajuste.resultado.aic)

    passos = max(PASSOS_VALIDACAO, max(hs))
    trajetoria = np.asarray(melhor.resultado.forecast(steps=passos), dtype=float)
    previsoes = {h: float(trajetoria[h - 1]) for h in hs}
    if not all(np.isfinite(v) for v in previsoes.values()):
        raise RuntimeError("Previsão não finita do SARIMA após a seleção.")
    order, s_order = melhor_ordem
    return ResultadoSARIMA(
        previsoes, tuple(order), tuple(s_order), melhor_aic, fallback, melhor.convergiu, n_avisos
    )


# ====================================================================== orquestração P3
def sequencia_origens(modo: str = "P3") -> pd.DatetimeIndex:
    """Sequência contígua de origens m(t) do modo, da menor à maior origem entre os seus horizontes.

    ``"P3"``: 2013-01 (primeira origem de h = 12) a 2025-11 (última de h = 1), 155 meses.
    ``"semana10"``: 2012-12 a 2025-11, 156 meses (h = 1). É sobre esta sequência fixa
    que o SARIMA revê a grade (``idx % 12 == 0``; no P3, revisões em janeiro), de modo
    que a especificação de cada origem não depende de quais horizontes foram pedidos
    (DEC-019).
    """
    horizontes = HORIZONTES_P3 if modo == "P3" else (1,)
    tabelas = [gerar_origens_alvos(modo=modo, h=h) for h in horizontes]
    inicio = min(t["origem_m_t"].min() for t in tabelas)
    fim = max(t["origem_m_t"].max() for t in tabelas)
    return pd.date_range(inicio, fim, freq="MS")


def _pares_origem_alvo(modo: str, horizontes: tuple[int, ...]) -> dict[pd.Timestamp, list[tuple[int, pd.Timestamp]]]:
    """Mapeia cada origem m(t) para a lista de (h, alvo) do modo, nos horizontes pedidos."""
    pares: dict[pd.Timestamp, list[tuple[int, pd.Timestamp]]] = {}
    for h in horizontes:
        _validar_modo_h(modo, h)
        tab = gerar_origens_alvos(modo=modo, h=h)
        for m_t, alvo in zip(tab["origem_m_t"], tab["alvo"]):
            pares.setdefault(pd.Timestamp(m_t), []).append((h, pd.Timestamp(alvo)))
    return pares


def _json_curto(d: dict) -> str:
    """JSON compacto e com chaves ordenadas para a coluna ``parametros``."""
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def _linha(modo, janela, h, modelo, m_t, alvo, observado, previsto, n_treino, parametros) -> dict:
    """Monta uma linha do esquema longo da Seção 6.5."""
    return {
        "protocolo": "P3" if modo == "P3" else modo,
        "janela": janela,
        "h": int(h),
        "modelo": modelo,
        "origem_m_t": f"{m_t:%Y-%m}",
        "alvo": f"{alvo:%Y-%m}",
        "observado": float(observado),
        "previsto": float(previsto),
        "erro": float(observado) - float(previsto),
        "n_treino": int(n_treino),
        "parametros": parametros,
    }


def _finalizar(registros: list[dict], diag: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monta os DataFrames de previsões (Seção 6.5) e de diagnósticos, com asserts de consistência."""
    df = pd.DataFrame(registros, columns=COLUNAS_PREVISOES)
    df = df.sort_values(["h", "alvo"], kind="mergesort").reset_index(drop=True)
    assert np.isfinite(df[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all()
    for _, g in df.groupby("h"):
        assert g["alvo"].is_unique
    diag_df = (
        pd.DataFrame(diag)
        .groupby(["janela", "h", "modelo"], as_index=False)
        .agg(
            n_origens=("fallback", "size"),
            n_fallbacks=("fallback", "sum"),
            n_nao_convergidas=("nao_convergiu", "sum"),
            n_avisos_convergencia=("n_avisos", "sum"),
        )
    )
    return df, diag_df


def executar_ar_sazonal_p3(
    serie: pd.Series,
    horizontes=HORIZONTES_P3,
    janela: str = "expansiva",
    modo: str = "P3",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o ``ar_sazonal`` em todas as origens e devolve ``(previsões, diagnósticos)``.

    Em cada origem da ``sequencia_origens(modo)`` que tenha algum alvo pedido, usa
    ``recortar_serie_origem(serie, m_t, janela)`` e uma única estimação
    (``estimar_ar_sazonal_origem``) para todos os horizontes. Previsões no formato longo
    da Seção 6.5, com ``parametros`` = ``{"p": …, "sazonal": …}`` e ``n_treino`` =
    observações da série recortada. ``modo="semana10"`` (h = 1, alvos 2013–2025)
    reproduz a coluna ``ARIMA`` de ``t05`` e é rotulado ``protocolo = "semana10"``.

    A série de entrada deve ser exatamente a amostra oficial da DEC-013 (2005-01 a
    2025-12; ``validar_amostra_oficial``): dados de 2004, por exemplo, levantam
    ``ValueError``. Os diagnósticos por (janela, h) contam só as origens com previsão
    publicada para aquele h.
    """
    _validar_janela(janela)
    validar_amostra_oficial(serie, modo=modo)
    hs = _validar_horizontes(horizontes)
    pares = _pares_origem_alvo(modo, hs)
    registros, diag = [], []
    for m_t in sequencia_origens(modo):
        if m_t not in pares:
            continue
        info = recortar_serie_origem(serie, m_t, janela=janela)
        hs_origem = tuple(h for h, _ in pares[m_t])
        r = estimar_ar_sazonal_origem(info, hs_origem)
        parametros = _json_curto({"p": r.p, "sazonal": r.sazonal})
        for h, alvo in pares[m_t]:
            registros.append(
                _linha(modo, janela, h, "ar_sazonal", m_t, alvo, serie.loc[alvo], r.previsoes[h], len(info), parametros)
            )
            diag.append({"janela": janela, "h": h, "modelo": "ar_sazonal", "fallback": False, "nao_convergiu": False, "n_avisos": 0})
    return _finalizar(registros, diag)


def executar_sarima_p3(
    serie: pd.Series,
    horizontes=HORIZONTES_P3,
    janela: str = "expansiva",
    modo: str = "P3",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o ``sarima`` em todas as origens e devolve ``(previsões, diagnósticos)``.

    Percorre a ``sequencia_origens(modo)`` completa (inclusive origens sem alvo pedido,
    para que a ordem vigente evolua sempre da mesma forma): grade completa
    (``GRADE_SARIMA``) na primeira origem e quando ``idx % 12 == 0``; nas demais,
    reestima só a ordem vigente; a ordem efetivamente usada (inclusive o fallback) passa
    a ser a vigente, como no V6. Cada origem usa ``recortar_serie_origem(serie, m_t,
    janela)``. ``parametros`` traz ``order``, ``seasonal_order``, ``fallback`` e
    ``convergiu``.

    Calendário fixo (DEC-019): no P3 a contagem "a cada 12 origens" segue a sequência
    2013-01 a 2025-11 (revisões em janeiro), de modo que uma mesma origem recebe sempre
    a mesma especificação, rodando um único h ou todos juntos. Origens anteriores ao
    primeiro alvo de um h (por exemplo, 2013-01 a 2013-11 para h = 1) servem só para
    inicializar e manter a ordem vigente. Na ``deslizante96``, cada estimação e cada
    revisão da grade usa só os 96 meses encerrados na origem em que ocorre; herdar a
    ordem nas 11 origens seguintes não usa dado futuro.

    Diagnósticos por (janela, h): ``n_origens``, ``n_fallbacks``,
    ``n_nao_convergidas`` (ajustes finais não convergidos) e ``n_avisos_convergencia``
    (avisos ``ConvergenceWarning`` de todos os ajustes feitos na origem, inclusive os da
    busca na grade) contam **apenas as origens com previsão publicada para aquele h**;
    as origens de inicialização anteriores ao primeiro alvo de h não entram nesses
    totais (embora sejam estimadas). A série de entrada deve ser exatamente a amostra
    oficial da DEC-013 (``validar_amostra_oficial``); dados de 2004, por exemplo,
    levantam ``ValueError``.
    """
    _validar_janela(janela)
    validar_amostra_oficial(serie, modo=modo)
    hs = _validar_horizontes(horizontes)
    pares = _pares_origem_alvo(modo, hs)
    ultima = max(pares)
    registros, diag = [], []
    vigente = None
    for idx, m_t in enumerate(sequencia_origens(modo)):
        if m_t > ultima:
            break
        info = recortar_serie_origem(serie, m_t, janela=janela)
        grade = GRADE_SARIMA if (vigente is None or idx % PERIODO_SELECAO_SARIMA == 0) else (vigente,)
        hs_origem = tuple(h for h, _ in pares.get(m_t, [])) or (1,)
        r = selecionar_e_ajustar_sarima_origem(info, grade=grade, horizontes=hs_origem)
        vigente = (r.order, r.seasonal_order)
        if m_t not in pares:
            continue
        parametros = _json_curto(
            {
                "order": list(r.order),
                "seasonal_order": list(r.seasonal_order),
                "fallback": r.fallback,
                "convergiu": r.convergiu,
            }
        )
        for h, alvo in pares[m_t]:
            registros.append(
                _linha(modo, janela, h, "sarima", m_t, alvo, serie.loc[alvo], r.previsoes[h], len(info), parametros)
            )
            diag.append(
                {
                    "janela": janela,
                    "h": h,
                    "modelo": "sarima",
                    "fallback": r.fallback,
                    "nao_convergiu": not r.convergiu,
                    "n_avisos": r.n_avisos_convergencia,
                }
            )
    return _finalizar(registros, diag)


def executar_econometria_janela_h(
    serie: pd.Series, modelo: str, janela: str, h: int, modo: str = "P3"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa um modelo econométrico (``ar_sazonal`` ou ``sarima``) para um único par (janela, h).

    Atalho para o WP-06. Como a sequência de origens e a revisão da grade são fixas
    (``sequencia_origens``, DEC-019), o resultado de um h isolado é idêntico ao do mesmo
    h numa execução com todos os horizontes. Os diagnósticos devolvidos contam apenas as
    origens com previsão publicada para esse h (as origens de inicialização anteriores
    ao primeiro alvo de h não entram nos totais). Valida a amostra oficial da DEC-013 na
    entrada (``validar_amostra_oficial``), antes de qualquer estimação.
    """
    validar_amostra_oficial(serie, modo=modo)
    if modelo == "ar_sazonal":
        return executar_ar_sazonal_p3(serie, (h,), janela, modo)
    if modelo == "sarima":
        return executar_sarima_p3(serie, (h,), janela, modo)
    raise ValueError(f"Modelo econométrico desconhecido: {modelo!r}; use 'ar_sazonal' ou 'sarima'.")
