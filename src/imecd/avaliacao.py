"""Avaliação de desempenho fora da amostra: execução do modo de compatibilidade ``semana10`` e cálculo de MAE e RMSE.

``executar_modo_semana10`` reproduz o laço da seção 13.1 do notebook da Semana 10
usando os módulos de ``imecd``. Razões relativas ao AR-sazonal, recortes por
subperíodo e diagnósticos da Etapa 3 entram em WPs posteriores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from imecd.atributos import construir_atributos
from imecd.benchmarks import prever_ingenuo
from imecd.dados import carregar_ipca
from imecd.econometria import prever_arima
from imecd.inferencia import validar_pareamento
from imecd.ml import PERIODO_BUSCA_RF, escolher_params_rf, prever_rf, prever_ridge
from imecd.protocolo import gerar_origens_alvos, linha_teste, recortar_serie_origem, treino_ml

MODELOS_SEMANA10 = ["Ingênuo", "ARIMA", "Ridge", "Random Forest"]


def calcular_erros(observado: pd.Series, previsto: pd.Series) -> np.ndarray:
    """Erros e = observado − previsto após validação estrita do pareamento.

    Exige mesmo tamanho, valores finitos e, para ``pd.Series``, índices únicos e
    idênticos na mesma ordem (Seção 6.3, regra 6). Entrada mista (``pd.Series`` com
    array) levanta ``TypeError``; ver ``validar_pareamento``.
    """
    obs, prev = validar_pareamento(observado, previsto, "observado", "previsto")
    return obs - prev


def calcular_mae(observado: pd.Series, previsto: pd.Series) -> float:
    """Erro absoluto médio (p.p.) de e = observado − previsto, com pareamento estrito."""
    return float(np.abs(calcular_erros(observado, previsto)).mean())


def calcular_rmse(observado: pd.Series, previsto: pd.Series) -> float:
    """Raiz do erro quadrático médio (p.p.) de e = observado − previsto, com pareamento estrito."""
    return float(np.sqrt((calcular_erros(observado, previsto) ** 2).mean()))


def executar_modo_semana10(serie: pd.Series | None = None) -> pd.DataFrame:
    """Executa o protocolo exato da Etapa 2 (Semana 10) e devolve as previsões no formato de ``t05``.

    Configuração: h = 1, janela expansiva, 156 origens (m(t) de 2012-12 a 2025-11),
    ``TimeSeriesSplit(5)`` na validação interna, hiperparâmetros do RF revistos na
    primeira origem e a cada 12. O DataFrame é indexado por ``alvo`` e tem as colunas
    de ``results/semana10/t05_previsoes_fora_da_amostra.csv``.

    Se ``serie`` for ``None``, lê o IPCA da extração congelada (com SHA-256).
    """
    y = carregar_ipca() if serie is None else serie
    h, janela, modo = 1, "expansiva", "semana10"
    base = construir_atributos(y, h=h)
    tabela = gerar_origens_alvos(modo=modo, h=h)

    registros, params_rf = [], None
    for i, (m_t, alvo) in enumerate(zip(tabela["origem_m_t"], tabela["alvo"])):
        info = recortar_serie_origem(y, m_t, janela=janela)
        tr = treino_ml(base, m_t, h=h, janela=janela)
        te = linha_teste(base, m_t, h=h)
        if i % PERIODO_BUSCA_RF == 0:
            params_rf = escolher_params_rf(tr, h=h, janela=janela, modo=modo)
        p_arima, ordem_p, sazonal = prever_arima(info, h=h)
        p_ridge, alpha = prever_ridge(tr, te, h=h, janela=janela, modo=modo)
        registros.append(
            {
                "origem_m_t": m_t,
                "alvo": alvo,
                "observado": y[alvo],
                "Ingênuo": prever_ingenuo(info, h=h),
                "ARIMA": p_arima,
                "Ridge": p_ridge,
                "Random Forest": prever_rf(tr, te, params_rf, h=h, janela=janela),
                "ar_p": ordem_p,
                "ar_sazonal": sazonal,
                "ridge_alpha": alpha,
                "rf_min_samples_leaf": params_rf["min_samples_leaf"],
                "rf_max_features": str(params_rf["max_features"]),
                "n_treino_ml": len(tr),
                "n_treino_arima": len(info),
            }
        )
    prev = pd.DataFrame(registros).set_index("alvo")
    assert (prev.index == pd.DatetimeIndex(tabela["alvo"])).all()
    assert np.isfinite(prev[MODELOS_SEMANA10].to_numpy(dtype=float)).all()
    return prev
