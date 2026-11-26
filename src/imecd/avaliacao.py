"""Avaliação de desempenho fora da amostra: execução do modo de compatibilidade ``semana10`` e cálculo de MAE e RMSE.

``executar_modo_semana10`` reproduz o laço da seção 13.1 do notebook da Semana 10
usando os módulos de ``imecd``.

Etapa 3 (WP-08), sempre a partir das previsões gravadas (nunca recalcula previsões):

- ``calcular_metricas``: ``e3_t01_metricas.csv`` (Seção 6.5) por janela, h, recorte
  (DEC-013) e modelo, com razões ao AR-sazonal;
- ``calcular_dm``: ``e3_t02_dm.csv`` (Seção 6.5) com as famílias primária e
  secundária da DEC-015, Holm por família e (janela, h) e as variantes de DM;
- ``veredito_dec016``: aplicação literal do critério de decisão da DEC-016.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from imecd.atributos import construir_atributos
from imecd.benchmarks import prever_ingenuo
from imecd.dados import carregar_ipca
from imecd.econometria import prever_arima
from imecd.inferencia import FAMILIAS_DM, ajustar_holm, comparar_dm, validar_pareamento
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


# =========================================================================== Etapa 3 (WP-08)
MODELOS_P3 = ("ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf")  # Seção 6.4
MODELO_REFERENCIA = "ar_sazonal"
COLUNAS_METRICAS = ["janela", "h", "recorte", "modelo", "N", "MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]
COLUNAS_DM = [
    "janela", "h", "familia", "modelo_A", "modelo_B", "delta_perda", "dm_hln", "p_principal",
    "p_holm", "p_bartlett_hm1", "p_nw4", "p_perda_absoluta", "variancia_fallback",
]
# DEC-013: recortes por alvo (AAAA-MM), inclusive; "sem_2020_2022" exclui 2020-01 a 2022-12
RECORTES_P3 = {
    "completo": ("2014-01", "2025-12"),
    "2014-2016": ("2014-01", "2016-12"),
    "2017-2019": ("2017-01", "2019-12"),
    "2020-2022": ("2020-01", "2022-12"),
    "2023-2025": ("2023-01", "2025-12"),
    "sem_2020_2022": None,
}
N_RECORTES_P3 = {"completo": 144, "2014-2016": 36, "2017-2019": 36, "2020-2022": 36, "2023-2025": 36, "sem_2020_2022": 108}
RECORTE_ANCORA = "ancora_2013_2025"
N_ANCORA = 156
NIVEL_DEC016 = 0.05


def mascara_recorte(alvos: pd.Series, recorte: str) -> np.ndarray:
    """Máscara booleana dos alvos ("AAAA-MM") que pertencem ao recorte da DEC-013 (ou à âncora 2013–2025)."""
    alvos = pd.Series(alvos).astype(str)
    if recorte == RECORTE_ANCORA:
        return ((alvos >= "2013-01") & (alvos <= "2025-12")).to_numpy()
    if recorte not in RECORTES_P3:
        raise ValueError(f"Recorte desconhecido: {recorte!r}; use um de {list(RECORTES_P3)}.")
    if recorte == "sem_2020_2022":
        dentro = (alvos >= "2014-01") & (alvos <= "2025-12")
        return (dentro & ~((alvos >= "2020-01") & (alvos <= "2022-12"))).to_numpy()
    inicio, fim = RECORTES_P3[recorte]
    return ((alvos >= inicio) & (alvos <= fim)).to_numpy()


def erros_pareados(previsoes: pd.DataFrame, janela: str, h: int) -> pd.DataFrame:
    """Erros (observado − previsto) de todos os modelos de um (janela, h) em formato largo, indexados por alvo.

    Assert (Seção 6.3, regra 6): todos os modelos têm exatamente os mesmos alvos, na
    mesma ordem, sem repetição, e o mesmo observado em cada alvo; ``erro`` coerente com
    ``observado − previsto`` (|dif| ≤ 1e-12). Colunas na ordem da Seção 6.4.
    """
    bloco = previsoes[(previsoes["janela"] == janela) & (previsoes["h"] == h)]
    assert len(bloco) > 0, f"Sem previsões para {janela}/h={h}"
    modelos = [m for m in MODELOS_P3 if m in set(bloco["modelo"])]
    referencia = bloco[bloco["modelo"] == modelos[0]]
    alvos = list(referencia["alvo"])
    assert len(alvos) == len(set(alvos)), "Alvo repetido"
    colunas = {}
    for m in modelos:
        g = bloco[bloco["modelo"] == m]
        assert list(g["alvo"]) == alvos, f"Alvos de {m} diferentes em {janela}/h={h}"
        assert np.array_equal(g["observado"].to_numpy(), referencia["observado"].to_numpy())
        assert float(np.abs(g["erro"] - (g["observado"] - g["previsto"])).max()) <= 1e-12
        colunas[m] = g["erro"].to_numpy(dtype=float)
    largo = pd.DataFrame(colunas, index=pd.Index(alvos, name="alvo"))
    assert np.isfinite(largo.to_numpy()).all()
    return largo


def _metricas_vetor(e: np.ndarray) -> tuple[float, float, float]:
    """(MAE, RMSE, viés) de um vetor de erros; viés = média de observado − previsto (t06 da Semana 10)."""
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())), float(e.mean())


def calcular_metricas(previsoes: pd.DataFrame, recortes=None) -> pd.DataFrame:
    """Métricas por (janela, h, recorte, modelo) no esquema de ``e3_t01_metricas.csv`` (Seção 6.5).

    ``MAE`` e ``RMSE`` em p.p.; ``vies`` = média de ``erro = observado − previsto``
    (mesma convenção do "erro médio" de ``t06``: positivo = modelo subestima);
    ``RMSE_rel_ar`` = RMSE(modelo)/RMSE(ar_sazonal) e ``MAE_rel_ar`` =
    MAE(modelo)/MAE(ar_sazonal), no mesmo (janela, h, recorte) (= 1 no ``ar_sazonal``).
    ``recortes`` padrão: os 6 da DEC-013 (``RECORTES_P3``); para a âncora use
    ``[RECORTE_ANCORA]``. Os alvos dos modelos são conferidos por ``erros_pareados``.
    """
    recortes = list(RECORTES_P3) if recortes is None else list(recortes)
    linhas = []
    for janela in [j for j in ("expansiva", "deslizante96") if j in set(previsoes["janela"])]:
        for h in sorted(previsoes.loc[previsoes["janela"] == janela, "h"].unique()):
            largo = erros_pareados(previsoes, janela, int(h))
            assert MODELO_REFERENCIA in largo.columns, "ar_sazonal ausente: razões indefinidas"
            for recorte in recortes:
                sub = largo[mascara_recorte(largo.index.to_series(), recorte)]
                esperado = N_ANCORA if recorte == RECORTE_ANCORA else N_RECORTES_P3[recorte]
                assert len(sub) == esperado, f"{janela}/h={h}/{recorte}: N = {len(sub)} != {esperado}"
                mae_ar, rmse_ar, _ = _metricas_vetor(sub[MODELO_REFERENCIA].to_numpy())
                for m in largo.columns:
                    mae, rmse, vies = _metricas_vetor(sub[m].to_numpy())
                    linhas.append({
                        "janela": janela, "h": int(h), "recorte": recorte, "modelo": m, "N": len(sub),
                        "MAE": mae, "RMSE": rmse, "vies": vies,
                        "RMSE_rel_ar": rmse / rmse_ar, "MAE_rel_ar": mae / mae_ar,
                    })
    df = pd.DataFrame(linhas, columns=COLUNAS_METRICAS)
    assert np.isfinite(df[["MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]].to_numpy()).all()
    return df


def calcular_dm(previsoes: pd.DataFrame, divisor: str = "T") -> pd.DataFrame:
    """Testes DM por (janela, h) nas famílias da DEC-015, no esquema de ``e3_t02_dm.csv`` (Seção 6.5).

    Para cada par (A, B) de ``FAMILIAS_DM``: ``delta_perda`` = média de e_A² − e_B²
    (convenção de ``t07``; negativo = A com menor perda), ``dm_hln`` e ``p_principal``
    (perda quadrática, sem ponderação até h − 1, fallback de Bartlett registrado em
    ``variancia_fallback``), ``p_bartlett_hm1``, ``p_nw4`` e ``p_perda_absoluta``
    (``comparar_dm``, divisor T no P3, DEC-018). ``p_holm`` ajusta ``p_principal`` por
    Holm dentro de cada família e (janela, h), preservando ``NaN`` de pares degenerados.
    Usa toda a amostra do (janela, h) (recorte completo ou âncora).
    """
    linhas = []
    for janela in [j for j in ("expansiva", "deslizante96") if j in set(previsoes["janela"])]:
        for h in sorted(previsoes.loc[previsoes["janela"] == janela, "h"].unique()):
            largo = erros_pareados(previsoes, janela, int(h))
            for familia, pares in FAMILIAS_DM.items():
                bloco = []
                for a, b in pares:
                    r = comparar_dm(largo[a].to_numpy(), largo[b].to_numpy(), int(h), divisor)
                    bloco.append({
                        "janela": janela, "h": int(h), "familia": familia, "modelo_A": a, "modelo_B": b,
                        "delta_perda": r.delta_perda, "dm_hln": r.dm_hln, "p_principal": r.p_principal,
                        "p_holm": np.nan, "p_bartlett_hm1": r.p_bartlett_hm1, "p_nw4": r.p_nw4,
                        "p_perda_absoluta": r.p_perda_absoluta, "variancia_fallback": bool(r.variancia_fallback),
                    })
                p_holm = ajustar_holm(pd.Series([x["p_principal"] for x in bloco]))
                for x, ph in zip(bloco, p_holm):
                    x["p_holm"] = float(ph)
                linhas.extend(bloco)
    return pd.DataFrame(linhas, columns=COLUNAS_DM)


def veredito_dec016(metricas: pd.DataFrame, dm: pd.DataFrame, nivel: float = NIVEL_DEC016) -> pd.DataFrame:
    """Aplica literalmente a DEC-016 a ridge e rf contra o ar_sazonal em cada (janela, h), no recorte completo.

    "Um modelo de ML supera o AR-sazonal no horizonte h" somente se razão RMSE < 1 **e**
    p-valor DM principal ajustado por Holm (família primária) < 0,05; a mesma regra vale
    para "o AR-sazonal supera o ML" (razão RMSE > 1 e p de Holm < 0,05). Caso contrário,
    "sem evidência de diferença". Se MAE e RMSE apontarem em direções diferentes
    (razões em lados opostos de 1), relatam-se as duas métricas sem eleger vencedor.
    Devolve janela, h, modelo, RMSE_rel_ar, MAE_rel_ar, p_holm, ``mae_rmse_divergem`` e
    ``veredito``.
    """
    completo = metricas[metricas["recorte"] == "completo"].set_index(["janela", "h", "modelo"])
    primaria = dm[dm["familia"] == "primaria"]
    linhas = []
    for _, r in primaria.iterrows():
        m = completo.loc[(r["janela"], r["h"], r["modelo_A"])]
        rmse_rel, mae_rel, p = float(m["RMSE_rel_ar"]), float(m["MAE_rel_ar"]), float(r["p_holm"])
        divergem = bool(np.sign(rmse_rel - 1) * np.sign(mae_rel - 1) < 0)
        if np.isnan(p):
            veredito = "comparação não aplicável"
        elif p < nivel and divergem:
            veredito = "MAE e RMSE divergem: relatar as duas métricas sem eleger vencedor"
        elif p < nivel and rmse_rel < 1:
            veredito = f"{r['modelo_A']} supera o AR-sazonal"
        elif p < nivel and rmse_rel > 1:
            veredito = f"AR-sazonal supera {r['modelo_A']}"
        else:
            veredito = "sem evidência de diferença"
        linhas.append({
            "janela": r["janela"], "h": int(r["h"]), "modelo": r["modelo_A"], "RMSE_rel_ar": rmse_rel,
            "MAE_rel_ar": mae_rel, "p_holm": p, "mae_rmse_divergem": divergem, "veredito": veredito,
        })
    return pd.DataFrame(linhas)
