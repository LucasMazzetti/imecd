"""Avaliação de desempenho fora da amostra: execução do modo de compatibilidade ``semana10`` e cálculo de MAE e RMSE.

``executar_modo_semana10`` reproduz o laço da seção 13.1 do notebook da Semana 10
usando os módulos de ``imecd``.

Etapa 3 (WP-08), sempre a partir das previsões gravadas (nunca recalcula previsões):

- ``calcular_metricas``: ``e3_t01_metricas.csv`` (Seção 6.5) por janela, h, recorte
  (DEC-013) e modelo, com razões ao AR-sazonal;
- ``calcular_dm``: ``e3_t02_dm.csv`` (Seção 6.5) com as famílias primária e
  secundária da DEC-015, Holm por família e (janela, h) e as variantes de DM;
- ``veredito_dec016``: aplicação literal do critério de decisão da DEC-016.

Diagnósticos (WP-09), descritivos e sem alterar a DEC-016:

- ``calcular_vies_regime``: ``e3_t03_vies_regime.csv`` (viés, MAE e RMSE por recorte);
- ``calcular_coef_ridge``: ``e3_t04_coef_ridge.csv`` (coeficientes padronizados nas
  origens de janeiro, com o α gravado);
- ``calcular_importancia_rf``: ``e3_t05_importancia_rf.csv`` (permutação **no treino**
  da origem, nunca no teste; Seção 14.4);
- ``calcular_extrapolacao_rf``: ``e3_t06_extrapolacao_rf.csv`` (erros com o observado
  dentro ou fora do intervalo dos rótulos de treino do ML);
- ``calcular_ar_vs_ml_amostra_ml``: ``e3_t07_ar_vs_ml_amostra84.csv`` (sensibilidade
  opcional: AR-sazonal estimado desde 2005-12 contra ridge e rf em h = 1).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imecd.atributos import ATRIBUTOS, COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos
from imecd.benchmarks import prever_ingenuo
from imecd.dados import carregar_ipca
from imecd.econometria import estimar_ar_sazonal_origem, prever_arima
from imecd.inferencia import FAMILIAS_DM, ajustar_holm, comparar_dm, validar_pareamento
from imecd.ml import (
    N_ARVORES_RF,
    PERIODO_BUSCA_RF,
    SEMENTE,
    _conferir_treino,
    conferir_origem_treino_teste,
    escolher_params_rf,
    prever_rf,
    prever_ridge,
)
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    gerar_origens_alvos,
    linha_teste,
    recortar_serie_origem,
    treino_ml,
    validar_amostra_oficial,
)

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


# ======================================================================= diagnósticos (WP-09)
# Diagnósticos descritivos: não alteram o critério de decisão da DEC-016 nem as previsões.
COLUNAS_T03 = ["janela", "h", "recorte", "modelo", "N", "vies", "MAE", "RMSE"]
COLUNAS_T04 = ["janela", "h", "origem_m_t", "alpha", "n_treino", "intercepto", "atributo", "coeficiente_padronizado"]
COLUNAS_T05 = [
    "janela", "h", "origem_m_t", "n_treino", "max_features", "min_samples_leaf", "n_estimators",
    "n_repeats", "atributo", "importancia_media", "importancia_dp",
]
COLUNAS_T06 = [
    "janela", "h", "modelo", "fora_intervalo_treino", "N", "N_acima_max", "N_abaixo_min",
    "MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar",
]
COLUNAS_INTERVALO = ["janela", "h", "origem_m_t", "alvo", "n_treino_ml", "y_min_treino", "y_max_treino"]
COLUNAS_T07 = [
    "janela", "h", "recorte", "modelo", "N", "MAE", "RMSE", "vies", "RMSE_rel_ar_ml", "MAE_rel_ar_ml",
    "delta_perda", "dm_hln", "p_principal", "p_holm",
]
JANELAS_P3 = ("expansiva", "deslizante96")
N_REPETICOES_PERMUTACAO = 10
INICIO_AR_AMOSTRA_ML = pd.Timestamp("2005-12-01")  # primeiro m(s) do treino do ML (DEC-014)
MODELO_AR_AMOSTRA_ML = "ar_sazonal_desde_2005_12"
TOLERANCIA_REPRODUCAO = 1e-9


def calcular_vies_regime(previsoes: pd.DataFrame) -> pd.DataFrame:
    """Viés médio, MAE e RMSE por (janela, h, recorte da DEC-013, modelo): esquema de ``e3_t03_vies_regime.csv``.

    ``vies`` = média de ``erro = observado − previsto`` (positivo = o modelo subestimou a
    inflação no recorte). Calculado por ``calcular_metricas``, com os mesmos recortes
    (``completo``, ``2014-2016``, ``2017-2019``, ``2020-2022``, ``2023-2025`` e
    ``sem_2020_2022``) e o mesmo pareamento estrito entre modelos.
    """
    return calcular_metricas(previsoes)[COLUNAS_T03].reset_index(drop=True)


def origens_janeiro(h: int, modo: str = "P3") -> pd.DatetimeIndex:
    """Origens m(t) de janeiro da sequência ``gerar_origens_alvos(modo, h)`` (12 no P3 para todo h)."""
    origens = pd.DatetimeIndex(gerar_origens_alvos(modo=modo, h=h)["origem_m_t"])
    return origens[origens.month == 1]


def registro_previsao(previsoes: pd.DataFrame, janela: str, h: int, modelo: str, m_t: pd.Timestamp) -> pd.Series:
    """Linha única de ``e3_previsoes.csv`` de (janela, h, modelo, origem m(t)); levanta ``ValueError`` se não for única."""
    sel = previsoes[
        (previsoes["janela"] == janela) & (previsoes["h"] == h) & (previsoes["modelo"] == modelo)
        & (previsoes["origem_m_t"].astype(str) == f"{pd.Timestamp(m_t):%Y-%m}")
    ]
    if len(sel) != 1:
        raise ValueError(f"{janela}/h={h}/{modelo}/{pd.Timestamp(m_t):%Y-%m}: {len(sel)} linhas (esperada 1).")
    return sel.iloc[0]


def coeficientes_ridge_origem(tr: pd.DataFrame, alpha: float, h: int, janela: str) -> tuple[object, pd.DataFrame]:
    """Ajusta ``StandardScaler + Ridge(alpha)`` no treino da origem e devolve ``(pipeline, coeficientes padronizados)``.

    O α é o escolhido pela validação interna naquela origem (gravado em ``parametros``);
    nenhuma busca é refeita. Os coeficientes estão na escala dos atributos padronizados
    (efeito de 1 desvio-padrão do atributo, no treino, sobre y_alvo em p.p.). Confere o
    treino com ``_conferir_treino`` (horizonte vinculado e 85 − h linhas na deslizante).
    Devolve as colunas ``atributo`` e ``coeficiente_padronizado`` na ordem de ``ATRIBUTOS``.
    """
    _conferir_treino(tr, h, janela)
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
    pipe.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    coef = pipe[-1].coef_
    return pipe, pd.DataFrame({"atributo": ATRIBUTOS, "coeficiente_padronizado": coef.astype(float)})


def calcular_coef_ridge(serie: pd.Series, previsoes: pd.DataFrame, janelas=JANELAS_P3, horizontes=HORIZONTES_P3) -> pd.DataFrame:
    """Trajetória dos coeficientes padronizados da Ridge nas origens de janeiro: esquema de ``e3_t04_coef_ridge.csv``.

    Em cada (janela, h) e origem de janeiro (``origens_janeiro``), reajusta o pipeline
    com o α gravado em ``e3_previsoes.csv`` sobre ``treino_ml`` daquela origem. Assert de
    reprodução: ``n_treino`` igual ao gravado e previsão da linha de teste igual à
    gravada (|dif| ≤ 1e-9); a linha de teste só entra nesse assert, nunca no ajuste.
    """
    validar_amostra_oficial(serie, modo="P3")
    linhas = []
    for janela in janelas:
        for h in horizontes:
            base = construir_atributos(serie, h=h)
            for m_t in origens_janeiro(h):
                reg = registro_previsao(previsoes, janela, h, "ridge", m_t)
                alpha = float(json.loads(reg["parametros"])["alpha"])
                tr = treino_ml(base, m_t, h=h, janela=janela)
                pipe, coef = coeficientes_ridge_origem(tr, alpha, h, janela)
                assert len(tr) == int(reg["n_treino"]), "n_treino diferente do gravado"
                te = linha_teste(base, m_t, h=h)
                conferir_origem_treino_teste(tr, te, h)
                previsto = float(pipe.predict(te[ATRIBUTOS].values)[0])
                assert abs(previsto - float(reg["previsto"])) <= TOLERANCIA_REPRODUCAO, (
                    f"Ridge não reproduz a previsão gravada em {janela}/h={h}/{m_t:%Y-%m}"
                )
                cab = {"janela": janela, "h": int(h), "origem_m_t": f"{m_t:%Y-%m}", "alpha": alpha,
                       "n_treino": len(tr), "intercepto": float(pipe[-1].intercept_)}
                for k, v in reversed(list(cab.items())):
                    coef.insert(0, k, v)
                linhas.append(coef)
    df = pd.concat(linhas, ignore_index=True)[COLUNAS_T04]
    assert np.isfinite(df[["alpha", "intercepto", "coeficiente_padronizado"]].to_numpy(dtype=float)).all()
    return df


def importancia_permutacao_rf(
    tr: pd.DataFrame,
    params: dict,
    h: int,
    janela: str,
    n_estimators: int = N_ARVORES_RF,
    n_repeats: int = N_REPETICOES_PERMUTACAO,
    n_jobs: int = -1,
) -> tuple[RandomForestRegressor, pd.DataFrame]:
    """Importância por permutação do RF calculada **no próprio treino** da origem (Seção 14.4); devolve ``(rf, tabela)``.

    Ajusta o RF da origem (``random_state = 42``, hiperparâmetros vigentes ``params``,
    ``n_estimators`` oficial 500) e chama ``permutation_importance`` sobre
    ``(X_treino, y_treino)``, com ``n_repeats`` permutações por atributo,
    ``random_state = 42`` e critério ``neg_mean_squared_error``: a importância é o
    aumento médio do EQM no treino (p.p.²) quando o atributo é embaralhado. A função não
    recebe a linha de teste, de modo que nenhum dado posterior a m(t) entra no cálculo.
    O RF prevê com ``n_jobs = 1`` (soma das árvores em ordem fixa); ``n_jobs`` só
    distribui os atributos entre processos, sem alterar o resultado.
    """
    _conferir_treino(tr, h, janela)
    X, y = tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values
    rf = RandomForestRegressor(n_estimators=int(n_estimators), random_state=SEMENTE, n_jobs=-1, **params)
    rf.fit(X, y)
    rf.set_params(n_jobs=1)
    r = permutation_importance(
        rf, X, y, scoring="neg_mean_squared_error", n_repeats=int(n_repeats), random_state=SEMENTE, n_jobs=n_jobs
    )
    tabela = pd.DataFrame({
        "atributo": ATRIBUTOS,
        "importancia_media": r.importances_mean.astype(float),
        "importancia_dp": r.importances_std.astype(float),
    })
    return rf, tabela


def calcular_importancia_rf(
    serie: pd.Series,
    previsoes: pd.DataFrame,
    janelas=JANELAS_P3,
    horizontes=HORIZONTES_P3,
    n_estimators: int = N_ARVORES_RF,
    n_repeats: int = N_REPETICOES_PERMUTACAO,
) -> pd.DataFrame:
    """Importância por permutação do RF nas origens de janeiro, no treino: esquema de ``e3_t05_importancia_rf.csv``.

    Usa os hiperparâmetros vigentes gravados em ``e3_previsoes.csv`` naquela origem
    (nenhuma busca é refeita) e ``importancia_permutacao_rf`` sobre ``treino_ml``. Com o
    número oficial de árvores (500), assert de reprodução: a previsão do RF reajustado
    para a linha de teste é igual à gravada (|dif| ≤ 1e-9); a linha de teste só entra
    nesse assert, nunca na importância. ``n_estimators`` menor só em testes.
    """
    validar_amostra_oficial(serie, modo="P3")
    linhas = []
    for janela in janelas:
        for h in horizontes:
            base = construir_atributos(serie, h=h)
            for m_t in origens_janeiro(h):
                reg = registro_previsao(previsoes, janela, h, "rf", m_t)
                params = json.loads(reg["parametros"])
                tr = treino_ml(base, m_t, h=h, janela=janela)
                assert len(tr) == int(reg["n_treino"]), "n_treino diferente do gravado"
                rf, tabela = importancia_permutacao_rf(tr, params, h, janela, n_estimators, n_repeats)
                if int(n_estimators) == N_ARVORES_RF:
                    te = linha_teste(base, m_t, h=h)
                    conferir_origem_treino_teste(tr, te, h)
                    previsto = float(rf.predict(te[ATRIBUTOS].values)[0])
                    assert abs(previsto - float(reg["previsto"])) <= TOLERANCIA_REPRODUCAO, (
                        f"RF não reproduz a previsão gravada em {janela}/h={h}/{m_t:%Y-%m}"
                    )
                cab = {
                    "janela": janela, "h": int(h), "origem_m_t": f"{m_t:%Y-%m}", "n_treino": len(tr),
                    "max_features": str(params["max_features"]), "min_samples_leaf": int(params["min_samples_leaf"]),
                    "n_estimators": int(n_estimators), "n_repeats": int(n_repeats),
                }
                for k, v in reversed(list(cab.items())):
                    tabela.insert(0, k, v)
                linhas.append(tabela)
    df = pd.concat(linhas, ignore_index=True)[COLUNAS_T05]
    assert np.isfinite(df[["importancia_media", "importancia_dp"]].to_numpy(dtype=float)).all()
    return df


def intervalo_rotulos_treino(serie: pd.Series, janela: str, h: int) -> pd.DataFrame:
    """Mínimo e máximo dos rótulos ``y_alvo`` do treino do ML em cada origem do P3 de (janela, h).

    Para cada m(t) de ``gerar_origens_alvos("P3", h)``, ``treino_ml`` (DEC-014) define os
    rótulos de treino (meses até m(t)); devolve ``janela``, ``h``, ``origem_m_t``,
    ``alvo``, ``n_treino_ml``, ``y_min_treino`` e ``y_max_treino``. Só usa informação
    disponível na origem.
    """
    validar_amostra_oficial(serie, modo="P3")
    base = construir_atributos(serie, h=h)
    tabela = gerar_origens_alvos(modo="P3", h=h)
    linhas = []
    for m_t, alvo in zip(tabela["origem_m_t"], tabela["alvo"]):
        tr = treino_ml(base, m_t, h=h, janela=janela)
        assert pd.Timestamp(tr[COLUNA_DATA_ALVO].max()) <= m_t
        y = tr[COLUNA_ALVO].to_numpy(dtype=float)
        linhas.append({
            "janela": janela, "h": int(h), "origem_m_t": f"{m_t:%Y-%m}", "alvo": f"{alvo:%Y-%m}",
            "n_treino_ml": len(tr), "y_min_treino": float(y.min()), "y_max_treino": float(y.max()),
        })
    return pd.DataFrame(linhas, columns=COLUNAS_INTERVALO)


def marcar_fora_intervalo(observado, y_min, y_max) -> np.ndarray:
    """``True`` quando o observado está estritamente fora de [y_min, y_max] (os extremos contam como dentro)."""
    obs, lo, hi = (np.asarray(v, dtype=float) for v in (observado, y_min, y_max))
    assert (lo <= hi).all(), "y_min maior que y_max"
    return (obs < lo) | (obs > hi)


def marcar_extrapolacao(serie: pd.Series, previsoes: pd.DataFrame, janelas=JANELAS_P3, horizontes=HORIZONTES_P3) -> pd.DataFrame:
    """Previsões de ``e3_previsoes.csv`` com o intervalo de rótulos do treino do ML e o indicador ``fora_intervalo_treino``.

    Junta, por (janela, h, origem, alvo), ``intervalo_rotulos_treino`` às previsões e
    marca ``fora_intervalo_treino`` (``marcar_fora_intervalo``), ``acima_max`` e
    ``abaixo_min``. O intervalo é o mesmo para todos os modelos de um (janela, h, alvo):
    o dos rótulos do treino do ML naquela origem. Assert: o observado gravado é o valor
    da série no alvo e cada previsão encontra exatamente um intervalo.
    """
    intervalos = pd.concat([intervalo_rotulos_treino(serie, j, h) for j in janelas for h in horizontes], ignore_index=True)
    prev = previsoes[previsoes["janela"].isin(janelas) & previsoes["h"].isin(horizontes)].copy()
    prev["origem_m_t"] = prev["origem_m_t"].astype(str)
    prev["alvo"] = prev["alvo"].astype(str)
    df = prev.merge(intervalos, on=["janela", "h", "origem_m_t", "alvo"], how="left", validate="many_to_one")
    assert len(df) == len(prev) and df["y_min_treino"].notna().all(), "Previsão sem intervalo de treino"
    obs_serie = serie.reindex(pd.DatetimeIndex(pd.to_datetime(df["alvo"]))).to_numpy(dtype=float)
    assert np.array_equal(obs_serie, df["observado"].to_numpy(dtype=float)), "Observado diferente da série"
    df["acima_max"] = df["observado"] > df["y_max_treino"]
    df["abaixo_min"] = df["observado"] < df["y_min_treino"]
    df["fora_intervalo_treino"] = marcar_fora_intervalo(df["observado"], df["y_min_treino"], df["y_max_treino"])
    return df


def calcular_extrapolacao_rf(serie: pd.Series, previsoes: pd.DataFrame, janelas=JANELAS_P3, horizontes=HORIZONTES_P3) -> pd.DataFrame:
    """Erros por (janela, h, modelo, fora_intervalo_treino): esquema de ``e3_t06_extrapolacao_rf.csv``.

    Teste descritivo da hipótese de que o RF, por não extrapolar além do intervalo dos
    rótulos de treino, erra mais quando o observado sai desse intervalo. Para os 7
    modelos (o RF e o AR-sazonal são os de interesse), reporta ``N``, ``N_acima_max``,
    ``N_abaixo_min``, ``MAE``, ``RMSE``, ``vies`` (observado − previsto) e as razões ao
    ``ar_sazonal`` no mesmo grupo (``RMSE_rel_ar``, ``MAE_rel_ar``). Grupos sem nenhum
    alvo (N = 0) não geram linha. Não estabelece causalidade.
    """
    df = marcar_extrapolacao(serie, previsoes, janelas, horizontes)
    linhas = []
    for janela in [j for j in JANELAS_P3 if j in set(df["janela"])]:
        for h in sorted(df.loc[df["janela"] == janela, "h"].unique()):
            for fora in (False, True):
                g = df[(df["janela"] == janela) & (df["h"] == h) & (df["fora_intervalo_treino"] == fora)]
                if g.empty:
                    continue
                ref = g[g["modelo"] == MODELO_REFERENCIA]["erro"].to_numpy(dtype=float)
                assert len(ref) > 0, "ar_sazonal ausente no grupo"
                mae_ar, rmse_ar, _ = _metricas_vetor(ref)
                for m in [x for x in MODELOS_P3 if x in set(g["modelo"])]:
                    gm = g[g["modelo"] == m]
                    assert len(gm) == len(ref), "Grupos com N diferente entre modelos"
                    mae, rmse, vies = _metricas_vetor(gm["erro"].to_numpy(dtype=float))
                    linhas.append({
                        "janela": janela, "h": int(h), "modelo": m, "fora_intervalo_treino": bool(fora),
                        "N": len(gm), "N_acima_max": int(gm["acima_max"].sum()),
                        "N_abaixo_min": int(gm["abaixo_min"].sum()), "MAE": mae, "RMSE": rmse, "vies": vies,
                        "RMSE_rel_ar": rmse / rmse_ar, "MAE_rel_ar": mae / mae_ar,
                    })
    out = pd.DataFrame(linhas, columns=COLUNAS_T06)
    assert np.isfinite(out[["MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]].to_numpy(dtype=float)).all()
    return out


def prever_ar_sazonal_amostra_ml(serie: pd.Series, h: int = 1, inicio: pd.Timestamp = INICIO_AR_AMOSTRA_ML) -> pd.DataFrame:
    """AR-sazonal (mesma especificação e seleção por AIC) estimado só com y de ``inicio`` (2005-12) a m(t), janela expansiva.

    Sensibilidade opcional (plano, Seção 4, item 20): 2005-12 é o primeiro m(s) do treino
    do ML (DEC-014), de modo que o AR passa a usar o mesmo começo de amostra do ML. Em
    cada origem do P3 de h, ``estimar_ar_sazonal_origem`` sobre
    ``recortar_serie_origem(serie, m_t).loc[inicio:]``. Devolve previsões no formato
    longo da Seção 6.5 com ``modelo = "ar_sazonal_desde_2005_12"``. Não altera a análise
    principal.
    """
    validar_amostra_oficial(serie, modo="P3")
    tabela = gerar_origens_alvos(modo="P3", h=h)
    registros = []
    for m_t, alvo in zip(tabela["origem_m_t"], tabela["alvo"]):
        info = recortar_serie_origem(serie, m_t, janela="expansiva").loc[pd.Timestamp(inicio):]
        assert info.index.min() == pd.Timestamp(inicio) and info.index.max() == m_t
        r = estimar_ar_sazonal_origem(info, (h,))
        obs = float(serie.loc[alvo])
        registros.append({
            "protocolo": "P3", "janela": "expansiva", "h": int(h), "modelo": MODELO_AR_AMOSTRA_ML,
            "origem_m_t": f"{m_t:%Y-%m}", "alvo": f"{alvo:%Y-%m}", "observado": obs, "previsto": r.previsoes[h],
            "erro": obs - r.previsoes[h], "n_treino": len(info),
            "parametros": json.dumps({"p": r.p, "sazonal": r.sazonal}, sort_keys=True, separators=(",", ":")),
        })
    return pd.DataFrame(registros, columns=COLUNAS_PREVISOES)


def calcular_ar_vs_ml_amostra_ml(serie: pd.Series, previsoes: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Compara ridge, rf e o ar_sazonal oficial com o AR-sazonal desde 2005-12 (``expansiva``, h = 1): ``e3_t07``.

    Por recorte da DEC-013: ``N``, ``MAE``, ``RMSE``, ``vies`` e razões ao
    ``ar_sazonal_desde_2005_12`` (``RMSE_rel_ar_ml``, ``MAE_rel_ar_ml``). No recorte
    completo, DM principal (``comparar_dm``, divisor T) de ridge, rf e ar_sazonal (A)
    contra o AR desde 2005-12 (B), com Holm só sobre ridge e rf (espelho da família
    primária da DEC-015); demais recortes e a própria referência ficam com ``NaN``.
    Sensibilidade opcional: não substitui a família primária nem o veredito da DEC-016.
    """
    ar_ml = prever_ar_sazonal_amostra_ml(serie, h=h)
    modelos = ["ar_sazonal", "ridge", "rf"]
    bloco = previsoes[(previsoes["janela"] == "expansiva") & (previsoes["h"] == h)]
    erros = {}
    for m in modelos:
        g = bloco[bloco["modelo"] == m]
        assert list(g["alvo"].astype(str)) == list(ar_ml["alvo"]), f"Alvos de {m} diferentes"
        assert np.array_equal(g["observado"].to_numpy(dtype=float), ar_ml["observado"].to_numpy(dtype=float))
        erros[m] = g["erro"].to_numpy(dtype=float)
    erros[MODELO_AR_AMOSTRA_ML] = ar_ml["erro"].to_numpy(dtype=float)
    dm = {m: comparar_dm(erros[m], erros[MODELO_AR_AMOSTRA_ML], int(h), "T") for m in modelos}
    p_holm = ajustar_holm(pd.Series([dm["ridge"].p_principal, dm["rf"].p_principal]))
    holm = {"ridge": float(p_holm.iloc[0]), "rf": float(p_holm.iloc[1])}
    linhas = []
    for recorte in RECORTES_P3:
        mask = mascara_recorte(ar_ml["alvo"], recorte)
        assert mask.sum() == N_RECORTES_P3[recorte]
        mae_r, rmse_r, _ = _metricas_vetor(erros[MODELO_AR_AMOSTRA_ML][mask])
        for m in [MODELO_AR_AMOSTRA_ML] + modelos:
            mae, rmse, vies = _metricas_vetor(erros[m][mask])
            com_dm = recorte == "completo" and m != MODELO_AR_AMOSTRA_ML
            linhas.append({
                "janela": "expansiva", "h": int(h), "recorte": recorte, "modelo": m, "N": int(mask.sum()),
                "MAE": mae, "RMSE": rmse, "vies": vies, "RMSE_rel_ar_ml": rmse / rmse_r, "MAE_rel_ar_ml": mae / mae_r,
                "delta_perda": dm[m].delta_perda if com_dm else np.nan,
                "dm_hln": dm[m].dm_hln if com_dm else np.nan,
                "p_principal": dm[m].p_principal if com_dm else np.nan,
                "p_holm": holm.get(m, np.nan) if com_dm else np.nan,
            })
    df = pd.DataFrame(linhas, columns=COLUNAS_T07)
    assert np.isfinite(df[["MAE", "RMSE", "vies", "RMSE_rel_ar_ml", "MAE_rel_ar_ml"]].to_numpy(dtype=float)).all()
    return df
