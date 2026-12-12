"""Extensão Focus + exógenas (DEC-026, DEC-029 e DEC-030; Pedido EXT-3).

Uso (PowerShell, na raiz do repositório):
    .\\.venv\\Scripts\\python.exe scripts\\executar_extensao_dec026.py --fumaca   (Passo A: 3 origens, não grava nada)
    .\\.venv\\Scripts\\python.exe scripts\\executar_extensao_dec026.py            (Passo B: rodada única completa)

ALERTAS OBRIGATÓRIOS (DEC-026 itens 7 e 8; DEC-030 item 4), repetidos nas tabelas geradas:

(i) Em h = 1, o Focus coletado até o dia 14 de m(t)+1 é quase um *nowcast* do mês-alvo
    m(t)+1 (já está na metade dele): eventual vantagem em h = 1 de modelos com Focus, ou do
    próprio Focus, não vale como previsão pura.
(ii) IBC-Br e EPU estão na safra única de 2026-11-02, possivelmente revisada depois de cada
    origem e sem vintages (limitação declarada, DEC-026 item 7).

Entradas (todas conferidas, nada é baixado):

- IPCA do P3: ``imecd.dados.carregar_ipca`` (SHA-256 de ``data/raw/``), 2005-01 a 2025-12;
- exógenas: ``data/processed/ext_exogenas_alinhadas.csv`` (DEC-029). Os brutos de
  ``data/raw_exogenas/`` são conferidos contra ``SHA256SUMS.txt``, a tabela é recalculada
  por ``scripts/preparar_exogenas_ext.py`` e precisa ser byte a byte igual ao CSV; os
  asserts de disponibilidade da DEC-029 (``conferir_disponibilidade``) são refeitos;
- G0: ``results/predictions/e3_previsoes.csv`` (reuso sem reexecução: nenhum modelo do G0
  é reestimado; as previsões de ``ar_sazonal``, ``ridge`` e ``rf`` são copiadas com assert de
  igualdade exata, e (p, sazonal) do ``ar_sazonal`` é lido só da coluna ``parametros``).

Conjuntos e modelos (DEC-030):

- G0: ``ar_sazonal``, ``ridge`` e ``rf`` copiados de ``e3_previsoes.csv`` (assert de
  igualdade exata). LASSO não roda em G0. Referência descritiva ``ar_sazonal_direto`` (G0,
  mesma especificação do ARX sem exógenas), fora de qualquer Holm.
- G1 = 26 atributos do P3 + ``focus_mediana_h{h}`` (27); G2 = G1 + as 7 variáveis da
  DEC-029 (34): ``selic_d1_pp``, ``selic_d12_pp``, ``cambio_dlog1``, ``cambio_dlog12``,
  ``epu_dlog1``, ``epu_mm3_dlog1``, ``ibcbr_dlog12``. Nenhuma em nível bruto.
- Em G1 e G2: ``arx``, ``ridge``, ``lasso`` e ``rf``.
  * ARX-sazonal: MQO direto de y(m(s)+h) sobre constante, ``lag_1``…``lag_p`` (IPCA em
    m(s)), as dummies do mês-alvo m(s)+h (se ``sazonal``) e as exógenas do conjunto em
    m(s). (p, sazonal) herdados do ``ar_sazonal`` (G0) na mesma (janela, origem), lidos da
    coluna ``parametros`` de ``e3_previsoes.csv`` (``parametros_ar_g0``), sem AIC próprio e
    sem reestimar o ``ar_sazonal``. Amostra = a do ML (``treino_ml``: 2005-12 <= m(s) <= m(t)-h; na
    deslizante96, também m(s) >= m(t)-84).
  * Ridge, LASSO e RF: trava, amostra e validação da DEC-014 (``treino_ml``,
    ``TimeSeriesSplit(3, test_size=12, gap=h-1)`` conferido por
    ``conferir_dobras_internas``, 1º sub-treino >= 24); padronização ajustada só no
    treino (dentro de cada dobra e no refit); Ridge com α ∈ logspace(-3, 3, 13) em toda
    origem; LASSO (DEC-023 item 2) com α ∈ logspace(-3, 3, 13), ``max_iter=10000``, em
    toda origem; RF com a grade da DEC-014, busca com 200 árvores na origem de índice 0 e
    a cada 12 da sequência de cada h, final com 500 árvores, ``random_state=42``.
- Focus puro: previsão = mediana do Focus para m(t)+h coletada até o dia 14 de m(t)+1.

As funções de ML aqui recebem a lista de colunas porque ``prever_ridge`` e
``escolher_params_rf`` de ``src/imecd/ml.py`` usam fixos os 26 atributos (``src/imecd``
não é alterado). Com os 26 atributos, elas reproduzem exatamente o ridge e o rf do P3
(``tests/test_extensao_dec026.py``).

Inferência (DEC-015, DEC-016, DEC-018 e DEC-030), DM de ``imecd.inferencia.comparar_dm``
(divisor T) e Holm de ``ajustar_holm`` (preserva NaN):

- família ``extensao``: Holm por célula (janela, h, conjunto ∈ {G1, G2}) com 4 pares:
  ridge×arx, lasso×arx, rf×arx e arx×ar_sazonal(G0);
- família ``extensao_secundaria``: Holm por (janela, h) com 9 pares: focus×ar_sazonal(G0)
  e {arx, ridge, lasso, rf}(G1 e G2)×focus;
- veredito só pela DEC-016: "A supera B" se razão RMSE A/B < 1 e p de Holm < 0,05 (e o
  inverso se razão > 1); MAE e RMSE em direções opostas → relatar as duas métricas, sem
  veredito de superioridade; fora disso, "sem evidência de diferença".

Protocolo (DEC-030 item 5): ``--fumaca`` roda 3 origens de cada (janela, h) com todos os
asserts e não grava nem mostra métricas; a rodada completa grava, em LF e sem
sobrescrever, ``results/predictions/ext_previsoes.csv``,
``results/tables/ext_t02_metricas_dec026.csv`` e ``results/tables/ext_t03_dm_holm_dec026.csv``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from imecd.atributos import ATRIBUTOS, CHAVE_H, COLUNA_ALVO, construir_atributos  # noqa: E402
from imecd.dados import carregar_ipca  # noqa: E402
from imecd.inferencia import ajustar_holm, comparar_dm  # noqa: E402
from imecd.ml import (  # noqa: E402
    GRADE_ALPHA_RIDGE,
    GRADE_RF,
    N_ARVORES_RF,
    N_ARVORES_RF_BUSCA,
    PERIODO_BUSCA_RF,
    SEMENTE,
    _conferir_treino,
    conferir_dobras_internas,
    conferir_origem_treino_teste,
    parametros_rf_json,
)
from imecd.protocolo import (  # noqa: E402
    HORIZONTES_P3,
    JANELAS,
    MIN_SUBTREINO_P3,
    N_DOBRAS_P3,
    TAMANHO_VALIDACAO_P3,
    gerar_origens_alvos,
    treino_ml,
    validar_amostra_oficial,
)


def _importar_preparacao():
    """Importa ``scripts/preparar_exogenas_ext.py`` pelo caminho (sem executar o ``main``)."""
    spec = importlib.util.spec_from_file_location(
        "preparar_exogenas_ext", RAIZ / "scripts" / "preparar_exogenas_ext.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


px = _importar_preparacao()

ARQ_E3 = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_EXOG = Path("data") / "processed" / "ext_exogenas_alinhadas.csv"
ARQ_PREV = Path("results") / "predictions" / "ext_previsoes.csv"
ARQ_T02 = Path("results") / "tables" / "ext_t02_metricas_dec026.csv"
ARQ_T03 = Path("results") / "tables" / "ext_t03_dm_holm_dec026.csv"

PROTOCOLO = "EXT_DEC026"
MACRO = ["selic_d1_pp", "selic_d12_pp", "cambio_dlog1", "cambio_dlog12", "epu_dlog1", "epu_mm3_dlog1", "ibcbr_dlog12"]
CONJUNTOS_EXT = ("G1", "G2")
MODELOS_EXT = ("arx", "ridge", "lasso", "rf")
MODELOS_G0 = ("ar_sazonal", "ridge", "rf")
MODELO_AR_DIRETO = "ar_sazonal_direto"
MODELO_FOCUS = "focus"
CONJUNTO_FOCUS = "Focus"
GRADE_ALPHA_LASSO = np.logspace(-3, 3, 13)
MAX_ITER_LASSO = 10000
NIVEL_DEC016 = 0.05
N_ALVOS = 144
INDICES_FUMACA = (0, 72, 143)  # 3 origens por (janela, h): a primeira, uma do meio e a última

ALERTA_FOCUS_H1 = ("alerta (i): em h=1 o Focus coletado até o dia 14 de m(t)+1 é quase nowcast do mês-alvo; "
                   "vantagem em h=1 não vale como previsão pura")
ALERTA_SAFRA = ("alerta (ii): IBC-Br e EPU na safra única revisada de 2026-11-02, sem vintages "
                "(limitação declarada, DEC-026 item 7)")
SEM_ALERTA = "nenhum"

COLUNAS_PREV = ["protocolo", "janela", "h", "conjunto", "modelo", "origem_m_t", "alvo", "observado",
                "previsto", "erro", "n_treino", "parametros"]
COLUNAS_T02 = ["janela", "h", "conjunto", "modelo", "papel", "N", "MAE", "RMSE", "vies", "RMSE_rel_ar",
               "MAE_rel_ar", "alertas"]
COLUNAS_T03 = ["familia", "janela", "h", "celula_holm", "modelo_A", "conjunto_A", "modelo_B", "conjunto_B", "N",
               "delta_perda", "dm_hln", "p_bruto", "p_holm", "p_bartlett_hm1", "p_nw4", "p_perda_absoluta",
               "razao_rmse", "razao_mae", "mae_rmse_divergem", "variancia_fallback", "situacao", "veredito",
               "alertas"]


# ================================================================ conjuntos e alertas
def coluna_focus(h: int) -> str:
    """Nome do atributo do Focus no horizonte h: ``focus_mediana_h{h}``."""
    return f"focus_mediana_h{int(h)}"


def exogenas_conjunto(conjunto: str, h: int) -> list[str]:
    """Exógenas do conjunto (DEC-030): G0 nenhuma; G1 só o Focus do mês-alvo; G2 o Focus e as 7 da DEC-029."""
    if conjunto == "G0":
        return []
    if conjunto == "G1":
        return [coluna_focus(h)]
    if conjunto == "G2":
        return [coluna_focus(h)] + MACRO
    raise ValueError(f"Conjunto desconhecido: {conjunto!r}")


def atributos_conjunto(conjunto: str, h: int) -> list[str]:
    """Atributos do ML no conjunto: os 26 do P3 mais as exógenas (G0 = 26, G1 = 27, G2 = 34)."""
    return ATRIBUTOS + exogenas_conjunto(conjunto, h)


def alertas(h: int, conjuntos) -> str:
    """Texto dos alertas obrigatórios que se aplicam a uma linha (``"nenhum"`` se nenhum se aplica).

    (i) em h = 1, sempre que a linha envolve informação do Focus (G1, G2 ou o Focus puro);
    (ii) sempre que a linha envolve o G2 (IBC-Br e EPU).
    """
    conjuntos = set(conjuntos)
    textos = []
    if int(h) == 1 and conjuntos & {"G1", "G2", CONJUNTO_FOCUS}:
        textos.append(ALERTA_FOCUS_H1)
    if "G2" in conjuntos:
        textos.append(ALERTA_SAFRA)
    return "; ".join(textos) if textos else SEM_ALERTA


# ================================================================ leitura das entradas
def ler_exogenas(raiz: Path = RAIZ) -> pd.DataFrame:
    """Exógenas da DEC-029 indexadas pelo mês m(s), com SHA-256 dos brutos e asserts de disponibilidade refeitos.

    Confere os brutos de ``data/raw_exogenas/`` contra ``SHA256SUMS.txt``, recalcula a
    tabela alinhada e exige que ela seja byte a byte igual a
    ``data/processed/ext_exogenas_alinhadas.csv``; refaz ``conferir_disponibilidade`` e
    ``conferir_tabela`` (252 meses, 0 NaN, nada em nível).
    """
    tab = px.montar_exogenas(px.ler_brutos_verificados(raiz))
    texto = (raiz / ARQ_EXOG).read_bytes()
    assert px.formatar(tab).to_csv(index=False, lineterminator="\n").encode("utf-8") == texto, (
        f"{ARQ_EXOG.as_posix()} difere da tabela recalculada dos brutos")
    px.conferir_disponibilidade(tab)
    px.conferir_tabela(tab)
    tab = tab.set_index(pd.DatetimeIndex(pd.to_datetime(tab["origem_m_t"]), freq="MS"))
    return tab


def ler_e3(raiz: Path = RAIZ) -> pd.DataFrame:
    """Previsões do P3 (``e3_previsoes.csv``) com origem e alvo como texto ``AAAA-MM``."""
    e3 = pd.read_csv(raiz / ARQ_E3, dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    assert set(e3["protocolo"]) == {"P3"} and set(e3["janela"]) == set(JANELAS)
    return e3


def parametros_ar_g0(e3: pd.DataFrame) -> dict[tuple[str, str], tuple[int, bool]]:
    """(p, sazonal) do ``ar_sazonal`` (G0) por (janela, origem), lidos SÓ da coluna ``parametros`` de ``e3_previsoes.csv``.

    Nada do G0 é reestimado (DEC-030: "G0 reusa e3_previsoes.csv sem reexecução").
    Asserts: (1) presença: cada (janela, h) do P3 tem uma linha de ``ar_sazonal`` em cada
    uma das 144 origens de ``gerar_origens_alvos``, sem repetição; (2) formato: JSON com
    exatamente as chaves ``p`` (inteiro de 1 a 6, não booleano) e ``sazonal`` (booleano);
    (3) unicidade: o mesmo (p, sazonal) em todos os h de uma mesma (janela, origem), pois
    uma única estimação por origem atende todos os h. Levanta ``AssertionError``.
    """
    ar = e3[e3["modelo"] == "ar_sazonal"]
    for janela in JANELAS:
        for h in HORIZONTES_P3:
            g = ar[(ar["janela"] == janela) & (ar["h"] == h)]
            esperadas = [f"{d:%Y-%m}" for d in gerar_origens_alvos(modo="P3", h=h)["origem_m_t"]]
            assert sorted(g["origem_m_t"]) == esperadas, f"ar_sazonal ausente ou repetido em e3_previsoes.csv ({janela}/h={h})"
    saida: dict[tuple[str, str], tuple[int, bool]] = {}
    for (janela, origem), g in ar.groupby(["janela", "origem_m_t"]):
        lidos = set()
        for texto in g["parametros"]:
            assert isinstance(texto, str) and texto, f"parametros vazio do ar_sazonal em {janela}/{origem}"
            d = json.loads(texto)
            assert isinstance(d, dict) and set(d) == {"p", "sazonal"}, f"parametros inválido em {janela}/{origem}: {texto}"
            assert isinstance(d["p"], int) and not isinstance(d["p"], bool) and 1 <= d["p"] <= 6, (
                f"p inválido em {janela}/{origem}: {texto}")
            assert isinstance(d["sazonal"], bool), f"sazonal inválido em {janela}/{origem}: {texto}"
            lidos.add((d["p"], d["sazonal"]))
        assert len(lidos) == 1, f"ar_sazonal com (p, sazonal) diferentes entre os h em {janela}/{origem}"
        saida[(janela, origem)] = lidos.pop()
    return saida


# ================================================================ matriz, treino e teste
def montar_base(y: pd.Series, exog: pd.DataFrame, h: int) -> pd.DataFrame:
    """Matriz do P3 (``construir_atributos``) com o Focus de h, as 7 exógenas e as datas de informação de cada m(s).

    Acrescenta ``focus_mediana_h{h}`` (= ``focus_h{h}`` da DEC-029: Focus para m(s)+h
    coletado até o dia 14 de m(s)+1), as 7 variáveis de ``MACRO`` e duas colunas que não
    são atributos: ``corte_info`` (dia 14 de m(s)+1) e ``coleta_focus``. Mantém
    ``attrs["h"]``.
    """
    base = construir_atributos(y, h=h)
    assert base.index.equals(exog.index), "Meses do IPCA e das exógenas diferentes"
    assert (pd.to_datetime(exog[f"focus_ref_h{h}"]) == exog.index + pd.DateOffset(months=h)).all()
    base[coluna_focus(h)] = exog[f"focus_h{h}"].to_numpy(dtype=float)
    for c in MACRO:
        base[c] = exog[c].to_numpy(dtype=float)
    base["corte_info"] = pd.to_datetime(exog["corte"]).to_numpy()
    base["coleta_focus"] = pd.to_datetime(exog[f"focus_coleta_h{h}"]).to_numpy()
    base.attrs[CHAVE_H] = int(h)
    return base


def treino_teste(base: pd.DataFrame, m_t: pd.Timestamp, h: int, janela: str, colunas: list[str]):
    """Treino (``treino_ml``, DEC-014) e linha de teste m(t) com ``colunas``, com os asserts anti-vazamento.

    Exige: treino com ``max(m(s)) + h <= m(t)`` e sem rótulo posterior a m(t)
    (``treino_ml`` e ``conferir_origem_treino_teste``); nenhuma informação de exógena
    posterior ao corte da origem (dia 14 de m(t)+1: ``corte_info`` e ``coleta_focus`` de
    todas as linhas usadas); nenhum NaN; na deslizante96, 85 − h linhas.
    """
    m_t = pd.Timestamp(m_t)
    tr = treino_ml(base, m_t, h=h, janela=janela)
    te = base.loc[[m_t], colunas].copy()
    te.attrs[CHAVE_H] = int(h)
    _conferir_treino(tr, h, janela)
    conferir_origem_treino_teste(tr, te, h)
    corte_origem = base.loc[m_t, "corte_info"]
    assert corte_origem == px.corte(m_t), "Corte da origem diferente do dia 14 de m(t)+1"
    assert tr["corte_info"].max() <= corte_origem and tr["coleta_focus"].max() <= corte_origem, (
        "Exógena do treino posterior ao corte da origem")
    assert base.loc[m_t, "coleta_focus"] <= corte_origem, "Focus da origem coletado depois do corte"
    assert len(te) == 1 and not te.isna().any(axis=None) and not tr[colunas + [COLUNA_ALVO]].isna().any(axis=None)
    return tr, te


def primeiro_subtreino(n_linhas: int, h: int) -> int:
    """Tamanho do 1º sub-treino de ``TimeSeriesSplit(3, test_size=12, gap=h-1)`` com ``n_linhas`` linhas."""
    return n_linhas - N_DOBRAS_P3 * TAMANHO_VALIDACAO_P3 - (h - 1)


# ================================================================ modelos
def prever_ridge_colunas(tr: pd.DataFrame, te: pd.DataFrame, colunas: list[str], h: int) -> tuple[float, float]:
    """``StandardScaler + Ridge`` com α ∈ logspace(-3, 3, 13) por validação temporal (como ``prever_ridge``), nas ``colunas``."""
    busca = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": GRADE_ALPHA_RIDGE},
                         cv=conferir_dobras_internas(tr, h=h, modo="P3"), scoring="neg_mean_squared_error")
    busca.fit(tr[colunas].values, tr[COLUNA_ALVO].values)
    return float(busca.predict(te[colunas].values)[0]), float(busca.best_params_["ridge__alpha"])


def prever_lasso_colunas(tr: pd.DataFrame, te: pd.DataFrame, colunas: list[str], h: int) -> tuple[float, float, int]:
    """``StandardScaler + Lasso(max_iter=10000)`` com α ∈ logspace(-3, 3, 13) escolhido em toda origem (DEC-023 item 2).

    Mesmo critério do Ridge (``GridSearchCV``, erro quadrático médio, padronização dentro
    de cada dobra, refit em todo o treino). Devolve ``(previsão, α, avisos de não
    convergência)``; os avisos são contados, não alteram a estimativa.
    """
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        busca = GridSearchCV(make_pipeline(StandardScaler(), Lasso(max_iter=MAX_ITER_LASSO)),
                             {"lasso__alpha": GRADE_ALPHA_LASSO},
                             cv=conferir_dobras_internas(tr, h=h, modo="P3"), scoring="neg_mean_squared_error")
        busca.fit(tr[colunas].values, tr[COLUNA_ALVO].values)
    n_avisos = sum(1 for a in avisos if issubclass(a.category, ConvergenceWarning))
    return float(busca.predict(te[colunas].values)[0]), float(busca.best_params_["lasso__alpha"]), n_avisos


def escolher_params_rf_colunas(tr: pd.DataFrame, colunas: list[str], h: int,
                               n_estimators: int = N_ARVORES_RF_BUSCA) -> dict:
    """Busca da grade do RF (DEC-014) nas ``colunas``, como ``escolher_params_rf``: 200 árvores, ``random_state=42``."""
    busca = GridSearchCV(RandomForestRegressor(n_estimators=n_estimators, random_state=SEMENTE, n_jobs=-1),
                         GRADE_RF, cv=conferir_dobras_internas(tr, h=h, modo="P3"), scoring="neg_mean_squared_error")
    busca.fit(tr[colunas].values, tr[COLUNA_ALVO].values)
    return busca.best_params_


def prever_rf_colunas(tr: pd.DataFrame, te: pd.DataFrame, colunas: list[str], params: dict,
                      n_estimators: int = N_ARVORES_RF) -> float:
    """RF final (500 árvores, ``random_state=42``) nas ``colunas``, como ``prever_rf`` (previsão com ``n_jobs=1``)."""
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=SEMENTE, n_jobs=-1, **params)
    rf.fit(tr[colunas].values, tr[COLUNA_ALVO].values)
    rf.set_params(n_jobs=1)
    return float(rf.predict(te[colunas].values)[0])


def colunas_arx(p: int, sazonal: bool, exogenas: list[str]) -> list[str]:
    """Regressores do ARX-sazonal direto (sem a constante): ``lag_1``…``lag_p``, dummies do mês-alvo (se ``sazonal``) e exógenas."""
    assert 1 <= int(p) <= 6
    dummies = [c for c in ATRIBUTOS if c.startswith("mes_alvo_")] if sazonal else []
    return [f"lag_{k}" for k in range(1, int(p) + 1)] + dummies + list(exogenas)


def prever_arx(tr: pd.DataFrame, te: pd.DataFrame, p: int, sazonal: bool, exogenas: list[str]) -> float:
    """ARX-sazonal por MQO direto: y(m(s)+h) sobre constante e ``colunas_arx``; prevê a linha m(t).

    Sem exógenas é a referência descritiva ``ar_sazonal_direto`` (G0). Exige matriz de
    posto completo e previsão finita.
    """
    cols = colunas_arx(p, sazonal, exogenas)
    X = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(dtype=float)])
    assert np.linalg.matrix_rank(X) == X.shape[1], "Matriz do ARX sem posto completo"
    beta, *_ = np.linalg.lstsq(X, tr[COLUNA_ALVO].to_numpy(dtype=float), rcond=None)
    x0 = np.concatenate([[1.0], te[cols].to_numpy(dtype=float)[0]])
    previsto = float(x0 @ beta)
    assert np.isfinite(previsto)
    return previsto


def origem_busca_rf(indice: int) -> int:
    """Índice da origem em que ocorreu a última busca do RF (0, 12, 24, …), como no P3 (DEC-014 e DEC-019)."""
    return int(indice) - int(indice) % PERIODO_BUSCA_RF


# ================================================================ execução por bloco
def _linha(janela, h, conjunto, modelo, m_t, alvo, observado, previsto, n_treino, parametros) -> dict:
    """Uma linha do formato longo de ``ext_previsoes.csv``."""
    return {"protocolo": PROTOCOLO, "janela": janela, "h": int(h), "conjunto": conjunto, "modelo": modelo,
            "origem_m_t": f"{m_t:%Y-%m}", "alvo": f"{alvo:%Y-%m}", "observado": float(observado),
            "previsto": float(previsto), "erro": float(observado) - float(previsto), "n_treino": int(n_treino),
            "parametros": parametros}


def _json(d: dict) -> str:
    """JSON compacto e com chaves ordenadas para a coluna ``parametros``."""
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def prever_origem(base: pd.DataFrame, janela: str, h: int, conjunto: str, modelo: str, m_t: pd.Timestamp,
                  params_ar: tuple[int, bool], params_rf: dict | None = None) -> tuple[float, int, str]:
    """Previsão de um modelo da extensão numa origem: ``(previsto, n_treino, parametros)``.

    ``modelo`` ∈ {arx, ridge, lasso, rf} em G1/G2, ou ``ar_sazonal_direto`` em G0.
    ``params_ar`` = (p, sazonal) herdados do ``ar_sazonal`` (G0) na mesma (janela, origem);
    ``params_rf`` é obrigatório para o RF (busca feita na origem de ``origem_busca_rf``).
    """
    if modelo == MODELO_AR_DIRETO:
        assert conjunto == "G0"
    else:
        assert conjunto in CONJUNTOS_EXT and modelo in MODELOS_EXT
    colunas = atributos_conjunto(conjunto, h)
    tr, te = treino_teste(base, m_t, h, janela, colunas)
    if modelo in ("arx", MODELO_AR_DIRETO):
        p, sazonal = params_ar
        exog = exogenas_conjunto(conjunto, h)
        return prever_arx(tr, te, p, sazonal, exog), len(tr), _json({"p": p, "sazonal": sazonal, "n_exogenas": len(exog)})
    if modelo == "ridge":
        prev, alpha = prever_ridge_colunas(tr, te, colunas, h)
        return prev, len(tr), _json({"alpha": alpha})
    if modelo == "lasso":
        prev, alpha, n_av = prever_lasso_colunas(tr, te, colunas, h)
        return prev, len(tr), _json({"alpha": alpha, "avisos_convergencia": n_av})
    assert params_rf is not None, "RF sem hiperparâmetros"
    return prever_rf_colunas(tr, te, colunas, params_rf), len(tr), parametros_rf_json(params_rf)


def executar_bloco(y: pd.Series, base: pd.DataFrame, params_ar: dict, janela: str, h: int, conjunto: str,
                   modelos, indices=None) -> pd.DataFrame:
    """Previsões dos ``modelos`` de um (janela, h, conjunto) nas origens do P3 (todas ou só ``indices``).

    O RF faz a busca na origem ``origem_busca_rf(i)`` com o treino daquela origem (como
    no P3) e guarda o resultado para as 11 origens seguintes.
    """
    tabela = gerar_origens_alvos(modo="P3", h=h)
    indices = range(len(tabela)) if indices is None else indices
    cache_rf: dict[int, dict] = {}
    linhas = []
    for i in indices:
        m_t, alvo = pd.Timestamp(tabela["origem_m_t"].iloc[i]), pd.Timestamp(tabela["alvo"].iloc[i])
        par = params_ar[(janela, f"{m_t:%Y-%m}")]
        for modelo in modelos:
            prf = None
            if modelo == "rf":
                i0 = origem_busca_rf(i)
                if i0 not in cache_rf:
                    m0 = pd.Timestamp(tabela["origem_m_t"].iloc[i0])
                    colunas = atributos_conjunto(conjunto, h)
                    tr0, _ = treino_teste(base, m0, h, janela, colunas)
                    cache_rf[i0] = escolher_params_rf_colunas(tr0, colunas, h)
                prf = cache_rf[i0]
            prev, n, par_json = prever_origem(base, janela, h, conjunto, modelo, m_t, par, prf)
            linhas.append(_linha(janela, h, conjunto, modelo, m_t, alvo, y.loc[alvo], prev, n, par_json))
    return pd.DataFrame(linhas, columns=COLUNAS_PREV)


def linhas_g0(e3: pd.DataFrame, janela: str, h: int, indices=None) -> pd.DataFrame:
    """Linhas G0 (``ar_sazonal``, ``ridge``, ``rf``) copiadas de ``e3_previsoes.csv`` sem reexecução."""
    tabela = gerar_origens_alvos(modo="P3", h=h)
    origens = [f"{d:%Y-%m}" for d in tabela["origem_m_t"]]
    if indices is not None:
        origens = [origens[i] for i in indices]
    bloco = e3[(e3["janela"] == janela) & (e3["h"] == h) & e3["modelo"].isin(MODELOS_G0) & e3["origem_m_t"].isin(origens)]
    out = bloco.assign(protocolo=PROTOCOLO, conjunto="G0")[COLUNAS_PREV].reset_index(drop=True)
    assert len(out) == len(MODELOS_G0) * len(origens)
    return out


def linhas_focus(y: pd.Series, exog: pd.DataFrame, janela: str, h: int, indices=None) -> pd.DataFrame:
    """Focus puro: a mediana para m(t)+h coletada até o dia 14 de m(t)+1 (``focus_h{h}`` da DEC-029)."""
    tabela = gerar_origens_alvos(modo="P3", h=h)
    indices = range(len(tabela)) if indices is None else indices
    linhas = []
    for i in indices:
        m_t, alvo = pd.Timestamp(tabela["origem_m_t"].iloc[i]), pd.Timestamp(tabela["alvo"].iloc[i])
        r = exog.loc[m_t]
        assert pd.Timestamp(r[f"focus_ref_h{h}"]) == alvo and pd.Timestamp(r[f"focus_coleta_h{h}"]) <= px.corte(m_t)
        linhas.append(_linha(janela, h, CONJUNTO_FOCUS, MODELO_FOCUS, m_t, alvo, y.loc[alvo], r[f"focus_h{h}"], 0,
                             _json({"coleta": f"{pd.Timestamp(r[f'focus_coleta_h{h}']):%Y-%m-%d}"})))
    return pd.DataFrame(linhas, columns=COLUNAS_PREV)


def conferir_g0(prev: pd.DataFrame, e3: pd.DataFrame) -> None:
    """Assert de igualdade exata das linhas G0 com ``e3_previsoes.csv`` (mesmas origens, alvos, valores e parâmetros)."""
    g0 = prev[(prev["conjunto"] == "G0") & prev["modelo"].isin(MODELOS_G0)]
    chave = ["janela", "h", "modelo", "origem_m_t"]
    m = g0.merge(e3, on=chave, how="left", suffixes=("", "_e3"), validate="one_to_one")
    for c in ("alvo", "observado", "previsto", "erro", "n_treino", "parametros"):
        assert (m[c] == m[f"{c}_e3"]).all(), f"G0 difere de e3_previsoes.csv na coluna {c}"


def conferir_previsoes(prev: pd.DataFrame, y: pd.Series, n_origens: int) -> None:
    """Formato, ausência de NaN, mesmos alvos e observados em todos os modelos de cada (janela, h), erro coerente."""
    assert list(prev.columns) == COLUNAS_PREV
    assert not prev.isna().any(axis=None), "NaN nas previsões"
    assert np.isfinite(prev[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all()
    assert (np.abs(prev["erro"] - (prev["observado"] - prev["previsto"])) <= 1e-12).all()
    assert (prev["observado"].to_numpy() == y.loc[pd.to_datetime(prev["alvo"])].to_numpy()).all()
    modelos = {("G0", m) for m in MODELOS_G0} | {("G0", MODELO_AR_DIRETO), (CONJUNTO_FOCUS, MODELO_FOCUS)} | {
        (c, m) for c in CONJUNTOS_EXT for m in MODELOS_EXT}
    for (janela, h), g in prev.groupby(["janela", "h"]):
        assert set(zip(g["conjunto"], g["modelo"])) == modelos, f"Modelos incompletos em {janela}/h={h}"
        ref = None
        for _, gm in g.groupby(["conjunto", "modelo"]):
            alvos = list(gm["alvo"])
            assert len(alvos) == n_origens and len(set(alvos)) == n_origens
            ref = alvos if ref is None else ref
            assert alvos == ref, f"Alvos diferentes entre modelos em {janela}/h={h}"


def executar(y: pd.Series, exog: pd.DataFrame, e3: pd.DataFrame, horizontes=HORIZONTES_P3, janelas=JANELAS,
             indices=None, relatar=print) -> pd.DataFrame:
    """Roda a extensão (todas as origens ou só ``indices``) e devolve as previsões em formato longo, conferidas."""
    validar_amostra_oficial(y, modo="P3")
    params_ar = parametros_ar_g0(e3)
    partes = []
    for janela in janelas:
        n = sum(1 for (j, _) in params_ar if j == janela)
        relatar(f"[ok] {janela}: (p, sazonal) do ar_sazonal (G0) lidos de e3_previsoes.csv, sem reexecução "
                f"({n} origens; presença, formato e unicidade entre os h conferidos)")
        for h in horizontes:
            t0 = time.time()
            base = montar_base(y, exog, h)
            n_tr = len(treino_ml(base, gerar_origens_alvos(modo="P3", h=h)["origem_m_t"].iloc[0], h=h, janela=janela))
            assert primeiro_subtreino(n_tr, h) >= MIN_SUBTREINO_P3
            partes.append(linhas_g0(e3, janela, h, indices))
            partes.append(executar_bloco(y, base, params_ar, janela, h, "G0", (MODELO_AR_DIRETO,), indices))
            for conjunto in CONJUNTOS_EXT:
                partes.append(executar_bloco(y, base, params_ar, janela, h, conjunto, MODELOS_EXT, indices))
            partes.append(linhas_focus(y, exog, janela, h, indices))
            relatar(f"[ok] {janela} h={h}: 1º sub-treino na 1ª origem = {primeiro_subtreino(n_tr, h)} "
                    f"(>= {MIN_SUBTREINO_P3}); {time.time() - t0:.0f} s")
    prev = pd.concat(partes, ignore_index=True)
    ordem_conj = {"G0": 0, "G1": 1, "G2": 2, CONJUNTO_FOCUS: 3}
    prev = prev.assign(_j=prev["janela"].map({j: k for k, j in enumerate(JANELAS)}), _c=prev["conjunto"].map(ordem_conj))
    prev = prev.sort_values(["_j", "h", "_c", "modelo", "alvo"], kind="mergesort").drop(columns=["_j", "_c"])
    prev = prev.reset_index(drop=True)
    n_origens = N_ALVOS if indices is None else len(indices)
    conferir_previsoes(prev, y, n_origens)
    conferir_g0(prev, e3)
    herdados = prev[prev["modelo"].isin(["arx", MODELO_AR_DIRETO])]
    for _, r in herdados.iterrows():
        d = json.loads(r["parametros"])
        assert (d["p"], d["sazonal"]) == params_ar[(r["janela"], r["origem_m_t"])], "(p, sazonal) não herdados"
    return prev


# ================================================================ métricas, DM, Holm e veredito
def _erros(prev: pd.DataFrame, janela: str, h: int, conjunto: str, modelo: str) -> pd.Series:
    """Erros de um modelo num (janela, h), indexados pelo alvo."""
    g = prev[(prev["janela"] == janela) & (prev["h"] == h) & (prev["conjunto"] == conjunto) & (prev["modelo"] == modelo)]
    assert len(g) > 0, f"Sem previsões de {modelo}({conjunto}) em {janela}/h={h}"
    return pd.Series(g["erro"].to_numpy(dtype=float), index=pd.Index(g["alvo"], name="alvo"))


def papel(conjunto: str, modelo: str) -> str:
    """Papel de cada modelo na extensão (descrição para ``ext_t02``)."""
    if conjunto == "G0" and modelo == "ar_sazonal":
        return "referência AR-sazonal (G0, reuso do P3)"
    if conjunto == "G0" and modelo == MODELO_AR_DIRETO:
        return "referência descritiva AR-sazonal direto G0 (fora dos testes)"
    if conjunto == "G0":
        return "G0 (reuso do P3, descritivo)"
    if conjunto == CONJUNTO_FOCUS:
        return "Focus puro (benchmark; família extensao_secundaria)"
    return "família extensao e extensao_secundaria"


def calcular_metricas_ext(prev: pd.DataFrame) -> pd.DataFrame:
    """``ext_t02``: N, MAE, RMSE, viés e razões ao ``ar_sazonal`` (G0) por (janela, h, conjunto, modelo), com alertas."""
    linhas = []
    for janela in JANELAS:
        for h in sorted(prev.loc[prev["janela"] == janela, "h"].unique()):
            ref = _erros(prev, janela, int(h), "G0", "ar_sazonal")
            mae_ar, rmse_ar = float(ref.abs().mean()), float(np.sqrt((ref ** 2).mean()))
            bloco = prev[(prev["janela"] == janela) & (prev["h"] == h)]
            for (conjunto, modelo), _ in bloco.groupby(["conjunto", "modelo"], sort=False):
                e = _erros(prev, janela, int(h), conjunto, modelo)
                assert e.index.equals(ref.index)
                mae, rmse = float(e.abs().mean()), float(np.sqrt((e ** 2).mean()))
                linhas.append({"janela": janela, "h": int(h), "conjunto": conjunto, "modelo": modelo,
                               "papel": papel(conjunto, modelo), "N": len(e), "MAE": mae, "RMSE": rmse,
                               "vies": float(e.mean()), "RMSE_rel_ar": rmse / rmse_ar, "MAE_rel_ar": mae / mae_ar,
                               "alertas": alertas(int(h), {conjunto})})
    df = pd.DataFrame(linhas, columns=COLUNAS_T02)
    assert np.isfinite(df[["MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]].to_numpy(dtype=float)).all()
    return df


def pares_extensao(conjunto: str) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Os 4 pares da família ``extensao`` numa célula: ridge×arx, lasso×arx, rf×arx e arx×ar_sazonal(G0)."""
    return [((m, conjunto), ("arx", conjunto)) for m in ("ridge", "lasso", "rf")] + [
        (("arx", conjunto), ("ar_sazonal", "G0"))]


def pares_secundaria() -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Os 9 pares da família ``extensao_secundaria``: focus×ar_sazonal(G0) e {arx, ridge, lasso, rf}(G1, G2)×focus."""
    foco = (MODELO_FOCUS, CONJUNTO_FOCUS)
    return [(foco, ("ar_sazonal", "G0"))] + [((m, c), foco) for c in CONJUNTOS_EXT for m in MODELOS_EXT]


def veredito_dec016(razao_rmse: float, razao_mae: float, p_holm: float, rotulo_a: str, rotulo_b: str,
                    nivel: float = NIVEL_DEC016) -> str:
    """Veredito literal da DEC-016 para o par A×B.

    "A supera B" só com razão RMSE A/B < 1 e p de Holm < 0,05; "B supera A" com razão > 1
    e p de Holm < 0,05; MAE e RMSE em direções opostas (com p < 0,05) → relatar as duas
    métricas, sem veredito de superioridade; p ``NaN`` → comparação não aplicável;
    fora disso, "sem evidência de diferença".
    """
    divergem = bool(np.sign(razao_rmse - 1) * np.sign(razao_mae - 1) < 0)
    if np.isnan(p_holm):
        return "comparação não aplicável"
    if p_holm < nivel and divergem:
        return "MAE e RMSE divergem: relatar as duas métricas, sem veredito de superioridade"
    if p_holm < nivel and razao_rmse < 1:
        return f"{rotulo_a} supera {rotulo_b}"
    if p_holm < nivel and razao_rmse > 1:
        return f"{rotulo_b} supera {rotulo_a}"
    return "sem evidência de diferença"


def calcular_dm_ext(prev: pd.DataFrame) -> pd.DataFrame:
    """``ext_t03``: DM (``comparar_dm``, divisor T), Holm por família/célula e veredito DEC-016.

    ``extensao``: Holm por (janela, h, conjunto) sobre os 4 pares de ``pares_extensao``;
    ``extensao_secundaria``: Holm por (janela, h) sobre os 9 pares de ``pares_secundaria``.
    O ``ar_sazonal_direto`` não entra em nenhum par.
    """
    linhas = []
    for janela in JANELAS:
        for h in sorted(prev.loc[prev["janela"] == janela, "h"].unique()):
            h = int(h)
            celulas = [("extensao", f"{janela}/h={h}/{c}", pares_extensao(c)) for c in CONJUNTOS_EXT]
            celulas.append(("extensao_secundaria", f"{janela}/h={h}", pares_secundaria()))
            for familia, celula, pares in celulas:
                bloco = []
                for (ma, ca), (mb, cb) in pares:
                    ea, eb = _erros(prev, janela, h, ca, ma), _erros(prev, janela, h, cb, mb)
                    r = comparar_dm(ea, eb, h, "T")
                    razao_rmse = float(np.sqrt((ea ** 2).mean()) / np.sqrt((eb ** 2).mean()))
                    razao_mae = float(ea.abs().mean() / eb.abs().mean())
                    bloco.append({
                        "familia": familia, "janela": janela, "h": h, "celula_holm": celula,
                        "modelo_A": ma, "conjunto_A": ca, "modelo_B": mb, "conjunto_B": cb, "N": len(ea),
                        "delta_perda": r.delta_perda, "dm_hln": r.dm_hln, "p_bruto": r.p_principal, "p_holm": np.nan,
                        "p_bartlett_hm1": r.p_bartlett_hm1, "p_nw4": r.p_nw4, "p_perda_absoluta": r.p_perda_absoluta,
                        "razao_rmse": razao_rmse, "razao_mae": razao_mae,
                        "mae_rmse_divergem": bool(np.sign(razao_rmse - 1) * np.sign(razao_mae - 1) < 0),
                        "variancia_fallback": bool(r.variancia_fallback), "situacao": r.situacao,
                        "veredito": "", "alertas": alertas(h, {ca, cb}),
                    })
                for x, ph in zip(bloco, ajustar_holm(pd.Series([x["p_bruto"] for x in bloco]))):
                    x["p_holm"] = float(ph)
                    x["veredito"] = veredito_dec016(x["razao_rmse"], x["razao_mae"], x["p_holm"],
                                                    f"{x['modelo_A']}({x['conjunto_A']})",
                                                    f"{x['modelo_B']}({x['conjunto_B']})")
                linhas.extend(bloco)
    df = pd.DataFrame(linhas, columns=COLUNAS_T03)
    assert MODELO_AR_DIRETO not in set(df["modelo_A"]) | set(df["modelo_B"])
    return df


# ================================================================ gravação e main
def gravar_csv(df: pd.DataFrame, caminho: Path) -> None:
    """Grava CSV em UTF-8 com quebras de linha LF; recusa sobrescrever."""
    if caminho.exists():
        raise FileExistsError(f"{caminho} já existe; a rodada da DEC-030 é única.")
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n")


def main(argv=None) -> int:
    """Passo A (``--fumaca``: 3 origens, só asserts, nada gravado) ou Passo B (rodada única, grava as 3 saídas)."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--fumaca", action="store_true", help="teste de fumaça com 3 origens por (janela, h)")
    fumaca = args.parse_args(argv).fumaca
    destinos = [RAIZ / ARQ_PREV, RAIZ / ARQ_T02, RAIZ / ARQ_T03]
    if not fumaca:
        existentes = [d for d in destinos if d.exists()]
        if existentes:
            raise FileExistsError(f"Saídas já existem: {existentes}; a rodada da DEC-030 é única.")
    t0 = time.time()
    y = carregar_ipca(RAIZ)
    exog = ler_exogenas(RAIZ)
    e3 = ler_e3(RAIZ)
    print(f"[ok] entradas: IPCA {len(y)} meses; exógenas {exog.shape} (SHA-256 e asserts da DEC-029); "
          f"e3_previsoes {len(e3)} linhas")
    print(ALERTA_FOCUS_H1)
    print(ALERTA_SAFRA)
    indices = INDICES_FUMACA if fumaca else None
    prev = executar(y, exog, e3, indices=indices)
    if fumaca:
        print(f"[fumaça] previsões: {prev.shape[0]} linhas x {prev.shape[1]} colunas; 0 NaN; G0 idêntico a "
              f"e3_previsoes.csv; (p, sazonal) herdados; {prev.groupby(['conjunto', 'modelo']).ngroups} "
              f"(conjunto, modelo) por (janela, h); nenhum arquivo gravado e nenhuma métrica calculada")
        print(f"[fumaça] APROVADO em {time.time() - t0:.0f} s")
        return 0
    t02 = calcular_metricas_ext(prev)
    t03 = calcular_dm_ext(prev)
    gravar_csv(prev, destinos[0])
    gravar_csv(t02, destinos[1])
    gravar_csv(t03, destinos[2])
    for d, df in zip(destinos, (prev, t02, t03)):
        print(f"[gravado] {d.relative_to(RAIZ).as_posix()}: {len(df)} linhas")
    print(f"[ok] rodada completa em {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
