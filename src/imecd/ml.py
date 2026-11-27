"""Modelos de machine learning com previsão direta por horizonte h: regressão Ridge e Random Forest com validação temporal interna.

Reproduz as seções 11.1 e 12.1 do notebook da Semana 10. O validador interno vem de
``imecd.protocolo.criar_validador_interno``: ``TimeSeriesSplit(5)`` no modo
``"semana10"`` e ``TimeSeriesSplit(3, test_size=12, gap=h − 1)`` no modo ``"P3"``,
conferido dobra a dobra por ``conferir_dobras_internas`` (nenhum rótulo do sub-treino
posterior ao primeiro m(s) do bloco de validação; DEC-014).

Orquestradores do protocolo P3 (WP-05; reutilizados pelo WP-06):

- ``executar_ridge_p3``: ``StandardScaler + Ridge``, α ∈ logspace(−3, 3, 13) escolhido
  em toda origem;
- ``executar_rf_p3``: busca da grade do RF com 200 árvores na primeira origem e a cada
  12 origens da sequência de origens de cada h (DEC-014 e DEC-019), modelo final com
  500 árvores e ``random_state = 42`` em toda origem;
- ``executar_ml_janela_h``: um par (janela, h) para um ou mais modelos, com assert de
  origens e alvos idênticos entre modelos.

Previsão direta: para cada h, a matriz ``construir_atributos(serie, h)`` (dummies do
mês-alvo m(s) + h), o treino ``treino_ml`` e a linha ``linha_teste`` do protocolo.
"""

from __future__ import annotations

import json
import numbers

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imecd.atributos import ATRIBUTOS, COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos
from imecd.protocolo import (
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    MIN_SUBTREINO_P3,
    TAMANHO_VALIDACAO_P3,
    _validar_janela,
    _validar_modo_h,
    criar_validador_interno,
    gerar_origens_alvos,
    linha_teste,
    treino_ml,
    validar_amostra_oficial,
    validar_linha_teste,
    validar_matriz_atributos,
)

SEMENTE = 42
GRADE_ALPHA_RIDGE = np.logspace(-3, 3, 13)
GRADE_RF = {"min_samples_leaf": [3, 5, 10], "max_features": ["sqrt", 0.5]}
N_ARVORES_RF = 500
N_ARVORES_RF_BUSCA = 200
PERIODO_BUSCA_RF = 12
MODELOS_ML = ("ridge", "rf")


def _conferir_treino(
    tr: pd.DataFrame, h: int, janela: str, te: pd.DataFrame | None = None
) -> None:
    """Confere treino (e teste) antes de qualquer dobra: horizonte vinculado, coerência e janela.

    Exige ``tr.attrs["h"] == h`` com ``data_alvo`` coerente e calendário mensal
    (``validar_matriz_atributos``); se ``te`` for dado, ``te.attrs["h"] == h`` e só as
    26 colunas de atributos (``validar_linha_teste``) e treino sem informação posterior
    à origem da linha de teste (``conferir_origem_treino_teste``). Na deslizante, exige
    85 − h linhas de treino (DEC-014). Levanta ``ValueError``/``AssertionError`` na
    divergência.
    """
    _validar_janela(janela)
    validar_matriz_atributos(tr, h)
    if te is not None:
        validar_linha_teste(te, h)
        conferir_origem_treino_teste(tr, te, h)
    if janela == "deslizante96":
        assert len(tr) == 85 - h, "Treino deslizante sem 85 − h linhas"


def conferir_origem_treino_teste(tr: pd.DataFrame, te: pd.DataFrame, h: int) -> None:
    """Exige que o treino não contenha informação posterior à origem m(t) da linha de teste (Seção 6.3, regra 2).

    A linha de teste deve ter exatamente uma linha, com índice m(t). Exige
    ``max(data_alvo do treino) <= m(t)`` e ``max(m(s) do treino) + h <= m(t)``: nenhum
    rótulo usado no ajuste pode ser de um mês ainda não publicado na origem da
    previsão. Levanta ``ValueError`` na violação (por exemplo, treino montado para uma
    origem mais recente que a da linha de teste).
    """
    if len(te) != 1:
        raise ValueError(f"A linha de teste deve ter 1 linha (tem {len(te)}).")
    m_t = pd.Timestamp(te.index[0])
    ultimo_rotulo = pd.Timestamp(pd.DatetimeIndex(tr[COLUNA_DATA_ALVO]).max())
    if ultimo_rotulo > m_t:
        raise ValueError(
            f"Treino com rótulo de {ultimo_rotulo:%Y-%m}, posterior à origem da linha de teste "
            f"({m_t:%Y-%m}): vazamento de informação futura."
        )
    if pd.Timestamp(tr.index.max()) + pd.DateOffset(months=h) > m_t:
        raise ValueError(
            f"Treino com m(s) = {tr.index.max():%Y-%m}: m(s) + h ultrapassa a origem {m_t:%Y-%m} da linha de teste."
        )


def _validar_n_arvores(n: int, nome: str) -> int:
    """Exige número de árvores inteiro ≥ 1 (não booleano) e o devolve como ``int``; levanta ``ValueError``."""
    if not isinstance(n, numbers.Integral) or isinstance(n, bool) or n < 1:
        raise ValueError(f"{nome} deve ser um inteiro >= 1.")
    return int(n)


def conferir_dobras_internas(tr: pd.DataFrame, h: int = 1, modo: str = "P3") -> TimeSeriesSplit:
    """Cria o validador interno do modo e confere, dobra a dobra, que a validação não usa rótulo do futuro.

    Para cada dobra ``(idx_tr, idx_va)`` gerada sobre as linhas de ``tr`` (em ordem
    cronológica), exige ``max(data_alvo[idx_tr]) <= min(m(s)[idx_va])``: nenhum rótulo
    do sub-treino é posterior ao primeiro m(s) do bloco de validação (DEC-014). Com
    ``gap = h − 1`` a última linha do sub-treino é m(s_va,0) − h, cujo rótulo é
    exatamente m(s_va,0). No modo ``"P3"`` exige ainda sub-treino ≥ 24 linhas, bloco
    de validação de 12 linhas e ``h − 1`` linhas descartadas entre os dois. Levanta
    ``AssertionError`` na violação e devolve o validador (as mesmas dobras são usadas
    pelo ``GridSearchCV``).
    """
    validador = criar_validador_interno(len(tr), h=h, modo=modo)
    datas_alvo = pd.DatetimeIndex(tr[COLUNA_DATA_ALVO])
    for idx_tr, idx_va in validador.split(np.arange(len(tr))):
        assert datas_alvo[idx_tr].max() <= tr.index[idx_va].min(), (
            "Rótulo do sub-treino posterior ao início do bloco de validação"
        )
        if modo == "P3":
            assert len(idx_tr) >= MIN_SUBTREINO_P3, (
                f"Sub-treino com {len(idx_tr)} < {MIN_SUBTREINO_P3} linhas"
            )
            assert len(idx_va) == TAMANHO_VALIDACAO_P3
            assert idx_va[0] - idx_tr[-1] - 1 == h - 1, "gap diferente de h − 1"
    return validador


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
    Antes de criar as dobras, exige ``attrs["h"] == h`` em ``tr`` e ``te`` e treino sem
    informação posterior à origem da linha de teste (``_conferir_treino``) e confere as
    dobras (``conferir_dobras_internas``). Retorna ``(previsão, α escolhido)``.
    """
    _conferir_treino(tr, h, janela, te)
    busca = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": GRADE_ALPHA_RIDGE},
        cv=conferir_dobras_internas(tr, h=h, modo=modo),
        scoring="neg_mean_squared_error",
    )
    busca.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    previsao = float(busca.predict(te[ATRIBUTOS].values)[0])
    return previsao, float(busca.best_params_["ridge__alpha"])


def escolher_params_rf(
    tr: pd.DataFrame,
    h: int = 1,
    janela: str = "expansiva",
    modo: str = "P3",
    n_estimators: int = N_ARVORES_RF_BUSCA,
) -> dict:
    """Escolhe ``min_samples_leaf`` e ``max_features`` do Random Forest por validação temporal.

    Busca em grade com ``n_estimators`` árvores (oficial: 200) e ``random_state = 42``
    usando só o treino da origem. No protocolo, é chamada na primeira origem e a cada
    12 origens. Antes de criar as dobras, exige ``attrs["h"] == h`` em ``tr``
    (``_conferir_treino``) e confere as dobras (``conferir_dobras_internas``).

    Paralelismo: cada RF da busca usa ``n_jobs = -1`` (ajuste e previsão nas dobras em
    todos os núcleos). Só a ordem da soma das árvores nas previsões de validação muda
    entre execuções (diferenças da ordem de 1e-16 no erro de validação), o que só poderia
    alterar a escolha num empate exato entre combinações da grade.
    """
    _conferir_treino(tr, h, janela)
    n_estimators = _validar_n_arvores(n_estimators, "n_estimators")
    busca = GridSearchCV(
        RandomForestRegressor(
            n_estimators=n_estimators, random_state=SEMENTE, n_jobs=-1
        ),
        GRADE_RF,
        cv=conferir_dobras_internas(tr, h=h, modo=modo),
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
    n_estimators: int = N_ARVORES_RF,
) -> float:
    """Ajusta o Random Forest final (oficial: 500 árvores, ``random_state = 42``) e prevê a linha de teste.

    Exige ``attrs["h"] == h`` em ``tr`` e ``te`` e treino sem informação posterior à
    origem da linha de teste antes do ajuste (``_conferir_treino``).

    Paralelismo: o ajuste final usa ``n_jobs = -1`` (árvores construídas em paralelo,
    idênticas às de um ajuste sequencial graças ao ``random_state = 42``); a previsão
    final usa ``n_jobs = 1``, para somar as árvores sempre na mesma ordem e obter
    previsões bit a bit reprodutíveis (com ``n_jobs = -1`` a ordem da soma varia entre
    execuções e a previsão oscila na casa de 1e-16).
    """
    _conferir_treino(tr, h, janela, te)
    n_estimators = _validar_n_arvores(n_estimators, "n_estimators")
    rf = RandomForestRegressor(
        n_estimators=n_estimators, random_state=SEMENTE, n_jobs=-1, **params
    )
    rf.fit(tr[ATRIBUTOS].values, tr[COLUNA_ALVO].values)
    rf.set_params(n_jobs=1)
    return float(rf.predict(te[ATRIBUTOS].values)[0])


# ====================================================================== orquestração P3
def _json_curto(d: dict) -> str:
    """JSON compacto e com chaves ordenadas para a coluna ``parametros``."""
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def parametros_rf_json(params: dict) -> str:
    """JSON curto do RF: ``{"max_features": "sqrt" ou 0.5, "min_samples_leaf": int}``."""
    mf = params["max_features"]
    mf = mf if isinstance(mf, str) else float(mf)
    return _json_curto({"max_features": mf, "min_samples_leaf": int(params["min_samples_leaf"])})


def _validar_horizontes_modo(horizontes, modo: str) -> tuple[int, ...]:
    """Valida uma coleção não vazia de horizontes do modo e a devolve ordenada e sem repetições."""
    hs = []
    for h in horizontes:
        if not isinstance(h, numbers.Integral) or isinstance(h, bool):
            raise ValueError("O horizonte h deve ser um inteiro.")
        _validar_modo_h(modo, int(h))
        hs.append(int(h))
    if not hs:
        raise ValueError("Informe pelo menos um horizonte.")
    return tuple(sorted(set(hs)))


def _executar_modelo_ml(
    serie: pd.Series,
    modelo: str,
    horizontes,
    janela: str,
    modo: str,
    n_estimators_busca: int,
    n_estimators_final: int,
) -> pd.DataFrame:
    """Laço comum de Ridge e RF: para cada h, matriz direta, treino/teste por origem e linhas da Seção 6.5."""
    if modelo not in MODELOS_ML:
        raise ValueError(f"Modelo de ML desconhecido: {modelo!r}; use um de {MODELOS_ML}.")
    _validar_janela(janela)
    validar_amostra_oficial(serie, modo=modo)
    hs = _validar_horizontes_modo(horizontes, modo)
    n_estimators_busca = _validar_n_arvores(n_estimators_busca, "n_estimators_busca")
    n_estimators_final = _validar_n_arvores(n_estimators_final, "n_estimators_final")
    protocolo = "P3" if modo == "P3" else modo

    registros = []
    for h in hs:
        base = construir_atributos(serie, h=h)
        tabela = gerar_origens_alvos(modo=modo, h=h)
        params_rf = None
        for idx, (m_t, alvo) in enumerate(zip(tabela["origem_m_t"], tabela["alvo"])):
            tr = treino_ml(base, m_t, h=h, janela=janela)
            te = linha_teste(base, m_t, h=h)
            if modelo == "ridge":
                previsto, alpha = prever_ridge(tr, te, h=h, janela=janela, modo=modo)
                parametros = _json_curto({"alpha": float(alpha)})
            else:
                if idx % PERIODO_BUSCA_RF == 0:
                    params_rf = escolher_params_rf(
                        tr, h=h, janela=janela, modo=modo, n_estimators=n_estimators_busca
                    )
                previsto = prever_rf(
                    tr, te, params_rf, h=h, janela=janela, n_estimators=n_estimators_final
                )
                parametros = parametros_rf_json(params_rf)
            observado = float(serie.loc[alvo])
            registros.append(
                {
                    "protocolo": protocolo,
                    "janela": janela,
                    "h": int(h),
                    "modelo": modelo,
                    "origem_m_t": f"{m_t:%Y-%m}",
                    "alvo": f"{alvo:%Y-%m}",
                    "observado": observado,
                    "previsto": float(previsto),
                    "erro": observado - float(previsto),
                    "n_treino": len(tr),
                    "parametros": parametros,
                }
            )
    df = pd.DataFrame(registros, columns=COLUNAS_PREVISOES)
    assert np.isfinite(df[["observado", "previsto", "erro"]].to_numpy(dtype=float)).all()
    for h, g in df.groupby("h"):
        esperado = gerar_origens_alvos(modo=modo, h=int(h))
        assert list(g["origem_m_t"]) == [f"{d:%Y-%m}" for d in esperado["origem_m_t"]]
        assert list(g["alvo"]) == [f"{d:%Y-%m}" for d in esperado["alvo"]]
    return df


def executar_ridge_p3(
    serie: pd.Series,
    horizontes=HORIZONTES_P3,
    janela: str = "expansiva",
    modo: str = "P3",
) -> pd.DataFrame:
    """Executa o ``ridge`` (previsão direta, um modelo por h) em todas as origens e devolve o formato longo da Seção 6.5.

    Para cada h: ``construir_atributos(serie, h)``; em cada origem de
    ``gerar_origens_alvos(modo, h)``, ``treino_ml`` (DEC-014) e ``linha_teste``;
    ``StandardScaler + Ridge`` com α ∈ logspace(−3, 3, 13) escolhido em toda origem
    por ``TimeSeriesSplit(3, test_size=12, gap=h − 1)`` (dobras conferidas por
    ``conferir_dobras_internas``). ``parametros`` = ``{"alpha": …}``; ``n_treino`` =
    linhas do treino da origem (Seção 6.6). A série deve ser exatamente a amostra
    oficial da DEC-013 (``validar_amostra_oficial``). ``modo="semana10"`` (h = 1)
    reproduz a coluna ``Ridge`` de ``t05`` e é rotulado ``protocolo = "semana10"``.
    Não grava arquivos.
    """
    return _executar_modelo_ml(serie, "ridge", horizontes, janela, modo, N_ARVORES_RF_BUSCA, N_ARVORES_RF)


def executar_rf_p3(
    serie: pd.Series,
    horizontes=HORIZONTES_P3,
    janela: str = "expansiva",
    modo: str = "P3",
    n_estimators_busca: int = N_ARVORES_RF_BUSCA,
    n_estimators_final: int = N_ARVORES_RF,
) -> pd.DataFrame:
    """Executa o ``rf`` (previsão direta, um modelo por h) em todas as origens e devolve o formato longo da Seção 6.5.

    Para cada h, percorre as origens de ``gerar_origens_alvos(modo, h)`` (144 no P3):
    busca da grade (``min_samples_leaf`` ∈ {3, 5, 10}, ``max_features`` ∈ {"sqrt",
    0,5}) na origem de índice 0 e a cada 12 (``idx % 12 == 0``: 0, 12, …, 132), só com
    o treino daquela origem; nas 11 origens seguintes os hiperparâmetros vigentes são
    herdados (DEC-014 e DEC-019; na ``deslizante96`` cada busca usa só o treino da
    janela encerrada na origem em que ocorre). O modelo final é reajustado em toda
    origem com ``random_state = 42``. ``parametros`` = ``{"max_features": …,
    "min_samples_leaf": …}``; ``n_treino`` = linhas do treino da origem.

    ``n_estimators_busca`` (padrão oficial 200) e ``n_estimators_final`` (padrão
    oficial 500) só devem ser reduzidos em testes da mecânica de orquestração; o uso
    padrão, inclusive o do WP-06, executa 200 e 500 árvores. Valida a amostra oficial
    da DEC-013 na entrada. Não grava arquivos.
    """
    return _executar_modelo_ml(serie, "rf", horizontes, janela, modo, n_estimators_busca, n_estimators_final)


def executar_ml_janela_h(
    serie: pd.Series,
    janela: str,
    h: int,
    modelos=MODELOS_ML,
    modo: str = "P3",
    n_estimators_busca: int = N_ARVORES_RF_BUSCA,
    n_estimators_final: int = N_ARVORES_RF,
) -> pd.DataFrame:
    """Executa os modelos de ML pedidos (``ridge`` e/ou ``rf``) para um único par (janela, h) e concatena as previsões.

    Atalho para o WP-06. Valida a amostra oficial da DEC-013, a janela, o horizonte e
    os nomes dos modelos antes de estimar. Assert (Seção 6.3, regra 6): todos os
    modelos têm as mesmas origens e os mesmos alvos, na mesma ordem. Os números de
    árvores seguem a regra de ``executar_rf_p3`` (oficial: 200 e 500).
    """
    validar_amostra_oficial(serie, modo=modo)
    _validar_janela(janela)
    modelos = tuple(modelos)
    if not modelos:
        raise ValueError("Informe pelo menos um modelo de ML.")
    for modelo in modelos:
        if modelo not in MODELOS_ML:
            raise ValueError(f"Modelo de ML desconhecido: {modelo!r}; use um de {MODELOS_ML}.")
    if len(set(modelos)) != len(modelos):
        raise ValueError("Modelos repetidos.")
    _validar_horizontes_modo((h,), modo)
    partes = [
        _executar_modelo_ml(serie, m, (h,), janela, modo, n_estimators_busca, n_estimators_final)
        for m in modelos
    ]
    for p in partes[1:]:
        assert list(p["origem_m_t"]) == list(partes[0]["origem_m_t"]), "Origens diferentes entre modelos"
        assert list(p["alvo"]) == list(partes[0]["alvo"]), "Alvos diferentes entre modelos"
    return pd.concat(partes, ignore_index=True)
