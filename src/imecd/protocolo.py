"""Protocolo temporal anti-vazamento: geração de origens e alvos, recorte da série na origem, partição de treino do ML por horizonte h e janela (expansiva ou deslizante W = 96), linha de teste e validador interno.

Generaliza a seção 8.1 do notebook da Semana 10 segundo a DEC-013, a DEC-014 e a
Seção 6.3 do plano. Modos disponíveis:

- ``"semana10"``: compatibilidade exata com a Etapa 2 (h = 1, alvos 2013-01 a 2025-12,
  N = 156, ``TimeSeriesSplit(5)``);
- ``"P3"``: protocolo da Etapa 3 (alvos 2014-01 a 2025-12, N = 144, h ∈ {1, 2, 3, 6, 12},
  ``TimeSeriesSplit(n_splits=3, test_size=12, gap=h − 1)``).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from imecd.atributos import (
    ATRIBUTOS,
    CHAVE_H,
    COLUNA_ALVO,
    COLUNA_DATA_ALVO,
    validar_calendario_mensal,
)

MODOS = ("semana10", "P3")
JANELAS = ("expansiva", "deslizante96")
HORIZONTES_P3 = (1, 2, 3, 6, 12)

W_DESLIZANTE = 96
INICIO_AMOSTRA = pd.Timestamp("2005-01-01")  # DEC-013: amostra de dados 2005-01 a 2025-12
PRIMEIRA_LINHA_ML = pd.Timestamp("2005-12-01")
FIM_AMOSTRA = pd.Timestamp("2025-12-01")
PRIMEIRO_ALVO = {"semana10": pd.Timestamp("2013-01-01"), "P3": pd.Timestamp("2014-01-01")}
N_ALVOS = {"semana10": 156, "P3": 144}

N_DOBRAS_SEMANA10 = 5
N_DOBRAS_P3 = 3
TAMANHO_VALIDACAO_P3 = 12
MIN_SUBTREINO_P3 = 24

# Esquema longo de previsões da Seção 6.5 (results/predictions/e3_previsoes.csv)
COLUNAS_PREVISOES = [
    "protocolo",
    "janela",
    "h",
    "modelo",
    "origem_m_t",
    "alvo",
    "observado",
    "previsto",
    "erro",
    "n_treino",
    "parametros",
]


def meses(n: int) -> pd.DateOffset:
    """Retorna um deslocamento de calendário de ``n`` meses (atalho para ``pd.DateOffset``)."""
    return pd.DateOffset(months=n)


def _validar_modo_h(modo: str, h: int) -> None:
    """Confere se o modo é conhecido e se o horizonte é compatível com ele."""
    if modo not in MODOS:
        raise ValueError(f"Modo desconhecido: {modo!r}; use um de {MODOS}.")
    if modo == "semana10" and h != 1:
        raise ValueError("O modo 'semana10' só admite h = 1.")
    if modo == "P3" and h not in HORIZONTES_P3:
        raise ValueError(f"No modo 'P3', h deve estar em {HORIZONTES_P3}.")


def _validar_janela(janela: str) -> None:
    """Confere se a janela é ``"expansiva"`` ou ``"deslizante96"``."""
    if janela not in JANELAS:
        raise ValueError(f"Janela desconhecida: {janela!r}; use uma de {JANELAS}.")


def validar_amostra_oficial(serie: pd.Series, modo: str = "P3") -> None:
    """Confere se a série de entrada de um orquestrador oficial é exatamente a amostra da DEC-013.

    Exige modo conhecido (``"P3"`` ou ``"semana10"``), ``pd.Series`` com calendário
    mensal contíguo, primeiro mês exatamente ``2005-01`` (rejeita dados anteriores, como
    2004) e último mês exatamente ``2025-12`` (rejeita dados posteriores ao fim da
    amostra). Levanta ``ValueError``; assim o rótulo ``"P3"`` (ou ``"semana10"``) nunca é
    emitido sobre uma amostra fora da DEC-013. As funções de origem única não chamam
    esta validação, para continuarem aceitando séries sintéticas nos testes unitários.
    """
    if modo not in MODOS:
        raise ValueError(f"Modo desconhecido: {modo!r}; use um de {MODOS}.")
    if not isinstance(serie, pd.Series):
        raise ValueError("A série de entrada deve ser uma pd.Series mensal.")
    if len(serie) == 0:
        raise ValueError("Série de entrada vazia.")
    validar_calendario_mensal(serie.index)
    inicio, fim = pd.Timestamp(serie.index[0]), pd.Timestamp(serie.index[-1])
    if inicio != INICIO_AMOSTRA:
        raise ValueError(
            f"A amostra oficial (DEC-013) começa em {INICIO_AMOSTRA:%Y-%m}; a série começa em "
            f"{inicio:%Y-%m}. Dados anteriores a {INICIO_AMOSTRA:%Y-%m} não são admitidos no "
            f"modo {modo!r}."
        )
    if fim != FIM_AMOSTRA:
        raise ValueError(
            f"A amostra oficial (DEC-013) termina em {FIM_AMOSTRA:%Y-%m}; a série termina em "
            f"{fim:%Y-%m}."
        )


def validar_horizonte_vinculado(df: pd.DataFrame, h: int, nome: str = "Matriz") -> None:
    """Exige que ``df.attrs["h"]`` exista e seja igual ao horizonte ``h`` solicitado.

    Vale para a matriz de atributos, para o treino de ``treino_ml`` e para a linha de
    ``linha_teste``. Levanta ``ValueError`` se o metadado faltar ou divergir.
    """
    if CHAVE_H not in df.attrs:
        raise ValueError(
            f"{nome} sem horizonte vinculado (attrs['h']); use construir_atributos, "
            "treino_ml e linha_teste."
        )
    h_df = df.attrs[CHAVE_H]
    if h_df != h:
        raise ValueError(f"{nome} construída para h = {h_df}, mas foi solicitado h = {h}.")


def validar_matriz_atributos(df_atributos: pd.DataFrame, h: int) -> None:
    """Confere se a matriz de atributos (ou um treino recortado dela) foi construída para o horizonte h e é coerente.

    Exige ``attrs["h"]`` presente e igual a ``h``, as colunas ``y_alvo`` e ``data_alvo``,
    calendário mensal contíguo e ``data_alvo == m(s) + h`` em todas as linhas.
    Levanta ``ValueError`` em qualquer divergência (Bloqueante 1 da revisão do WP-02).
    """
    validar_horizonte_vinculado(df_atributos, h, "Matriz")
    faltando = [c for c in ATRIBUTOS + [COLUNA_ALVO, COLUNA_DATA_ALVO] if c not in df_atributos]
    if faltando:
        raise ValueError(f"Colunas ausentes na matriz de atributos: {faltando}")
    validar_calendario_mensal(df_atributos.index)
    esperado = df_atributos.index + meses(h)
    if not (pd.DatetimeIndex(df_atributos[COLUNA_DATA_ALVO]) == esperado).all():
        raise ValueError("Coluna data_alvo incoerente com m(s) + h.")


def validar_linha_teste(te: pd.DataFrame, h: int) -> None:
    """Confere a linha de teste: ``attrs["h"]`` igual a ``h``, uma linha, só as 26 colunas de atributos e nenhum ausente.

    Levanta ``ValueError`` se o horizonte faltar ou divergir, se houver colunas além dos
    atributos (``y_alvo``/``data_alvo``) ou valores ausentes.
    """
    validar_horizonte_vinculado(te, h, "Linha de teste")
    if list(te.columns) != ATRIBUTOS:
        raise ValueError("A linha de teste deve conter exatamente as 26 colunas de atributos.")
    if len(te) != 1:
        raise ValueError(f"A linha de teste deve ter 1 linha (tem {len(te)}).")
    if te.isna().any(axis=None):
        raise ValueError("Linha de teste com valores ausentes.")


def gerar_origens_alvos(modo: str = "P3", h: int = 1) -> pd.DataFrame:
    """Gera a tabela de origens m(t) e alvos m(t) + h do experimento fora da amostra.

    - ``modo="semana10"`` (somente h = 1): alvos 2013-01 a 2025-12, N = 156;
    - ``modo="P3"``: alvos comuns 2014-01 a 2025-12, N = 144, para h ∈ {1, 2, 3, 6, 12}.

    Retorna um DataFrame com as colunas ``origem_m_t`` e ``alvo`` (ordem cronológica).
    """
    _validar_modo_h(modo, h)
    alvos = pd.date_range(PRIMEIRO_ALVO[modo], FIM_AMOSTRA, freq="MS")
    origens = alvos - meses(h)
    assert len(alvos) == N_ALVOS[modo]
    return pd.DataFrame({"origem_m_t": origens, "alvo": alvos})


def recortar_serie_origem(
    serie: pd.Series, m_t: pd.Timestamp, janela: str = "expansiva"
) -> pd.Series:
    """Retorna a informação publicada na origem, ``y[:m(t)]``, opcionalmente na janela deslizante de 96 meses.

    Asserts (Seção 6.3, regras 1 e 7): o último mês é exatamente m(t) e, na janela
    ``"deslizante96"``, a série tem 96 observações e nenhum dado anterior a
    m(t) − 95 meses é usado.
    """
    _validar_janela(janela)
    m_t = pd.Timestamp(m_t)
    info = serie.loc[:m_t]
    if janela == "deslizante96":
        inicio = m_t - meses(W_DESLIZANTE - 1)
        info = info.loc[inicio:]
        assert len(info) == W_DESLIZANTE, "Janela deslizante sem 96 meses de dados"
        assert info.index.min() >= inicio, "Dado anterior a m(t) − 95 na janela deslizante"
    assert info.index.max() == m_t
    return info


def treino_ml(
    df_atributos: pd.DataFrame,
    m_t: pd.Timestamp,
    h: int = 1,
    janela: str = "expansiva",
) -> pd.DataFrame:
    """Seleciona as linhas de treino do ML na origem m(t) para o horizonte h (DEC-014).

    Regras: 2005-12 ≤ m(s) ≤ m(t) − h; na janela ``"deslizante96"`` também
    m(s) ≥ m(t) − 84, de modo que ``lag_12`` de cada linha fique dentro dos 96 meses
    (85 − h linhas). O DataFrame devolvido mantém ``attrs["h"] = h``. A matriz precisa ter sido construída para o mesmo h, com
    calendário mensal contíguo (``validar_matriz_atributos``). Asserts:
    ``max(m(s)) + h ≤ m(t)``, ``max(data_alvo) ≤ m(t)``, ausência de valores ausentes
    e, na deslizante, nenhum dado anterior a m(t) − 95.
    """
    _validar_janela(janela)
    validar_matriz_atributos(df_atributos, h)
    m_t = pd.Timestamp(m_t)
    inicio = PRIMEIRA_LINHA_ML
    if janela == "deslizante96":
        inicio = max(inicio, m_t - meses(W_DESLIZANTE - 12))
    fim = m_t - meses(h)
    tr = df_atributos.loc[inicio:fim].copy()
    tr.attrs[CHAVE_H] = h
    assert len(tr) > 0, "Treino vazio"
    assert (tr.index + meses(h)).max() <= m_t, "Rótulo futuro no treino"
    assert tr[COLUNA_DATA_ALVO].max() <= m_t, "Data efetiva de rótulo posterior a m(t)"
    assert tr.index.min() >= PRIMEIRA_LINHA_ML
    assert not tr[ATRIBUTOS + [COLUNA_ALVO]].isna().any(axis=None), "Ausentes no treino"
    if janela == "deslizante96":
        assert tr.index.min() - meses(11) >= m_t - meses(W_DESLIZANTE - 1), (
            "Dado anterior a m(t) − 95 no treino deslizante"
        )
        assert len(tr) == 85 - h, "Treino deslizante sem 85 − h linhas"
    validar_matriz_atributos(tr, h)
    return tr


def linha_teste(df_atributos: pd.DataFrame, m_t: pd.Timestamp, h: int = 1) -> pd.DataFrame:
    """Retorna a linha de atributos m(s) = m(t) usada para prever m(t) + h (sem a coluna-alvo).

    A matriz precisa ter sido construída para o mesmo h (as dummies do mês-alvo
    dependem de h). Asserts: a linha existe, é única, contém só as 26 colunas de
    atributos (nunca ``y_alvo`` nem ``data_alvo``) e não tem valores ausentes
    (Seção 6.3, regra 3). O DataFrame devolvido mantém ``attrs["h"] = h``.
    """
    validar_matriz_atributos(df_atributos, h)
    m_t = pd.Timestamp(m_t)
    linha = df_atributos.loc[[m_t], ATRIBUTOS].copy()
    linha.attrs[CHAVE_H] = h
    assert len(linha) == 1 and linha.index[0] == m_t
    assert list(linha.columns) == ATRIBUTOS
    assert COLUNA_ALVO not in linha.columns and COLUNA_DATA_ALVO not in linha.columns
    assert not linha.isna().any(axis=None)
    validar_linha_teste(linha, h)
    return linha


def criar_validador_interno(n_amostras: int, h: int = 1, modo: str = "P3") -> TimeSeriesSplit:
    """Cria o validador temporal interno usado na escolha de α (Ridge) e da grade do RF.

    - ``modo="semana10"``: ``TimeSeriesSplit(n_splits=5)``, idêntico à Etapa 2;
    - ``modo="P3"``: ``TimeSeriesSplit(n_splits=3, test_size=12, gap=h − 1)`` (DEC-014),
      com assert de que o primeiro sub-treino tem pelo menos 24 observações.
    """
    _validar_modo_h(modo, h)
    if modo == "semana10":
        return TimeSeriesSplit(n_splits=N_DOBRAS_SEMANA10)
    validador = TimeSeriesSplit(
        n_splits=N_DOBRAS_P3, test_size=TAMANHO_VALIDACAO_P3, gap=h - 1
    )
    primeiro_subtreino = n_amostras - N_DOBRAS_P3 * TAMANHO_VALIDACAO_P3 - (h - 1)
    assert primeiro_subtreino >= MIN_SUBTREINO_P3, (
        f"Primeiro sub-treino com {primeiro_subtreino} < {MIN_SUBTREINO_P3} observações"
    )
    return validador
