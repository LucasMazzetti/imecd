"""Diagnósticos descritivos do Pedido 2 (especificação v1.2, Seções 9 e 13): ``e3_t08``, ``e3_t09`` e ``e3_t10``.

- ``calcular_sazonalidade`` → ``e3_t09_sazonalidade.csv``: regressão de MQO da variação
  mensal em constante + 11 dummies de mês (janeiro como referência), como na célula 6.1
  do notebook da Semana 10, só nos três recortes grandes (2005-2012, 2013-2025 e
  2014-2025), com a decomposição da variância entre e dentro dos meses;
- ``calcular_exemplo_origem`` → ``e3_t08_exemplo_origem_h6.csv``: limites do treino do ML
  (DEC-014) para o alvo 2014-01 nas duas janelas, com a origem 2013-07 (h = 6) como
  exemplo e o primeiro sub-treino do ``TimeSeriesSplit(3, 12, gap = h − 1)`` em h = 1 e
  h = 12 comparado aos 26 atributos;
- ``calcular_distribuicao_erros`` → ``e3_t10_distribuicao_erros.csv``: quantis do erro
  absoluto e participação dos 5 maiores erros quadráticos no EQM, por janela, h e modelo.

Tudo é descritivo: nenhuma previsão é recalculada e nenhum veredito é emitido.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant

from imecd.atributos import ATRIBUTOS, COLUNA_DATA_ALVO, construir_atributos
from imecd.protocolo import JANELAS, criar_validador_interno, meses, treino_ml

# ---------------------------------------------------------------- e3_t09 (sazonalidade)
RECORTES_SAZONALIDADE = {
    "2005-2012": ("2005-01-01", "2012-12-01"),
    "2013-2025": ("2013-01-01", "2025-12-01"),
    "2014-2025": ("2014-01-01", "2025-12-01"),
}
N_DUMMIES = 11
MAXLAGS_HAC = 12
COLUNAS_T09 = [
    "recorte", "n", "R2", "R2_ajustado", "E_R2_H0", "F_hac", "p", "var_total", "s2_dentro",
    "var_entre_bruta", "var_entre_corrigida", "amplitude_medias", "amplitude_medianas",
]
# Correspondência com as linhas de results/semana10/t02_teste_sazonalidade.csv
AMOSTRAS_T02 = {"2005-2012": "Treino inicial 2005–2012", "2013-2025": "Avaliação 2013–2025"}
R2_SEMANA10 = {"2005-2012": 0.3598, "2013-2025": 0.1799}
TOLERANCIA_ARREDONDAMENTO = 5e-5  # o t02 foi gravado com 4 casas decimais


def regressao_dummies_mensais(s: pd.Series):
    """Ajusta o MQO de ``s`` em constante + 11 dummies de mês (janeiro como referência), com covariância HAC(12).

    Reproduz ``teste_sazonalidade`` da célula 6.1 do notebook da Semana 10. Devolve o
    resultado do ``statsmodels`` e o teste F (HAC) de que as 11 dummies são nulas.
    """
    dummies = pd.get_dummies(s.index.month, prefix="m", drop_first=True, dtype=float)
    dummies.index = s.index
    assert dummies.shape[1] == N_DUMMIES, "O recorte precisa conter os 12 meses do calendário"
    res = OLS(s, add_constant(dummies)).fit(cov_type="HAC", cov_kwds={"maxlags": MAXLAGS_HAC})
    teste = res.f_test(np.eye(len(res.params))[1:])  # H0: todas as 11 dummies = 0
    return res, teste


def decompor_sazonalidade(s: pd.Series, recorte: str) -> dict:
    """Calcula uma linha do ``e3_t09`` para a série ``s`` já recortada.

    Definições (n = número de meses; SQ = soma de quadrados em torno da média):
    ``E_R2_H0 = 11/(n − 1)`` (valor esperado do R² sem sazonalidade); ``F_hac`` e ``p``
    do teste F com covariância HAC(12); ``var_total = SQ_total/n``;
    ``s2_dentro = SQ_dentro/(n − 12)`` (variância dentro do mês, não viesada);
    ``var_entre_bruta = SQ_entre/n``; ``var_entre_corrigida = SQ_entre/n − 11·s2_dentro/n``;
    amplitudes = máximo − mínimo das 12 médias e das 12 medianas mensais. Asserts: SQ_entre
    e SQ_dentro calculados pelos grupos de mês coincidem com os do MQO.
    """
    n = len(s)
    res, teste = regressao_dummies_mensais(s)
    grupos = s.groupby(s.index.month)
    medias = grupos.transform("mean")
    sq_total = float(((s - s.mean()) ** 2).sum())
    sq_dentro = float(((s - medias) ** 2).sum())
    sq_entre = float(((medias - s.mean()) ** 2).sum())
    assert np.isclose(sq_dentro, res.ssr) and np.isclose(sq_entre, res.ess), "Decomposição diverge do MQO"
    assert np.isclose(sq_entre + sq_dentro, sq_total)
    s2_dentro = sq_dentro / (n - (N_DUMMIES + 1))
    return {
        "recorte": recorte,
        "n": n,
        "R2": float(res.rsquared),
        "R2_ajustado": float(res.rsquared_adj),
        "E_R2_H0": N_DUMMIES / (n - 1),
        "F_hac": float(np.squeeze(teste.fvalue)),
        "p": float(teste.pvalue),
        "var_total": sq_total / n,
        "s2_dentro": s2_dentro,
        "var_entre_bruta": sq_entre / n,
        "var_entre_corrigida": sq_entre / n - N_DUMMIES * s2_dentro / n,
        "amplitude_medias": float(grupos.mean().max() - grupos.mean().min()),
        "amplitude_medianas": float(grupos.median().max() - grupos.median().min()),
    }


def calcular_sazonalidade(serie: pd.Series, recortes: dict | None = None) -> pd.DataFrame:
    """Monta o ``e3_t09``: uma linha por recorte grande (2005-2012, 2013-2025, 2014-2025).

    Não há subperíodos de 3 anos nem janela móvel de 60 meses (cancelados na v1.2: com
    11 dummies, E[R² sob H0] seria 31,4% e 18,6%). Assert: cada recorte está completo na série.
    """
    recortes = RECORTES_SAZONALIDADE if recortes is None else recortes
    linhas = []
    for nome, (ini, fim) in recortes.items():
        s = serie.loc[ini:fim]
        esperado = len(pd.date_range(ini, fim, freq="MS"))
        assert len(s) == esperado and s.notna().all(), f"Recorte {nome} incompleto"
        linhas.append(decompor_sazonalidade(s, nome))
    df = pd.DataFrame(linhas, columns=COLUNAS_T09)
    assert list(df.columns) == COLUNAS_T09
    return df


def conferir_r2_semana10(t09: pd.DataFrame, caminho_t02: Path) -> None:
    """Exige (``assert``) que os R² de 2005-2012 e 2013-2025 batam com o ``t02`` da Semana 10 (0,3598 e 0,1799).

    Confere contra o arquivo ``results/semana10/t02_teste_sazonalidade.csv`` (gravado com
    4 casas) e contra os valores fixados na especificação; também confere o F (HAC).
    """
    t02 = pd.read_csv(caminho_t02).set_index("amostra")
    for recorte, amostra in AMOSTRAS_T02.items():
        linha = t09.set_index("recorte").loc[recorte]
        r2_arquivo = float(t02.loc[amostra, "R² das dummies"])
        assert r2_arquivo == R2_SEMANA10[recorte], f"t02 da Semana 10 mudou em {amostra}"
        assert abs(linha["R2"] - r2_arquivo) <= TOLERANCIA_ARREDONDAMENTO, (
            f"R² de {recorte} ({linha['R2']:.6f}) não bate com a Semana 10 ({r2_arquivo})"
        )
        f_arquivo = float(t02.loc[amostra, "F (HAC, 11 restrições)"])
        assert abs(linha["F_hac"] - f_arquivo) <= TOLERANCIA_ARREDONDAMENTO, f"F HAC de {recorte} diverge"


# ------------------------------------------------------ e3_t08 (exemplo de origem, h = 6)
ALVO_EXEMPLO = pd.Timestamp("2014-01-01")
H_EXEMPLO = 6
HORIZONTES_DOBRAS = (1, 12)
N_TREINO_EXEMPLO = {"expansiva": 86, "deslizante96": 79}
MODELOS_ML = ("ridge", "rf")
COLUNAS_T08 = [
    "janela", "h", "papel", "origem_m_t", "alvo", "primeiro_m_s_treino", "ultimo_m_s_treino",
    "mes_ultimo_rotulo", "n_treino", "primeiro_subtreino", "n_atributos", "subtreino_por_atributo",
]


def primeiro_subtreino(n_treino: int, h: int) -> int:
    """Tamanho do primeiro sub-treino interno do ``TimeSeriesSplit(3, 12, gap = h − 1)`` (DEC-014) num treino de ``n_treino`` linhas.

    Usa o próprio validador do protocolo (``criar_validador_interno``, modo P3) e confere
    (``assert``) que o tamanho é ``n − 3·12 − (h − 1)``.
    """
    validador = criar_validador_interno(n_treino, h, "P3")
    tamanho = len(next(validador.split(np.zeros((n_treino, 1))))[0])
    assert tamanho == n_treino - 36 - (h - 1)
    return tamanho


def linha_exemplo_origem(serie: pd.Series, janela: str, h: int, alvo: pd.Timestamp = ALVO_EXEMPLO) -> dict:
    """Descreve o treino do ML (``treino_ml``, DEC-014) na origem m(t) = alvo − h para a ``janela`` dada.

    Registra m(t), primeiro e último m(s) do treino, mês do último rótulo (último m(s) + h),
    n de treino, primeiro sub-treino interno e a razão sub-treino / 26 atributos.
    Asserts: o último rótulo não passa de m(t).
    """
    m_t = pd.Timestamp(alvo) - meses(h)
    tr = treino_ml(construir_atributos(serie, h), m_t, h, janela)
    ultimo_rotulo = pd.Timestamp(tr[COLUNA_DATA_ALVO].max())
    assert ultimo_rotulo <= m_t, "Rótulo posterior à origem"
    n = len(tr)
    sub = primeiro_subtreino(n, h)
    return {
        "janela": janela,
        "h": h,
        "papel": "exemplo_origem" if h == H_EXEMPLO else "dobras_internas",
        "origem_m_t": f"{m_t:%Y-%m}",
        "alvo": f"{pd.Timestamp(alvo):%Y-%m}",
        "primeiro_m_s_treino": f"{tr.index.min():%Y-%m}",
        "ultimo_m_s_treino": f"{tr.index.max():%Y-%m}",
        "mes_ultimo_rotulo": f"{ultimo_rotulo:%Y-%m}",
        "n_treino": n,
        "primeiro_subtreino": sub,
        "n_atributos": len(ATRIBUTOS),
        "subtreino_por_atributo": sub / len(ATRIBUTOS),
    }


def calcular_exemplo_origem(serie: pd.Series, previsoes: pd.DataFrame) -> pd.DataFrame:
    """Monta o ``e3_t08``: alvo 2014-01, janelas expansiva e deslizante96, h = 6 (exemplo, origem 2013-07) e h ∈ {1, 12}.

    Asserts: em h = 6 o n de treino é 86 (expansiva) e 79 (deslizante96); em todas as
    linhas o n de treino é igual ao ``n_treino`` de Ridge e RF gravado em
    ``e3_previsoes.csv`` na mesma (janela, h, origem).
    """
    linhas = [linha_exemplo_origem(serie, j, h) for j in JANELAS for h in (H_EXEMPLO, *HORIZONTES_DOBRAS)]
    df = pd.DataFrame(linhas, columns=COLUNAS_T08)
    for _, r in df.iterrows():
        gravado = previsoes[
            (previsoes["janela"] == r["janela"]) & (previsoes["h"] == r["h"])
            & (previsoes["origem_m_t"] == r["origem_m_t"]) & (previsoes["modelo"].isin(MODELOS_ML))
        ]["n_treino"]
        assert len(gravado) == len(MODELOS_ML), f"Previsões de ML ausentes em {r['janela']} h={r['h']}"
        assert (gravado == r["n_treino"]).all(), f"n_treino diverge de e3_previsoes em {r['janela']} h={r['h']}"
        if r["h"] == H_EXEMPLO:
            assert r["origem_m_t"] == "2013-07" and r["n_treino"] == N_TREINO_EXEMPLO[r["janela"]]
    return df


# ------------------------------------------------------ e3_t10 (distribuição dos erros)
N_MAIORES = 5
COLUNAS_T10 = ["janela", "h", "modelo", "q50_abs", "q90_abs", "max_abs", "participacao_top5_eqm"]


def resumir_erros(erros: np.ndarray) -> dict:
    """Resume um vetor de erros: quantis 50% e 90% e máximo de |erro| e participação dos 5 maiores e² no EQM.

    ``participacao_top5_eqm = soma dos 5 maiores e² / soma de todos os e²`` (fração entre 0
    e 1; igual à razão das médias, pois o N é o mesmo). Quantis com a interpolação linear
    padrão do NumPy. Asserts: vetor finito com pelo menos 5 erros e EQM positivo.
    """
    e = np.asarray(erros, dtype=float)
    assert len(e) >= N_MAIORES and np.isfinite(e).all(), "Erros insuficientes ou não finitos"
    abs_e, quad = np.abs(e), e ** 2
    assert quad.sum() > 0
    return {
        "q50_abs": float(np.quantile(abs_e, 0.5)),
        "q90_abs": float(np.quantile(abs_e, 0.9)),
        "max_abs": float(abs_e.max()),
        "participacao_top5_eqm": float(np.sort(quad)[-N_MAIORES:].sum() / quad.sum()),
    }


def calcular_distribuicao_erros(previsoes: pd.DataFrame) -> pd.DataFrame:
    """Monta o ``e3_t10`` a partir de ``e3_previsoes.csv``: uma linha por (janela, h, modelo) nos 144 alvos comuns.

    Asserts: só o protocolo P3 e exatamente 144 previsões por grupo; o erro gravado é
    observado − previsto.
    """
    assert (previsoes["protocolo"] == "P3").all(), "e3_t10 usa só o protocolo P3"
    assert np.allclose(previsoes["erro"], previsoes["observado"] - previsoes["previsto"])
    linhas = []
    for (janela, h, modelo), g in previsoes.groupby(["janela", "h", "modelo"], sort=False):
        assert len(g) == 144, f"{janela} h={h} {modelo}: {len(g)} previsões (esperadas 144)"
        linhas.append({"janela": janela, "h": int(h), "modelo": modelo, **resumir_erros(g["erro"].to_numpy())})
    df = pd.DataFrame(linhas, columns=COLUNAS_T10)
    assert list(df.columns) == COLUNAS_T10
    return df
