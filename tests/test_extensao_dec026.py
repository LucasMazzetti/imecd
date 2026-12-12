"""Testes do Pedido EXT-3 (DEC-026, DEC-029 e DEC-030): ``scripts/executar_extensao_dec026.py`` e suas 3 saídas.

Conferem: anti-vazamento (numa origem e h = 3, alterar dados posteriores à origem não muda
as previsões; assert que barra exógena posterior ao corte), igualdade exata do G0 com
``e3_previsoes.csv``, (p, sazonal) lidos só de ``e3_previsoes.csv`` (o script não reestima o
G0) e herdados pelo ARX, reprodução do ridge e do rf do P3 pelas
funções com colunas, contagem exata de pares (4 por célula em ``extensao``; 9 por
(janela, h) em ``extensao_secundaria``), recálculo independente de DM, Holm e vereditos
da DEC-016, ``ar_sazonal_direto`` fora dos testes, os dois alertas obrigatórios e LF.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQ_SCRIPT = RAIZ / "scripts" / "executar_extensao_dec026.py"
ORIGEM_TESTE = pd.Timestamp("2019-06-01")


@pytest.fixture(scope="module")
def ex():
    """Módulo ``scripts/executar_extensao_dec026.py`` importado pelo caminho."""
    spec = importlib.util.spec_from_file_location("executar_extensao_dec026", ARQ_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def y(ex):
    """IPCA do P3 (2005-01 a 2025-12) com SHA-256 conferido."""
    return ex.carregar_ipca(RAIZ)


@pytest.fixture(scope="module")
def exog(ex):
    """Exógenas da DEC-029 (brutos com SHA-256, CSV igual ao recalculado)."""
    return ex.ler_exogenas(RAIZ)


@pytest.fixture(scope="module")
def e3(ex):
    """``results/predictions/e3_previsoes.csv``."""
    return ex.ler_e3(RAIZ)


@pytest.fixture(scope="module")
def prev():
    """``results/predictions/ext_previsoes.csv`` gravado na rodada única."""
    return pd.read_csv(RAIZ / "results" / "predictions" / "ext_previsoes.csv",
                       dtype={"origem_m_t": str, "alvo": str, "parametros": str})


@pytest.fixture(scope="module")
def t02():
    """``results/tables/ext_t02_metricas_dec026.csv``."""
    return pd.read_csv(RAIZ / "results" / "tables" / "ext_t02_metricas_dec026.csv")


@pytest.fixture(scope="module")
def t03():
    """``results/tables/ext_t03_dm_holm_dec026.csv``."""
    return pd.read_csv(RAIZ / "results" / "tables" / "ext_t03_dm_holm_dec026.csv")


# ================================================================ conjuntos, funções auxiliares
def test_conjuntos_de_atributos(ex, exog) -> None:
    """G0 = 26 atributos do P3, G1 = 27 (+ Focus do h), G2 = 34 (+ as 7 da DEC-029); nada em nível bruto."""
    for h in (1, 2, 3, 6, 12):
        assert ex.atributos_conjunto("G0", h) == ex.ATRIBUTOS and len(ex.ATRIBUTOS) == 26
        assert ex.atributos_conjunto("G1", h) == ex.ATRIBUTOS + [f"focus_mediana_h{h}"]
        assert len(ex.atributos_conjunto("G2", h)) == 34
    assert ex.MACRO == ["selic_d1_pp", "selic_d12_pp", "cambio_dlog1", "cambio_dlog12", "epu_dlog1",
                        "epu_mm3_dlog1", "ibcbr_dlog12"]
    assert ex.px.colunas_em_nivel(ex.MACRO) == [] and set(ex.MACRO) <= set(exog.columns)
    with pytest.raises(ValueError):
        ex.exogenas_conjunto("G3", 1)


def test_funcoes_auxiliares(ex) -> None:
    """Busca do RF a cada 12 origens, 1º sub-treino, regressores do ARX e gravação que recusa sobrescrever."""
    assert [ex.origem_busca_rf(i) for i in (0, 11, 12, 143)] == [0, 0, 12, 132]
    assert ex.primeiro_subtreino(108, 1) == 72 and ex.primeiro_subtreino(73, 12) == 26
    assert ex.colunas_arx(2, False, []) == ["lag_1", "lag_2"]
    assert ex.colunas_arx(1, True, ["x"]) == ["lag_1"] + [f"mes_alvo_{m:02d}" for m in range(2, 13)] + ["x"]


def test_gravar_csv_lf_e_recusa_sobrescrever(ex, tmp_path) -> None:
    """``gravar_csv`` grava em LF e não sobrescreve arquivo existente."""
    arq = tmp_path / "a.csv"
    ex.gravar_csv(pd.DataFrame({"x": [1, 2]}), arq)
    assert arq.read_bytes() == b"x\n1\n2\n"
    with pytest.raises(FileExistsError):
        ex.gravar_csv(pd.DataFrame({"x": [3]}), arq)


def test_alertas_funcao(ex) -> None:
    """Alerta (i) em h = 1 com Focus (G1, G2 ou Focus puro); alerta (ii) com G2; G0 sem alerta."""
    assert ex.alertas(1, {"G1"}) == ex.ALERTA_FOCUS_H1
    assert ex.alertas(1, {"Focus", "G0"}) == ex.ALERTA_FOCUS_H1
    assert ex.alertas(1, {"G2"}) == f"{ex.ALERTA_FOCUS_H1}; {ex.ALERTA_SAFRA}"
    assert ex.alertas(3, {"G2"}) == ex.ALERTA_SAFRA
    assert ex.alertas(3, {"G1", "G0"}) == ex.SEM_ALERTA == ex.alertas(1, {"G0"})


def test_veredito_dec016_regra(ex) -> None:
    """Regra literal da DEC-016 para A×B (razão RMSE A/B e p de Holm), sem termos proibidos."""
    v = ex.veredito_dec016
    assert v(0.9, 0.9, 0.01, "a", "b") == "a supera b"
    assert v(1.1, 1.2, 0.01, "a", "b") == "b supera a"
    assert v(0.9, 1.1, 0.01, "a", "b").startswith("MAE e RMSE divergem")
    assert v(0.9, 0.9, 0.05, "a", "b") == v(1.3, 1.3, 0.2, "a", "b") == "sem evidência de diferença"
    assert v(0.9, 0.9, float("nan"), "a", "b") == "comparação não aplicável"


# ================================================================ anti-vazamento
def _perturbar_futuro(ex, y, exog, m_t):
    """Cópias de y e das exógenas com todos os valores posteriores a m(t) trocados (dados futuros)."""
    y2 = y.copy()
    y2.loc[y2.index > m_t] = 9.9
    ex2 = exog.copy()
    valores = [c for c in ex2.columns if c.startswith("focus_h")] + ex.MACRO
    ex2.loc[ex2.index > m_t, valores] = 99.0
    return y2, ex2


@pytest.mark.parametrize("janela", ["expansiva", "deslizante96"])
def test_dados_futuros_nao_mudam_a_previsao(ex, y, exog, e3, janela) -> None:
    """Só na origem 2019-06, h = 3 e na ``janela`` do parâmetro: trocar o IPCA e as exógenas (Focus e as 7 da
    DEC-029) posteriores a m(t) não muda as previsões de ar_sazonal_direto (G0), arx (G1), arx (G2), ridge (G2),
    lasso (G2) e rf (G2), nem a busca de hiperparâmetros do rf (G2) feita nessa origem."""
    h, m_t = 3, ORIGEM_TESTE
    par = ex.parametros_ar_g0(e3)[(janela, f"{m_t:%Y-%m}")]
    y2, exog2 = _perturbar_futuro(ex, y, exog, m_t)
    base, base2 = ex.montar_base(y, exog, h), ex.montar_base(y2, exog2, h)
    assert not base.drop(columns=["data_alvo"]).equals(base2.drop(columns=["data_alvo"]))
    casos = [("G0", ex.MODELO_AR_DIRETO), ("G1", "arx"), ("G2", "arx"), ("G2", "ridge"), ("G2", "lasso")]
    for conjunto, modelo in casos:
        a = ex.prever_origem(base, janela, h, conjunto, modelo, m_t, par)
        b = ex.prever_origem(base2, janela, h, conjunto, modelo, m_t, par)
        assert a == b, (conjunto, modelo)
    cols = ex.atributos_conjunto("G2", h)
    tr, _ = ex.treino_teste(base, m_t, h, janela, cols)
    tr2, _ = ex.treino_teste(base2, m_t, h, janela, cols)
    params, params2 = ex.escolher_params_rf_colunas(tr, cols, h), ex.escolher_params_rf_colunas(tr2, cols, h)
    assert params == params2
    assert ex.prever_origem(base, janela, h, "G2", "rf", m_t, par, params) == \
        ex.prever_origem(base2, janela, h, "G2", "rf", m_t, par, params2)


def test_assert_barra_exogena_posterior_ao_corte(ex, y, exog) -> None:
    """Uma linha de treino com coleta do Focus depois do dia 14 de m(t)+1 faz o assert falhar."""
    h, m_t = 3, ORIGEM_TESTE
    base = ex.montar_base(y, exog, h)
    ex.treino_teste(base, m_t, h, "expansiva", ex.atributos_conjunto("G1", h))
    base.loc[m_t - pd.DateOffset(months=h), "coleta_focus"] = ex.px.corte(m_t) + pd.Timedelta(days=1)
    with pytest.raises(AssertionError, match="posterior ao corte"):
        ex.treino_teste(base, m_t, h, "expansiva", ex.atributos_conjunto("G1", h))


# ================================================================ G0, herança e reprodução
def test_g0_identico_ao_e3(ex, prev, e3) -> None:
    """ar_sazonal, ridge e rf do G0 são cópia exata de ``e3_previsoes.csv`` (144 alvos × 2 janelas × 5 h cada)."""
    g0 = prev[(prev["conjunto"] == "G0") & prev["modelo"].isin(["ar_sazonal", "ridge", "rf"])]
    assert len(g0) == 3 * 144 * 10
    ex.conferir_g0(prev, e3)
    m = g0.merge(e3, on=["janela", "h", "modelo", "origem_m_t"], suffixes=("", "_e3"))
    assert len(m) == len(g0)
    for c in ("alvo", "observado", "previsto", "erro", "n_treino", "parametros"):
        assert (m[c] == m[f"{c}_e3"]).all(), c
    errado = prev.copy()
    errado.loc[errado.index[(errado["conjunto"] == "G0") & (errado["modelo"] == "rf")][0], "previsto"] += 1e-9
    with pytest.raises(AssertionError, match="G0 difere"):
        ex.conferir_g0(errado, e3)


def test_heranca_de_p_e_sazonal(ex, prev, e3) -> None:
    """arx (G1, G2) e ar_sazonal_direto (G0) gravados usam o (p, sazonal) lido de ``e3_previsoes.csv`` na mesma (janela, origem)."""
    par = ex.parametros_ar_g0(e3)
    herdados = prev[prev["modelo"].isin(["arx", "ar_sazonal_direto"])]
    assert len(herdados) == 3 * 144 * 10
    for _, r in herdados.iterrows():
        d = json.loads(r["parametros"])
        assert (d["p"], d["sazonal"]) == par[(r["janela"], r["origem_m_t"])]
        assert d["n_exogenas"] == {"G0": 0, "G1": 1, "G2": 8}[r["conjunto"]]


def test_p_e_sazonal_lidos_so_de_e3_previsoes(ex, e3) -> None:
    """``parametros_ar_g0`` devolve exatamente o (p, sazonal) da coluna ``parametros`` do ``ar_sazonal`` em
    ``e3_previsoes.csv`` (155 origens por janela) e falha se faltar linha, se o formato for inválido ou se
    (p, sazonal) mudar entre os h de uma mesma (janela, origem)."""
    par = ex.parametros_ar_g0(e3)
    ar = e3[e3["modelo"] == "ar_sazonal"]
    assert len(par) == 2 * 155
    for _, r in ar.iterrows():
        d = json.loads(r["parametros"])
        assert par[(r["janela"], r["origem_m_t"])] == (d["p"], d["sazonal"])
    i = ar.index[(ar["janela"] == "expansiva") & (ar["h"] == 3) & (ar["origem_m_t"] == "2019-06")][0]
    with pytest.raises(AssertionError, match="ausente ou repetido"):
        ex.parametros_ar_g0(e3.drop(index=i))
    for texto, msg in (('{"p":1}', "parametros inválido"), ('{"p":0,"sazonal":true}', "p inválido"),
                       ('{"p":true,"sazonal":true}', "p inválido"), ('{"p":2,"sazonal":1}', "sazonal inválido")):
        errado = e3.copy()
        errado.loc[i, "parametros"] = texto
        with pytest.raises(AssertionError, match=msg):
            ex.parametros_ar_g0(errado)
    errado = e3.copy()
    p, s = json.loads(e3.loc[i, "parametros"]).values()
    errado.loc[i, "parametros"] = json.dumps({"p": 6 if p != 6 else 5, "sazonal": s}, separators=(",", ":"))
    with pytest.raises(AssertionError, match="diferentes entre os h"):
        ex.parametros_ar_g0(errado)


def test_script_nao_reestima_o_g0() -> None:
    """O script não importa nem chama ``estimar_ar_sazonal_origem`` (nem outra função de ``imecd.econometria``):
    o G0 e o (p, sazonal) vêm só de ``results/predictions/e3_previsoes.csv`` (DEC-030)."""
    import ast
    arvore = ast.parse(ARQ_SCRIPT.read_text(encoding="utf-8"))
    nomes = {n.id for n in ast.walk(arvore) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(arvore) if isinstance(n, ast.Attribute)}
    importados = set()
    for n in ast.walk(arvore):
        if isinstance(n, ast.ImportFrom):
            importados |= {f"{n.module}.{a.name}" for a in n.names} | {n.module}
        elif isinstance(n, ast.Import):
            importados |= {a.name for a in n.names}
    assert "estimar_ar_sazonal_origem" not in nomes and "conferir_ar_sazonal_g0" not in nomes
    assert not any(i.startswith("imecd.econometria") for i in importados)
    assert "estimar_ar_sazonal_origem" not in ARQ_SCRIPT.read_text(encoding="utf-8")
    assert 'ARQ_E3 = Path("results") / "predictions" / "e3_previsoes.csv"' in ARQ_SCRIPT.read_text(encoding="utf-8")


@pytest.mark.parametrize("janela, h, i", [("expansiva", 3, 5), ("deslizante96", 12, 24)])
def test_ml_com_colunas_reproduz_o_p3(ex, y, e3, janela, h, i) -> None:
    """Com os 26 atributos, ``prever_ridge_colunas`` e o RF com colunas reproduzem exatamente ridge e rf do P3."""
    from imecd.protocolo import gerar_origens_alvos, linha_teste, treino_ml
    tab = gerar_origens_alvos("P3", h)
    m_t, m0 = tab["origem_m_t"].iloc[i], tab["origem_m_t"].iloc[ex.origem_busca_rf(i)]
    base = ex.construir_atributos(y, h)
    tr, te = treino_ml(base, m_t, h, janela), linha_teste(base, m_t, h)
    g = e3[(e3["janela"] == janela) & (e3["h"] == h) & (e3["origem_m_t"] == f"{m_t:%Y-%m}")].set_index("modelo")
    assert ex.prever_ridge_colunas(tr, te, ex.ATRIBUTOS, h)[0] == g.loc["ridge", "previsto"]
    params = ex.escolher_params_rf_colunas(treino_ml(base, m0, h, janela), ex.ATRIBUTOS, h)
    assert ex.parametros_rf_json(params) == g.loc["rf", "parametros"]
    assert ex.prever_rf_colunas(tr, te, ex.ATRIBUTOS, params) == g.loc["rf", "previsto"]


@pytest.mark.parametrize("janela, h, i", [("expansiva", 1, 0), ("deslizante96", 6, 77)])
def test_previsoes_gravadas_sao_reproduzidas(ex, y, exog, e3, prev, janela, h, i) -> None:
    """Recalcular arx, ridge, lasso, rf (G1 e G2), ar_sazonal_direto e Focus numa origem dá exatamente o gravado."""
    from imecd.protocolo import gerar_origens_alvos
    tab = gerar_origens_alvos("P3", h)
    m_t, m0 = tab["origem_m_t"].iloc[i], tab["origem_m_t"].iloc[ex.origem_busca_rf(i)]
    base = ex.montar_base(y, exog, h)
    par = ex.parametros_ar_g0(e3)[(janela, f"{m_t:%Y-%m}")]
    gravado = prev[(prev["janela"] == janela) & (prev["h"] == h) & (prev["origem_m_t"] == f"{m_t:%Y-%m}")]
    gravado = gravado.set_index(["conjunto", "modelo"])
    casos = [("G0", "ar_sazonal_direto")] + [(c, m) for c in ("G1", "G2") for m in ("arx", "ridge", "lasso", "rf")]
    for conjunto, modelo in casos:
        prf = None
        if modelo == "rf":
            cols = ex.atributos_conjunto(conjunto, h)
            prf = ex.escolher_params_rf_colunas(ex.treino_teste(base, m0, h, janela, cols)[0], cols, h)
        previsto, n, parametros = ex.prever_origem(base, janela, h, conjunto, modelo, m_t, par, prf)
        r = gravado.loc[(conjunto, modelo)]
        assert (previsto, n, parametros) == (r["previsto"], r["n_treino"], r["parametros"]), (conjunto, modelo)
    assert gravado.loc[("Focus", "focus"), "previsto"] == exog.loc[m_t, f"focus_h{h}"]


def test_estrutura_das_previsoes(ex, prev, y) -> None:
    """13 (conjunto, modelo) × 144 alvos × 2 janelas × 5 h, sem NaN, mesmos alvos em todos os modelos; LASSO só em G1/G2."""
    assert len(prev) == 13 * 144 * 10
    ex.conferir_previsoes(prev, y, 144)
    assert set(prev.loc[prev["modelo"] == "lasso", "conjunto"]) == {"G1", "G2"}
    assert set(prev["protocolo"]) == {"EXT_DEC026"}


# ================================================================ métricas, pares, DM, Holm e veredito
def _dm_independente(ea: np.ndarray, eb: np.ndarray, h: int) -> tuple[float, float]:
    """DM-HLN escrito de novo (perda quadrática, divisor T, autocovariâncias até h−1, Bartlett se var ≤ 0)."""
    d = ea ** 2 - eb ** 2
    T = len(d)
    u = d - d.mean()
    gama = [float(np.dot(u[k:], u[:T - k]) / T) for k in range(h)]
    var = gama[0] + 2 * sum(gama[1:])
    if var <= 0:
        var = gama[0] + 2 * sum((1 - k / h) * gama[k] for k in range(1, h))
    estat = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T) * d.mean() / np.sqrt(var / T)
    return float(estat), float(2 * stats.t.sf(abs(estat), df=T - 1))


def _holm_independente(p: list[float]) -> list[float]:
    """Holm escrito de novo (sem NaN): i-ésimo menor × (m − i), máximo acumulado, teto 1."""
    ordem = sorted(range(len(p)), key=lambda k: p[k])
    saida, acum = [0.0] * len(p), 0.0
    for i, k in enumerate(ordem):
        acum = max(acum, (len(p) - i) * p[k])
        saida[k] = min(1.0, acum)
    return saida


def test_contagem_exata_de_pares(t03) -> None:
    """``extensao``: 4 pares em cada uma das 20 células (janela, h, conjunto); ``extensao_secundaria``: 9 por (janela, h)."""
    ext = t03[t03["familia"] == "extensao"]
    sec = t03[t03["familia"] == "extensao_secundaria"]
    assert set(t03["familia"]) == {"extensao", "extensao_secundaria"} and len(ext) == 80 and len(sec) == 90
    for (janela, h, conj), g in ext.groupby(["janela", "h", "conjunto_A"]):
        assert g["celula_holm"].nunique() == 1 and len(g) == 4
        assert set(zip(g["modelo_A"], g["conjunto_A"], g["modelo_B"], g["conjunto_B"])) == {
            ("ridge", conj, "arx", conj), ("lasso", conj, "arx", conj), ("rf", conj, "arx", conj),
            ("arx", conj, "ar_sazonal", "G0")}
    for _, g in sec.groupby(["janela", "h"]):
        assert g["celula_holm"].nunique() == 1 and len(g) == 9
        assert set(zip(g["modelo_A"], g["conjunto_A"], g["modelo_B"], g["conjunto_B"])) == {
            ("focus", "Focus", "ar_sazonal", "G0")} | {
            (m, c, "focus", "Focus") for c in ("G1", "G2") for m in ("arx", "ridge", "lasso", "rf")}
    assert t03.groupby("celula_holm").ngroups == 20 + 10


def test_dm_holm_e_veredito_recalculados(ex, prev, t03) -> None:
    """DM, p bruto, Holm por célula, razões e veredito DEC-016 de ``ext_t03`` conferem com um cálculo independente."""
    def erros(r, lado):
        g = prev[(prev["janela"] == r["janela"]) & (prev["h"] == r["h"]) & (prev["conjunto"] == r[f"conjunto_{lado}"])
                 & (prev["modelo"] == r[f"modelo_{lado}"])].sort_values("alvo")
        return g["erro"].to_numpy(dtype=float)

    for _, g in t03.groupby("celula_holm"):
        p_brutos = []
        for _, r in g.iterrows():
            ea, eb = erros(r, "A"), erros(r, "B")
            assert len(ea) == len(eb) == r["N"] == 144
            estat, p = _dm_independente(ea, eb, int(r["h"]))
            assert abs(estat - r["dm_hln"]) < 1e-9 and abs(p - r["p_bruto"]) < 1e-10
            assert abs(np.sqrt((ea ** 2).mean() / (eb ** 2).mean()) - r["razao_rmse"]) < 1e-12
            assert abs(np.abs(ea).mean() / np.abs(eb).mean() - r["razao_mae"]) < 1e-12
            p_brutos.append(p)
        for (_, r), ph in zip(g.iterrows(), _holm_independente(p_brutos)):
            assert abs(ph - r["p_holm"]) < 1e-10
            rr, rm = r["razao_rmse"], r["razao_mae"]
            a, b = f"{r['modelo_A']}({r['conjunto_A']})", f"{r['modelo_B']}({r['conjunto_B']})"
            if ph < 0.05 and (rr - 1) * (rm - 1) < 0:
                esperado = "MAE e RMSE divergem: relatar as duas métricas, sem veredito de superioridade"
            elif ph < 0.05 and rr < 1:
                esperado = f"{a} supera {b}"
            elif ph < 0.05 and rr > 1:
                esperado = f"{b} supera {a}"
            else:
                esperado = "sem evidência de diferença"
            assert r["veredito"] == esperado


def test_metricas_recalculadas(prev, t02) -> None:
    """``ext_t02``: 13 linhas por (janela, h) com N = 144; MAE, RMSE, viés, ``RMSE_rel_ar`` e ``MAE_rel_ar``
    (razões ao ar_sazonal do G0) recalculados das previsões gravadas, com diferença < 1e-12."""
    assert len(t02) == 13 * 10 and (t02["N"] == 144).all()
    for _, r in t02.iterrows():
        bloco = prev[(prev["janela"] == r["janela"]) & (prev["h"] == r["h"])]
        e = bloco[(bloco["conjunto"] == r["conjunto"]) & (bloco["modelo"] == r["modelo"])]["erro"].to_numpy()
        ar = bloco[(bloco["conjunto"] == "G0") & (bloco["modelo"] == "ar_sazonal")]["erro"].to_numpy()
        assert abs(np.sqrt((e ** 2).mean()) - r["RMSE"]) < 1e-12 and abs(np.abs(e).mean() - r["MAE"]) < 1e-12
        assert abs(e.mean() - r["vies"]) < 1e-12
        assert abs(np.sqrt((e ** 2).mean()) / np.sqrt((ar ** 2).mean()) - r["RMSE_rel_ar"]) < 1e-12
        assert abs(np.abs(e).mean() / np.abs(ar).mean() - r["MAE_rel_ar"]) < 1e-12


def test_ar_sazonal_direto_fora_dos_testes(t02, t03) -> None:
    """O ``ar_sazonal_direto`` (referência descritiva) está nas métricas e em nenhum par de DM/Holm."""
    assert "ar_sazonal_direto" not in set(t03["modelo_A"]) | set(t03["modelo_B"])
    linhas = t02[t02["modelo"] == "ar_sazonal_direto"]
    assert len(linhas) == 10 and (linhas["conjunto"] == "G0").all()
    assert linhas["papel"].str.contains("fora dos testes").all()


def test_alertas_obrigatorios(ex, t02, t03) -> None:
    """Os dois alertas estão no docstring do script e nas linhas das tabelas a que se aplicam."""
    doc = ex.__doc__
    assert "quase um *nowcast*" in doc and "safra única de 2026-11-02" in doc
    for df, conj in ((t02, lambda r: {r["conjunto"]}), (t03, lambda r: {r["conjunto_A"], r["conjunto_B"]})):
        for _, r in df.iterrows():
            c = conj(r)
            assert (ex.ALERTA_FOCUS_H1 in r["alertas"]) == (r["h"] == 1 and bool(c & {"G1", "G2", "Focus"}))
            assert (ex.ALERTA_SAFRA in r["alertas"]) == ("G2" in c)
            assert (r["alertas"] == ex.SEM_ALERTA) == (ex.ALERTA_FOCUS_H1 not in r["alertas"]
                                                        and ex.ALERTA_SAFRA not in r["alertas"])
    assert (t02.loc[t02["h"] == 1, "alertas"] != ex.SEM_ALERTA).sum() == 2 * 9  # G1 e G2 (4 cada) + Focus


def test_lf_e_sem_termos_proibidos() -> None:
    """As 3 saídas estão em LF (sem CR) e não usam "vence", "melhor modelo" nem linguagem causal."""
    for arq in ("results/predictions/ext_previsoes.csv", "results/tables/ext_t02_metricas_dec026.csv",
                "results/tables/ext_t03_dm_holm_dec026.csv"):
        texto = (RAIZ / arq).read_bytes()
        assert b"\r" not in texto and texto.endswith(b"\n"), arq
        minusculo = texto.decode("utf-8").lower()
        for termo in ("vence", "melhor modelo", "causa"):
            assert termo not in minusculo, (arq, termo)
