"""Testes dos diagnósticos descritivos do Pedido 2 (``e3_t08``, ``e3_t09`` e ``e3_t10``).

Cobrem as contas com exemplos feitos à mão, a reprodução dos R² da Semana 10, os
tamanhos de treino do protocolo (86/79 em h = 6; primeiro sub-treino 27/26 em h = 12),
a regra anti-vazamento (último rótulo ≤ m(t)) e a reprodução byte a byte dos três CSVs
gravados, sem alterar nenhum outro arquivo de ``results/``.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imecd.dados import carregar_ipca
from imecd.diagnosticos import (
    COLUNAS_T08,
    COLUNAS_T09,
    COLUNAS_T10,
    calcular_distribuicao_erros,
    calcular_exemplo_origem,
    calcular_sazonalidade,
    conferir_r2_semana10,
    decompor_sazonalidade,
    linha_exemplo_origem,
    primeiro_subtreino,
    regressao_dummies_mensais,
    resumir_erros,
)

RAIZ = Path(__file__).resolve().parents[1]
TAB = RAIZ / "results" / "tables"
PREV = RAIZ / "results" / "predictions" / "e3_previsoes.csv"
T02 = RAIZ / "results" / "semana10" / "t02_teste_sazonalidade.csv"
DTYPES = {"origem_m_t": str, "alvo": str, "parametros": str}
NOVOS = ("e3_t08_exemplo_origem_h6.csv", "e3_t09_sazonalidade.csv", "e3_t10_distribuicao_erros.csv")


@pytest.fixture(scope="module")
def serie() -> pd.Series:
    """Série oficial do IPCA (2005-01 a 2025-12), com conferência de SHA-256."""
    return carregar_ipca(RAIZ)


@pytest.fixture(scope="module")
def previsoes() -> pd.DataFrame:
    """Previsões gravadas do protocolo P3."""
    return pd.read_csv(PREV, dtype=DTYPES)


@pytest.fixture(scope="module")
def script():
    """Carrega ``scripts/gerar_diagnosticos_pedido2.py`` como módulo."""
    spec = importlib.util.spec_from_file_location("gerar_p2", RAIZ / "scripts" / "gerar_diagnosticos_pedido2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------- e3_t09
def _serie_sazonal_exata(anos: int = 4) -> pd.Series:
    """Série sintética = efeito do mês + ruído fixo de média zero em cada mês (decomposição conhecida)."""
    idx = pd.date_range("2001-01-01", periods=12 * anos, freq="MS")
    efeito = np.arange(12, dtype=float) / 10           # médias mensais 0,0 … 1,1
    ruido = np.tile([0.2, -0.2, 0.1, -0.1][:anos], (12, 1)).T.ravel()  # média zero dentro de cada mês
    return pd.Series(efeito[idx.month - 1] + ruido, index=idx)


def test_decomposicao_com_conta_a_mao() -> None:
    """Numa série com efeitos mensais e ruído conhecidos, as variâncias e amplitudes saem das fórmulas da v1.2."""
    s = _serie_sazonal_exata()
    n = len(s)
    linha = decompor_sazonalidade(s, "teste")
    sq_entre = 4 * float(((np.arange(12) / 10 - np.arange(12).mean() / 10) ** 2).sum())
    sq_dentro = 12 * (0.04 + 0.04 + 0.01 + 0.01)
    s2 = sq_dentro / (n - 12)
    assert linha["n"] == 48 and linha["E_R2_H0"] == pytest.approx(11 / 47)
    assert linha["var_total"] == pytest.approx((sq_entre + sq_dentro) / n)
    assert linha["s2_dentro"] == pytest.approx(s2)
    assert linha["var_entre_bruta"] == pytest.approx(sq_entre / n)
    assert linha["var_entre_corrigida"] == pytest.approx(sq_entre / n - 11 * s2 / n)
    assert linha["R2"] == pytest.approx(sq_entre / (sq_entre + sq_dentro))
    assert linha["amplitude_medias"] == pytest.approx(1.1) and linha["amplitude_medianas"] == pytest.approx(1.1)


def test_regressao_exige_os_12_meses() -> None:
    """Um recorte sem os 12 meses do calendário não gera as 11 dummies e é recusado."""
    s = _serie_sazonal_exata().iloc[:11]
    with pytest.raises(AssertionError):
        regressao_dummies_mensais(s)


def test_t09_reproduz_r2_e_f_da_semana10(serie) -> None:
    """Os R² de 2005-2012 e 2013-2025 batem com o t02 da Semana 10 (0,3598 e 0,1799) e só há os 3 recortes grandes."""
    t09 = calcular_sazonalidade(serie)
    conferir_r2_semana10(t09, T02)
    assert list(t09.columns) == COLUNAS_T09
    assert t09["recorte"].tolist() == ["2005-2012", "2013-2025", "2014-2025"]
    assert t09["n"].tolist() == [96, 156, 144]
    assert round(t09.loc[0, "R2"], 4) == 0.3598 and round(t09.loc[1, "R2"], 4) == 0.1799
    assert np.allclose(t09["R2"], t09["var_entre_bruta"] / t09["var_total"])
    assert np.allclose(t09["E_R2_H0"], 11 / (t09["n"] - 1))


def test_conferencia_da_semana10_falha_se_r2_divergir(serie, tmp_path: Path) -> None:
    """Se o R² gravado na Semana 10 fosse outro, o assert dispara (não há tolerância folgada)."""
    t02 = pd.read_csv(T02)
    t02.loc[t02["amostra"] == "Treino inicial 2005–2012", "R² das dummies"] = 0.3597
    t02.to_csv(tmp_path / "t02.csv", index=False)
    with pytest.raises(AssertionError):
        conferir_r2_semana10(calcular_sazonalidade(serie), tmp_path / "t02.csv")


def test_recorte_incompleto_e_recusado(serie) -> None:
    """Um recorte que ultrapassa a série (2026) é recusado em vez de calculado com menos meses."""
    with pytest.raises(AssertionError):
        calcular_sazonalidade(serie, {"2020-2026": ("2020-01-01", "2026-12-01")})


# ------------------------------------------------------------------------- e3_t08
@pytest.mark.parametrize("n, h, esperado", [(86, 6, 45), (74, 12, 27), (73, 12, 26), (96, 1, 60)])
def test_primeiro_subtreino(n: int, h: int, esperado: int) -> None:
    """Primeiro sub-treino do TimeSeriesSplit(3, 12, gap = h − 1) = n − 36 − (h − 1)."""
    assert primeiro_subtreino(n, h) == esperado


def test_exemplo_h6_tem_86_e_79_e_nao_vaza(serie) -> None:
    """Origem 2013-07, alvo 2014-01: n de treino 86 (expansiva) e 79 (deslizante96); último rótulo = m(t)."""
    for janela, n in (("expansiva", 86), ("deslizante96", 79)):
        linha = linha_exemplo_origem(serie, janela, 6)
        assert linha["origem_m_t"] == "2013-07" and linha["alvo"] == "2014-01"
        assert linha["n_treino"] == n and linha["papel"] == "exemplo_origem"
        assert linha["ultimo_m_s_treino"] == "2013-01" and linha["mes_ultimo_rotulo"] == "2013-07"
    assert linha_exemplo_origem(serie, "expansiva", 6)["primeiro_m_s_treino"] == "2005-12"


def test_t08_completo_e_coerente_com_previsoes(serie, previsoes) -> None:
    """O e3_t08 tem 2 janelas × h ∈ {6, 1, 12}; em h = 12 o primeiro sub-treino fica em 27 e 26 para 26 atributos."""
    t08 = calcular_exemplo_origem(serie, previsoes)
    assert list(t08.columns) == COLUNAS_T08 and len(t08) == 6
    h12 = t08[t08["h"] == 12].set_index("janela")
    assert h12.loc["expansiva", "primeiro_subtreino"] == 27
    assert h12.loc["deslizante96", "primeiro_subtreino"] == 26
    assert (t08["n_atributos"] == 26).all()
    assert (pd.to_datetime(t08["mes_ultimo_rotulo"]) <= pd.to_datetime(t08["origem_m_t"])).all()


def test_t08_recusa_n_treino_divergente(serie, previsoes) -> None:
    """Se o n_treino gravado divergisse do protocolo, o assert dispara."""
    alterado = previsoes.copy()
    alvo = (alterado["janela"] == "expansiva") & (alterado["h"] == 6) & (alterado["origem_m_t"] == "2013-07")
    alterado.loc[alvo & (alterado["modelo"] == "ridge"), "n_treino"] = 85
    with pytest.raises(AssertionError):
        calcular_exemplo_origem(serie, alterado)


# ------------------------------------------------------------------------- e3_t10
def test_resumir_erros_com_conta_a_mao() -> None:
    """Erros 1…10: mediana 5,5; q90 9,1; máximo 10; top-5 = (36+…+100)/385."""
    r = resumir_erros(np.array([-1, 2, -3, 4, -5, 6, -7, 8, -9, 10], dtype=float))
    assert r["q50_abs"] == pytest.approx(5.5) and r["q90_abs"] == pytest.approx(9.1)
    assert r["max_abs"] == 10
    assert r["participacao_top5_eqm"] == pytest.approx((36 + 49 + 64 + 81 + 100) / 385)


def test_resumir_erros_recusa_vetor_curto_ou_nao_finito() -> None:
    """Menos de 5 erros ou erros não finitos são recusados."""
    with pytest.raises(AssertionError):
        resumir_erros(np.array([1.0, 2.0]))
    with pytest.raises(AssertionError):
        resumir_erros(np.array([1.0, 2.0, 3.0, 4.0, np.nan]))


def test_t10_cobre_todos_os_grupos(previsoes) -> None:
    """70 linhas (2 janelas × 5 h × 7 modelos), participação entre 5/144 e 1 e quantis ordenados."""
    t10 = calcular_distribuicao_erros(previsoes)
    assert list(t10.columns) == COLUNAS_T10 and len(t10) == 70
    assert not t10.duplicated(["janela", "h", "modelo"]).any()
    assert ((t10["participacao_top5_eqm"] >= 5 / 144) & (t10["participacao_top5_eqm"] <= 1)).all()
    assert ((t10["q50_abs"] <= t10["q90_abs"]) & (t10["q90_abs"] <= t10["max_abs"])).all()


def test_t10_recusa_grupo_incompleto(previsoes) -> None:
    """Um grupo com menos de 144 previsões é recusado."""
    with pytest.raises(AssertionError):
        calcular_distribuicao_erros(previsoes.iloc[1:])


# ------------------------------------------------------------------------- script
def test_csvs_gravados_reproduzem(script, tmp_path: Path) -> None:
    """Rodar o script numa cópia mínima do repositório gera os 3 CSVs idênticos aos versionados e não toca nos demais."""
    shutil.copytree(RAIZ / "data" / "raw", tmp_path / "data" / "raw")
    for rel in ("results/predictions/e3_previsoes.csv", "results/semana10/t02_teste_sazonalidade.csv",
                "results/tables/e3_t01_metricas.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAIZ / rel, tmp_path / rel)
    antes = script.hashes_results(tmp_path, set())
    tabelas = script.gerar(tmp_path, informar=lambda *_: None)
    assert sorted(tabelas) == sorted(NOVOS)
    for nome in NOVOS:
        assert (tmp_path / "results" / "tables" / nome).read_bytes() == (TAB / nome).read_bytes(), nome
    depois = script.hashes_results(tmp_path, {Path("results/tables") / n for n in NOVOS})
    assert depois == antes


def test_main_existe_e_devolve_inteiro(script) -> None:
    """O script expõe ``main`` (ponto de entrada) e ``hashes_results`` ignora os caminhos pedidos."""
    assert callable(script.main)
    todos = script.hashes_results(RAIZ, set())
    sem = script.hashes_results(RAIZ, {Path("results/tables/e3_t01_metricas.csv")})
    assert "results/tables/e3_t01_metricas.csv" in todos and "results/tables/e3_t01_metricas.csv" not in sem
