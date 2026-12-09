"""Testes do Pedido EXT-1a (DEC-027 a): avaliação adicional DESCRITIVA de jan–out/2026.

Conferem o SHA-256 da extração de ``data/raw_extensao/``, as regras anti-vazamento da
DEC-014 nas origens m(t) = alvo − h, os 10 alvos 2026-01 a 2026-10, as 700 previsões sem
NaN, a consistência entre os erros e ``ext_t01_avaliacao_2026_jan_out.csv`` e a ausência de
colunas de Diebold-Mariano, p-valor ou Holm.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
ARQ_SCRIPT = RAIZ / "scripts" / "avaliar_2026_jan_out.py"
ARQ_PREV = RAIZ / "results" / "predictions" / "ext_avaliacao_2026_jan_out.csv"
ARQ_TAB = RAIZ / "results" / "tables" / "ext_t01_avaliacao_2026_jan_out.csv"
ARQ_PROSP = RAIZ / "results" / "predictions" / "e3_prospectiva_2026.csv"
ALVOS = [f"2026-{m:02d}" for m in range(1, 11)]


@pytest.fixture(scope="module")
def av():
    """Módulo ``scripts/avaliar_2026_jan_out.py`` importado pelo caminho."""
    spec = importlib.util.spec_from_file_location("avaliar_2026_jan_out", ARQ_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def serie(av):
    """Série 2005-01 a 2026-10 da extração versionada (SHA-256 conferido)."""
    return av.pp.carregar_serie_extensao(RAIZ)


@pytest.fixture(scope="module")
def prev():
    """Previsões gravadas da avaliação adicional."""
    return pd.read_csv(ARQ_PREV, dtype={"origem_m_t": str, "alvo": str})


@pytest.fixture(scope="module")
def tab():
    """Resumo descritivo gravado."""
    return pd.read_csv(ARQ_TAB)


# ================================================================ SHA-256 do bruto
def test_sha256_do_bruto_confere(av) -> None:
    """O bruto versionado tem o SHA-256 registrado em ``SHA256SUMS.txt`` e nos metadados."""
    conteudo, meta = av.pp.ler_extracao_verificada(RAIZ)
    assert meta["arquivo_bruto"] == "ipca_sidra_t1737_v63_raw_20261209.json"
    manifesto = dict(reversed(l.split(maxsplit=1)) for l in
                     (RAIZ / "data" / "raw_extensao" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines())
    assert av.pp.sha256(conteudo) == manifesto[meta["arquivo_bruto"]] == meta["sha256_bruto"]


def test_bruto_alterado_e_rejeitado(av, tmp_path) -> None:
    """Um byte a mais no bruto faz a leitura (e portanto a avaliação) falhar."""
    shutil.copytree(RAIZ / "data" / "raw_extensao", tmp_path / "data" / "raw_extensao")
    arq = tmp_path / "data" / "raw_extensao" / "ipca_sidra_t1737_v63_raw_20261209.json"
    arq.write_bytes(arq.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        av.pp.ler_extracao_verificada(tmp_path)


# ================================================================ anti-vazamento (DEC-014)
def test_anti_vazamento_em_todas_as_origens(av, serie) -> None:
    """Em cada (janela, h, origem), a série termina em m(t), o alvo fica fora e o treino do ML para em m(t)."""
    for janela in av.JANELAS:
        for h in av.HORIZONTES_P3:
            for m_t, alvo in av.origens_alvos(h):
                ate = av.serie_na_origem(serie, m_t)
                assert ate.index[-1] == m_t and alvo not in ate.index and alvo in serie.index
                av.conferir_origem(ate, m_t, h, janela)


def test_travas_recusam_vazamento(av, serie, prev) -> None:
    """Série além de 2026-10, origem fora da série ou ``origem_m_t`` ≠ alvo − h são recusados."""
    estendida = pd.concat([serie, pd.Series([0.3], index=[pd.Timestamp("2026-11-01")])]).asfreq("MS")
    with pytest.raises(AssertionError, match="posterior a 2026-10"):
        av.montar_avaliacao(estendida, pd.DataFrame())
    with pytest.raises(AssertionError, match="não termina na origem"):
        av.serie_na_origem(serie.loc[:"2025-06-01"], pd.Timestamp("2025-07-01"))
    with pytest.raises(AssertionError, match="vazamento"):  # série com o alvo 2026-04 dentro, origem 2026-03
        av.conferir_origem(serie.loc[:"2026-04-01"], pd.Timestamp("2026-03-01"), 1, "expansiva")
    errado = prev.copy()
    errado.loc[0, "origem_m_t"] = errado.loc[0, "alvo"]
    with pytest.raises(AssertionError, match="alvo − h"):
        av.conferir_avaliacao(errado, serie)


def test_busca_do_rf_numa_so_origem_por_h(av) -> None:
    """Pela regra de 12 origens da sequência de cada h, as 10 origens de cada h usam uma só busca do RF."""
    buscas = {h: {f"{av.pp.origem_busca_rf(h, m):%Y-%m}" for m, _ in av.origens_alvos(h)} for h in av.HORIZONTES_P3}
    assert buscas == {1: {"2025-12"}, 2: {"2025-11"}, 3: {"2025-10"}, 6: {"2025-07"}, 12: {"2025-01"}}


def test_rf_h1_usa_os_mesmos_parametros_da_prospectiva(prev) -> None:
    """Em h = 1 a busca (origem 2025-12) é a mesma da prospectiva: parâmetros iguais aos de ``e3_prospectiva_2026.csv``."""
    prosp = pd.read_csv(ARQ_PROSP)
    for janela in ("expansiva", "deslizante96"):
        a = set(prev.query("modelo == 'rf' and h == 1 and janela == @janela")["parametros"])
        b = set(prosp.query("modelo == 'rf' and h == 1 and janela == @janela")["parametros"])
        assert a == b and len(a) == 1


# ================================================================ alvos, linhas e esquema
def test_alvos_exatos_e_origens(av, prev) -> None:
    """Exatamente os 10 alvos 2026-01 a 2026-10 em cada (janela, h, modelo), com origem = alvo − h."""
    for (janela, h, modelo), g in prev.groupby(["janela", "h", "modelo"]):
        assert sorted(g["alvo"]) == ALVOS, (janela, h, modelo)
        esperadas = [f"{pd.Timestamp(a + '-01') - pd.DateOffset(months=int(h)):%Y-%m}" for a in g["alvo"]]
        assert list(g["origem_m_t"]) == esperadas
    assert [f"{a:%Y-%m}" for a in av.ALVOS] == ALVOS


def test_700_linhas_sem_nan_no_esquema(av, serie, prev) -> None:
    """700 linhas no esquema da Seção 9, sem NaN, protocolo ``P3_avaliacao_2026`` e observado igual à série."""
    from imecd.protocolo import COLUNAS_PREVISOES
    assert list(prev.columns) == COLUNAS_PREVISOES and len(prev) == 700
    assert not prev.isna().any().any()
    assert (prev["protocolo"] == "P3_avaliacao_2026").all()
    assert set(prev["modelo"]) == {"ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"}
    assert set(prev["janela"]) == {"expansiva", "deslizante96"} and set(prev["h"]) == {1, 2, 3, 6, 12}
    av.conferir_avaliacao(prev, serie)
    assert "\r" not in ARQ_PREV.read_text(encoding="utf-8")


def test_parametros_com_as_mesmas_chaves_do_p3(prev) -> None:
    """Nenhum hiperparâmetro novo: as chaves de ``parametros`` são as do P3 para cada modelo."""
    p3 = pd.read_csv(RAIZ / "results" / "predictions" / "e3_previsoes.csv")
    chaves_p3 = {m: set(json.loads(g["parametros"].iloc[0])) for m, g in p3.groupby("modelo")}
    for m, g in prev.groupby("modelo"):
        assert all(set(json.loads(p)) == chaves_p3[m] for p in g["parametros"]), m


def test_previsoes_reproduziveis(av, serie, prev) -> None:
    """Benchmarks, AR-sazonal e Ridge recalculados em todas as origens coincidem com o CSV."""
    for janela in av.JANELAS:
        for h in av.HORIZONTES_P3:
            for m_t, alvo in av.origens_alvos(h):
                ate = av.serie_na_origem(serie, m_t)
                g = prev[(prev["janela"] == janela) & (prev["h"] == h) & (prev["alvo"] == f"{alvo:%Y-%m}")].set_index("modelo")
                for modelo in av.BENCHMARKS:
                    p, n, _ = av.pp.prever_benchmark(ate, m_t, janela, modelo, h)
                    assert p == g.loc[modelo, "previsto"] and n == g.loc[modelo, "n_treino"]
                d, n, par = av.pp.prever_ar_sazonal(ate, m_t, janela, av.HORIZONTES_P3)
                assert abs(d[h] - g.loc["ar_sazonal", "previsto"]) < 1e-12 and par == g.loc["ar_sazonal", "parametros"]
                p, n, par = av.pp.prever_ml(ate, m_t, janela, "ridge", h)
                assert abs(p - g.loc["ridge", "previsto"]) < 1e-12 and n == g.loc["ridge", "n_treino"]


# ================================================================ resumo descritivo
def test_resumo_consistente_com_os_erros(av, prev, tab) -> None:
    """RMSE, MAE e razão sobre o ingênuo recalculados dos erros gravados (n_alvos = 10 em 70 linhas)."""
    assert list(tab.columns) == ["janela", "h", "modelo", "n_alvos", "RMSE", "MAE", "razao_RMSE_ingenuo"]
    assert len(tab) == 70 and (tab["n_alvos"] == 10).all()
    for r in tab.itertuples():
        e = prev.query("janela == @r.janela and h == @r.h and modelo == @r.modelo")["erro"].to_numpy(float)
        e_ing = prev.query("janela == @r.janela and h == @r.h and modelo == 'ingenuo'")["erro"].to_numpy(float)
        assert len(e) == 10
        assert math.isclose(r.RMSE, math.sqrt(np.mean(e ** 2)), rel_tol=0, abs_tol=1e-12)
        assert math.isclose(r.MAE, np.mean(np.abs(e)), rel_tol=0, abs_tol=1e-12)
        assert math.isclose(r.razao_RMSE_ingenuo, math.sqrt(np.mean(e ** 2)) / math.sqrt(np.mean(e_ing ** 2)),
                            rel_tol=0, abs_tol=1e-12)
    av.conferir_resumo(tab, prev)
    recalculado = av.resumir(prev)
    pd.testing.assert_frame_equal(recalculado, tab, check_exact=False, rtol=0, atol=1e-12)


def test_sem_colunas_de_dm_ou_holm(tab, prev) -> None:
    """Nenhuma coluna de Diebold-Mariano, p-valor ou Holm nas saídas (DEC-027 a: descritivo)."""
    for colunas in (tab.columns, prev.columns):
        for c in colunas:
            assert not any(t in c.lower() for t in ("dm", "holm", "p_valor", "pvalor", "p_principal", "p_holm"))


def test_docstrings_declaram_carater_descritivo(av) -> None:
    """O docstring declara que a avaliação é descritiva e NÃO mede o viés; sem termos proibidos no script."""
    doc = " ".join(av.__doc__.split())
    assert "DESCRITIVA e NÃO mede o viés pseudo-fora-da-amostra" in doc
    assert "jan–set/2026 estavam no período de avaliação do V6" in doc
    assert "publicados antes do desenho de 25/11/2026" in doc
    assert "Não há teste de Diebold-Mariano, correção de Holm nem veredito" in doc
    assert "Diebold-Mariano" in av.resumir.__doc__ and "Holm" in av.resumir.__doc__
    texto = ARQ_SCRIPT.read_text(encoding="utf-8").lower()
    for termo in ("vence", "melhor modelo", "2026 mede o viés"):
        assert termo not in texto, termo
