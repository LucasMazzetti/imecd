"""Testes dos diagnósticos do WP-09 (``e3_t03`` a ``e3_t07``).

Cobrem o esquema e a coerência das tabelas gravadas, a reprodução das previsões
gravadas de Ridge e RF nas origens de janeiro, a regra anti-vazamento da importância por
permutação (calculada só no treino: alterar a linha de teste ou meses posteriores à
origem não muda nada) e o indicador de extrapolação do ``e3_t06``.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imecd.atributos import ATRIBUTOS, COLUNA_ALVO, construir_atributos
from imecd.avaliacao import (
    COLUNAS_INTERVALO,
    COLUNAS_T03,
    COLUNAS_T04,
    COLUNAS_T05,
    COLUNAS_T06,
    COLUNAS_T07,
    MODELO_AR_AMOSTRA_ML,
    MODELOS_P3,
    calcular_ar_vs_ml_amostra_ml,
    calcular_extrapolacao_rf,
    calcular_importancia_rf,
    calcular_metricas,
    calcular_vies_regime,
    coeficientes_ridge_origem,
    importancia_permutacao_rf,
    intervalo_rotulos_treino,
    marcar_extrapolacao,
    marcar_fora_intervalo,
    origens_janeiro,
    prever_ar_sazonal_amostra_ml,
    registro_previsao,
)
from imecd.dados import carregar_ipca
from imecd.protocolo import HORIZONTES_P3, gerar_origens_alvos, linha_teste, treino_ml

RAIZ = Path(__file__).resolve().parents[1]
PRED = RAIZ / "results" / "predictions"
TAB = RAIZ / "results" / "tables"
DTYPES = {"origem_m_t": str, "alvo": str, "parametros": str}
ARQS_DIAG = {
    "e3_t03_vies_regime.csv": COLUNAS_T03,
    "e3_t04_coef_ridge.csv": COLUNAS_T04,
    "e3_t05_importancia_rf.csv": COLUNAS_T05,
    "e3_t06_extrapolacao_rf.csv": COLUNAS_T06,
    "e3_t07_ar_vs_ml_amostra84.csv": COLUNAS_T07,
}


@pytest.fixture(scope="module")
def serie() -> pd.Series:
    """Série oficial do IPCA (2005-01 a 2025-12) lida da extração congelada."""
    return carregar_ipca()


@pytest.fixture(scope="module")
def prev() -> pd.DataFrame:
    """Previsões do P3 gravadas em ``e3_previsoes.csv``."""
    return pd.read_csv(PRED / "e3_previsoes.csv", dtype=DTYPES)


def _importar(nome: str, caminho: Path):
    """Importa um script do repositório como módulo."""
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ================================================================== origens e registros
@pytest.mark.parametrize("h", HORIZONTES_P3)
def test_origens_janeiro_12_por_h(h: int) -> None:
    """Há 12 origens de janeiro em cada h do P3, todas na sequência de origens daquele h."""
    jan = origens_janeiro(h)
    todas = set(pd.DatetimeIndex(gerar_origens_alvos("P3", h)["origem_m_t"]))
    assert len(jan) == 12 and (jan.month == 1).all() and set(jan) <= todas


def test_registro_previsao_exige_linha_unica(prev: pd.DataFrame) -> None:
    """``registro_previsao`` devolve a linha gravada e levanta ``ValueError`` para origem inexistente."""
    r = registro_previsao(prev, "expansiva", 1, "ridge", pd.Timestamp("2014-01-01"))
    assert r["alvo"] == "2014-02"
    with pytest.raises(ValueError):
        registro_previsao(prev, "expansiva", 1, "ridge", pd.Timestamp("2030-01-01"))


# ======================================================================== e3_t03 (viés)
def test_vies_regime_igual_as_metricas(prev: pd.DataFrame) -> None:
    """``e3_t03`` traz viés, MAE e RMSE idênticos aos de ``calcular_metricas`` nos 6 recortes da DEC-013."""
    t03 = calcular_vies_regime(prev)
    assert list(t03.columns) == COLUNAS_T03 and len(t03) == 420
    t01 = calcular_metricas(prev)
    pd.testing.assert_frame_equal(t03, t01[COLUNAS_T03].reset_index(drop=True))
    sub = t03[(t03["janela"] == "expansiva") & (t03["h"] == 1) & (t03["recorte"] == "2020-2022") & (t03["modelo"] == "rf")]
    erros = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "rf")
                 & prev["alvo"].between("2020-01", "2022-12")]["erro"]
    assert sub["vies"].iloc[0] == pytest.approx(erros.mean(), abs=1e-12)


# ======================================================================== e3_t04 (ridge)
@pytest.mark.parametrize("janela", ["expansiva", "deslizante96"])
def test_ridge_reproduz_previsao_gravada(serie: pd.Series, prev: pd.DataFrame, janela: str) -> None:
    """Com o α gravado, o pipeline reajustado no treino da origem reproduz a previsão gravada (< 1e-9)."""
    h, m_t = 3, pd.Timestamp("2020-01-01")
    base = construir_atributos(serie, h=h)
    tr = treino_ml(base, m_t, h=h, janela=janela)
    reg = registro_previsao(prev, janela, h, "ridge", m_t)
    pipe, coef = coeficientes_ridge_origem(tr, json.loads(reg["parametros"])["alpha"], h, janela)
    assert list(coef["atributo"]) == ATRIBUTOS and np.isfinite(coef["coeficiente_padronizado"]).all()
    te = linha_teste(base, m_t, h=h)
    assert abs(pipe.predict(te[ATRIBUTOS].values)[0] - reg["previsto"]) < 1e-9


def test_ridge_rejeita_treino_da_janela_errada(serie: pd.Series) -> None:
    """Treino expansivo declarado como ``deslizante96`` é rejeitado (85 − h linhas exigidas)."""
    base = construir_atributos(serie, h=1)
    tr = treino_ml(base, pd.Timestamp("2020-01-01"), h=1, janela="expansiva")
    with pytest.raises(AssertionError):
        coeficientes_ridge_origem(tr, 1.0, 1, "deslizante96")


# ============================================================== e3_t05 (permutação no treino)
def test_importancia_nao_recebe_linha_teste() -> None:
    """A assinatura de ``importancia_permutacao_rf`` só recebe o treino: não há como passar a linha de teste."""
    assert list(inspect.signature(importancia_permutacao_rf).parameters) == [
        "tr", "params", "h", "janela", "n_estimators", "n_repeats", "n_jobs"
    ]


@pytest.mark.parametrize("h,janela", [(1, "expansiva"), (6, "deslizante96"), (12, "expansiva")])
def test_importancia_invariante_a_linha_teste_e_ao_futuro(serie: pd.Series, h: int, janela: str) -> None:
    """Alterar a linha de teste (atributos e alvo de m(t)) e todos os meses posteriores a m(t) − h não muda a importância."""
    m_t = pd.Timestamp("2018-01-01")
    params = {"max_features": 0.5, "min_samples_leaf": 5}
    base = construir_atributos(serie, h=h)
    _, ref = importancia_permutacao_rf(treino_ml(base, m_t, h=h, janela=janela), params, h, janela, 20, 3)
    adulterada = base.copy()
    futuro = adulterada.index > m_t - pd.DateOffset(months=h)
    adulterada.loc[futuro, ATRIBUTOS] = 1e3
    adulterada.loc[futuro, COLUNA_ALVO] = -1e3
    adulterada.attrs = dict(base.attrs)
    assert (linha_teste(adulterada, m_t, h=h).to_numpy() == 1e3).all()
    _, alt = importancia_permutacao_rf(treino_ml(adulterada, m_t, h=h, janela=janela), params, h, janela, 20, 3)
    pd.testing.assert_frame_equal(ref, alt)


def test_importancia_muda_com_rotulo_de_treino(serie: pd.Series) -> None:
    """Contraprova: alterar um rótulo do treino altera a importância (o teste anterior não é vazio)."""
    h, janela, m_t = 1, "expansiva", pd.Timestamp("2018-01-01")
    params = {"max_features": 0.5, "min_samples_leaf": 5}
    base = construir_atributos(serie, h=h)
    tr = treino_ml(base, m_t, h=h, janela=janela)
    _, ref = importancia_permutacao_rf(tr, params, h, janela, 20, 3)
    tr2 = tr.copy()
    tr2.iloc[-1, tr2.columns.get_loc(COLUNA_ALVO)] += 5.0
    tr2.attrs = dict(tr.attrs)
    _, alt = importancia_permutacao_rf(tr2, params, h, janela, 20, 3)
    assert not np.allclose(ref["importancia_media"], alt["importancia_media"])


def test_importancia_serie_alterada_depois_da_origem(serie: pd.Series, prev: pd.DataFrame) -> None:
    """Em ``calcular_importancia_rf``, mudar y depois de 2014-01 não altera a importância da origem 2014-01 (h = 1)."""
    alterada = serie.copy()
    alterada.loc["2014-02-01":] = alterada.loc["2014-02-01":] + 3.0
    kw = dict(janelas=("expansiva",), horizontes=(1,), n_estimators=10, n_repeats=2)
    a = calcular_importancia_rf(serie, prev, **kw)
    b = calcular_importancia_rf(alterada, prev, **kw)
    assert list(a.columns) == COLUNAS_T05 and len(a) == 12 * 26
    pa, pb = a[a["origem_m_t"] == "2014-01"], b[b["origem_m_t"] == "2014-01"]
    pd.testing.assert_frame_equal(pa.reset_index(drop=True), pb.reset_index(drop=True))
    assert not a.equals(b)  # origens posteriores mudam, como esperado


def test_importancia_independe_de_n_jobs(serie: pd.Series) -> None:
    """A importância é a mesma com ``n_jobs = 1`` e ``n_jobs = 2`` (paralelismo só entre atributos)."""
    h, janela, m_t = 2, "deslizante96", pd.Timestamp("2016-01-01")
    tr = treino_ml(construir_atributos(serie, h=h), m_t, h=h, janela=janela)
    params = {"max_features": "sqrt", "min_samples_leaf": 3}
    _, a = importancia_permutacao_rf(tr, params, h, janela, 15, 2, n_jobs=1)
    _, b = importancia_permutacao_rf(tr, params, h, janela, 15, 2, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)


# ================================================================ e3_t06 (extrapolação)
def test_marcar_fora_intervalo_casos() -> None:
    """Abaixo do mínimo e acima do máximo marcam ``True``; dentro e nos extremos, ``False``."""
    obs = [-0.5, 0.0, 0.3, 1.0, 1.2]
    assert list(marcar_fora_intervalo(obs, [0.0] * 5, [1.0] * 5)) == [True, False, False, False, True]
    with pytest.raises(AssertionError):
        marcar_fora_intervalo([0.5], [1.0], [0.0])


@pytest.mark.parametrize("janela,h", [("expansiva", 1), ("deslizante96", 12)])
def test_intervalo_igual_aos_rotulos_do_treino(serie: pd.Series, janela: str, h: int) -> None:
    """``y_min_treino``/``y_max_treino`` são o mínimo e o máximo de ``y_alvo`` de ``treino_ml`` em cada origem."""
    iv = intervalo_rotulos_treino(serie, janela, h)
    assert list(iv.columns) == COLUNAS_INTERVALO and len(iv) == 144
    base = construir_atributos(serie, h=h)
    for i in (0, 71, 143):
        tr = treino_ml(base, pd.Timestamp(iv.loc[i, "origem_m_t"]), h=h, janela=janela)
        assert iv.loc[i, "y_min_treino"] == tr[COLUNA_ALVO].min()
        assert iv.loc[i, "y_max_treino"] == tr[COLUNA_ALVO].max()
        assert iv.loc[i, "n_treino_ml"] == len(tr)


def test_marcar_extrapolacao_coerente(serie: pd.Series, prev: pd.DataFrame) -> None:
    """``fora_intervalo_treino`` = observado fora de [mín., máx.], igual para todos os modelos de um alvo."""
    df = marcar_extrapolacao(serie, prev, janelas=("expansiva",), horizontes=(1, 6))
    esperado = (df["observado"] < df["y_min_treino"]) | (df["observado"] > df["y_max_treino"])
    assert (df["fora_intervalo_treino"] == esperado).all()
    assert (df["fora_intervalo_treino"] == (df["acima_max"] | df["abaixo_min"])).all()
    por_alvo = df.groupby(["h", "alvo"])["fora_intervalo_treino"].nunique()
    assert (por_alvo == 1).all()


def test_extrapolacao_agrega_todos_os_alvos(serie: pd.Series, prev: pd.DataFrame) -> None:
    """Em ``e3_t06`` os grupos dentro/fora somam 144 alvos por (janela, h, modelo) e o ar_sazonal tem razão 1."""
    t06 = calcular_extrapolacao_rf(serie, prev, janelas=("deslizante96",), horizontes=(1, 3))
    assert list(t06.columns) == COLUNAS_T06
    assert (t06.groupby(["janela", "h", "modelo"])["N"].sum() == 144).all()
    ar = t06[t06["modelo"] == "ar_sazonal"]
    assert np.allclose(ar["RMSE_rel_ar"], 1.0) and np.allclose(ar["MAE_rel_ar"], 1.0)
    dentro = t06[~t06["fora_intervalo_treino"]]
    assert (dentro["N_acima_max"] == 0).all() and (dentro["N_abaixo_min"] == 0).all()


# ======================================================== e3_t07 (AR desde 2005-12, opcional)
def test_ar_amostra_ml_reproduz_oficial_com_inicio_2005_01(serie: pd.Series, prev: pd.DataFrame) -> None:
    """Com início em 2005-01 (amostra oficial), a mesma função reproduz o ``ar_sazonal`` gravado (h = 1, expansiva)."""
    ar = prever_ar_sazonal_amostra_ml(serie, h=1, inicio=pd.Timestamp("2005-01-01"))
    oficial = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "ar_sazonal")]
    assert list(ar["alvo"]) == list(oficial["alvo"])
    assert np.abs(ar["previsto"].to_numpy() - oficial["previsto"].to_numpy()).max() < 1e-9
    assert list(ar["parametros"]) == list(oficial["parametros"])


def test_ar_amostra_ml_comeca_em_2005_12(serie: pd.Series, prev: pd.DataFrame) -> None:
    """O AR desde 2005-12 usa 11 observações a menos que o oficial e ``e3_t07`` tem 6 recortes × 4 modelos."""
    ar = prever_ar_sazonal_amostra_ml(serie, h=1)
    oficial = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "ar_sazonal")]
    assert (ar["modelo"] == MODELO_AR_AMOSTRA_ML).all()
    assert (oficial["n_treino"].to_numpy() - ar["n_treino"].to_numpy() == 11).all()
    t07 = calcular_ar_vs_ml_amostra_ml(serie, prev)
    assert list(t07.columns) == COLUNAS_T07 and len(t07) == 24
    comp = t07[t07["recorte"] == "completo"].set_index("modelo")
    assert np.isnan(comp.loc[MODELO_AR_AMOSTRA_ML, "p_principal"])
    assert np.isfinite(comp.loc[["ridge", "rf"], "p_holm"]).all()
    assert np.isnan(comp.loc["ar_sazonal", "p_holm"]) and np.isfinite(comp.loc["ar_sazonal", "p_principal"])


# ============================================================ script e tabelas gravadas
def test_gerar_diagnosticos_numa_raiz_temporaria(tmp_path: Path) -> None:
    """``gerar_diagnosticos`` (com poucas árvores) grava as 5 tabelas com os esquemas documentados e valores finitos."""
    gerar = _importar("gerar_tabelas_figuras", RAIZ / "scripts" / "gerar_tabelas_figuras.py")
    for rel in ("data/raw/ipca_sidra_t1737_raw_20261017.json", "data/raw/ipca_sidra_t1737_metadata_20261017.json",
                "results/predictions/e3_previsoes.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAIZ / rel, tmp_path / rel)
    tabelas = gerar.gerar_diagnosticos(tmp_path, informar=lambda *_: None, n_estimators_rf=5, n_repeats=2)
    assert set(tabelas) == set(ARQS_DIAG)
    for nome, colunas in ARQS_DIAG.items():
        df = pd.read_csv(tmp_path / "results" / "tables" / nome)
        assert list(df.columns) == colunas, nome
    assert (tmp_path / "results/tables/e3_t03_vies_regime.csv").read_bytes() == (TAB / "e3_t03_vies_regime.csv").read_bytes()
    gerar.resumir_diagnosticos(tabelas, informar=lambda *_: None)


@pytest.mark.parametrize("nome", list(ARQS_DIAG))
def test_tabelas_diagnosticas_gravadas(nome: str) -> None:
    """As tabelas versionadas do WP-09 têm o esquema documentado e valores numéricos finitos (exceto DM não aplicável)."""
    df = pd.read_csv(TAB / nome)
    assert list(df.columns) == ARQS_DIAG[nome]
    numericas = [c for c in df.columns if c not in ("delta_perda", "dm_hln", "p_principal", "p_holm")
                 and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    assert np.isfinite(df[numericas].to_numpy(dtype=float)).all()


def test_tamanhos_das_tabelas_gravadas() -> None:
    """t03 = 420, t04 e t05 = 2 janelas × 5 h × 12 origens × 26 atributos, t07 = 24; t06 soma 144 por modelo."""
    assert len(pd.read_csv(TAB / "e3_t03_vies_regime.csv")) == 420
    t04, t05 = pd.read_csv(TAB / "e3_t04_coef_ridge.csv"), pd.read_csv(TAB / "e3_t05_importancia_rf.csv")
    assert len(t04) == len(t05) == 2 * 5 * 12 * 26
    assert (t05["n_estimators"] == 500).all() and (t05["n_repeats"] == 10).all()
    assert pd.to_datetime(t05["origem_m_t"]).dt.month.eq(1).all()
    t06 = pd.read_csv(TAB / "e3_t06_extrapolacao_rf.csv")
    assert (t06.groupby(["janela", "h", "modelo"])["N"].sum() == 144).all()
    assert set(t06["modelo"]) == set(MODELOS_P3)
    assert len(pd.read_csv(TAB / "e3_t07_ar_vs_ml_amostra84.csv")) == 24


def test_sem_caminhos_pessoais() -> None:
    """Código e tabelas do WP-09 não contêm caminhos absolutos pessoais."""
    # padrão montado por partes, para que este próprio arquivo não contenha os trechos procurados
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "/" + "Users/", "PIC" + "HAU"]
    padrao = re.compile("|".join(trechos), re.IGNORECASE)
    arquivos = [RAIZ / "src" / "imecd" / "avaliacao.py", RAIZ / "scripts" / "gerar_tabelas_figuras.py",
                Path(__file__)] + [TAB / n for n in ARQS_DIAG]
    for arq in arquivos:
        assert not padrao.search(arq.read_text(encoding="utf-8")), arq.name


def test_verificar_resultados_continua_tudo_confere() -> None:
    """Com as tabelas do WP-09 gravadas, ``verificar_resultados.py`` continua terminando com TUDO CONFERE."""
    r = subprocess.run([sys.executable, str(RAIZ / "verificar_resultados.py")], capture_output=True, text=True,
                       encoding="utf-8", cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Resultado: TUDO CONFERE" in r.stdout
