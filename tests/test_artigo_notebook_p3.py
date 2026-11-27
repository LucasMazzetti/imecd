"""Testes do WP-11: notebook da Etapa 3 (`notebooks/02_etapa3_robustez.ipynb`) e rascunho IMRaD (`article/rascunho_etapa3.md`).

Conferem que o notebook é JSON válido, roda do início ao fim contra os CSVs atuais (os
``assert`` das células amarram as frases de leitura aos números) e tem frases de leitura
para cada diagnóstico; que as tabelas do rascunho são idênticas às geradas a partir dos CSVs
por ``scripts/montar_tabelas_rascunho.py``; que os números citados na prosa batem com
``e3_t01``/``e3_t02``; e que o rascunho traz o enquadramento da DEC-016 e os avisos NÃO
VERIFICADO.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import nbformat
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
NOTEBOOK = RAIZ / "notebooks" / "02_etapa3_robustez.ipynb"
RASCUNHO = RAIZ / "article" / "rascunho_etapa3.md"
TAB = RAIZ / "results" / "tables"


def _importar_script():
    """Importa ``scripts/montar_tabelas_rascunho.py`` como módulo."""
    spec = importlib.util.spec_from_file_location("montar_tabelas_rascunho", RAIZ / "scripts" / "montar_tabelas_rascunho.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def texto() -> str:
    """Conteúdo do rascunho IMRaD."""
    return RASCUNHO.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tabelas():
    """Métricas e DM do P3."""
    return pd.read_csv(TAB / "e3_t01_metricas.csv"), pd.read_csv(TAB / "e3_t02_dm.csv")


def _v(x: float, casas: int) -> str:
    """Número com vírgula decimal, como no rascunho."""
    return f"{x:.{casas}f}".replace(".", ",")


# ============================================================================== notebook
def test_notebook_json_valido_e_sem_erros() -> None:
    """O notebook é JSON válido no esquema nbformat 4, tem saídas gravadas e nenhuma saída de erro."""
    json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    codigo = [c for c in nb.cells if c.cell_type == "code"]
    assert len(codigo) >= 10 and all(c.get("outputs") for c in codigo)
    assert not any(o.get("output_type") == "error" for c in codigo for o in c.outputs)


def test_notebook_le_todos_os_csvs_com_caminhos_relativos() -> None:
    """O notebook carrega e3_t01 a e3_t07 (e a âncora) por ``Path`` relativo, sem caminhos pessoais."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    fonte = "\n".join(c.source for c in nb.cells)
    for nome in ("e3_t01_metricas", "e3_t02_dm", "e3_t03_vies_regime", "e3_t04_coef_ridge", "e3_t05_importancia_rf",
                 "e3_t06_extrapolacao_rf", "e3_t07_ar_vs_ml_amostra84", "e3_t01_ancora_h1", "e3_t02_ancora_h1"):
        assert f"{nome}.csv" in fonte, nome
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "/" + "Users/", "PIC" + "HAU"]
    assert not re.search("|".join(trechos), NOTEBOOK.read_text(encoding="utf-8"), re.IGNORECASE)


def test_notebook_tem_frases_de_leitura_por_diagnostico() -> None:
    """Há uma frase de leitura (célula Markdown iniciada por "**Leitura.**") após cada bloco, inclusive e3_t03 a e3_t07."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    leituras = [c.source for c in nb.cells if c.cell_type == "markdown" and c.source.startswith("**Leitura.**")]
    assert len(leituras) >= 11
    titulos = [c.source for c in nb.cells if c.cell_type == "markdown" and c.source.startswith("###")]
    for diag in ("e3_t03", "e3_t04", "e3_t05", "e3_t06", "e3_t07"):
        assert any(diag in t for t in titulos), diag
    juntas = " ".join(leituras)
    assert "sem evidência de diferença" in juntas and "não estabelece causalidade" in juntas


def test_notebook_executa_contra_os_csvs_atuais(monkeypatch) -> None:
    """Todas as células de código rodam (a partir de ``notebooks/``) e seus ``assert`` passam com os CSVs atuais."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    monkeypatch.chdir(RAIZ / "notebooks")
    ambiente: dict = {}
    for c in nb.cells:
        if c.cell_type == "code":
            exec(compile(c.source, "02_etapa3_robustez", "exec"), ambiente)  # noqa: S102
    assert len(ambiente["vered"]) == 20


# ============================================================================== rascunho
def test_rascunho_tem_estrutura_imrad(texto: str) -> None:
    """O rascunho tem as seções do roteiro 9.2: resumo, introdução, literatura, dados, métodos, resultados, discussão e conclusão."""
    for titulo in ("## Resumo", "## 1 Introdução", "## 2 Revisão da literatura", "## 3 Dados", "## 4 Métodos",
                   "## 5 Resultados", "## 6 Discussão", "## 7 Considerações finais", "## Referências"):
        assert titulo in texto, titulo
    for fig in range(1, 7):
        assert f"fig{fig}_" in texto


def test_tabelas_do_rascunho_iguais_as_dos_csvs(texto: str) -> None:
    """Cada tabela entre marcadores é idêntica à gerada agora por ``montar_tabelas`` a partir dos CSVs."""
    script = _importar_script()
    esperadas = script.montar_tabelas(RAIZ)
    atuais = script.tabelas_do_rascunho(texto)
    assert set(atuais) == set(esperadas)
    for nome, tabela in esperadas.items():
        assert atuais[nome] == tabela, nome


def test_numeros_da_prosa_batem_com_os_csvs(texto: str, tabelas) -> None:
    """Faixas e valores citados na prosa (razões, p de Holm, sensibilidades, âncora) conferem com e3_t01 e e3_t02."""
    t01, t02 = tabelas
    comp = t01[t01["recorte"] == "completo"].set_index(["janela", "h", "modelo"])
    ml = comp[comp.index.get_level_values("modelo").isin(["ridge", "rf"])]
    assert f"{_v(ml['RMSE_rel_ar'].min(), 3)} e {_v(ml['RMSE_rel_ar'].max(), 3)}" in texto  # resumo
    assert f"{_v(ml['RMSE_rel_ar'].min(), 3)} a {_v(ml['RMSE_rel_ar'].max(), 3)}" in texto
    prim = t02[t02["familia"] == "primaria"]
    assert f"entre {_v(prim['p_holm'].min(), 3)} e {_v(prim['p_holm'].max(), 3)}" in texto
    assert f"foi {_v(prim['p_bartlett_hm1'].min(), 3)}" in texto and f"Newey-West, {_v(prim['p_nw4'].min(), 3)}" in texto
    p_abs = prim["p_perda_absoluta"].min()
    assert f"p ≈ {p_abs:.2e}".replace(".", ",").replace("e-08", "e-8") in texto
    assert f"(0,3354 contra 0,3355" in texto
    assert _v(comp.loc[("expansiva", 1, "sarima"), "RMSE"], 4) == "0,3354"
    assert _v(comp.loc[("expansiva", 1, "ar_sazonal"), "RMSE"], 4) == "0,3355"
    sec = t02[t02["familia"] == "secundaria"]
    assert int((sec["p_holm"] < 0.05).sum()) == 28 and "28 tiveram p de Holm < 0,05" in texto
    a01 = pd.read_csv(TAB / "e3_t01_ancora_h1.csv").set_index("modelo")["RMSE"]
    for m in ("ingenuo", "ar_sazonal", "ridge", "rf", "sarima"):
        assert _v(a01[m], 4) in texto, m


def test_rascunho_aplica_a_dec016(texto: str, tabelas) -> None:
    """O rascunho cita o critério literal da DEC-016 e o veredito "sem evidência de diferença" nos 20 pares, sem vencedor."""
    script = _importar_script()
    t01, t02 = tabelas
    vered = script.veredito_dec016(t01, t02)
    assert (vered["veredito"] == "sem evidência de diferença").all()
    assert "somente se** (1) a razão de RMSE for menor que 1 **e**" in texto
    assert "sem evidência de diferença** nos 20 pares" in texto
    assert texto.count("| sem evidência de diferença |") == 20
    assert not re.search(r"(Ridge|Random Forest) supera(m)? o AR-sazonal(?! no horizonte h)", texto)


def test_rascunho_mantem_avisos_nao_verificado(texto: str) -> None:
    """Os itens bibliográficos sem conferência continuam marcados como NÃO VERIFICADO e não há DOI nem link inventado."""
    assert texto.count("NÃO VERIFICAD") >= 6
    for item in ("Marcellino, Stock e Watson (2006)", "Stock e Watson (2007)", "Goulet Coulombe et al. (2022)"):
        assert item in texto
    assert "doi.org" not in texto.lower() and "http" not in texto.lower()


def test_sem_caminhos_pessoais_no_rascunho_e_script(texto: str) -> None:
    """Rascunho e script não contêm caminhos absolutos pessoais."""
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "/" + "Users/", "PIC" + "HAU"]
    padrao = re.compile("|".join(trechos), re.IGNORECASE)
    assert not padrao.search(texto)
    assert not padrao.search((RAIZ / "scripts" / "montar_tabelas_rascunho.py").read_text(encoding="utf-8"))


# ======================================================================= script auxiliar
def test_numero_formata_com_virgula() -> None:
    """``numero`` usa vírgula, menos tipográfico e notação científica para p-valores < 0,001."""
    script = _importar_script()
    assert script.numero(0.33554) == "0,3355" and script.numero(-0.2749, 3) == "−0,275"
    assert script.numero(2.3845e-08, 3) == "2,38e-08" and script.numero(0.0927, 3) == "0,093"


def test_inserir_tabelas_exige_marcador_unico(tmp_path: Path) -> None:
    """``inserir_tabelas`` substitui só entre marcadores e recusa marcador ausente; ``main`` regrava o rascunho idêntico."""
    script = _importar_script()
    base = "antes\n<!-- X -->\nvelho\n<!-- /X -->\ndepois\n"
    novo = script.inserir_tabelas(base, {"X": "| a |"})
    assert novo == "antes\n<!-- X -->\n| a |\n<!-- /X -->\ndepois\n"
    assert script.tabelas_do_rascunho(novo) == {"X": "| a |"}
    with pytest.raises(ValueError):
        script.inserir_tabelas(base, {"Y": "| b |"})
    (tmp_path / "article").mkdir()
    shutil.copy(RASCUNHO, tmp_path / "article" / "rascunho_etapa3.md")
    shutil.copytree(TAB, tmp_path / "results" / "tables")
    (tmp_path / "results" / "semana10").mkdir()
    shutil.copy(RAIZ / "results" / "semana10" / "t01_estatisticas_descritivas.csv", tmp_path / "results" / "semana10")
    assert script.main(tmp_path, informar=lambda *_: None) == 0
    assert (tmp_path / "article" / "rascunho_etapa3.md").read_bytes() == RASCUNHO.read_bytes()
