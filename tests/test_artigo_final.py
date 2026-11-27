"""Testes do WP-15: artigo final (`article/artigo_final.md`), sincronização das tabelas e prévia de paginação (`scripts/paginar_artigo.py`).

Conferem que as tabelas do artigo final são idênticas às geradas dos CSVs (e da Tabela 2 de
`literatura_comparada.md`), que o texto mantém a DEC-016 e os avisos NÃO VERIFICADO, que não
há DOI ou link inventado, e testam o conversor Markdown → HTML, o CSS da Seção 9.5 e a
contagem de páginas de PDF. Se o Microsoft Edge estiver instalado, a prévia deve ficar entre
15 e 25 páginas.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
ARTIGO = RAIZ / "article" / "artigo_final.md"


def _importar(nome: str):
    """Importa ``scripts/<nome>.py`` como módulo."""
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def texto() -> str:
    """Conteúdo do artigo final."""
    return ARTIGO.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pag():
    """Módulo ``scripts/paginar_artigo.py``."""
    return _importar("paginar_artigo")


# ======================================================================= conteúdo do artigo
def test_tabelas_do_artigo_iguais_as_geradas(texto: str) -> None:
    """Todas as tabelas marcadas do artigo final são idênticas às de ``tabelas_artigo_final`` (CSVs e Tabela 2)."""
    m = _importar("montar_tabelas_rascunho")
    esperadas = m.tabelas_artigo_final(RAIZ)
    atuais = m.tabelas_do_rascunho(texto)
    assert set(atuais) == set(esperadas) and "TAB1_DESC" in atuais and "TAB2_LIT" in atuais
    for nome, tabela in esperadas.items():
        assert atuais[nome] == tabela, nome


def test_tabela1_vem_do_t01_da_semana10() -> None:
    """A Tabela 1 reproduz ``results/semana10/t01`` (N inteiro e médias com vírgula)."""
    m = _importar("montar_tabelas_rascunho")
    t01 = pd.read_csv(RAIZ / "results" / "semana10" / "t01_estatisticas_descritivas.csv")
    tab = m.tabela_descritiva(t01)
    assert "| N | 252 | 96 | 156 | 48 | 36 | 36 | 36 |" in tab
    assert f"| média | {m.numero(float(t01.iloc[1, 1]))} |" in tab


def test_tabela_literatura_extraida_e_erro_sem_tabela() -> None:
    """``tabela_literatura`` copia a tabela de 8 colunas da Seção 2 e falha sem ela."""
    m = _importar("montar_tabelas_rascunho")
    tab = m.tabela_literatura((RAIZ / "article" / "literatura_comparada.md").read_text(encoding="utf-8"))
    assert tab.splitlines()[0].count("|") == 9 and "NV" in tab
    with pytest.raises((ValueError, IndexError)):
        m.tabela_literatura("## 2. Tabela 2\n\nsem tabela\n")


def test_artigo_estrutura_e_elementos_do_wp15(texto: str) -> None:
    """IMRaD, Abstract, 6 figuras embutidas com fonte, declaração de IA e disponibilidade (link NÃO VERIFICADO)."""
    for titulo in ("## Resumo", "## Abstract", "## 1 Introdução", "## 2 Revisão da literatura", "## 3 Dados",
                   "## 4 Métodos", "## 5 Resultados", "## 6 Discussão", "## 7 Considerações finais",
                   "## Declaração de uso de inteligência artificial generativa", "## Disponibilidade de código e dados",
                   "## Referências"):
        assert titulo in texto, titulo
    figuras = re.findall(r"!\[Figura (\d)\]\(\.\./results/figures/(fig\d_\w+\.png)\)", texto)
    assert [n for n, _ in figuras] == ["1", "2", "3", "4", "5", "6"]
    for _, arq in figuras:
        assert (RAIZ / "results" / "figures" / arq).exists()
    assert "Link do repositório público: **NÃO VERIFICADO**" in texto
    assert not re.search(r"\(Tabela 1737\)\.\n\*\*Figura", texto), "fonte colada à legenda seguinte"


def test_artigo_dec016_e_numeros_chave(texto: str) -> None:
    """O artigo mantém o critério literal da DEC-016, os 20 vereditos e as faixas citadas, conferidas com os CSVs."""
    t01 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_metricas.csv")
    t02 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t02_dm.csv")
    ml = t01[(t01["recorte"] == "completo") & t01["modelo"].isin(["ridge", "rf"])]["RMSE_rel_ar"]
    v = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    assert f"{v(ml.min())} e {v(ml.max())}" in texto and f"{v(ml.min())} to {v(ml.max())}".replace(",", ".") in texto
    prim = t02[t02["familia"] == "primaria"]
    assert f"entre {v(prim['p_holm'].min())} e {v(prim['p_holm'].max())}" in texto
    assert "somente se** (1) a razão de RMSE for menor que 1 **e**" in texto
    assert texto.count("| sem evidência de diferença |") == 20
    assert not re.search(r"(Ridge|Random Forest) supera(m)? o AR-sazonal(?! no horizonte h)", texto)


def test_artigo_avisos_e_sem_referencias_inventadas(texto: str) -> None:
    """Pendências marcadas (NÃO VERIFICADO, A CONFIRMAR), sem DOI nem URL e sem caminhos pessoais."""
    assert texto.count("NÃO VERIFICAD") >= 8 and "**A CONFIRMAR**" in texto
    assert "NÃO é a versão\n> de entrega" in texto
    assert "doi.org" not in texto.lower() and "http" not in texto.lower()
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "PIC" + "HAU"]
    assert not re.search("|".join(trechos), texto, re.IGNORECASE)
    assert "V6" not in texto


def test_checklist_registra_criterio_nao_atendido() -> None:
    """O checklist do WP-15 declara o WP como não concluído e lista os itens da Seção 14.2."""
    ck = (RAIZ / "article" / "checklist_wp15.md").read_text(encoding="utf-8")
    assert "O WP-15 não está concluído" in ck
    for item in ("15 a 25 páginas", "Todo número rastreável", "DEC-016 aplicada literalmente", "Limitações explícitas",
                 "Literatura brasileira aprofundada", "Declaração de IA e link", "Nenhum resultado do V6"):
        assert item in ck, item


# =============================================================================== paginação
def test_markdown_para_html_elementos(pag) -> None:
    """O conversor gera títulos, legenda, fonte, tabela, imagem, lista, citação, ênfase e descarta marcadores."""
    md = ("## 1 Título\n\n**Tabela 1 — X.**\n\n<!-- TAB -->\n| a | b |\n|---|---|\n| 1 | *2* |\n<!-- /TAB -->\n\n"
          "Fonte: `csv`.\n\n![Figura 1](../f.png)\n\n- item **um**\n- item dois\n  continua\n\n> nota\n\nTexto & <x>.")
    h = pag.markdown_para_html(md)
    assert "<h2>1 Título</h2>" in h and '<p class="legenda"><strong>Tabela 1 — X.</strong></p>' in h
    assert "<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td><em>2</em></td></tr>" in h
    assert '<p class="fonte">Fonte: <code>csv</code>.</p>' in h and '<img alt="Figura 1" src="../f.png">' in h
    assert "<li>item <strong>um</strong></li><li>item dois continua</li>" in h
    assert "<blockquote><p>nota</p></blockquote>" in h and "Texto &amp; &lt;x&gt;." in h and "TAB" not in h


def test_css_segue_secao_9_5(pag) -> None:
    """O CSS da prévia usa A4, margens 3/2 cm, Times New Roman 12 e entrelinha 1,5 no corpo."""
    css = pag.CSS_ABNT
    assert "size: A4; margin: 3cm 2cm 2cm 3cm" in css
    assert re.search(r"body \{[^}]*Times New Roman[^}]*font-size: 12pt; line-height: 1.5", css)
    assert (pag.PAGINAS_MIN, pag.PAGINAS_MAX) == (15, 25)


def test_contar_paginas_pdf(pag) -> None:
    """A contagem usa o ``/Count`` da árvore de páginas (ou conta ``/Type /Page``)."""
    assert pag.contar_paginas_pdf(b"<< /Type /Pages /Kids [1 0 R] /Count 19 >> << /Type /Pages /Count 3 >>") == 19
    assert pag.contar_paginas_pdf(b"<< /Count 7 /Type /Pages >>") == 7
    assert pag.contar_paginas_pdf(b"<< /Type /Page >> << /Type /Page >>") == 2


@pytest.mark.skipif(_importar("paginar_artigo").localizar_edge() is None, reason="Microsoft Edge não instalado")
def test_previa_do_artigo_entre_15_e_25_paginas(pag, tmp_path: Path) -> None:
    """Numa cópia temporária, a prévia ABNT do artigo final fica entre 15 e 25 páginas."""
    (tmp_path / "article").mkdir()
    shutil.copy(ARTIGO, tmp_path / "article" / "artigo_final.md")
    shutil.copytree(RAIZ / "results" / "figures", tmp_path / "results" / "figures")
    paginas = pag.paginar(tmp_path, informar=lambda *_: None)
    assert paginas is not None and 15 <= paginas <= 25
