"""Testes do Pedido 4a (teste seco do PDF ABNT): ``scripts/gerar_entrega_etapa3.py`` e ``article/entrega_etapa3/artigo_etapa3.md``.

Cobrem a derivação da fonte única (só notas internas, parênteses "provisório" e caminhos
de figura mudam; marcações NÃO VERIFICADO do corpo ficam), a leitura do Markdown, o DOCX
montado com a biblioteca padrão (A4, margens 3/3/2/2 cm, Times New Roman 12, entrelinha 1,5,
paginação no canto superior direito, figuras embutidas, XML válido, bytes determinísticos) e,
se houver Microsoft Edge, a impressão em PDF.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

RAIZ = Path(__file__).resolve().parents[1]
FONTE = RAIZ / "article" / "entrega_etapa3" / "artigo_etapa3.md"
ORIGEM = RAIZ / "article" / "artigo_final.md"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@pytest.fixture(scope="module")
def ent():
    """Carrega ``scripts/gerar_entrega_etapa3.py`` como módulo."""
    spec = importlib.util.spec_from_file_location("gerar_entrega_etapa3", RAIZ / "scripts" / "gerar_entrega_etapa3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MD_MINIMO = """# Título do teste

Parágrafo com **negrito**, *itálico* e `codigo`.

## 1 Seção (provisório; apagar)

**Tabela 1 — Exemplo.**

| Modelo | h = 1 |
|---|---|
| Ridge | 0,3386 (1,009) |

Fonte: elaboração própria.

**Figura 1 — Exemplo.**

![Figura 1](../../results/figures/fig1_serie_volatilidade.png)

Fonte: IBGE.

> Citação longa.

## Referências

- AUTOR (2020). *Obra*.
"""


# ------------------------------------------------------------------ fonte única
def test_contar_nv_inclusive_quebrado(ent) -> None:
    """NÃO VERIFICADO é contado também quando quebrado entre linhas de uma citação."""
    assert ent.contar_nv("a NÃO VERIFICADO b; c **NÃO\n> VERIFICADO** d; NÃO VERIFICADOS") == 3


def test_derivar_fonte_muda_so_o_previsto(ent) -> None:
    """Só saem as 3 notas internas e os parênteses provisórios; figuras apontam para ../../results/figures/."""
    origem = ORIGEM.read_text(encoding="utf-8")
    saida, resumo = ent.derivar_fonte(origem)
    assert len(resumo["notas_removidas"]) == 3 and len(resumo["titulos_ajustados"]) == 3
    assert "Semana 15" in origem and "Semana 15" not in saida
    assert resumo["nv_fonte"] == resumo["nv_origem"] - resumo["nv_nas_notas"]
    titulos = dict(resumo["titulos_ajustados"])
    esperado = [titulos.get(b, b).replace("](../results/", "](../../results/")
                for b in origem.split("\n\n") if b not in resumo["notas_removidas"]]
    assert saida.split("\n\n") == esperado  # todo o resto fica byte a byte igual
    for ref in re.findall(r"\]\((\.\./\.\./results/figures/[^)]+)\)", saida):
        assert (FONTE.parent / ref).resolve().exists(), ref
    assert "## Referências\n" in saida and "## Resumo\n" in saida


def test_derivar_fonte_exige_as_notas(ent) -> None:
    """Se as notas internas não estiverem no texto, a derivação recusa (assert)."""
    with pytest.raises(AssertionError):
        ent.derivar_fonte("# T\n\nTexto.\n")


def test_criar_fonte_recusa_sobrescrever(ent, tmp_path: Path) -> None:
    """``criar_fonte`` grava a fonte numa cópia e recusa sobrescrevê-la na segunda chamada."""
    (tmp_path / "article").mkdir()
    shutil.copy(ORIGEM, tmp_path / "article" / "artigo_final.md")
    destino = ent.criar_fonte(tmp_path, informar=lambda *_: None)
    assert destino.read_text(encoding="utf-8") == ent.derivar_fonte(ORIGEM.read_text(encoding="utf-8"))[0]
    with pytest.raises(FileExistsError):
        ent.criar_fonte(tmp_path, informar=lambda *_: None)
    assert FONTE.exists()
    with pytest.raises(FileExistsError):  # a fonte versionada também nunca é sobrescrita pelo main
        ent.main(["--criar-fonte"])


def test_fonte_versionada_sem_notas_internas(ent) -> None:
    """A fonte de entrega não tem 'Semana 15', notas internas nem títulos provisórios, e as 6 figuras existem."""
    texto = FONTE.read_text(encoding="utf-8")
    assert "Semana 15" not in texto
    assert not any(n in texto for n in ent.NOTAS_INTERNAS)
    assert not re.search(r"^#{2,4} .*\(provisóri", texto, re.MULTILINE)
    figuras = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", texto)
    assert len(figuras) == 6 and all((FONTE.parent / f).resolve().exists() for f in figuras)


# ------------------------------------------------------------------ leitura do Markdown
def test_blocos_markdown(ent) -> None:
    """Os blocos saem tipados: título, legenda, tabela, fonte, imagem, citação e lista de referências."""
    tipos = [(b["tipo"], b.get("classe", b.get("referencias"))) for b in ent.blocos_markdown(MD_MINIMO)]
    assert tipos == [("titulo", None), ("paragrafo", ""), ("titulo", None), ("paragrafo", "legenda"),
                     ("tabela", None), ("paragrafo", "fonte"), ("paragrafo", "legenda"), ("imagem", None),
                     ("paragrafo", "fonte"), ("citacao", None), ("titulo", None), ("lista", True)]


def test_trechos_inline(ent) -> None:
    """Negrito, itálico (inclusive dentro de negrito) e código viram pedaços com a formatação certa."""
    t = ent.trechos_inline("a **b *c* d** `e` f")
    assert [(x["texto"], x["negrito"], x["italico"], x["codigo"]) for x in t] == [
        ("a ", False, False, False), ("b ", True, False, False), ("c", True, True, False),
        (" d", True, False, False), (" ", False, False, False), ("e", False, False, True),
        (" f", False, False, False)]


# ------------------------------------------------------------------ DOCX
def test_estilos_abnt(ent) -> None:
    """styles.xml: Times New Roman 12 (24 meios-pontos), entrelinha 1,5 (360) e estilos de título, legenda e fonte."""
    xml = ent.xml_estilos()
    ET.fromstring(xml)
    assert 'w:ascii="Times New Roman"' in xml and '<w:sz w:val="24"/>' in xml and 'w:line="360"' in xml
    for id_ in ("Heading1", "Heading2", "Legenda", "Fonte", "Referencia", "Citacao"):
        assert f'w:styleId="{id_}"' in xml
    assert ent._tw(3) == 1701 and ent._tw(2) == 1134


def test_tamanho_figura(ent) -> None:
    """Figura de 917 px a 200 dpi = 11,65 cm de largura (dentro da largura útil de 16 cm)."""
    largura, altura = ent.tamanho_figura_cm(RAIZ / "results" / "figures" / "fig1_serie_volatilidade.png")
    assert largura == pytest.approx(917 / 200 * 2.54, rel=1e-3) and largura <= 16
    assert altura == pytest.approx(672 / 200 * 2.54, rel=1e-3)


def test_montar_docx_minimo(ent, tmp_path: Path) -> None:
    """DOCX mínimo: XML válido, A4, margens 3/3/2/2, cabeçalho com PAGE à direita, tabela e figura embutidas, bytes estáveis."""
    base = tmp_path / "article" / "entrega_etapa3"
    base.mkdir(parents=True)
    (tmp_path / "results" / "figures").mkdir(parents=True)
    shutil.copy(RAIZ / "results" / "figures" / "fig1_serie_volatilidade.png", tmp_path / "results" / "figures")
    a, b = tmp_path / "a.docx", tmp_path / "b.docx"
    contagem = ent.montar_docx(MD_MINIMO, base, a, "Teste")
    ent.montar_docx(MD_MINIMO, base, b, "Teste")
    assert a.read_bytes() == b.read_bytes()
    assert contagem == {"tabelas": 1, "imagens": 1, "paragrafos": 6}
    z = zipfile.ZipFile(a)
    for parte in ("[Content_Types].xml", "word/document.xml", "word/styles.xml", "word/header1.xml",
                  "word/_rels/document.xml.rels", "_rels/.rels", "docProps/core.xml"):
        ET.fromstring(z.read(parte))
    doc = z.read("word/document.xml").decode()
    assert '<w:pgSz w:w="11906" w:h="16838"/>' in doc
    assert 'w:top="1701" w:right="1134" w:bottom="1134" w:left="1701"' in doc
    assert "<w:tblHeader/>" in doc and "<w:drawing>" in doc and "(provisório" in doc
    assert z.read("word/media/figura1.png") == (RAIZ / "results/figures/fig1_serie_volatilidade.png").read_bytes()
    cab = z.read("word/header1.xml").decode()
    assert 'w:instr=" PAGE "' in cab and "Cabecalho" in cab
    assert '<w:pStyle w:val="Referencia"/>' in doc and '<w:pStyle w:val="Citacao"/>' in doc


def test_montar_docx_recusa_figura_ausente(ent, tmp_path: Path) -> None:
    """Figura citada que não existe interrompe a montagem (assert)."""
    with pytest.raises(AssertionError):
        ent.montar_docx("![F](nao_existe.png)\n", tmp_path, tmp_path / "x.docx")


def test_helpers_xml(ent) -> None:
    """Os auxiliares geram XML bem formado e escapam caracteres especiais."""
    ns = ent.W_NS
    assert "&lt;" in ent._run({"texto": "<", "negrito": True, "italico": False, "codigo": False})
    ET.fromstring(f"<w:body {ns}>{ent._paragrafo('a & b', 'Normal', '•\t')}</w:body>")
    ET.fromstring(f"<w:body {ns}>{ent._tabela({'cabecalho': ['A', 'B'], 'linhas': [['1', '2']]})}</w:body>")
    ET.fromstring(f"<w:body {ns}>{ent._imagem('rId1', 1, 'f.png', 10, 5)}</w:body>")
    ET.fromstring(f"<w:styles {ns}>{ent._estilo('X', 'x', rpr='<w:b/>')}</w:styles>")


def test_gerar_sem_pdf_na_copia(ent, tmp_path: Path) -> None:
    """``gerar`` numa cópia mínima grava o DOCX com todas as tabelas e as 6 figuras da fonte de entrega."""
    (tmp_path / "article" / "entrega_etapa3").mkdir(parents=True)
    shutil.copy(FONTE, tmp_path / "article" / "entrega_etapa3")
    shutil.copytree(RAIZ / "results" / "figures", tmp_path / "results" / "figures")
    r = ent.gerar(tmp_path, informar=lambda *_: None, com_pdf=False)
    n_tabelas = sum(b["tipo"] == "tabela" for b in ent.blocos_markdown(FONTE.read_text(encoding="utf-8")))
    assert n_tabelas >= 10  # as 10 tabelas da versão de 4a, mais as acrescentadas depois
    assert r == {"tabelas": n_tabelas, "imagens": 6, "paragrafos": r["paragrafos"], "paginas_pdf": None}
    assert (tmp_path / "article" / "entrega_etapa3" / "artigo_etapa3.docx").exists()


# ------------------------------------------------------------------ PDF
def test_html_com_figuras_absolutas(ent, tmp_path: Path) -> None:
    """No HTML do PDF as figuras viram endereços file: absolutos que existem; o CSS ABNT é o do paginar_artigo."""
    base = RAIZ / "article" / "entrega_etapa3"
    html = ent.html_com_figuras_absolutas(MD_MINIMO, base, "Teste")
    assert ent.pag.CSS_ABNT in html and 'src="file:' in html
    with pytest.raises(AssertionError):
        ent.html_com_figuras_absolutas("![F](nao_existe.png)\n", base, "T")


def test_pdf_minimo_com_edge(ent, tmp_path: Path) -> None:
    """Com o Edge instalado, o HTML mínimo vira um PDF de pelo menos 1 página; sem Edge o teste é pulado."""
    navegador = ent.pag.localizar_edge()
    if navegador is None:
        pytest.skip("Microsoft Edge não encontrado")
    arq_html = tmp_path / "t.html"
    arq_html.write_text(ent.html_com_figuras_absolutas(MD_MINIMO, RAIZ / "article" / "entrega_etapa3", "T"),
                        encoding="utf-8")
    pdf = ent.pag.imprimir_pdf(arq_html, tmp_path / "t.pdf", navegador)
    assert ent.pag.contar_paginas_pdf(pdf.read_bytes()) >= 1


# ------------------------------------------------------------------ Pedido 4b: consertos de layout
def _html_fonte(ent) -> str:
    """HTML de impressão gerado da fonte de entrega versionada."""
    return ent.html_com_figuras_absolutas(FONTE.read_text(encoding="utf-8"), FONTE.parent, "Etapa 3")


def _blocos_html(html: str) -> list[str]:
    """Conteúdo de cada ``div.bloco`` (legenda + tabela/figura + fonte) do HTML."""
    return re.findall(r'<div class="bloco">(.*?)</div>', html, re.DOTALL)


def test_figuras_com_uma_unica_fonte(ent) -> None:
    """(a) Cada figura tem uma legenda acima e uma só fonte: a nota gravada na própria imagem, sem linha "Fonte:" repetida."""
    blocos = ent.blocos_markdown(FONTE.read_text(encoding="utf-8"))
    indices = [i for i, b in enumerate(blocos) if b["tipo"] == "imagem"]
    assert len(indices) == 6
    for i in indices:
        assert blocos[i - 1]["classe"] == "legenda" and blocos[i - 1]["texto"].startswith("**Figura")
        assert not (blocos[i + 1]["tipo"] == "paragrafo" and blocos[i + 1]["classe"] == "fonte"), blocos[i + 1]
    figuras_py = (RAIZ / "src" / "imecd" / "figuras.py").read_text(encoding="utf-8")
    chamadas = re.findall(r"^[ \t]+_nota_fonte\(fig\b", figuras_py, re.MULTILINE)  # só chamadas, não o def
    assert len(chamadas) == 6 and 'NOTA_FONTE = "Fonte: ' in figuras_py
    blocos_fig = [b for b in _blocos_html(_html_fonte(ent)) if "<img " in b]
    assert len(blocos_fig) == 6 and not any('class="fonte"' in b for b in blocos_fig)


def test_legenda_presa_a_tabela(ent) -> None:
    """(b) Toda legenda fica num bloco indivisível com a sua tabela/figura (PDF) e mantida com a próxima linha (DOCX)."""
    html = _html_fonte(ent)
    assert ".bloco { break-inside: avoid; page-break-inside: avoid;" in html
    blocos = _blocos_html(html)
    n_legendas = html.count('<p class="legenda">')
    assert n_legendas == len(blocos) == 21  # 13 tabelas + Quadros 1 e 2 + 6 figuras
    for b in blocos:
        assert re.match(r'<p class="legenda">.*?</p>\n(<table>|<img )', b, re.DOTALL), b[:80]
    assert '<div class="bloco"><p class="legenda"><strong>Tabela 6b' in html
    with pytest.raises(AssertionError):
        ent.agrupar_blocos('<p class="legenda">Tabela X</p>\n<p>texto</p>')
    estilos = ent.xml_estilos()
    assert re.search(r'w:styleId="Legenda">.*?<w:keepNext/>', estilos)
    tabela = ent._tabela({"cabecalho": ["A"], "linhas": [["1"], ["2"]]})
    assert tabela.count("<w:keepNext/>") == 3 and tabela.count("<w:cantSplit/>") == 3


def test_fonte_da_tabela8_integra(ent) -> None:
    """(c) A linha "Fonte:" da Tabela 8 está completa e no mesmo bloco indivisível da tabela; código longo pode quebrar."""
    texto = FONTE.read_text(encoding="utf-8")
    assert "\n\nFonte: `results/tables/e3_t06_extrapolacao_rf.csv`.\n\n" in texto
    html = _html_fonte(ent)
    bloco8 = next(b for b in _blocos_html(html) if "<strong>Tabela 8 —" in b)
    assert bloco8.rstrip().endswith('<p class="fonte">Fonte: <code>results/tables/e3_t06_extrapolacao_rf.csv</code>.</p>')
    assert "code { overflow-wrap: anywhere;" in html


def test_toda_tabela_tem_fonte_propria(ent) -> None:
    """Toda tabela da fonte de entrega (inclusive Tabelas 3 e 6) tem a sua linha "Fonte:" logo abaixo, no mesmo bloco."""
    blocos = ent.blocos_markdown(FONTE.read_text(encoding="utf-8"))
    tabelas = [i for i, b in enumerate(blocos) if b["tipo"] == "tabela"]
    assert len(tabelas) == 15  # 13 tabelas + Quadros 1 e 2
    for i in tabelas:
        assert blocos[i + 1]["tipo"] == "paragrafo" and blocos[i + 1]["classe"] == "fonte", blocos[i - 1]["texto"]
    assert ent.tabelas_sem_fonte(blocos) == []
    blocos_tab = [b for b in _blocos_html(_html_fonte(ent)) if "<table>" in b]
    assert len(blocos_tab) == 15 and all('<p class="fonte">' in b for b in blocos_tab)
    fonte_t01 = '<p class="fonte">Fonte: <code>results/tables/e3_t01_metricas.csv</code>.</p>'
    for rotulo in ("Tabela 3 —", "Tabela 3b —", "Tabela 6 —", "Tabela 6b —"):
        bloco = next(b for b in blocos_tab if f"<strong>{rotulo}" in b)
        assert bloco.rstrip().endswith(fonte_t01), rotulo


def test_tabelas_sem_fonte_aponta_a_legenda(ent) -> None:
    """``tabelas_sem_fonte`` devolve a legenda da tabela sem fonte e nada quando a fonte vem logo abaixo."""
    tab = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    sem = ent.blocos_markdown(f"**Tabela X — Teste.**\n\n{tab}\nTexto corrido.\n")
    com = ent.blocos_markdown(f"**Tabela X — Teste.**\n\n{tab}\nFonte: teste.\n")
    assert ent.tabelas_sem_fonte(sem) == ["**Tabela X — Teste.**"]
    assert ent.tabelas_sem_fonte(com) == []
    with pytest.raises(AssertionError, match="sem a fonte"):
        ent.agrupar_blocos('<p class="legenda">L</p>\n<table><tr><td>1</td></tr></table>\n<p>texto</p>')


def test_numeracao_das_tabelas_em_ordem_de_aparicao() -> None:
    """Legendas de tabela numeradas em ordem de aparição (ABNT): 1, 2, 3, 3b, 4, ..., 11; quadros 1 e 2."""
    texto = FONTE.read_text(encoding="utf-8")
    tabelas = re.findall(r"^\*\*Tabela (\d+b?) —", texto, re.MULTILINE)
    assert tabelas == ["1", "2", "3", "3b", "4", "5", "6", "6b", "7", "8", "9", "10", "11"]
    assert re.findall(r"^\*\*Quadro (\d+) —", texto, re.MULTILINE) == ["1", "2"]
    assert "**Tabela 1 — Literatura comparada.**" in texto
    assert "**Tabela 2 — Estatísticas descritivas da variação mensal do IPCA (%).**" in texto
    assert "As estatísticas descritivas (Tabela 2)" in texto


def test_declaracao_de_ia_em_quadro(ent) -> None:
    """Declaração de IA em quadro (ferramenta, etapa e uso, conferência do autor), com fonte e sem nota interna."""
    texto = FONTE.read_text(encoding="utf-8")
    secao = texto.split("## Declaração de uso de inteligência artificial generativa", 1)[1].split("\n## ", 1)[0]
    assert "**Quadro 2 — Declaração de uso de inteligência artificial generativa.**" in secao
    assert "| Ferramenta | Etapa e uso | O que o autor conferiu |" in secao
    assert "Fonte: Elaboração própria a partir de `docs/registro_uso_ia.md`." in secao
    for ferramenta in ("Gemini (Gem", "Gemini com Antigravity", "ChatGPT", "Claude (claude.ai)", "Claude Code", "Codex"):
        assert f"| {ferramenta}" in secao, ferramenta
    assert "NotebookLM" not in secao and "deve ser conferido pelo autor" not in secao
    blocos = ent.blocos_markdown(secao)
    i = next(k for k, b in enumerate(blocos) if b["tipo"] == "tabela")
    assert blocos[i - 1]["classe"] == "legenda" and blocos[i + 1]["classe"] == "fonte"
    assert all(len(linha) == 3 for linha in blocos[i]["linhas"]) and len(blocos[i]["linhas"]) == 6


VETADOS = ("centenas de séries", "isola a classe", "isola a contribuição da classe", "quase linear", "vence",
           "melhor modelo", "3.13", "não se aplica", "mede o viés", "Semana 15")


def test_fonte_sem_nao_verificado_nem_termos_vetados(ent) -> None:
    """Fonte de entrega: zero NÃO/NAO VERIFICADO (inclusive quebrado entre linhas), zero "NV" e zero termos vetados."""
    texto = FONTE.read_text(encoding="utf-8")
    assert not re.search(r"N[ÃA]O[\s>]+VERIFICAD", texto, re.IGNORECASE)
    assert not re.search(r"\bNV\b", texto)
    for termo in VETADOS:
        assert termo.lower() not in texto.lower(), termo


def test_referencias_com_destaque_nbr6023() -> None:
    """Cada referência tem exatamente um destaque (negrito) no título do periódico ou do livro."""
    texto = FONTE.read_text(encoding="utf-8")
    itens = [l for l in texto[texto.index("## Referências"):].splitlines() if l.startswith("- ")]
    assert len(itens) == 16
    for l in itens:
        assert l.count("**") == 2, l[:60]
    assert "**Journal of Money, Credit and Banking**, v. 39, supl. 1, p. 3-33, 2007" in texto


def test_pdf_e_docx_versionados(ent) -> None:
    """O PDF versionado tem 15 a 25 páginas e o DOCX versionado embute as 6 figuras de results/figures."""
    pdf = (RAIZ / ent.ARQ_PDF).read_bytes()
    assert ent.PAGINAS_MIN <= ent.pag.contar_paginas_pdf(pdf) <= ent.PAGINAS_MAX
    z = zipfile.ZipFile(RAIZ / ent.ARQ_DOCX)
    midias = sorted(n for n in z.namelist() if n.startswith("word/media/"))
    assert len(midias) == 6
    originais = {p.read_bytes() for p in (RAIZ / "results" / "figures").glob("*.png")}
    assert all(z.read(n) in originais for n in midias)
