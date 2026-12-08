"""Gera a versão de entrega da Etapa 3 (Pedido 4 da especificação v1.2): fonte única em Markdown, DOCX e PDF no padrão ABNT.

Uso, a partir da raiz do repositório (PowerShell)::

    .\\.venv\\Scripts\\python.exe scripts\\gerar_entrega_etapa3.py --criar-fonte   # uma vez: copia o artigo final
    .\\.venv\\Scripts\\python.exe scripts\\gerar_entrega_etapa3.py                 # gera DOCX e PDF e conta as páginas

- ``--criar-fonte`` cria ``article/entrega_etapa3/artigo_etapa3.md`` a partir de
  ``article/artigo_final.md``, removendo só as notas internas de rascunho (os blocos de
  citação de situação da versão, de base da revisão e de "rascunho a confirmar", que contêm
  o rótulo "Semana 15") e os parênteses "(provisório…)" dos títulos, e ajustando os caminhos
  das figuras para ``../../results/figures/``. Referências e marcações NÃO VERIFICADO do
  corpo do texto não são tocadas. Recusa sobrescrever uma fonte que já exista.
- Sem opção, lê a fonte e grava ``artigo_etapa3.docx`` (montado só com a biblioteca padrão:
  um DOCX é um ZIP de XML) e ``artigo_etapa3.pdf`` (o mesmo HTML ABNT de
  ``scripts/paginar_artigo.py``, impresso pelo Microsoft Edge sem interface).

Formato (Seção 13 da v1.2 e Seção 9.5 do plano): A4; margens de 3 cm em cima e à esquerda e
2 cm embaixo e à direita; Times New Roman 12; entrelinha 1,5; títulos com estilo; legenda
acima e fonte abaixo de tabelas e figuras; paginação no canto superior direito; referências
em espaço simples, alinhadas à esquerda (NBR 6023). A meta é 15 a 25 páginas **sem** reduzir
fonte ou margens; fora disso o script só informa (não corta nada).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import paginar_artigo as pag  # noqa: E402

ARQ_ORIGEM = Path("article") / "artigo_final.md"
PASTA_ENTREGA = Path("article") / "entrega_etapa3"
ARQ_FONTE = PASTA_ENTREGA / "artigo_etapa3.md"
ARQ_DOCX = PASTA_ENTREGA / "artigo_etapa3.docx"
ARQ_PDF = PASTA_ENTREGA / "artigo_etapa3.pdf"
PAGINAS_MIN, PAGINAS_MAX = pag.PAGINAS_MIN, pag.PAGINAS_MAX

# ------------------------------------------------------------------ fonte única (Markdown)
NOTAS_INTERNAS = (  # início de cada bloco de citação que é nota interna de rascunho
    "> **Situação desta versão",
    "> Base: `article/literatura_comparada.md`",
    "> Rascunho a confirmar pelo autor",
)
RE_TITULO_PROVISORIO = re.compile(r"^(#{2,4} .+?) \(provisóri[oa]s?[^)]*\)$")
RE_NV = re.compile(r"NÃO\s+(?:>\s*)?VERIFICAD")
CAMINHO_FIGURAS_ORIGEM = "](../results/figures/"
CAMINHO_FIGURAS_ENTREGA = "](../../results/figures/"
N_FIGURAS = 6


def contar_nv(texto: str) -> int:
    """Conta as marcações NÃO VERIFICADO (também quando quebradas entre linhas ou dentro de citação)."""
    return len(RE_NV.findall(texto))


def derivar_fonte(texto: str) -> tuple[str, dict]:
    """Deriva a fonte de entrega a partir do texto de ``artigo_final.md``; devolve o texto e um resumo do que mudou.

    Remove exatamente os 3 blocos de ``NOTAS_INTERNAS`` e o parêntese "(provisório…)" dos
    títulos; troca o caminho das figuras. Todo o resto fica byte a byte igual. Asserts: as 3
    notas foram encontradas, "Semana 15" some, as 6 figuras continuam e o número de
    marcações NÃO VERIFICADO só cai pelas que estavam dentro das notas removidas.
    """
    blocos = texto.split("\n\n")
    mantidos, notas, titulos = [], [], []
    for bloco in blocos:
        if bloco.startswith(NOTAS_INTERNAS) and all(l.startswith(">") for l in bloco.splitlines()):
            notas.append(bloco)
            continue
        m = RE_TITULO_PROVISORIO.match(bloco)
        if m and "\n" not in bloco:
            titulos.append((bloco, m.group(1)))
            bloco = m.group(1)
        mantidos.append(bloco)
    saida = "\n\n".join(mantidos).replace(CAMINHO_FIGURAS_ORIGEM, CAMINHO_FIGURAS_ENTREGA)
    assert len(notas) == len(NOTAS_INTERNAS), f"Notas internas encontradas: {len(notas)} (esperadas {len(NOTAS_INTERNAS)})"
    assert "Semana 15" not in saida, "Rótulo 'Semana 15' ainda presente"
    assert saida.count(CAMINHO_FIGURAS_ENTREGA) == N_FIGURAS and CAMINHO_FIGURAS_ORIGEM not in saida
    nv_notas = sum(contar_nv(n) for n in notas)
    assert contar_nv(saida) == contar_nv(texto) - nv_notas, "Marcação NÃO VERIFICADO do corpo foi alterada"
    resumo = {"notas_removidas": notas, "titulos_ajustados": titulos, "nv_origem": contar_nv(texto),
              "nv_fonte": contar_nv(saida), "nv_nas_notas": nv_notas}
    return saida, resumo


def criar_fonte(raiz: Path = RAIZ, informar=print) -> Path:
    """Grava ``article/entrega_etapa3/artigo_etapa3.md`` a partir do artigo final; recusa sobrescrever (``FileExistsError``)."""
    destino = raiz / ARQ_FONTE
    if destino.exists():
        raise FileExistsError(f"{ARQ_FONTE.as_posix()} já existe; a fonte única é editada à mão a partir daqui.")
    texto, resumo = derivar_fonte((raiz / ARQ_ORIGEM).read_text(encoding="utf-8"))
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(texto, encoding="utf-8", newline="\n")
    informar(f"[gravado] {ARQ_FONTE.as_posix()}: {len(resumo['notas_removidas'])} notas internas removidas, "
             f"{len(resumo['titulos_ajustados'])} títulos ajustados; NÃO VERIFICADO: {resumo['nv_origem']} → "
             f"{resumo['nv_fonte']} ({resumo['nv_nas_notas']} estavam só nas notas removidas)")
    return destino


# ------------------------------------------------------------------ leitura do Markdown
def blocos_markdown(texto: str) -> list[dict]:
    """Divide o Markdown do artigo em blocos tipados, com as mesmas regras de ``paginar_artigo.markdown_para_html``.

    Tipos: ``titulo`` (nível 1–4), ``tabela`` (cabeçalho e linhas), ``imagem`` (alt, src),
    ``citacao`` (blocos internos), ``lista`` (itens, ordenada, referências) e ``paragrafo``
    (classe ``legenda``, ``fonte`` ou vazia; legendas de quadro também são ``legenda``).
    Comentários HTML são descartados.
    """
    texto = re.sub(r"<!--.*?-->\n?", "", texto, flags=re.DOTALL)
    saida, em_referencias = [], False
    for bloco in re.split(r"\n\s*\n", texto.strip()):
        linhas = bloco.splitlines()
        primeira = linhas[0]
        titulo = re.match(r"^(#{1,4}) (.+)$", primeira)
        imagem = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", primeira)
        if titulo and len(linhas) == 1:
            em_referencias = titulo.group(2).startswith("Referências")
            saida.append({"tipo": "titulo", "nivel": len(titulo.group(1)), "texto": titulo.group(2)})
        elif all(l.startswith("|") for l in linhas) and len(linhas) >= 2:
            saida.append({"tipo": "tabela", "cabecalho": pag._celulas(linhas[0]),
                          "linhas": [pag._celulas(l) for l in linhas[2:]]})
        elif imagem and len(linhas) == 1:
            saida.append({"tipo": "imagem", "alt": imagem.group(1), "src": imagem.group(2)})
        elif all(l.startswith(">") for l in linhas):
            interno = "\n".join(re.sub(r"^> ?", "", l) for l in linhas)
            saida.append({"tipo": "citacao", "blocos": blocos_markdown(interno)})
        elif re.match(r"^(\s*)([-*]|\d+\.) ", primeira):
            itens, atual = [], []
            for l in linhas:
                if re.match(r"^([-*]|\d+\.) ", l):
                    if atual:
                        itens.append(" ".join(atual))
                    atual = [re.sub(r"^([-*]|\d+\.) (\[[ x]\] )?", "", l)]
                else:
                    atual.append(l.strip())
            itens.append(" ".join(atual))
            saida.append({"tipo": "lista", "itens": itens, "ordenada": bool(re.match(r"^\s*\d+\. ", primeira)),
                          "referencias": em_referencias})
        else:
            corrido = " ".join(l.strip() for l in linhas)
            classe = "legenda" if corrido.startswith(("**Tabela", "**Figura", "**Quadro")) else (
                "fonte" if corrido.startswith("Fonte:") else "")
            saida.append({"tipo": "paragrafo", "texto": corrido, "classe": classe})
    return saida


RE_INLINE = re.compile(r"`([^`]+)`|\*\*(.+?)\*\*|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")


def trechos_inline(texto: str, negrito: bool = False, italico: bool = False) -> list[dict]:
    """Quebra um trecho de Markdown em linha em pedaços com formatação (negrito, itálico, código).

    Usa as mesmas marcações de ``paginar_artigo._inline``. Devolve dicionários com
    ``texto``, ``negrito``, ``italico`` e ``codigo``.
    """
    saida, pos = [], 0
    for m in RE_INLINE.finditer(texto):
        if m.start() > pos:
            saida.append({"texto": texto[pos:m.start()], "negrito": negrito, "italico": italico, "codigo": False})
        if m.group(1) is not None:
            saida.append({"texto": m.group(1), "negrito": negrito, "italico": italico, "codigo": True})
        elif m.group(2) is not None:
            saida += trechos_inline(m.group(2), True, italico)
        else:
            saida += trechos_inline(m.group(3), negrito, True)
        pos = m.end()
    if pos < len(texto):
        saida.append({"texto": texto[pos:], "negrito": negrito, "italico": italico, "codigo": False})
    return saida


# ------------------------------------------------------------------ DOCX (biblioteca padrão)
TWIPS_CM = 566.929
EMU_CM = 360000
LARGURA_UTIL_CM = 21.0 - 3.0 - 2.0
W_NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
PAGINA = {"largura": 11906, "altura": 16838, "topo": 1701, "esquerda": 1701, "base": 1134, "direita": 1134,
          "cabecalho": 709}
ESTILO_TITULO = {1: "Title", 2: "Heading1", 3: "Heading2", 4: "Heading3"}


def _tw(cm: float) -> int:
    """Centímetros em twips (1/20 de ponto)."""
    return round(cm * TWIPS_CM)


def _estilo(id_: str, nome: str, ppr: str = "", rpr: str = "", base: str = "Normal", tipo: str = "paragraph") -> str:
    """XML de um estilo de parágrafo do ``styles.xml``."""
    base_xml = f'<w:basedOn w:val="{base}"/>' if base else ""
    return (f'<w:style w:type="{tipo}" w:styleId="{id_}"><w:name w:val="{nome}"/>{base_xml}<w:qFormat/>'
            f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")


def xml_estilos() -> str:
    """``word/styles.xml``: Times New Roman 12, entrelinha 1,5 e os estilos de título, legenda, fonte, tabela, citação e referência."""
    simples = '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
    sem_recuo = '<w:ind w:firstLine="0"/>'
    estilos = [
        _estilo("Normal", "Normal", f'<w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>'
                f'<w:ind w:firstLine="{_tw(1.25)}"/>', "", base=""),
        _estilo("Title", "Title", '<w:keepNext/><w:spacing w:after="240"/><w:jc w:val="center"/>' + sem_recuo,
                '<w:b/><w:sz w:val="28"/><w:szCs w:val="28"/>'),
        _estilo("Heading1", "heading 1", '<w:keepNext/><w:spacing w:before="360" w:after="120"/><w:jc w:val="left"/>'
                + sem_recuo + '<w:outlineLvl w:val="0"/>', "<w:b/><w:caps/>"),
        _estilo("Heading2", "heading 2", '<w:keepNext/><w:spacing w:before="240" w:after="120"/><w:jc w:val="left"/>'
                + sem_recuo + '<w:outlineLvl w:val="1"/>', "<w:b/>"),
        _estilo("Heading3", "heading 3", '<w:keepNext/><w:spacing w:before="240" w:after="120"/><w:jc w:val="left"/>'
                + sem_recuo + '<w:outlineLvl w:val="2"/>', "<w:b/>"),
        _estilo("Legenda", "Legenda ABNT", '<w:keepNext/><w:spacing w:before="240" w:after="60" w:line="240" '
                'w:lineRule="auto"/><w:jc w:val="left"/>' + sem_recuo, '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
        _estilo("Fonte", "Fonte ABNT", '<w:spacing w:before="60" w:after="240" w:line="240" w:lineRule="auto"/>'
                '<w:jc w:val="left"/>' + sem_recuo, '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
        _estilo("Tabela", "Texto de tabela", simples + '<w:jc w:val="center"/>' + sem_recuo,
                '<w:sz w:val="18"/><w:szCs w:val="18"/>'),
        _estilo("Figura", "Figura", simples + '<w:jc w:val="center"/>' + sem_recuo),
        _estilo("Citacao", "Citação longa", '<w:spacing w:before="120" w:after="120" w:line="240" w:lineRule="auto"/>'
                f'<w:ind w:left="{_tw(4)}" w:firstLine="0"/>', '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
        _estilo("Lista", "Lista", f'<w:ind w:left="{_tw(1.25)}" w:hanging="{_tw(0.6)}"/>'),
        _estilo("Referencia", "Referência NBR 6023", '<w:spacing w:before="0" w:after="240" w:line="240" '
                'w:lineRule="auto"/><w:jc w:val="left"/>' + sem_recuo, '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
        _estilo("Cabecalho", "header", '<w:jc w:val="right"/>' + simples + sem_recuo,
                '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
    ]
    fonte = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<w:styles {W_NS}><w:docDefaults><w:rPrDefault><w:rPr>{fonte}<w:sz w:val="24"/><w:szCs w:val="24"/>'
            '<w:lang w:val="pt-BR"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="360" '
            'w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>' + "".join(estilos) + "</w:styles>")


def _run(trecho: dict) -> str:
    """XML de um ``w:r`` com negrito, itálico ou fonte de código (Courier New 10)."""
    rpr = ("<w:b/>" if trecho["negrito"] else "") + ("<w:i/>" if trecho["italico"] else "")
    if trecho["codigo"]:
        rpr += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="20"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(trecho["texto"])}</w:t></w:r>'


def _paragrafo(texto: str, estilo: str = "Normal", prefixo: str = "", ppr_extra: str = "", negrito: bool = False) -> str:
    """XML de um parágrafo com estilo e marcação em linha."""
    runs = ([_run({"texto": prefixo, "negrito": False, "italico": False, "codigo": False})] if prefixo else [])
    runs += [_run(t) for t in trechos_inline(texto, negrito=negrito)]
    return f'<w:p><w:pPr><w:pStyle w:val="{estilo}"/>{ppr_extra}</w:pPr>{"".join(runs)}</w:p>'


def _tabela(bloco: dict) -> str:
    """XML de uma tabela com linhas horizontais finas (0,5 pt), cabeçalho em negrito repetido em cada página.

    Todas as linhas ficam com "manter com o próximo" (``keepNext``) e sem quebra interna
    (``cantSplit``): no Word, a tabela não se separa da legenda acima nem da fonte abaixo.
    """
    n_col = len(bloco["cabecalho"])
    borda = 'w:val="single" w:sz="4" w:space="0" w:color="000000"'
    largura = round(LARGURA_UTIL_CM * TWIPS_CM / n_col)
    partes = [f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:jc w:val="center"/><w:tblBorders>'
              f'<w:top {borda}/><w:bottom {borda}/><w:insideH {borda}/></w:tblBorders>'
              '<w:tblLayout w:type="autofit"/><w:tblCellMar><w:left w:w="40" w:type="dxa"/>'
              '<w:right w:w="40" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
              + f'<w:gridCol w:w="{largura}"/>' * n_col + "</w:tblGrid>"]
    for i, linha in enumerate([bloco["cabecalho"], *bloco["linhas"]]):
        trpr = '<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if i == 0 else '<w:trPr><w:cantSplit/></w:trPr>'
        celulas = []
        for j, c in enumerate(linha):
            jc = "<w:keepNext/>" + ('<w:jc w:val="left"/>' if j == 0 else "")
            celulas.append(f'<w:tc><w:tcPr><w:tcW w:w="{largura}" w:type="dxa"/></w:tcPr>'
                           f"{_paragrafo(c, 'Tabela', ppr_extra=jc, negrito=(i == 0))}</w:tc>")
        partes.append(f"<w:tr>{trpr}{''.join(celulas)}</w:tr>")
    return "".join(partes) + "</w:tbl>"


def _imagem(rid: str, id_num: int, nome: str, largura_cm: float, altura_cm: float) -> str:
    """XML de uma figura embutida em linha (``wp:inline``), centralizada."""
    cx, cy = round(largura_cm * EMU_CM), round(altura_cm * EMU_CM)
    nome = quoteattr(nome)
    return (f'<w:p><w:pPr><w:pStyle w:val="Figura"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" '
            f'distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{id_num}" name={nome}/><a:graphic><a:graphicData '
            'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr>'
            f'<pic:cNvPr id="{id_num}" name={nome}/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/>'
            '<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>")


def tamanho_figura_cm(caminho: Path) -> tuple[float, float]:
    """Largura e altura de impressão de um PNG em cm, pela resolução gravada (dpi), limitadas à largura útil de 16 cm."""
    with Image.open(caminho) as im:
        px_l, px_a = im.size
        dpi = float((im.info.get("dpi") or (96, 96))[0])
    largura, altura = px_l / dpi * 2.54, px_a / dpi * 2.54
    if largura > LARGURA_UTIL_CM:
        largura, altura = LARGURA_UTIL_CM, altura * LARGURA_UTIL_CM / largura
    return largura, altura


def tabelas_sem_fonte(blocos: list[dict]) -> list[str]:
    """Devolve a legenda (ou a 1ª célula) de cada tabela que NÃO tem uma linha "Fonte:" própria logo abaixo.

    Usada como trava na montagem do DOCX e do PDF: toda tabela da entrega precisa da sua fonte
    imediatamente depois dela (padrão ABNT), e a lista devolvida tem de ser vazia.
    """
    faltando = []
    for i, b in enumerate(blocos):
        if b["tipo"] != "tabela":
            continue
        seguinte = blocos[i + 1] if i + 1 < len(blocos) else {}
        if not (seguinte.get("tipo") == "paragrafo" and seguinte.get("classe") == "fonte"):
            anterior = blocos[i - 1] if i > 0 else {}
            faltando.append(anterior.get("texto", "") if anterior.get("classe") == "legenda" else " | ".join(b["cabecalho"]))
    return faltando


def montar_docx(texto_md: str, base: Path, destino: Path, titulo: str = "Artigo") -> dict:
    """Grava ``destino`` (DOCX) a partir do Markdown; imagens resolvidas a partir da pasta ``base``. Devolve contagens.

    O ZIP é determinístico (datas fixas), de modo que a mesma fonte gera os mesmos bytes.
    Asserts: toda imagem citada existe; toda tabela tem a sua linha "Fonte:" logo abaixo (presa
    à tabela pelo ``keepNext`` das linhas).
    """
    corpo, midias, contagem = [], [], {"tabelas": 0, "imagens": 0, "paragrafos": 0}

    def renderizar(blocos: list[dict], estilo_texto: str = "Normal") -> None:
        for b in blocos:
            if b["tipo"] == "titulo":
                corpo.append(_paragrafo(b["texto"], ESTILO_TITULO[b["nivel"]]))
            elif b["tipo"] == "tabela":
                corpo.append(_tabela(b))
                contagem["tabelas"] += 1
            elif b["tipo"] == "imagem":
                caminho = (base / b["src"]).resolve()
                assert caminho.exists(), f"Figura não encontrada: {b['src']}"
                rid = f"rIdImg{len(midias) + 1}"
                nome = f"figura{len(midias) + 1}{caminho.suffix}"
                midias.append((rid, nome, caminho))
                corpo.append(_imagem(rid, len(midias), nome, *tamanho_figura_cm(caminho)))
                contagem["imagens"] += 1
            elif b["tipo"] == "citacao":
                renderizar(b["blocos"], "Citacao")
            elif b["tipo"] == "lista":
                estilo = "Referencia" if b["referencias"] else ("Citacao" if estilo_texto == "Citacao" else "Lista")
                for i, item in enumerate(b["itens"], 1):
                    prefixo = "" if b["referencias"] else (f"{i}.\t" if b["ordenada"] else "•\t")
                    corpo.append(_paragrafo(item, estilo, prefixo))
            else:
                estilo = {"legenda": "Legenda", "fonte": "Fonte"}.get(b["classe"], estilo_texto)
                corpo.append(_paragrafo(b["texto"], estilo))
                contagem["paragrafos"] += 1

    blocos = blocos_markdown(texto_md)
    sem_fonte = tabelas_sem_fonte(blocos)
    assert not sem_fonte, f"Tabela(s) sem linha 'Fonte:' logo abaixo: {sem_fonte}"
    renderizar(blocos)
    p = PAGINA
    sect = (f'<w:sectPr><w:headerReference w:type="default" r:id="rIdCab"/><w:pgSz w:w="{p["largura"]}" '
            f'w:h="{p["altura"]}"/><w:pgMar w:top="{p["topo"]}" w:right="{p["direita"]}" w:bottom="{p["base"]}" '
            f'w:left="{p["esquerda"]}" w:header="{p["cabecalho"]}" w:footer="{p["cabecalho"]}" w:gutter="0"/></w:sectPr>')
    documento = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                 f'<w:document {W_NS}><w:body>{"".join(corpo)}{sect}</w:body></w:document>')
    cabecalho = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                 f'<w:hdr {W_NS}><w:p><w:pPr><w:pStyle w:val="Cabecalho"/></w:pPr><w:fldSimple w:instr=" PAGE ">'
                 '<w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:hdr>')
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rels_doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rIdEstilos" Type="{rel}/styles" Target="styles.xml"/>'
                f'<Relationship Id="rIdCab" Type="{rel}/header" Target="header1.xml"/>'
                + "".join(f'<Relationship Id="{rid}" Type="{rel}/image" Target="media/{nome}"/>' for rid, nome, _ in midias)
                + "</Relationships>")
    rels_pacote = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/>'
                   '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/'
                   'core-properties" Target="docProps/core.xml"/></Relationships>')
    tipos = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
             '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
             'wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/'
             'vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/header1.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
             '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.'
             'core-properties+xml"/></Types>')
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + escape(titulo) + "</dc:title>"
            "<dc:language>pt-BR</dc:language></cp:coreProperties>")
    partes = [("[Content_Types].xml", tipos), ("_rels/.rels", rels_pacote), ("docProps/core.xml", core),
              ("word/document.xml", documento), ("word/styles.xml", xml_estilos()),
              ("word/header1.xml", cabecalho), ("word/_rels/document.xml.rels", rels_doc)]
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for nome, conteudo in partes:
            z.writestr(zipfile.ZipInfo(nome, (1980, 1, 1, 0, 0, 0)), conteudo.encode("utf-8"), zipfile.ZIP_DEFLATED)
        for _, nome, caminho in midias:
            z.writestr(zipfile.ZipInfo(f"word/media/{nome}", (1980, 1, 1, 0, 0, 0)), caminho.read_bytes(),
                       zipfile.ZIP_DEFLATED)
    return contagem


# ------------------------------------------------------------------ PDF (Edge) e orquestração
CSS_BLOCOS = """
.bloco { break-inside: avoid; page-break-inside: avoid; margin: 0; }
.bloco .legenda { break-after: avoid; page-break-after: avoid; }
.bloco table, .bloco img { break-before: avoid; page-break-before: avoid; }
tr { break-inside: avoid; page-break-inside: avoid; }
code { overflow-wrap: anywhere; word-break: break-word; }
"""
RE_BLOCO = re.compile(
    r'(<p class="legenda">.*?</p>)\n(<table>.*?</table>|<img [^>]*>)((?:\n<p class="fonte">.*?</p>)?)', re.DOTALL)


def agrupar_blocos(html_corpo: str) -> str:
    """Envolve cada legenda com a sua tabela ou figura (e a linha "Fonte:" logo abaixo, se houver) num ``div.bloco``.

    Com ``CSS_BLOCOS`` (``break-inside: avoid``), a impressão não separa a legenda da tabela
    nem a tabela da sua fonte entre páginas. Asserts: toda legenda fica dentro de um bloco e
    todo bloco de tabela contém a sua linha "Fonte:".
    """
    saida = RE_BLOCO.sub(lambda m: f'<div class="bloco">{m.group(1)}\n{m.group(2)}{m.group(3)}</div>', html_corpo)
    soltas = re.sub(r'<div class="bloco">.*?</div>', "", saida, flags=re.DOTALL).count('<p class="legenda">')
    assert soltas == 0, f"{soltas} legenda(s) sem tabela ou figura logo abaixo"
    tabelas_sem_fonte_html = [b for b in re.findall(r'<div class="bloco">.*?</div>', saida, re.DOTALL)
                              if "<table>" in b and '<p class="fonte">' not in b]
    assert not tabelas_sem_fonte_html, f"{len(tabelas_sem_fonte_html)} tabela(s) sem a fonte dentro do bloco"
    return saida


def html_com_figuras_absolutas(texto_md: str, base: Path, titulo: str) -> str:
    """HTML ABNT de ``paginar_artigo.montar_html``, com legenda, tabela/figura e fonte agrupadas e figuras em ``file:`` absoluto.

    Acrescenta ``CSS_BLOCOS`` ao CSS ABNT (sem mudar fonte, margens nem entrelinha) e aplica
    ``agrupar_blocos``.
    """
    documento = pag.montar_html(texto_md, titulo).replace("</style>", CSS_BLOCOS + "</style>", 1)
    documento = documento.replace("<p><strong>Quadro", '<p class="legenda"><strong>Quadro')  # legenda de quadro
    inicio, fim = documento.index("<body>") + len("<body>"), documento.index("</body>")
    documento = documento[:inicio] + agrupar_blocos(documento[inicio:fim]) + documento[fim:]

    def trocar(m: re.Match) -> str:
        caminho = (base / m.group(1)).resolve()
        assert caminho.exists(), f"Figura não encontrada: {m.group(1)}"
        return f'src="{caminho.as_uri()}"'

    return re.sub(r'src="([^"]+)"', trocar, documento)


def gerar(raiz: Path = RAIZ, informar=print, com_pdf: bool = True) -> dict:
    """Gera o DOCX e (se ``com_pdf`` e houver Edge) o PDF da fonte de entrega; devolve contagens e páginas.

    O número de páginas do DOCX depende do editor de texto e fica NÃO VERIFICADO aqui; o do
    PDF é contado no arquivo gerado.
    """
    fonte = raiz / ARQ_FONTE
    texto = fonte.read_text(encoding="utf-8")
    titulo = re.search(r"^# (.+)$", texto, re.MULTILINE).group(1)
    contagem = montar_docx(texto, fonte.parent, raiz / ARQ_DOCX, titulo)
    informar(f"[gravado] {ARQ_DOCX.as_posix()}: {contagem['tabelas']} tabelas, {contagem['imagens']} figuras "
             "(páginas no editor: NÃO VERIFICADO)")
    resultado = {**contagem, "paginas_pdf": None}
    if not com_pdf:
        return resultado
    navegador = pag.localizar_edge()
    if navegador is None:
        informar("[aviso] Microsoft Edge não encontrado: PDF e contagem de páginas NÃO VERIFICADOS.")
        return resultado
    with tempfile.TemporaryDirectory() as tmp:
        arq_html = Path(tmp) / "artigo_etapa3.html"
        arq_html.write_text(html_com_figuras_absolutas(texto, fonte.parent, titulo), encoding="utf-8", newline="\n")
        pag.imprimir_pdf(arq_html, raiz / ARQ_PDF, navegador)
    paginas = pag.contar_paginas_pdf((raiz / ARQ_PDF).read_bytes())
    situacao = "dentro" if PAGINAS_MIN <= paginas <= PAGINAS_MAX else "FORA"
    informar(f"[gravado] {ARQ_PDF.as_posix()}: {paginas} páginas ({situacao} da meta de {PAGINAS_MIN} a "
             f"{PAGINAS_MAX}, sem reduzir fonte ou margens)")
    resultado["paginas_pdf"] = paginas
    return resultado


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada: ``--criar-fonte`` cria a fonte; sem opção gera DOCX e PDF. Devolve 0 (o teste seco só informa a faixa)."""
    p = argparse.ArgumentParser(description="Versão de entrega da Etapa 3: fonte Markdown, DOCX e PDF (ABNT).")
    p.add_argument("--criar-fonte", action="store_true", help="cria a fonte a partir de article/artigo_final.md")
    args = p.parse_args(argv)
    if args.criar_fonte:
        criar_fonte(RAIZ)
    else:
        gerar(RAIZ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
