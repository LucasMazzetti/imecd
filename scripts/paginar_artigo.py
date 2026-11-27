"""Pagina o artigo final (WP-15) na formatação da Seção 9.5 do plano e conta as páginas.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\paginar_artigo.py

Converte ``article/artigo_final.md`` em HTML com a formatação ABNT da Seção 9.5 (A4; margens
de 3 cm em cima e à esquerda e 2 cm embaixo e à direita; Times New Roman 12; entrelinha 1,5;
legendas, notas, tabelas e referências em tamanho menor e espaço simples; paginação no canto
superior direito), imprime em PDF com o Microsoft Edge sem interface e conta as páginas.
Grava ``article/build/artigo_final.html`` e ``article/build/artigo_final.pdf`` (pasta ignorada
pelo git). O critério do WP-15 é ficar entre 15 e 25 páginas **sem** reduzir fonte ou margens
do corpo do texto: as constantes de ``CSS_ABNT`` não devem ser alteradas para caber.

É uma prévia de paginação: a versão de entrega em DOCX/PDF segue a Seção 9.5 e deve ter a
contagem conferida de novo no editor de texto.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQ_ARTIGO = Path("article") / "artigo_final.md"
PASTA_BUILD = Path("article") / "build"
PAGINAS_MIN, PAGINAS_MAX = 15, 25
CSS_ABNT = """
@page { size: A4; margin: 3cm 2cm 2cm 3cm; @top-right { content: counter(page); font: 10pt "Times New Roman", serif; } }
body { font-family: "Times New Roman", Times, serif; font-size: 12pt; line-height: 1.5; text-align: justify; margin: 0; }
h1 { font-size: 14pt; text-align: center; line-height: 1.5; margin: 0 0 12pt; }
h2 { font-size: 12pt; font-weight: bold; text-transform: uppercase; margin: 18pt 0 6pt; break-after: avoid; }
h3, h4 { font-size: 12pt; font-weight: bold; margin: 12pt 0 6pt; break-after: avoid; }
p { margin: 0 0 6pt; text-indent: 1.25cm; }
li p, blockquote p, td p { text-indent: 0; }
blockquote { font-size: 10pt; line-height: 1.0; margin: 6pt 0 6pt 4cm; }
.legenda { text-indent: 0; text-align: left; font-size: 10pt; line-height: 1.0; margin: 12pt 0 3pt; break-after: avoid; }
.fonte { text-indent: 0; text-align: left; font-size: 10pt; line-height: 1.0; margin: 3pt 0 12pt; }
table { border-collapse: collapse; font-size: 9pt; line-height: 1.0; margin: 0 auto; width: 100%; break-inside: auto; }
th, td { border-top: 0.5pt solid #000; border-bottom: 0.5pt solid #000; padding: 1.5pt 2pt; text-align: center; vertical-align: top; }
td:first-child, th:first-child { text-align: left; }
img { display: block; max-width: 100%; margin: 0 auto; }
ul, ol { margin: 0 0 6pt 0; }
code { font-family: "Courier New", monospace; font-size: 10pt; }
.referencias li { font-size: 10pt; line-height: 1.0; margin-bottom: 6pt; }
"""


def _inline(texto: str) -> str:
    """Converte a marcação em linha (código, negrito e itálico) de um trecho já escapado para HTML."""
    texto = html.escape(texto, quote=False)
    texto = re.sub(r"`([^`]+)`", r"<code>\1</code>", texto)
    texto = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", texto)
    texto = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", texto)
    return texto


def _celulas(linha: str) -> list[str]:
    """Células de uma linha de tabela Markdown."""
    return [c.strip() for c in linha.strip().strip("|").split("|")]


def markdown_para_html(texto: str) -> str:
    """Converte o subconjunto de Markdown usado no artigo (títulos, parágrafos, listas, citações, tabelas e imagens) em HTML.

    Comentários HTML (os marcadores ``<!-- TAB… -->``) são descartados. Parágrafos que começam
    por ``**Tabela`` ou ``**Figura`` viram legenda (classe ``legenda``) e os que começam por
    ``Fonte:`` viram nota de fonte (classe ``fonte``), no padrão da Seção 9.5. Itens de lista
    depois do título "Referências" recebem a classe ``referencias``.
    """
    texto = re.sub(r"<!--.*?-->\n?", "", texto, flags=re.DOTALL)
    blocos, saida, em_referencias = re.split(r"\n\s*\n", texto.strip()), [], False
    for bloco in blocos:
        linhas = bloco.splitlines()
        primeira = linhas[0]
        titulo = re.match(r"^(#{1,4}) (.+)$", primeira)
        if titulo and len(linhas) == 1:
            nivel = len(titulo.group(1))
            em_referencias = titulo.group(2).startswith("Referências")
            saida.append(f"<h{nivel}>{_inline(titulo.group(2))}</h{nivel}>")
        elif all(l.startswith("|") for l in linhas) and len(linhas) >= 2:
            cab, corpo = _celulas(linhas[0]), linhas[2:]
            partes = ["<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cab) + "</tr></thead><tbody>"]
            partes += ["<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in _celulas(l)) + "</tr>" for l in corpo]
            saida.append("".join(partes) + "</tbody></table>")
        elif re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", primeira) and len(linhas) == 1:
            alt, src = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", primeira).groups()
            saida.append(f'<img alt="{html.escape(alt)}" src="{html.escape(src)}">')
        elif all(l.startswith(">") for l in linhas):
            interno = markdown_para_html("\n".join(re.sub(r"^> ?", "", l) for l in linhas))
            saida.append(f"<blockquote>{interno}</blockquote>")
        elif re.match(r"^(\s*)([-*]|\d+\.) ", primeira):
            ordenada = bool(re.match(r"^\s*\d+\. ", primeira))
            itens, atual = [], []
            for l in linhas:
                if re.match(r"^([-*]|\d+\.) ", l):
                    if atual:
                        itens.append(" ".join(atual))
                    atual = [re.sub(r"^([-*]|\d+\.) (\[[ x]\] )?", "", l)]
                else:
                    atual.append(l.strip())
            itens.append(" ".join(atual))
            tag = "ol" if ordenada else "ul"
            classe = ' class="referencias"' if em_referencias else ""
            saida.append(f"<{tag}{classe}>" + "".join(f"<li>{_inline(i)}</li>" for i in itens) + f"</{tag}>")
        else:
            corrido = " ".join(l.strip() for l in linhas)
            classe = ""
            if corrido.startswith(("**Tabela", "**Figura")):
                classe = ' class="legenda"'
            elif corrido.startswith("Fonte:"):
                classe = ' class="fonte"'
            saida.append(f"<p{classe}>{_inline(corrido)}</p>")
    return "\n".join(saida)


def montar_html(texto_md: str, titulo: str = "Artigo final") -> str:
    """Documento HTML completo com o ``CSS_ABNT`` e o corpo convertido de ``texto_md``."""
    return (f'<!doctype html>\n<html lang="pt-BR"><head><meta charset="utf-8"><title>{html.escape(titulo)}</title>'
            f"<style>{CSS_ABNT}</style></head><body>\n{markdown_para_html(texto_md)}\n</body></html>\n")


def contar_paginas_pdf(conteudo: bytes) -> int:
    """Número de páginas de um PDF: o maior ``/Count`` dos nós ``/Type /Pages`` (ou o total de ``/Type /Page``)."""
    contagens = [int(n) for n in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", conteudo, re.DOTALL)]
    contagens += [int(n) for n in re.findall(rb"/Count\s+(\d+)[^>]*?/Type\s*/Pages\b", conteudo, re.DOTALL)]
    if contagens:
        return max(contagens)
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", conteudo))


def localizar_edge() -> Path | None:
    """Caminho do Microsoft Edge (``msedge`` no PATH ou instalação padrão em Arquivos de Programas); ``None`` se ausente."""
    no_path = shutil.which("msedge")
    if no_path:
        return Path(no_path)
    for var in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(var)
        if base:
            candidato = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if candidato.exists():
                return candidato
    return None


def imprimir_pdf(arq_html: Path, arq_pdf: Path, navegador: Path) -> Path:
    """Imprime ``arq_html`` em ``arq_pdf`` com o navegador sem interface (sem cabeçalho e rodapé do navegador)."""
    arq_pdf.unlink(missing_ok=True)
    subprocess.run([str(navegador), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                    "--no-pdf-header-footer", f"--print-to-pdf={arq_pdf}", arq_html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    if not arq_pdf.exists():
        raise RuntimeError("O navegador não gerou o PDF.")
    return arq_pdf


def paginar(raiz: Path = RAIZ, informar=print) -> int | None:
    """Gera o HTML e, se houver Edge, o PDF do artigo final; devolve o número de páginas (ou ``None`` sem navegador)."""
    build = raiz / PASTA_BUILD
    build.mkdir(parents=True, exist_ok=True)
    texto = (raiz / ARQ_ARTIGO).read_text(encoding="utf-8")
    # as imagens do Markdown são relativas a article/; o HTML fica em article/build/
    texto = texto.replace("](../results/", "](../../results/")
    arq_html = build / "artigo_final.html"
    arq_html.write_text(montar_html(texto), encoding="utf-8", newline="\n")
    informar(f"[gravado] {arq_html.relative_to(raiz).as_posix()}")
    navegador = localizar_edge()
    if navegador is None:
        informar("[aviso] Microsoft Edge não encontrado: contagem de páginas NÃO VERIFICADA.")
        return None
    arq_pdf = imprimir_pdf(arq_html, build / "artigo_final.pdf", navegador)
    paginas = contar_paginas_pdf(arq_pdf.read_bytes())
    situacao = "dentro" if PAGINAS_MIN <= paginas <= PAGINAS_MAX else "FORA"
    informar(f"[gravado] {arq_pdf.relative_to(raiz).as_posix()}: {paginas} páginas ({situacao} do limite de "
             f"{PAGINAS_MIN} a {PAGINAS_MAX}, sem reduzir fonte ou margens)")
    return paginas


if __name__ == "__main__":
    n = paginar()
    sys.exit(0 if n is None or PAGINAS_MIN <= n <= PAGINAS_MAX else 1)
