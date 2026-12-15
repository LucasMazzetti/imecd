"""Testes de ``scripts/capturar_painel.py`` (capturas do painel, comparação de imagens e checagem do console).

As funções puras são testadas com dados sintéticos. Com o Edge instalado, o teste também confere que
a verificação acusa erros de propósito numa página de teste, e que o painel real não tem erro no
console nem elemento cortado em 1366 × 768 (tela de notebook) em nenhuma das 14 seções.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"


@pytest.fixture(scope="module")
def cap():
    """Módulo ``scripts/capturar_painel.py``."""
    spec = importlib.util.spec_from_file_location("capturar_painel", RAIZ / "scripts" / "capturar_painel.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def edge(cap):
    """Caminho do Edge (pula os testes que precisam dele se não estiver instalado)."""
    caminho = cap.localizar_edge()
    if caminho is None:
        pytest.skip("Microsoft Edge não instalado")
    return caminho


def test_secoes_do_menu_e_nomes_das_capturas(cap) -> None:
    """As 14 seções saem na ordem do menu, e os nomes seguem ``NN_<secao>_<largura>.png``."""
    secoes = cap.secoes_do_menu((DOCS / "index.html").read_text(encoding="utf-8"))
    assert len(secoes) == 14 and secoes[0] == "resposta" and secoes[-1] == "sobre"
    assert secoes.index("conclusoes") == secoes.index("ano-2026") + 1 == secoes.index("extensao") - 1
    assert cap.nome_captura(1, "resposta", 1920) == "01_resposta_1920.png"
    assert cap.nome_captura(11, "conclusoes", 390) == "11_conclusoes_390.png"
    assert cap.RE_CAPTURA.match("10_ano-2026_390.png") and not cap.RE_CAPTURA.match("notas.png")
    assert cap.TAMANHOS == {1920: 1600, 390: 3600}


def test_pagina_iframe(cap) -> None:
    """A página auxiliar tem só um ``iframe`` com a largura e a altura pedidas."""
    html = cap.pagina_iframe("file:///x/index.html#serie", 390, 3600)
    assert '<iframe src="file:///x/index.html#serie" width="390" height="3600"' in html
    assert html.count("<iframe") == 1 and "<script" not in html


def test_diferenca_imagens(cap) -> None:
    """Conta os pixels diferentes a partir da coluna ``x0`` e acusa tamanhos diferentes."""
    a = Image.new("RGB", (10, 6), "white")
    b = a.copy()
    assert cap.diferenca_imagens(a, b)["pixels_diferentes"] == 0
    b.putpixel((1, 2), (0, 0, 0))
    b.putpixel((7, 4), (0, 0, 0))
    d = cap.diferenca_imagens(a, b)
    assert (d["pixels_diferentes"], d["primeira_linha"], d["ultima_linha"]) == (2, 2, 4)
    assert cap.diferenca_imagens(a, b, x0=5)["pixels_diferentes"] == 1
    assert cap.diferenca_imagens(a, Image.new("RGB", (10, 7)))["mesmo_tamanho"] is False


def test_pagina_instrumentada_e_leitura_do_resultado(cap) -> None:
    """O script de verificação entra logo depois do ``<meta charset>``, antes dos scripts do painel; o resultado é lido do DOM."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    nova = cap.pagina_instrumentada(html)
    assert nova.index(cap.SCRIPT_VERIFICACAO) < nova.index('<script src="dados.js">')
    assert nova.index("<meta charset") < nova.index(cap.SCRIPT_VERIFICACAO)
    assert nova.replace("\n" + cap.SCRIPT_VERIFICACAO, "", 1) == html
    dom = '<body><pre id="verificacao-painel">{&quot;erros&quot;: [], &quot;secoes&quot;: []}</pre></body>'
    assert cap.ler_resultado(dom) == {"erros": [], "secoes": []}
    with pytest.raises(RuntimeError):
        cap.ler_resultado("<body></body>")


def test_verificacao_acusa_erros_de_proposito(cap, edge, tmp_path: Path) -> None:
    """Numa página de teste com ``console.error``, exceção, imagem ausente e bloco largo demais, tudo é registrado."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "index.html").write_text(
        '<!doctype html><html><head><meta charset="utf-8"><script>console.error("erro de teste");</script></head><body>'
        '<nav id="lateral"><nav><a href="#a">A</a></nav></nav>'
        '<section id="a" class="secao ativa"><div style="width:5000px;height:20px">largo</div>'
        '<img src="nao_existe.png" alt=""></section>'
        '<script>setTimeout(function () { throw new Error("falha de teste"); }, 0);</script></body></html>',
        encoding="utf-8")
    res = cap.verificar_console_e_layout(edge, tmp_path / "tmp", docs=docs)
    tipos = {e["tipo"] for e in res["erros"]}
    assert {"console.error", "pageerror", "recurso"} <= tipos, res["erros"]
    assert res["secoes"][0]["n_cortados"] >= 1


def test_painel_sem_erros_no_console_e_sem_cortes_no_notebook(cap, edge, tmp_path: Path) -> None:
    """Painel real em 1366 × 768: nenhum erro no console e, nas 14 seções, seção ativa, sem rolagem horizontal da
    página e sem elemento passando da borda (tabelas e mapas com rolagem própria são permitidos)."""
    res = cap.verificar_console_e_layout(edge, tmp_path)
    assert res["erros"] == []
    secoes = cap.secoes_do_menu((DOCS / "index.html").read_text(encoding="utf-8"))
    assert [s["secao"] for s in res["secoes"]] == secoes
    for s in res["secoes"]:
        assert s["ativa"] and s["altura"] > 0, s
        assert s["largura_documento"] <= s["largura_janela"] and s["n_cortados"] == 0, s


def test_captura_estreita_feita_no_iframe(cap, edge, tmp_path: Path) -> None:
    """Uma captura de 390 px (menor que a janela mínima do Edge) sai com 390 px, e a página auxiliar é apagada."""
    arq = cap.capturar(edge, DOCS / "index.html", "conclusoes", 390, 900, tmp_path / "t_390.png")
    with Image.open(arq) as img:
        assert img.size == (390, 900)
    assert not list(tmp_path.glob("*.iframe.html"))
