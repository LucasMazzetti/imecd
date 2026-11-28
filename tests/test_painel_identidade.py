"""Testes da Parte A da extensão do painel: identidade do site, "Sobre o estudo" e Modo Seminário.

Conferem que o nome do site existe numa única constante (``NOME_SITE`` em
``scripts/exportar_painel.py``) e chega à página só por ``docs/dados.js``; que o topo não cita
trabalho, Semana nem UFJF e que a autoria (lida do README) fica no rodapé; que a seção "Sobre o
estudo" existe e não tem números de resultado escritos à mão; que cada passo do Modo Seminário
corresponde a uma seção real do painel e ao roteiro falado; e, via Node (se instalado), que a
integração das teclas P e S e a navegação entre passos se comportam como documentado.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def exp():
    """Módulo ``scripts/exportar_painel.py``."""
    spec = importlib.util.spec_from_file_location("exportar_painel_identidade", RAIZ / "scripts" / "exportar_painel.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def dados() -> dict:
    """Objeto de ``window.DADOS_CADERNO`` em ``docs/dados.js``."""
    texto = (DOCS / "dados.js").read_text(encoding="utf-8")
    return json.loads(texto.split("window.DADOS_CADERNO = ", 1)[1].rsplit(";", 1)[0])


@pytest.fixture(scope="module")
def html() -> str:
    """Conteúdo de ``docs/index.html``."""
    return (DOCS / "index.html").read_text(encoding="utf-8")


# ============================================================================ nome do site
def test_nome_do_site_numa_constante_unica(exp, dados) -> None:
    """O nome aparece uma vez no exportador (a constante) e em nenhum outro arquivo escrito à mão do painel."""
    fonte_exp = (RAIZ / "scripts" / "exportar_painel.py").read_text(encoding="utf-8")
    assert exp.NOME_SITE == "Observatório de Inflação e Renda"
    assert fonte_exp.count(exp.NOME_SITE) == 1
    for arq in ("index.html", "caderno.js", "caderno_logica.js", "caderno.css"):
        texto = (DOCS / arq).read_text(encoding="utf-8")
        assert exp.NOME_SITE not in texto, arq
        assert "caderno do ipca" not in texto.lower(), arq
    assert dados["identidade"]["nome"] == exp.NOME_SITE
    assert dados["versao"].startswith(exp.NOME_SITE)


def test_pagina_recebe_o_nome_de_dados_js(html) -> None:
    """Título, marca lateral e topo do celular são preenchidos por ``caderno.js`` a partir de ``D.identidade``."""
    assert html.count("data-nome-site") == 2 and 'id="subtitulo-site"' in html
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert "document.title = `${I.nome}" in js and 'querySelectorAll("[data-nome-site]")' in js


# ===================================================================== topo e rodapé
def test_topo_sem_trabalho_semana_nem_ufjf(html, dados) -> None:
    """Nem o cabeçalho estático (até a navegação) nem o subtítulo exportado citam trabalho, Semana, Etapa ou UFJF."""
    topo = html.split("<nav>", 1)[0].lower()
    subtitulo = dados["identidade"]["subtitulo"].lower()
    for termo in ("trabalho", "semana", "ufjf", "etapa"):
        assert termo not in topo, termo
        assert termo not in subtitulo, termo


def test_autoria_no_rodape_lida_do_readme(exp, html, dados) -> None:
    """A autoria fica no rodapé e é a do README (autor e disciplina), sem campo NÃO DISPONÍVEL."""
    rodape = html.split("<footer>", 1)[1].split("</footer>", 1)[0]
    assert 'id="rodape-autoria"' in rodape
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    ident = dados["identidade"]
    assert ident == exp.identidade_site(readme)
    assert f"**Autor:** {ident['autor']}" in readme and f"**Disciplina:** {ident['disciplina']}" in readme
    assert exp.NAO_DISPONIVEL not in (ident["autor"], ident["disciplina"])
    assert "$(\"rodape-autoria\").textContent = `${I.autor} · ${I.disciplina}`" in (DOCS / "caderno.js").read_text(encoding="utf-8")


def test_identidade_sem_readme_marca_nao_disponivel(exp) -> None:
    """Sem as linhas de autoria no README, o exportador escreve NÃO DISPONÍVEL em vez de inventar."""
    ident = exp.identidade_site("# README sem autoria\n")
    assert ident["autor"] == ident["disciplina"] == exp.NAO_DISPONIVEL == "NÃO DISPONÍVEL"


# ===================================================================== sobre o estudo
def test_secao_sobre_o_estudo(html) -> None:
    """A seção "Sobre o estudo" existe, está na navegação e não tem números escritos à mão no HTML."""
    assert '<a href="#sobre">Sobre o estudo</a>' in html
    secao = html.split('<section id="sobre" class="secao"', 1)[1].split("</section>", 1)[0]
    assert '<h2 id="t-sobre">Sobre o estudo</h2>' in secao
    for id_ in ("frase-sobre", "sobre-desenho", "sobre-limites", "regra-dec016-sobre", "sobre-uso", "sobre-autoria"):
        assert f'id="{id_}"' in secao, id_
    texto = re.sub(r"<[^>]+>", " ", secao)
    assert not re.search(r"\d", texto), "número escrito à mão na seção Sobre o estudo"


def test_textos_de_sobre_sem_numeros_digitados() -> None:
    """Os textos da função ``sobre()`` só têm números vindos de ``D`` (nenhum dígito literal fora de ``${…}``)."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    corpo = js.split("function sobre() {", 1)[1].split("\n  }\n", 1)[0]
    sem_interp = re.sub(r"\$\{[^}]*\}", "", corpo).replace("SHA-256", "SHA")  # nome do algoritmo, não um resultado
    literais = [x for x in re.findall(r'"[^"]*"|`[^`]*`', sem_interp) if " " in x]  # frases exibidas; ids não têm espaço
    assert len(literais) >= 10
    for lit in literais:
        assert not re.search(r"\d", lit), lit


# ======================================================================== modo seminário
def test_passos_do_seminario_vem_do_roteiro_e_existem_no_painel(exp, html, dados) -> None:
    """Cada passo do Modo Seminário é uma seção real do painel citada no roteiro falado, na ordem do roteiro."""
    roteiro = (RAIZ / "article" / "seminario" / "roteiro_falado.md").read_text(encoding="utf-8")
    assert dados["seminario"] == exp.roteiro_seminario(roteiro)
    titulos = set(re.findall(r'<h2 id="t-[\w-]+">([^<]+)</h2>', html))
    assert dados["seminario"]
    for passo in dados["seminario"]:
        assert passo["secao"] in titulos, passo
        assert f"## [{passo['tempo']}] {passo['bloco']} (" in roteiro, passo


def test_roteiro_sem_painel_nao_gera_passo(exp) -> None:
    """Bloco só com slides não vira passo; bloco com várias seções gera um passo por seção."""
    texto = ('## [0:00–1:00] Abertura (slides 1 e 2)\n\ntexto\n\n'
             '## [1:00–3:00] Resultados (slide 3 e painel, seções "Placar" e "Previsões")\n')
    assert exp.roteiro_seminario(texto) == [
        {"tempo": "1:00–3:00", "bloco": "Resultados", "secao": "Placar"},
        {"tempo": "1:00–3:00", "bloco": "Resultados", "secao": "Previsões"},
    ]


def test_botoes_e_barra_dos_modos(html) -> None:
    """A página tem os botões P e S e a barra do seminário; a barra some na impressão."""
    assert 'id="botao-apresentacao"' in html and 'id="botao-seminario"' in html and 'id="barra-seminario"' in html
    css = (DOCS / "caderno.css").read_text(encoding="utf-8")
    assert "body.seminario .barra-seminario" in css
    impressao = css.split("@media print", 1)[1]
    assert ".barra-seminario" in impressao


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_dos_modos_p_e_s(tmp_path: Path, dados) -> None:
    """P alterna a apresentação; S liga apresentação + seminário e desliga os dois; P encerra o seminário; passos ficam no intervalo."""
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
eval(fs.readFileSync(process.argv[3], "utf-8"));
const L = window.CadernoLogica;
const s0 = { apresentacao: false, seminario: false };
const s1 = L.alternarModos(s0, "s");
const s2 = L.alternarModos(s1, "p");
const s3 = L.alternarModos(s0, "p");
const s4 = L.alternarModos(s3, "s");
const s5 = L.alternarModos(s4, "s");
const s6 = L.alternarModos(s0, "x");
const n = Number(process.argv[2]);
console.log(JSON.stringify({ s1, s2, s3, s4, s5, s6, inalterado: s0,
  passos: [L.passoSeminario(n, 0, -1), L.passoSeminario(n, 0, 1), L.passoSeminario(n, n - 1, 1), L.passoSeminario(0, 0, 1)],
  texto: L.textoPassoSeminario({ tempo: "1:00–3:00", bloco: "Dados", secao: "Placar" }, 0, n) }));
"""
    caminho = tmp_path / "teste_modos.js"
    caminho.write_text(script, encoding="utf-8")
    n = len(dados["seminario"])
    r = subprocess.run([NODE, str(caminho), str(n), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["s1"] == {"apresentacao": True, "seminario": True}
    assert out["s2"] == {"apresentacao": False, "seminario": False}
    assert out["s3"] == {"apresentacao": True, "seminario": False}
    assert out["s4"] == {"apresentacao": True, "seminario": True}
    assert out["s5"] == {"apresentacao": False, "seminario": False}
    assert out["s6"] == out["inalterado"] == {"apresentacao": False, "seminario": False}
    assert out["passos"] == [0, 1, n - 1, -1]
    assert out["texto"].startswith(f"Seminário · tela 1 de {n} · [1:00–3:00] Dados — Placar")
