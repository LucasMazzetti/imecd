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


# ================================================================ correções da revisão da Parte A
@pytest.mark.parametrize("readme", [
    "**Autor:**\n**Disciplina:** Disciplina X\n",
    "**Autor:**   \n**Disciplina:** Disciplina X\n",
    "**Autor:**\r\n**Disciplina:** Disciplina X\r\n",
])
def test_autor_vazio_nao_copia_a_linha_seguinte(exp, readme) -> None:
    """Campo ``**Autor:**`` vazio vira NÃO DISPONÍVEL; a leitura fica na mesma linha e não copia a disciplina."""
    ident = exp.identidade_site(readme)
    assert ident["autor"] == exp.NAO_DISPONIVEL
    assert ident["disciplina"] == "Disciplina X"


def test_titulos_das_extensoes_iguais_no_menu_e_no_h2(html) -> None:
    """As seções da DEC-031 e a extensão futura têm o mesmo título no menu e no ``h2`` (o Modo Seminário acha a
    seção pelo ``h2``).

    Ordem: ``#ancora``, ``#variaveis-economicas``, ``#ano-2026``, ``#conclusoes`` e ``#extensao`` (a "Extensão
    futura"), seguidas. Os subtítulos ``.sobre`` de ``#ano-2026`` e ``#conclusoes`` são os pedidos, e as seções
    não ganharam estilo, cor ou fonte próprios.
    """
    nav = html.split("<nav>", 1)[1].split("</nav>", 1)[0]
    menu = dict(re.findall(r'<a href="#([\w-]+)">([^<]+)</a>', nav))
    for secao, titulo in (("variaveis-economicas", "Extensão: Focus e variáveis exógenas"),
                          ("ano-2026", "2026: avaliação e previsão de nov/2026"),
                          ("conclusoes", "Principais conclusões"),
                          ("extensao", "Extensão futura: território e renda")):
        assert menu[secao] == titulo
        assert f'<h2 id="t-{secao}">{titulo}</h2>' in html
    ids = list(menu)
    a = ids.index("ancora")
    assert ids[a:a + 5] == ["ancora", "variaveis-economicas", "ano-2026", "conclusoes", "extensao"]
    for secao_id, subtitulo in (("ano-2026", "Fora do recorte 2005–2025: avaliação descritiva e confronto prospectivo"),
                                ("conclusoes", "Síntese dos resultados, limites e próximos passos")):
        secao = html.split(f'<section id="{secao_id}" class="secao" aria-labelledby="t-{secao_id}">', 1)[1].split(
            "</section>", 1)[0]
        assert secao.lstrip().startswith(f'<p class="sobre">{subtitulo}</p>')
        assert "style=" not in secao and "<style" not in secao


def test_sobre_descreve_holm_por_familia_janela_e_horizonte() -> None:
    """A seção "Sobre o estudo" descreve o ajuste de Holm por família, janela e horizonte (como em ``e3_t02``)."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    corpo = js.split("function sobre() {", 1)[1].split("\n  }\n", 1)[0]
    assert "ajuste de Holm por família, janela e horizonte" in corpo


def test_barra_do_seminario_tem_botoes_explicitos(html) -> None:
    """A barra do seminário (fora do menu lateral) tem os botões Anterior, Próxima e Sair, com alvo de toque de 44 px."""
    barra = html.split('id="barra-seminario"', 1)[1].split("</div>\n  </div>", 1)[0]
    assert 'id="seminario-anterior"' in barra and "Anterior" in barra
    assert 'id="seminario-proxima"' in barra and "Próxima" in barra
    assert 'id="seminario-sair"' in barra and "Sair" in barra
    lateral = html.split('<aside id="lateral"', 1)[1].split("</aside>", 1)[0]
    assert "seminario-anterior" not in lateral
    css = (DOCS / "caderno.css").read_text(encoding="utf-8")
    assert "min-height: 44px" in css.split("/* Barra fixa embaixo", 1)[1].split("/* ----", 1)[0]


def test_teclas_de_modo_ignoram_repeticao() -> None:
    """Segurar P ou S não alterna o modo de novo: o tratador confere ``ev.repeat``."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert 'if (livre && (tecla === "p" || tecla === "s")) { if (!ev.repeat) modo(tecla); }' in js


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_de_sincronizacao_do_seminario(tmp_path: Path) -> None:
    """``sincronizarPasso`` segue a seção exibida; fora do roteiro, Anterior e Próxima voltam ao passo sem pular etapa."""
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
eval(fs.readFileSync(process.argv[2], "utf-8"));
const L = window.CadernoLogica;
const passos = [{ id: "a", secao: "A", tempo: "1:00–3:00", bloco: "X" }, { id: "b", secao: "B", tempo: "3:00–7:00", bloco: "Y" },
                { id: "c", secao: "C", tempo: "3:00–7:00", bloco: "Y" }];
console.log(JSON.stringify({
  noRoteiro: L.sincronizarPasso(passos, "c", 0), fora: L.sincronizarPasso(passos, "zzz", 1),
  voltaSemPular: [L.passoSeminario(3, 1, 1, true), L.passoSeminario(3, 1, -1, true)],
  normal: [L.passoSeminario(3, 1, 1, false), L.passoSeminario(3, 1, -1)],
  textoFora: L.textoPassoSeminario(passos[1], 1, 3, true), textoDentro: L.textoPassoSeminario(passos[1], 1, 3, false) }));
"""
    caminho = tmp_path / "teste_sinc.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["noRoteiro"] == {"passo": 2, "fora": False}
    assert out["fora"] == {"passo": 1, "fora": True}
    assert out["voltaSemPular"] == [1, 1] and out["normal"] == [2, 0]
    assert "fora do roteiro" in out["textoFora"] and "tela 2 de 3 (B)" in out["textoFora"]
    assert out["textoDentro"].startswith("Seminário · tela 2 de 3 · [3:00–7:00] Y — B")


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_secao_repetida_no_roteiro_e_foco_da_barra(tmp_path: Path) -> None:
    """Seção em mais de um passo: vale o passo atual ou a ocorrência mais próxima (não a primeira às cegas).
    Botão focado que fica desativado passa o foco ao vizinho (ou a Sair)."""
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
eval(fs.readFileSync(process.argv[2], "utf-8"));
const L = window.CadernoLogica;
const passos = [{ id: "a" }, { id: "b" }, { id: "a" }, { id: "c" }, { id: "a" }];
const s = (id, atual) => L.sincronizarPasso(passos, id, atual).passo;
console.log(JSON.stringify({
  atual: [s("a", 0), s("a", 2), s("a", 4)], vizinha: [s("a", 3), s("a", 1)], unica: s("c", 0),
  fora: L.sincronizarPasso(passos, "z", 3),
  foco: [L.focoBarraSeminario("seminario-proxima", false, true), L.focoBarraSeminario("seminario-anterior", true, false),
         L.focoBarraSeminario("seminario-proxima", true, true), L.focoBarraSeminario("seminario-proxima", false, false),
         L.focoBarraSeminario("conteudo", true, true)] }));
"""
    caminho = tmp_path / "teste_repetida.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["atual"] == [0, 2, 4]          # o passo atual já mostra a seção: fica nele
    assert out["vizinha"] == [2, 0]           # do passo 3, Voltar para "a" é o passo 2 (não o 0); empate 0/2: o anterior
    assert out["unica"] == 3 and out["fora"] == {"passo": 3, "fora": True}
    assert out["foco"] == ["seminario-anterior", "seminario-proxima", "seminario-sair", None, None]


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_restaurar_passo_pelo_indice_do_historico(tmp_path: Path) -> None:
    """O índice gravado na entrada do histórico é restaurado exatamente quando ainda aponta para a seção exibida;
    sem índice válido, vale ``sincronizarPasso`` (ocorrência mais próxima)."""
    script = r"""
const fs = require("fs");
globalThis.window = globalThis;
eval(fs.readFileSync(process.argv[2], "utf-8"));
const L = window.CadernoLogica;
const passos = [{ id: "a" }, { id: "b" }, { id: "a" }, { id: "a" }, { id: "c" }];
const r = (id, atual, g) => L.restaurarPasso(passos, id, atual, g);
console.log(JSON.stringify({
  exato: [r("a", 1, 0), r("a", 1, 2), r("a", 2, 3), r("a", 4, 2)],
  semIndice: [r("a", 1, undefined), r("a", 4, null), r("c", 0, undefined)],
  invalido: [r("a", 1, 1), r("a", 1, 9), r("a", 1, -1), r("a", 1, 2.5), r("a", 4, "0")],
  fora: r("z", 3, 0) }));
"""
    caminho = tmp_path / "teste_restaurar.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert [x["passo"] for x in out["exato"]] == [0, 2, 3, 2]       # A → B → A e A → A: o passo exato
    assert all(x["fora"] is False for x in out["exato"])
    assert [x["passo"] for x in out["semIndice"]] == [0, 3, 4]        # sem índice: a ocorrência mais próxima
    assert [x["passo"] for x in out["invalido"]] == [0, 0, 0, 0, 3]   # índice que não aponta para a seção: ignorado
    assert out["fora"] == {"passo": 3, "fora": True}


def _edge():
    """Caminho do Edge (``localizar_edge`` de ``scripts/paginar_artigo.py``) ou ``None``."""
    spec = importlib.util.spec_from_file_location("paginar_artigo_identidade", RAIZ / "scripts" / "paginar_artigo.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.localizar_edge()


# Página auxiliar: carrega o painel num iframe da largura pedida, simula teclas, cliques e o histórico, e grava o estado.
ROTEIRO_NAVEGADOR = r"""<!doctype html><html><body style="margin:0"><pre id="out"></pre>
<iframe id="f" src="__URL__#resposta" style="border:0;width:__LARGURA__px;height:700px"></iframe>
<script>
const f = document.getElementById("f"), log = {};
const espera = (ms) => new Promise((r) => setTimeout(r, ms));
const estado = () => { const d = f.contentDocument, w = f.contentWindow;
  return { classes: d.body.className, hash: w.location.hash, texto: d.getElementById("texto-seminario").textContent,
           anterior: d.getElementById("seminario-anterior").disabled, proxima: d.getElementById("seminario-proxima").disabled }; };
const tecla = (k, repetida) => f.contentDocument.dispatchEvent(new KeyboardEvent("keydown", { key: k, repeat: !!repetida, bubbles: true }));
const botao = (id) => f.contentDocument.getElementById(id);
const visivel = (id) => { const d = f.contentDocument, w = f.contentWindow, r = botao(id).getBoundingClientRect();
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  return { dentro: r.left >= 0 && r.top >= 0 && r.right <= w.innerWidth && r.bottom <= w.innerHeight,
           largura: r.width, altura: r.height, toque: d.elementFromPoint(cx, cy) === botao(id) }; };
f.onload = async () => {
  try {
    await espera(800);
    tecla("s"); await espera(300); log.ligado = estado();
    tecla("s", true); tecla("s", true); tecla("p", true); await espera(200); log.repeticao = estado();
    log.botoes = ["seminario-anterior", "seminario-proxima", "seminario-sair"].map(visivel);
    botao("seminario-proxima").click(); await espera(300); log.proxima1 = estado();
    botao("seminario-proxima").click(); await espera(300); log.proxima2 = estado();
    f.contentWindow.history.back(); await espera(500); log.voltar = estado();
    f.contentWindow.history.forward(); await espera(500); log.avancar = estado();
    f.contentWindow.location.hash = "#sobre"; await espera(300); log.fora = estado();
    botao("seminario-proxima").click(); await espera(300); log.retorno = estado();
    botao("seminario-anterior").click(); await espera(300); log.anterior = estado();
    const foco = () => (f.contentDocument.activeElement || {}).id || "";
    botao("seminario-proxima").focus(); botao("seminario-proxima").click(); await espera(300);
    log.focoProxima = { ...estado(), foco: foco() };
    for (let k = 0; k < 20 && !botao("seminario-proxima").disabled; k++) { botao("seminario-proxima").click(); await espera(300); }
    log.focoFim = { ...estado(), foco: foco() };
    f.contentDocument.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
    await espera(300); log.focoSeta = { ...estado(), foco: foco() };
    botao("seminario-sair").focus(); botao("seminario-sair").click(); await espera(300); log.sair = estado();
    log.focoSair = foco();
    tecla("p", true); await espera(200); log.repeticaoP = estado();
  } catch (e) { log.erro = String(e); }
  document.getElementById("out").textContent = JSON.stringify(log);
};
</script></body></html>"""


@pytest.mark.parametrize("largura", [390, 1280])
def test_seminario_no_navegador_real(tmp_path: Path, html, dados, largura: int) -> None:
    """No Edge: botões visíveis e tocáveis (inclusive a 390 px), histórico sincronizado e repetição de tecla ignorada."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    pagina = tmp_path / "roteiro.html"
    pagina.write_text(ROTEIRO_NAVEGADOR.replace("__URL__", (DOCS / "index.html").resolve().as_uri())
                      .replace("__LARGURA__", str(largura)), encoding="utf-8")
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=20000", "--dump-dom", pagina.as_uri()],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    bruto = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.DOTALL).group(1)
    log = json.loads(bruto.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&"))
    assert "erro" not in log, log.get("erro")
    ids = [re.search(rf'<h2 id="t-([\w-]+)">{re.escape(p["secao"])}</h2>', html).group(1) for p in dados["seminario"]]
    n = len(ids)
    assert n >= 3
    assert log["ligado"]["classes"] == "apresentacao seminario" and log["ligado"]["hash"] == "#" + ids[0]
    assert log["ligado"]["anterior"] is True and log["ligado"]["proxima"] is False
    assert log["repeticao"] == log["ligado"]                      # P e S repetidos não alternam
    for b in log["botoes"]:                                       # visíveis, inteiros, tocáveis e com 44 px
        assert b["dentro"] and b["toque"] and b["largura"] >= 44 and b["altura"] >= 44, b
    assert log["proxima1"]["hash"] == "#" + ids[1] and f"tela 2 de {n}" in log["proxima1"]["texto"]
    assert log["proxima2"]["hash"] == "#" + ids[2] and f"tela 3 de {n}" in log["proxima2"]["texto"]
    assert log["voltar"]["hash"] == "#" + ids[1] and f"tela 2 de {n}" in log["voltar"]["texto"]
    assert log["avancar"]["hash"] == "#" + ids[2] and f"tela 3 de {n}" in log["avancar"]["texto"]
    assert "fora do roteiro" in log["fora"]["texto"]
    assert log["fora"]["proxima"] is False and log["fora"]["anterior"] is False
    assert log["retorno"]["hash"] == "#" + ids[2] and f"tela 3 de {n}" in log["retorno"]["texto"]   # não pula etapa
    assert log["anterior"]["hash"] == "#" + ids[1]
    # Foco de teclado: segue no botão ao navegar; na última tela passa a Anterior; a seta funciona com o foco na barra.
    assert log["focoProxima"]["hash"] == "#" + ids[2] and log["focoProxima"]["foco"] == "seminario-proxima"
    assert log["focoFim"]["hash"] == "#" + ids[-1] and log["focoFim"]["proxima"] is True
    assert log["focoFim"]["foco"] == "seminario-anterior"
    assert log["focoSeta"]["hash"] == "#" + ids[-2] and log["focoSeta"]["foco"] == "seminario-anterior"
    assert log["sair"]["classes"] == "" and log["sair"]["texto"] == ""
    assert log["focoSair"] == "conteudo"
    assert log["repeticaoP"]["classes"] == ""


# Painel com roteiro de teste A, B, A, A, C: avança até o fim, volta 4 vezes, avança 4 vezes e grava cada estado;
# depois encerra o modo pelas teclas P e S com o foco num botão da barra.
ROTEIRO_REPETIDO = r"""<!doctype html><html><body style="margin:0"><pre id="out"></pre>
<iframe id="f" src="__URL__#resposta" style="border:0;width:1280px;height:700px"></iframe>
<script>
const f = document.getElementById("f"), log = { ida: [], volta: [], avanco: [] };
const espera = (ms) => new Promise((r) => setTimeout(r, ms));
const d = () => f.contentDocument, w = () => f.contentWindow;
const estado = () => ({ classes: d().body.className, hash: w().location.hash, ativa: d().querySelector(".secao.ativa").id,
  texto: d().getElementById("texto-seminario").textContent, foco: (d().activeElement || {}).id || "" });
const tecla = (k) => (d().activeElement || d()).dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
const botao = (id) => d().getElementById(id);
f.onload = async () => {
  try {
    await espera(800);
    tecla("s"); await espera(300); log.ida.push(estado());
    for (let k = 0; k < 4; k++) { botao("seminario-proxima").click(); await espera(300); log.ida.push(estado()); }
    for (let k = 0; k < 4; k++) { w().history.back(); await espera(500); log.volta.push(estado()); }
    for (let k = 0; k < 4; k++) { w().history.forward(); await espera(500); log.avanco.push(estado()); }
    botao("seminario-anterior").focus(); tecla("p"); await espera(300); log.saidaP = estado();
    tecla("s"); await espera(300); botao("seminario-proxima").focus(); tecla("s"); await espera(300); log.saidaS = estado();
  } catch (e) { log.erro = String(e); }
  document.getElementById("out").textContent = JSON.stringify(log);
};
</script></body></html>"""


def test_historico_restaura_o_passo_exato_com_secao_repetida(tmp_path: Path, html, dados) -> None:
    """No Edge, com roteiro A → B → A → A → C (o #id não muda de A para A): Voltar e Avançar restauram a tela exata;
    encerrar o modo pelas teclas P ou S leva o foco ao conteúdo (como o botão Sair)."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    reais = dados["seminario"]
    assert len(reais) >= 3
    roteiro = [reais[0], reais[1], reais[0], reais[0], reais[2]]   # cópias de passos reais: nenhum número novo
    painel = tmp_path / "painel"
    painel.mkdir()
    for nome in ("index.html", "caderno.css", "caderno.js", "caderno_logica.js"):
        shutil.copy(DOCS / nome, painel / nome)
    copia = dict(dados, seminario=roteiro)
    (painel / "dados.js").write_text("window.DADOS_CADERNO = " + json.dumps(copia, ensure_ascii=False) + ";\n",
                                     encoding="utf-8")
    pagina = tmp_path / "repetido.html"
    pagina.write_text(ROTEIRO_REPETIDO.replace("__URL__", (painel / "index.html").as_uri()), encoding="utf-8")
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=30000", "--dump-dom", pagina.as_uri()],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    bruto = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.DOTALL).group(1)
    log = json.loads(bruto.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&"))
    assert "erro" not in log, log.get("erro")
    ids = [re.search(rf'<h2 id="t-([\w-]+)">{re.escape(p["secao"])}</h2>', html).group(1) for p in roteiro]
    n = len(roteiro)

    def confere(registro, k):
        assert registro["hash"] == "#" + ids[k] and registro["ativa"] == ids[k], (k, registro)
        assert f"tela {k + 1} de {n}" in registro["texto"], (k, registro["texto"])

    for k, registro in enumerate(log["ida"]):              # telas 1..5
        confere(registro, k)
    for k, registro in zip([3, 2, 1, 0], log["volta"]):     # Voltar: 4 (A, mesmo #id), 3 (A), 2 (B), 1 (A)
        confere(registro, k)
    for k, registro in zip([1, 2, 3, 4], log["avanco"]):    # Avançar: 2 (B), 3 (A), 4 (A, mesmo #id), 5 (C)
        confere(registro, k)
    assert log["saidaP"]["classes"] == "" and log["saidaP"]["foco"] == "conteudo"
    assert log["saidaS"]["classes"] == "" and log["saidaS"]["foco"] == "conteudo"


# Roteiro de teste A, B, A, A, C: foco em Anterior durante o Voltar até a tela 1; depois sair e reentrar com S no
# mesmo #id da tela 3 e voltar no histórico.
ROTEIRO_REENTRADA = r"""<!doctype html><html><body style="margin:0"><pre id="out"></pre>
<iframe id="f" src="__URL__#resposta" style="border:0;width:1280px;height:700px"></iframe>
<script>
const f = document.getElementById("f"), log = { volta: [], avanco: [], depois: [] };
const espera = (ms) => new Promise((r) => setTimeout(r, ms));
const d = () => f.contentDocument, w = () => f.contentWindow;
const estado = () => ({ classes: d().body.className, hash: w().location.hash, ativa: d().querySelector(".secao.ativa").id,
  texto: d().getElementById("texto-seminario").textContent, foco: (d().activeElement || {}).id || "",
  indice: w().history.state ? w().history.state.passoSeminario : null });
const tecla = (k) => (d().activeElement || d()).dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
const botao = (id) => d().getElementById(id);
f.onload = async () => {
  try {
    await espera(800);
    tecla("s"); await espera(300);
    botao("seminario-proxima").click(); await espera(300);
    botao("seminario-proxima").click(); await espera(300); log.tela3 = estado();
    botao("seminario-anterior").focus();
    for (let k = 0; k < 2; k++) { w().history.back(); await espera(500); log.volta.push(estado()); }
    for (let k = 0; k < 2; k++) { w().history.forward(); await espera(500); log.avanco.push(estado()); }
    tecla("s"); await espera(300); log.saiu = estado();
    tecla("s"); await espera(300); log.reentrou = estado();
    for (let k = 0; k < 2; k++) { w().history.back(); await espera(500); log.depois.push(estado()); }
  } catch (e) { log.erro = String(e); }
  document.getElementById("out").textContent = JSON.stringify(log);
};
</script></body></html>"""


def test_reentrada_preserva_historico_e_foco_passa_ao_vizinho(tmp_path: Path, html, dados) -> None:
    """No Edge, roteiro A → B → A → A → C: (1) Voltar com o foco em Anterior até a tela 1 deixa o foco em Próxima
    (vizinho habilitado), não no conteúdo; (2) sair na tela 3 e reentrar com S (tela 1, mesmo #id) não sobrescreve o
    índice da entrada da tela 3: Voltar mostra a tela 3 e depois a 2."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    reais = dados["seminario"]
    assert len(reais) >= 3
    roteiro = [reais[0], reais[1], reais[0], reais[0], reais[2]]   # cópias de passos reais: nenhum número novo
    painel = tmp_path / "painel"
    painel.mkdir()
    for nome in ("index.html", "caderno.css", "caderno.js", "caderno_logica.js"):
        shutil.copy(DOCS / nome, painel / nome)
    (painel / "dados.js").write_text("window.DADOS_CADERNO = " + json.dumps(dict(dados, seminario=roteiro), ensure_ascii=False)
                                     + ";\n", encoding="utf-8")
    pagina = tmp_path / "reentrada.html"
    pagina.write_text(ROTEIRO_REENTRADA.replace("__URL__", (painel / "index.html").as_uri()), encoding="utf-8")
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=30000", "--dump-dom", pagina.as_uri()],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    bruto = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.DOTALL).group(1)
    log = json.loads(bruto.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&"))
    assert "erro" not in log, log.get("erro")
    ids = [re.search(rf'<h2 id="t-([\w-]+)">{re.escape(p["secao"])}</h2>', html).group(1) for p in roteiro]
    n = len(roteiro)

    def confere(registro, k):
        assert registro["hash"] == "#" + ids[k] and registro["ativa"] == ids[k], (k, registro)
        assert f"tela {k + 1} de {n}" in registro["texto"], (k, registro["texto"])

    confere(log["tela3"], 2)
    for k, registro in zip([1, 0], log["volta"]):
        confere(registro, k)
    confere(log["avanco"][0], 1)
    confere(log["avanco"][1], 2)
    # (1) Reentrada com S na tela 1 sobre a entrada da tela 3 (mesmo #id): nova entrada, a da tela 3 preservada.
    assert log["saiu"]["classes"] == "" and log["saiu"]["indice"] == 2
    confere(log["reentrou"], 0)
    assert log["reentrou"]["indice"] == 0
    confere(log["depois"][0], 2)
    assert log["depois"][0]["indice"] == 2
    confere(log["depois"][1], 1)
    # (2) Foco: Voltar com o foco em Anterior fica em Anterior; na tela 1 Anterior é desativado e o foco passa a Próxima.
    assert log["volta"][0]["foco"] == "seminario-anterior"
    assert log["volta"][1]["foco"] == "seminario-proxima"


# Roteiro de teste A, A, B (A = seção com #lt-origem): foco no controle #lt-origem, fora da barra, durante
# Voltar/Avançar entre os dois passos A (o #id não muda); depois Avançar até B (a seção muda).
ROTEIRO_FOCO_EXTERNO = r"""<!doctype html><html><body style="margin:0"><pre id="out"></pre>
<iframe id="f" src="__URL__#resposta" style="border:0;width:1280px;height:700px"></iframe>
<script>
const f = document.getElementById("f"), log = {};
const espera = (ms) => new Promise((r) => setTimeout(r, ms));
const d = () => f.contentDocument, w = () => f.contentWindow;
const estado = () => ({ classes: d().body.className, hash: w().location.hash, ativa: d().querySelector(".secao.ativa").id,
  texto: d().getElementById("texto-seminario").textContent, foco: (d().activeElement || {}).id || "",
  indice: w().history.state ? w().history.state.passoSeminario : null });
const tecla = (k) => (d().activeElement || d()).dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
const botao = (id) => d().getElementById(id);
f.onload = async () => {
  try {
    await espera(800);
    tecla("s"); await espera(300);
    botao("seminario-proxima").click(); await espera(300); log.tela2 = estado();
    botao("seminario-proxima").click(); await espera(300); log.tela3 = estado();
    w().history.back(); await espera(500); log.voltaA = estado();
    d().getElementById("lt-origem").focus(); log.focou = estado();
    w().history.back(); await espera(500); log.voltaA1 = estado();
    w().history.forward(); await espera(500); log.avancaA2 = estado();
    w().history.forward(); await espera(500); log.avancaB = estado();
  } catch (e) { log.erro = String(e); }
  document.getElementById("out").textContent = JSON.stringify(log);
};
</script></body></html>"""


def test_foco_externo_preservado_entre_passos_da_mesma_secao(tmp_path: Path, html, dados) -> None:
    """No Edge, roteiro A → A → B com A = seção de #lt-origem: com o foco no controle (fora da barra), Voltar e
    Avançar entre os dois passos A mantêm o foco no controle e a barra sincronizada; ao mudar de seção (A → B),
    o foco vai ao conteúdo."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    secao_controle = re.search(r'<section id="([\w-]+)" class="secao"(?:(?!</section>).)*id="lt-origem"', html, re.DOTALL).group(1)
    titulo = re.search(rf'<h2 id="t-{secao_controle}">([^<]+)</h2>', html).group(1)
    reais = dados["seminario"]
    passo_a = next(p for p in reais if p["secao"] == titulo)          # passo real cuja seção tem #lt-origem
    passo_b = next(p for p in reais if p["secao"] != titulo)
    roteiro = [passo_a, passo_a, passo_b]                             # cópias de passos reais: nenhum número novo
    painel = tmp_path / "painel"
    painel.mkdir()
    for nome in ("index.html", "caderno.css", "caderno.js", "caderno_logica.js"):
        shutil.copy(DOCS / nome, painel / nome)
    (painel / "dados.js").write_text("window.DADOS_CADERNO = " + json.dumps(dict(dados, seminario=roteiro), ensure_ascii=False)
                                     + ";\n", encoding="utf-8")
    pagina = tmp_path / "foco_externo.html"
    pagina.write_text(ROTEIRO_FOCO_EXTERNO.replace("__URL__", (painel / "index.html").as_uri()), encoding="utf-8")
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=30000", "--dump-dom", pagina.as_uri()],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    bruto = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.DOTALL).group(1)
    log = json.loads(bruto.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&"))
    assert "erro" not in log, log.get("erro")
    ids = [re.search(rf'<h2 id="t-([\w-]+)">{re.escape(p["secao"])}</h2>', html).group(1) for p in roteiro]
    assert ids[0] == ids[1] == secao_controle != ids[2]
    n = len(roteiro)

    def confere(registro, k):
        assert registro["hash"] == "#" + ids[k] and registro["ativa"] == ids[k], (k, registro)
        assert f"tela {k + 1} de {n}" in registro["texto"] and registro["indice"] == k, (k, registro)

    confere(log["tela2"], 1)
    confere(log["tela3"], 2)
    confere(log["voltaA"], 1)
    assert log["voltaA"]["foco"] == "conteudo"                         # B → A: a seção mudou
    assert log["focou"]["foco"] == "lt-origem"
    confere(log["voltaA1"], 0)                                         # A → A pelo Voltar: foco fica no controle
    assert log["voltaA1"]["foco"] == "lt-origem"
    confere(log["avancaA2"], 1)                                        # A → A pelo Avançar: idem
    assert log["avancaA2"]["foco"] == "lt-origem"
    confere(log["avancaB"], 2)                                         # A → B: a seção mudou, foco ao conteúdo
    assert log["avancaB"]["foco"] == "conteudo"
