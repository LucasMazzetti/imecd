"""Testes do Caderno do IPCA v2 (WP-13): exportador `scripts/exportar_painel.py` e página estática em `docs/`.

Conferem que o painel lê só os resultados da Etapa 3 (`results/`) e a base congelada
(`data/raw/`), sem V6 nem reestimação; que `docs/dados.js` está sincronizado com os CSVs;
que o teste do exportador (Seção 10.3) detecta adulterações; que a nomenclatura é a da
Seção 6.4 e o aviso da extensão é o da Seção 10.4; e, via Node (se instalado), que a lógica
JavaScript reexibe os números dos CSVs e o veredito da DEC-016 sem declarar superioridade.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"
PLANO = (DOCS / "plano_conclusao_imecd.md").read_text(encoding="utf-8")
NODE = shutil.which("node")


def _exportador():
    """Importa ``scripts/exportar_painel.py`` como módulo."""
    spec = importlib.util.spec_from_file_location("exportar_painel", RAIZ / "scripts" / "exportar_painel.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def exp():
    """Módulo do exportador."""
    return _exportador()


@pytest.fixture(scope="module")
def fontes_dados(exp):
    """Fontes lidas e dados montados pelo exportador."""
    fontes = exp.ler_fontes(RAIZ)
    return fontes, exp.montar_dados(fontes, RAIZ)


def _ler_dados_js(caminho: Path) -> dict:
    """Extrai o objeto JSON de ``window.DADOS_CADERNO = {...};``."""
    texto = caminho.read_text(encoding="utf-8")
    return json.loads(texto.split("window.DADOS_CADERNO = ", 1)[1].rsplit(";", 1)[0])


# =================================================================== fontes exclusivas
def test_fontes_sao_so_resultados_da_etapa3_e_base_congelada(exp) -> None:
    """Toda fonte do painel está em ``results/predictions``, ``results/tables`` ou ``data/raw``; nada do V6."""
    for rel in exp.FONTES.values():
        assert rel.as_posix().startswith(("results/predictions/e3_", "results/tables/e3_", "data/raw/")), rel
    codigo = (RAIZ / "scripts" / "exportar_painel.py").read_text(encoding="utf-8")
    assert "reports/tables" not in codigo and "results/semana10" not in codigo


def test_exportador_nao_reestima_modelos(exp) -> None:
    """O exportador não importa nem chama funções de estimação (ml, econometria, benchmarks, executores)."""
    codigo = (RAIZ / "scripts" / "exportar_painel.py").read_text(encoding="utf-8")
    assert not re.search(r"imecd\.(ml|econometria|benchmarks|protocolo)|executar_|prever_|calcular_dm|calcular_metricas", codigo)


def test_dados_js_sincronizado_com_os_csvs(exp, tmp_path: Path) -> None:
    """Exportar de novo (para uma pasta temporária) gera ``dados.js`` e figuras idênticos aos versionados em ``docs/``."""
    exp.exportar(RAIZ, destino=tmp_path, informar=lambda *_: None)
    assert (tmp_path / "dados.js").read_bytes() == (DOCS / "dados.js").read_bytes()
    for nome in exp.ARQUIVOS_FIGURAS.values():
        assert (tmp_path / "figuras" / nome).read_bytes() == (RAIZ / "results" / "figures" / nome).read_bytes()
        assert (DOCS / "figuras" / nome).read_bytes() == (RAIZ / "results" / "figures" / nome).read_bytes()


def test_conferencia_do_exportador_passa_e_detecta_adulteracao(exp, fontes_dados) -> None:
    """``conferir_dados`` aceita os dados montados e acusa métrica, observado ou previsão adulterados."""
    fontes, dados = fontes_dados
    exp.conferir_dados(dados, fontes, RAIZ)
    for alterar in (
        lambda d: d["metricas"][5].__setitem__("RMSE", d["metricas"][5]["RMSE"] + 1e-6),
        lambda d: d["observado"].__setitem__(10, d["observado"][10] + 0.01),
        lambda d: d["previsoes"]["deslizante96"]["6"]["modelos"]["rf"]["previsto"].__setitem__(0, 0.0),
        lambda d: d["serie"]["valores"].pop(),
    ):
        adulterado = copy.deepcopy(dados)
        alterar(adulterado)
        with pytest.raises(AssertionError):
            exp.conferir_dados(adulterado, fontes, RAIZ)


def test_tamanhos_e_valores_exportados(fontes_dados) -> None:
    """N = 252 na série, 144 alvos comuns e 144 previsões por (janela, h, modelo); métricas iguais às do CSV."""
    fontes, dados = fontes_dados
    assert len(dados["serie"]["valores"]) == 252 and len(dados["alvos"]) == 144
    for janela, por_h in dados["previsoes"].items():
        for h, bloco in por_h.items():
            assert len(bloco["origens"]) == 144
            for m, p in bloco["modelos"].items():
                assert len(p["previsto"]) == len(p["n_treino"]) == 144, (janela, h, m)
    t01 = fontes["t01"]
    assert pd.DataFrame(dados["metricas"])["RMSE"].tolist() == t01["RMSE"].tolist()


# ============================================================== nomenclatura e DEC-016
def test_nomes_e_descricoes_iguais_a_secao_6_4(exp) -> None:
    """Os nomes e descrições exportados são exatamente os da tabela da Seção 6.4 do plano."""
    secao = PLANO.split("### 6.4", 1)[1].split("### 6.5", 1)[0]
    linhas = re.findall(r"^\| `(\w+)` \| (.+?) \| (.+?) \|$", secao, re.MULTILINE)
    assert len(linhas) == 7
    for codigo, nome, desc in linhas:
        assert exp.NOMES_SECAO_6_4[codigo] == nome
        assert exp.DESCRICOES_SECAO_6_4[codigo] == desc


def test_veredito_exportado_e_o_da_dec016(fontes_dados) -> None:
    """Os 20 vereditos exportados vêm de ``veredito_dec016`` e são todos "sem evidência de diferença"."""
    from imecd.avaliacao import veredito_dec016

    fontes, dados = fontes_dados
    esperado = veredito_dec016(fontes["t01"], fontes["t02"])
    assert [r["veredito"] for r in dados["veredito_dec016"]] == esperado["veredito"].tolist()
    assert {r["veredito"] for r in dados["veredito_dec016"]} == {"sem evidência de diferença"}


def test_javascript_nao_decide_superioridade() -> None:
    """A lógica JS não contém regra de decisão: o critério da DEC-016 e os vereditos vêm prontos de ``dados.js`` (painel v3)."""
    logica = (DOCS / "caderno_logica.js").read_text(encoding="utf-8")
    assert "supera" not in logica and "0.05" not in logica
    interface = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert "supera" not in interface and "0.05" not in interface
    assert "D.dec016.linhas" in interface and "D.dec016.nivel" in interface
    # a frase de resposta só fala em "sem evidência" para todos quando a contagem dos vereditos exportados confirma
    assert "v.sem === v.total" in interface


# ============================================================================ página
def test_pagina_estatica_offline_com_navegacao_v3() -> None:
    """``index.html`` carrega só arquivos locais e tem as 14 seções do painel: as 10 do v3 (que substituem as 8 abas da
    Seção 10.2), a "Extensão: Focus e variáveis exógenas" e a "2026: avaliação e previsão de nov/2026" da DEC-031 e
    as "Principais conclusões" (Passo 6) antes da extensão futura, e "Sobre o estudo". A referência do IBGE e o
    endereço do repositório (com URL) só chegam pela ``dados.js``."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert re.findall(r'<script src="([^"]+)"', html) == ["dados.js", "caderno_logica.js", "caderno.js"]
    assert "http://" not in html and "https://" not in html
    for js in ("caderno.js", "caderno_logica.js"):
        urls = re.findall(r"https?://[^\s\"']+", (DOCS / js).read_text(encoding="utf-8"))
        assert set(urls) <= {"http://www.w3.org/2000/svg"}, urls
    nav = html.split("<nav>", 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'<a href="#[\w-]+">([^<]+)</a>', nav) == [
        "Resposta", "A série do IPCA", "Como uma previsão é feita", "Previsões", "Placar",
        "As diferenças são significativas?", "Diagnósticos", "Âncora e histórico", "Extensão: Focus e variáveis exógenas",
        "2026: avaliação e previsão de nov/2026", "Principais conclusões", "Extensão futura: território e renda",
        "Reprodutibilidade e fontes", "Sobre o estudo"]


def test_aviso_da_extensao_igual_a_secao_10_4(exp) -> None:
    """O aviso fixo da aba de extensão é o texto literal da Seção 10.4."""
    secao = PLANO.split("### 10.4", 1)[1]
    aviso = re.search(r"^> (.+)$", secao, re.MULTILINE).group(1)
    assert exp.AVISO_EXTENSAO == aviso
    assert _ler_dados_js(DOCS / "dados.js")["aviso_extensao"] == aviso


def test_sem_caminhos_pessoais_no_painel() -> None:
    """Página, scripts e dados do painel não contêm caminhos absolutos pessoais."""
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "/" + "Users/", "PIC" + "HAU", r"C:\\" + "projetos"]
    padrao = re.compile("|".join(trechos), re.IGNORECASE)
    for arq in ("index.html", "caderno.js", "caderno_logica.js", "caderno.css", "dados.js"):
        assert not padrao.search((DOCS / arq).read_text(encoding="utf-8")), arq
    assert not padrao.search((RAIZ / "scripts" / "exportar_painel.py").read_text(encoding="utf-8"))


# ==================================================================== lógica JS via Node
@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_js_reexibe_csvs_e_veredito(tmp_path: Path) -> None:
    """Via Node: placar igual ao CSV com nomes da 6.4, veredito exportado, formatação pt-BR e simulador m(t) coerente."""
    script = """
globalThis.window = globalThis;
require(process.argv[2]);
const L = require(process.argv[3]);
const D = window.DADOS_CADERNO;
const placar = L.linhasPlacar(D, "expansiva", 1, "completo");
const vereditos = [];
for (const j of D.janelas) for (const h of D.horizontes) for (const m of ["ridge", "rf"]) vereditos.push(L.vereditoDec016(D, j, h, m));
let regra = true, origens = 0;
for (const j of D.janelas) for (const h of D.horizontes) for (const o of D.previsoes[j][String(h)].origens) {
  const r = L.simularOrigem(D, j, h, o); regra = regra && r.regra_respeitada && r.rotulo_mais_recente_ml === o; origens++;
}
let erroNome = false; try { L.nomeModelo(D, "xgboost", false); } catch (e) { erroNome = true; }
const prev = L.seriePrevisao(D, "deslizante96", 12, "rf", "2020");
console.log(JSON.stringify({placar, vereditos, regra, origens, erroNome, prev_n: prev.length, prev0: prev[0],
  fmt: [L.fmt(0.33554, 4), L.fmt(-0.2749, 3), L.fmt(2.3845e-8, 3, true), L.fmt(null), L.fmt(-0.000417, 3)],
  dm_sec: L.linhasDM(D, "expansiva", 3, "secundaria").length, meses: L.somarMeses("2014-01", -12)}));
"""
    caminho = tmp_path / "teste_node.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "dados.js"), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    t01 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_metricas.csv")
    esperado = t01[(t01["janela"] == "expansiva") & (t01["h"] == 1) & (t01["recorte"] == "completo")].set_index("modelo")
    exp = _exportador()
    assert [l["nome"] for l in out["placar"]] == [exp.NOMES_SECAO_6_4[m] for m in esperado.index]
    for l in out["placar"]:
        assert l["RMSE"] == esperado.loc[l["codigo"], "RMSE"] and l["MAE"] == esperado.loc[l["codigo"], "MAE"]
    assert out["vereditos"] == ["sem evidência de diferença"] * 20
    assert out["regra"] and out["origens"] == 1440 and out["erroNome"]
    assert out["prev_n"] == 12 and out["prev0"]["alvo"] == "2020-01" and out["prev0"]["origem"] == "2019-01"
    prev = pd.read_csv(RAIZ / "results" / "predictions" / "e3_previsoes.csv", dtype={"alvo": str})
    linha = prev[(prev["janela"] == "deslizante96") & (prev["h"] == 12) & (prev["modelo"] == "rf") & (prev["alvo"] == "2020-01")].iloc[0]
    assert out["prev0"]["previsto"] == linha["previsto"] and out["prev0"]["n_treino"] == linha["n_treino"]
    assert out["fmt"] == ["0,3355", "−0,275", "2,38e−8", "—", "−0,000"]
    assert out["dm_sec"] == 9 and out["meses"] == "2013-01"
