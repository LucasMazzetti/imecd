"""Testes do Caderno do IPCA v3 (painel em `docs/`, gerado por `scripts/exportar_painel.py`).

Conferem que `dados.js` é gerado e contém todas as chaves que o JavaScript usa; que os valores
exportados batem com os CSVs (amostras de MAE, RMSE e p de Holm); que os arquivos do painel não
têm termos proibidos ("Bonferroni", "Robustez V6", "cinco dobras", "chatgpt.site"), URLs de CDN
nem números de resultado escritos à mão no HTML; que a seção de extensão traz o selo "não
avaliada"; que as seções estão na ordem pedida (com a da DEC-031); e, via Node (se instalado), que a lógica da
linha do tempo, da escala divergente, dos vereditos e da âncora é coerente com os dados.
"""

from __future__ import annotations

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
ARQUIVOS_PAINEL = ("index.html", "caderno.css", "caderno.js", "caderno_logica.js", "dados.js")
NODE = shutil.which("node")
# Única URL externa admitida (Pedido FINAL-4b, Passo 5): a divulgação oficial do IBGE, só como texto da referência
# em dados.js (nunca carregada pela página). CDNs e qualquer outro endereço continuam bloqueados.
URL_IBGE_NOV2026 = ("https://ftp.ibge.gov.br/Precos_Indices_de_Precos_ao_Consumidor/IPCA/Fasciculo_Indicadores_IBGE/"
                    "ipca-inpc_202611caderno.pdf")
# Título e subtítulo da seção #ano-2026, fixados pelo pedido; os dígitos deles são conferidos contra dados.js
# em tests/test_painel_ext.py (test_titulo_e_subtitulo_de_2026_conferem_com_os_dados).
TITULO_2026 = "2026: avaliação e previsão de nov/2026"
# Endereço do repositório (Passo 6, Opção C2): lido do README pelo exportador e exibido em "Principais conclusões"
URL_REPOSITORIO = "https://github.com/LucasMazzetti/imecd"
ORDEM_SECOES = ["resposta", "serie", "previsao-feita", "previsoes", "placar", "significancia", "diagnosticos", "ancora",
                "variaveis-economicas", "ano-2026", "conclusoes", "extensao", "reprodutibilidade", "sobre"]
SUBTITULO_2026 = "Fora do recorte 2005–2025: avaliação descritiva e confronto prospectivo"


def _dados() -> dict:
    """Objeto de ``window.DADOS_CADERNO`` em ``docs/dados.js``."""
    texto = (DOCS / "dados.js").read_text(encoding="utf-8")
    return json.loads(texto.split("window.DADOS_CADERNO = ", 1)[1].rsplit(";", 1)[0])


@pytest.fixture(scope="module")
def dados() -> dict:
    """Dados exportados para o painel."""
    return _dados()


@pytest.fixture(scope="module")
def exp():
    """Módulo ``scripts/exportar_painel.py``."""
    spec = importlib.util.spec_from_file_location("exportar_painel", RAIZ / "scripts" / "exportar_painel.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


# ============================================================================ geração e chaves
def test_dados_js_gerado_e_sincronizado(exp, tmp_path: Path) -> None:
    """Exportar de novo para uma pasta temporária gera um ``dados.js`` idêntico ao versionado."""
    exp.exportar(RAIZ, destino=tmp_path, informar=lambda *_: None)
    assert (tmp_path / "dados.js").read_bytes() == (DOCS / "dados.js").read_bytes()


def test_chaves_usadas_pelo_js_existem(dados) -> None:
    """Toda chave de primeiro nível lida pelo JavaScript (``D.x`` e ``dados.x``) existe em ``dados.js``."""
    usadas = set()
    for arq in ("caderno.js", "caderno_logica.js"):
        texto = (DOCS / arq).read_text(encoding="utf-8")
        usadas |= set(re.findall(r"\bD\.([a-z_0-9]+)", texto)) | set(re.findall(r"\bdados\.([a-z_0-9]+)", texto))
    usadas -= {"js"}  # "dados.js" em comentários é nome de arquivo, não chave
    assert usadas, "nenhuma chave encontrada"
    faltam = sorted(usadas - set(dados))
    assert not faltam, faltam
    for chave in ("dec016", "periodos", "especificacoes", "protocolo", "semana10", "decs", "comandos_readme", "uso_ia",
                  "referencias_metodo", "coef_ridge", "importancia_rf", "extrapolacao_rf", "ar_amostra_ml", "log_sarima"):
        assert chave in dados, chave


# ======================================================================= valores × CSVs
def test_metricas_exportadas_batem_com_o_csv(dados) -> None:
    """Amostra de MAE e RMSE do painel igual a ``e3_t01_metricas.csv`` (igualdade exata)."""
    t01 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_metricas.csv")
    exp = pd.DataFrame(dados["metricas"])
    amostra = t01.sample(40, random_state=7)
    for _, r in amostra.iterrows():
        e = exp[(exp["janela"] == r["janela"]) & (exp["h"] == r["h"]) & (exp["recorte"] == r["recorte"]) & (exp["modelo"] == r["modelo"])]
        assert len(e) == 1 and e["MAE"].iloc[0] == r["MAE"] and e["RMSE"].iloc[0] == r["RMSE"]


def test_p_holm_exportado_bate_com_o_csv(dados) -> None:
    """p de Holm do painel igual a ``e3_t02_dm.csv`` em todas as 110 comparações (NaN vira nulo)."""
    t02 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t02_dm.csv")
    exp = pd.DataFrame(dados["dm"])
    assert len(exp) == len(t02) == 110
    for (_, a), (_, b) in zip(t02.iterrows(), exp.iterrows()):
        assert (pd.isna(a["p_holm"]) and pd.isna(b["p_holm"])) or a["p_holm"] == b["p_holm"]


def test_vereditos_literais_da_dec016(dados) -> None:
    """Os vereditos vêm de ``veredito_dec016`` e o texto da DEC-016 é o literal do plano."""
    from imecd.avaliacao import veredito_dec016

    t01 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_metricas.csv")
    t02 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t02_dm.csv")
    assert [r["veredito"] for r in dados["veredito_dec016"]] == veredito_dec016(t01, t02)["veredito"].tolist()
    plano = (RAIZ / "docs" / "plano_conclusao_imecd.md").read_text(encoding="utf-8").replace("**", "")
    secao = plano.split("### DEC-016", 1)[1].split("\n### ", 1)[0]
    for linha in dados["dec016"]["linhas"]:
        assert linha in secao, linha


def test_semana10_so_como_historico(dados) -> None:
    """A Semana 10 aparece só no bloco ``semana10``, rotulado como histórico; o resultado principal tem 144 alvos."""
    assert "histórico" in dados["semana10"]["rotulo"] and "não é o resultado principal" in dados["semana10"]["rotulo"]
    assert len(dados["alvos"]) == 144 and dados["periodos"]["alvos"] == ["2014-01", "2025-12"]


def test_literatura_sem_itens_nao_verificados(dados) -> None:
    """A lista de referências exibida não tem nenhum item NÃO VERIFICADO nem marcado NV."""
    texto = json.dumps(dados["referencias_metodo"], ensure_ascii=False)
    assert dados["referencias_metodo"] and "NÃO VERIFICAD" not in texto and " NV" not in texto


# ======================================================================== conteúdo proibido
@pytest.mark.parametrize("arq", ARQUIVOS_PAINEL)
def test_sem_termos_proibidos_nem_cdn(arq: str) -> None:
    """Os arquivos do painel não contêm Bonferroni, Robustez V6, cinco dobras, chatgpt.site nem URLs externas.

    Permissão controlada: só ``dados.js`` pode ter a URL exata da divulgação do IBGE (``ftp.ibge.gov.br``), e só
    dentro de ``ext_ano2026`` (a referência e o campo ``url_ibge``), e a URL exata do repositório, só em
    ``conclusoes.repositorio``. Qualquer outro endereço, inclusive outro arquivo dos mesmos servidores,
    continua proibido.
    """
    texto = (DOCS / arq).read_text(encoding="utf-8")
    for termo in ("bonferroni", "robustez v6", "cinco dobras", "chatgpt.site"):
        assert termo not in texto.lower(), termo
    urls = set(re.findall(r"https?://[^\s\"'<>)]+", texto))
    # a referência termina em ".pdf." (ponto final da ABNT): o ponto não faz parte da URL
    urls = {u[:-1] if u.endswith(".") else u for u in urls}
    permitidas = {"http://www.w3.org/2000/svg"} | ({URL_IBGE_NOV2026, URL_REPOSITORIO} if arq == "dados.js" else set())
    assert urls <= permitidas, urls
    if arq == "dados.js":
        assert texto.count("ftp.ibge.gov.br") == texto.count(URL_IBGE_NOV2026) == 2
        bloco = json.dumps(_dados()["ext_ano2026"], ensure_ascii=False)
        assert bloco.count(URL_IBGE_NOV2026) == 2
        assert texto.count("github.com") == texto.count(URL_REPOSITORIO) == 1
        assert _dados()["conclusoes"]["repositorio"] == URL_REPOSITORIO
    assert "@import" not in texto and "@font-face" not in texto
    assert not re.search(r"cdn\.[a-z0-9]|[a-z0-9]\.cdn\b|jsdelivr|unpkg|googleapis|cloudflare", texto, re.IGNORECASE)  # hosts de CDN


def test_nota_de_sensibilidade_cita_a_dec016_completa(dados) -> None:
    """A nota das sensibilidades mostra a DEC-016 inteira (lida de ``dados.js``), não um resumo só com o DM e Holm."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    trecho = js.split('const nota = $("nota-sensibilidade")', 1)[1].split("casos.forEach", 1)[0]
    assert 'regraDec016("regra-dec016-sensibilidade")' in trecho
    assert "só o DM principal" not in js
    texto = " ".join(dados["dec016"]["linhas"])
    for parte in ("razão RMSE < 1", "ajustado por Holm (família primária)", "MAE e o RMSE", "sem eleger um vencedor"):
        assert parte in texto, parte


def test_rotulo_do_vies_com_sinal() -> None:
    """O destaque de viés mostra o valor com sinal, então o rótulo fala em magnitude, não em "viés absoluto"."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert "Viés de maior magnitude:" in js and "Maior viés absoluto" not in js


TERMOS_PROIBIDOS = ("bonferroni", "robustez v6", "cinco dobras", "chatgpt.site")
DOCS_HISTORICOS = ("plano_conclusao_imecd.md", "diario_decisoes.md")
DOCS_TEXTO = sorted(p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*")
                    if p.suffix in {".html", ".css", ".js", ".md", ".txt", ".json"} and p.name not in DOCS_HISTORICOS)


def test_lista_de_docs_cobre_painel_e_registro() -> None:
    """A varredura de termos proibidos inclui os arquivos do painel e o registro de uso de IA."""
    assert set(ARQUIVOS_PAINEL) | {"registro_uso_ia.md"} <= set(DOCS_TEXTO)


@pytest.mark.parametrize("arq", DOCS_TEXTO)
def test_docs_sem_termos_proibidos(arq: str) -> None:
    """Nenhum arquivo de texto de ``docs/`` (exceto plano e diário, históricos) cita os termos proibidos."""
    texto = (DOCS / arq).read_text(encoding="utf-8").lower()
    for termo in TERMOS_PROIBIDOS:
        assert termo not in texto, termo


@pytest.mark.parametrize("arq", ("index.html", "caderno.js", "caderno_logica.js"))
def test_sem_linguagem_de_vencedor(arq: str) -> None:
    """Nada de "vence", "venceu", "melhor modelo" ou "vencedor" afirmado no HTML/JS (o texto da DEC-016 vem dos dados)."""
    texto = (DOCS / arq).read_text(encoding="utf-8").lower()
    assert not re.search(r"\bvence(u|m)?\b|melhor modelo", texto)
    assert "supera" not in texto


def test_html_sem_numeros_de_resultado_escritos_a_mao() -> None:
    """No texto visível do HTML só há identificadores (DEC-0NN, Tabela 1737, P3, v3, e3_tNN), nunca resultados.

    Permissão controlada: o título (no menu e no ``h2``) e o subtítulo exatos da seção ``#ano-2026``, fixados
    pelo pedido; cada um aparece no número exato de vezes esperado, e os seus dígitos são conferidos contra
    ``dados.js`` em ``tests/test_painel_ext.py``.
    """
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    corpo = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
    corpo = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", corpo, flags=re.DOTALL)
    visivel = re.sub(r"<[^>]+>", " ", corpo)
    assert visivel.count(TITULO_2026) == 2 and visivel.count(SUBTITULO_2026) == 1
    visivel = visivel.replace(TITULO_2026, " ").replace(SUBTITULO_2026, " ")
    permitidos = re.compile(r"DEC-0\d\d|Tabela 1737|\bP3\b|\bv3\b|e3_t0\d|Etapa \d|Semana 10|SHA-256|\(P\)")
    resto = permitidos.sub(" ", visivel)
    assert not re.findall(r"\d", resto), re.findall(r".{20}\d.{10}", resto)


def test_extensao_com_selo_nao_avaliada() -> None:
    """A extensão futura (território e renda) mantém o selo "Extensão exploratória — não avaliada" e o aviso de pesos ilustrativos."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    secao = html.split('id="extensao"', 1)[1].split("</section>", 1)[0]
    assert '<h2 id="t-extensao">Extensão futura: território e renda</h2>' in secao
    assert "Extensão exploratória — não avaliada" in secao and 'class="selo"' in secao
    assert "ilustrativos" in secao and "DEC-017" in secao


def test_secoes_na_ordem_pedida() -> None:
    """A navegação lateral tem as 14 seções na ordem final: ``variaveis-economicas``, ``ano-2026`` (DEC-031) e
    ``conclusoes`` (Passo 6) entre a âncora e a extensão futura, seguidas de "Sobre o estudo"; o corpo segue a
    mesma ordem."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    nav = html.split("<nav>", 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'href="#([\w-]+)"', nav) == ORDEM_SECOES and len(ORDEM_SECOES) == 14
    for secao in ORDEM_SECOES:
        assert f'<section id="{secao}" class="secao"' in html
    assert re.findall(r'<section id="([\w-]+)" class="secao"', html) == ORDEM_SECOES


def test_capturas_das_secoes() -> None:
    """Se as capturas foram geradas (``scripts/capturar_painel.py``), são exatamente 28: uma por seção do menu em
    1920 × 1600 px e outra em 390 × 3600 px, com o número e o id da seção no nome, sem arquivos obsoletos."""
    pasta = DOCS / "capturas"
    if not pasta.exists():
        pytest.skip("capturas não geradas")
    from PIL import Image

    esperados = {f"{i:02d}_{s}_{w}.png": (w, h) for i, s in enumerate(ORDEM_SECOES, start=1)
                 for w, h in ((1920, 1600), (390, 3600))}
    assert len(esperados) == 28
    assert sorted(a.name for a in pasta.glob("*.png")) == sorted(esperados)
    for nome, tamanho in esperados.items():
        with Image.open(pasta / nome) as img:
            assert img.size == tamanho, nome


# ========================================================================= lógica JS via Node
@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_v3_via_node(tmp_path: Path, dados) -> None:
    """Linha do tempo coerente com a regra m(s) + h ≤ m(t) em todas as origens; escala cinza no 1; âncora e vereditos."""
    script = """
globalThis.window = globalThis;
require(process.argv[2]);
const L = require(process.argv[3]);
const D = window.DADOS_CADERNO;
const erros = [];
for (const j of D.janelas) for (const h of D.horizontes) for (const o of D.previsoes[j][String(h)].origens) {
  const t = L.janelaTreino(D, j, h, o);
  if (!t.regra_respeitada || t.ml_rotulos[1] !== o || L.somarMeses(t.ml_base[1], h) !== o || t.econ[1] !== o) erros.push([j, h, o]);
  if (j === "deslizante96" && t.n_ml !== D.protocolo.w_deslizante - D.protocolo.defasagens + 1 - h) erros.push(["n_ml", j, h, o, t.n_ml]);
}
const cinza = L.corDivergente(1, 0.5), abaixo = L.corDivergente(0.5, 0.5), acima = L.corDivergente(1.5, 0.5);
console.log(JSON.stringify({ erros, cinza, abaixo, acima, vereditos: L.contarVereditos(D), ancora: L.compararAncora(D),
  casos: L.casosPerdaAbsoluta(D).map((r) => [r.janela, r.h, r.modelo_A, r.veredito]), mes: L.fmtMes("2022-07"),
  faixa: L.faixa([1.2, null, 0.9]) }));
"""
    caminho = tmp_path / "teste_v3.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "dados.js"), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["erros"] == []
    assert out["cinza"]["fundo"] == "rgb(230,226,216)" and out["abaixo"]["fundo"] != out["acima"]["fundo"]
    assert out["vereditos"]["total"] == 20 and out["vereditos"]["sem"] == sum(
        1 for v in dados["veredito_dec016"] if v["veredito"] == "sem evidência de diferença")
    assert out["ancora"]["maior_diferenca"] < 5e-5  # Semana 10 publicada com 4 casas
    assert all(c[3] == "sem evidência de diferença" for c in out["casos"])
    assert out["mes"] == "jul/2022" and out["faixa"] == [0.9, 1.2]
