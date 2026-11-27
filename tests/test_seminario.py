"""Testes do WP-16 (seminário): `scripts/gerar_seminario.py` e os textos de `article/seminario/`.

Conferem que os números dos slides, do roteiro falado e das respostas da arguição batem com os
CSVs de `results/`, que a DEC-016 é aplicada literalmente (sem vencedor declarado), que a
estimativa de duração do roteiro cabe em 10 minutos e que o critério de aceite (dois ensaios
completos abaixo de 10 minutos) só é dado como atendido com ensaios reais registrados.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
SEM = RAIZ / "article" / "seminario"


@pytest.fixture(scope="module")
def gs():
    """Módulo ``scripts/gerar_seminario.py``."""
    spec = importlib.util.spec_from_file_location("gerar_seminario", RAIZ / "scripts" / "gerar_seminario.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def numeros(gs) -> dict:
    """Números do seminário lidos dos CSVs."""
    return gs.numeros_seminario(RAIZ)


def _tabela(arq: str) -> pd.DataFrame:
    """Lê uma tabela de ``results/tables``."""
    return pd.read_csv(RAIZ / "results" / "tables" / arq)


# ================================================================ números e DEC-016
def test_numeros_batem_com_os_csvs(numeros) -> None:
    """Pares da DEC-016, faixas de razões e p de Holm e caso de jul/2022 conferem com os CSVs."""
    t01, t02 = _tabela("e3_t01_metricas.csv"), _tabela("e3_t02_dm.csv")
    ml = t01[(t01["recorte"] == "completo") & t01["modelo"].isin(["ridge", "rf"])]["RMSE_rel_ar"]
    prim = t02[t02["familia"] == "primaria"]["p_holm"]
    assert numeros["n_pares"] == numeros["n_sem_evidencia"] == 20
    assert numeros["rmse_rel_ml"] == (ml.min(), ml.max()) and numeros["p_holm_prim"] == (prim.min(), prim.max())
    assert numeros["jul22_observado"] == -0.68 and all(e < 0 for e in numeros["jul22_erro"].values())


def test_slides_aplicam_dec016_e_tem_10_slides(gs, numeros) -> None:
    """Os slides têm 9 + 1 de reserva, o critério literal da DEC-016, o veredito dos 20 pares e figuras existentes."""
    h = gs.montar_slides_html(numeros)
    assert h.count('<section class="slide">') == 10
    assert "<strong>somente se</strong> razão RMSE &lt; 1 <strong>e</strong>" in h
    assert "20 de 20 pares: sem evidência de diferença" in h
    assert not re.search(r"(Ridge|Random Forest|ML) supera o AR-sazonal(?! em h <strong>somente)", h)
    for arq in re.findall(r'src="\.\./\.\./\.\./results/figures/([^"]+)"', h):
        assert (RAIZ / "results" / "figures" / arq).exists(), arq
    assert "NÃO VERIFICADO" in h and "http" not in h.replace('"http', "")


def test_roteiro_cita_numeros_dos_csvs(gs, numeros) -> None:
    """Cada número citado no roteiro falado vem dos CSVs (faixas, p de Holm, jul/2022, extrapolação)."""
    texto = (SEM / "roteiro_falado.md").read_text(encoding="utf-8")
    v = gs._v
    esperados = [v(numeros["rmse_rel_ml"][0]), v(numeros["rmse_rel_ml"][1]), v(numeros["p_holm_prim"][0]),
                 v(numeros["p_holm_prim"][1]), v(numeros["fora_rel"][0]), v(numeros["fora_rel"][1]),
                 v(numeros["dentro_rel"][0]), v(numeros["dentro_rel"][1]), v(-numeros["jul22_observado"], 2),
                 v(-numeros["jul22_erro"]["ar_sazonal"], 2), v(-numeros["jul22_erro"]["ridge"], 2),
                 v(-numeros["jul22_erro"]["rf"], 2), "144", "501"]
    for x in esperados:
        assert x in texto, x
    assert f"entre {numeros['fora_n'][0]} e {numeros['fora_n'][1]} de 144" in texto
    assert "não há\nevidência de diferença" in texto or "não há evidência de diferença" in " ".join(texto.split())


def test_duracao_estimada_cabe_em_10_minutos(gs) -> None:
    """O roteiro tem os 5 blocos da Seção 11.1 (10 minutos de orçamento) e a estimativa total fica abaixo de 10 min."""
    blocos = gs.estimar_duracao((SEM / "roteiro_falado.md").read_text(encoding="utf-8"))
    assert len(blocos) == 5 and sum(b["orcamento_min"] for b in blocos) == 10
    assert all(b["estimado_min"] <= b["orcamento_min"] for b in blocos)
    assert sum(b["estimado_min"] for b in blocos) < 10


def test_estimar_duracao_conta_palavras(gs) -> None:
    """``estimar_duracao`` mede o orçamento pelo cabeçalho e divide as palavras pela taxa."""
    b = gs.estimar_duracao("## [0:00–1:30] Teste\n\num dois três quatro\n", palavras_por_minuto=2)
    assert b == [{"bloco": "Teste", "orcamento_min": 1.5, "palavras": 4, "estimado_min": 2.0}]


def test_arguicao_preenchida_com_numeros_do_p3(gs) -> None:
    """A arguição não tem mais marcadores [ETAPA 3] e seus números conferem com os CSVs."""
    texto = (SEM / "arguicao.md").read_text(encoding="utf-8")
    assert "[ETAPA 3]" not in texto.replace("`[ETAPA 3]`", "").split("\n", 3)[-1]
    t01, t02 = _tabela("e3_t01_metricas.csv"), _tabela("e3_t02_dm.csv")
    c = t01[(t01["recorte"] == "completo")]
    sar = c[c["modelo"] == "sarima"]["RMSE_rel_ar"]
    assert f"entre {gs._v(sar.min())} e {gs._v(sar.max())}" in texto
    par = t02[(t02["familia"] == "secundaria") & (t02["modelo_A"] == "ar_sazonal") & (t02["modelo_B"] == "sarima")]
    assert (par["p_holm"] >= 0.05).all()
    rf1 = t02[(t02["janela"] == "expansiva") & (t02["h"] == 1) & (t02["familia"] == "primaria") & (t02["modelo_A"] == "rf")].iloc[0]
    assert gs._v(rf1["p_principal"]) == "0,768" and "0,768" in texto and gs._v(rf1["p_holm"]) == "1,000"
    h1 = c[(c["janela"] == "expansiva") & (c["h"] == 1)].set_index("modelo")
    for m in ("rf", "ar_sazonal"):
        assert gs._v(h1.loc[m, "MAE"], 4) in texto and gs._v(h1.loc[m, "RMSE"], 4) in texto
    prev = pd.read_csv(RAIZ / "results" / "predictions" / "e3_previsoes.csv", dtype={"origem_m_t": str})
    n = prev[(prev["modelo"] == "ridge") & (prev["janela"] == "expansiva")].groupby("h")["n_treino"].first()
    assert (n[12], n[1]) == (74, 96) and "74 a 96 exemplos" in texto
    assert "**NÃO VERIFICADO**" in texto


# ======================================================================= ensaios
def test_criterio_nao_atendido_sem_ensaios_reais(gs) -> None:
    """Com a tabela de ensaios vazia (nenhum ensaio feito), o critério do WP-16 não é dado como atendido."""
    registros = gs.ler_ensaios((SEM / "ensaios.md").read_text(encoding="utf-8"))
    assert registros == []
    atende, msg = gs.conferir_ensaios(registros)
    assert not atende and "NÃO atendido" in msg


def test_conferir_ensaios_regra(gs) -> None:
    """Dois ensaios completos abaixo de 10:00 atendem; 10:00 exato, incompleto ou só um ensaio não atendem."""
    cab = "<!-- ENSAIOS -->\n| Nº | Data | Duração | Completo | Observações |\n|---|---|---|---|---|\n"
    ok = gs.ler_ensaios(cab + "| 1 | 2026-12-10 | 9:40 | sim | — |\n| 2 | 2026-12-11 | 9:12 | sim | — |\n<!-- /ENSAIOS -->")
    assert gs.conferir_ensaios(ok)[0]
    nao = gs.ler_ensaios(cab + "| 1 | 2026-12-10 | 10:00 | sim | — |\n| 2 | 2026-12-11 | 8:50 | não | — |\n"
                               "| 3 | 2026-12-12 | 9:59 | sim | — |\n<!-- /ENSAIOS -->")
    assert not gs.conferir_ensaios(nao)[0]
    assert gs.segundos("9:59") == 599
    with pytest.raises(ValueError):
        gs.segundos("9.5")
    with pytest.raises(ValueError):
        gs.ler_ensaios("sem marcadores")


# =================================================================== saídas geradas
@pytest.mark.skipif(importlib.util.find_spec("PIL") is None, reason="Pillow ausente")
def test_capturar_painel_gera_pdf(gs, tmp_path: Path) -> None:
    """Com o Edge instalado, a captura de uma aba do painel gera um PDF de reserva não vazio."""
    navegador = gs.localizar_edge()
    if navegador is None:
        pytest.skip("Microsoft Edge não instalado")
    pdf = gs.capturar_painel(RAIZ, tmp_path / "reserva.pdf", navegador, abas=("placar",))
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF") and (tmp_path / "painel_placar.png").exists()


def test_atalhos_do_gerador_existem_no_painel(gs) -> None:
    """Todo atalho usado pelo gerador (``ABAS_RESERVA``) é o id de uma seção de ``docs/index.html``."""
    secoes = gs.secoes_do_painel(RAIZ)
    assert len(secoes) >= len(gs.ABAS_RESERVA)
    for aba in gs.ABAS_RESERVA:
        assert aba in secoes, aba
    assert len(set(gs.ABAS_RESERVA)) == len(gs.ABAS_RESERVA)
    gs.validar_abas(gs.ABAS_RESERVA, RAIZ)


def test_atalho_inexistente_interrompe_o_gerador(gs, tmp_path: Path) -> None:
    """Atalho que não existe no painel gera erro claro, antes de abrir o navegador (o caminho do navegador é fictício)."""
    with pytest.raises(ValueError, match="inexistente.*sintese"):
        gs.validar_abas(("resposta", "sintese"), RAIZ)
    with pytest.raises(ValueError, match="inexistente"):
        gs.capturar_painel(RAIZ, tmp_path / "x.pdf", tmp_path / "navegador_inexistente.exe", abas=("robustez",))
    assert not (tmp_path / "x.pdf").exists()


def test_secao_exibida_le_a_secao_ativa(gs) -> None:
    """``secao_exibida`` devolve só as seções com a classe ``ativa`` no DOM renderizado."""
    dom = ('<section id="resposta" class="secao" aria-labelledby="t-resposta"></section>'
           '<section id="placar" class="secao ativa" aria-labelledby="t-placar"></section>')
    assert gs.secao_exibida(dom) == ["placar"]
    assert gs.secao_exibida('<section id="resposta" class="secao"></section>') == []


def test_textos_do_seminario_citam_secoes_reais_do_painel(gs, numeros) -> None:
    """Os nomes de seção do painel citados no roteiro e no slide 3 são títulos reais de ``docs/index.html``."""
    titulos = set(gs.secoes_do_painel(RAIZ).values())
    roteiro = (SEM / "roteiro_falado.md").read_text(encoding="utf-8")
    citados = []
    for cab in re.findall(r"^## \[.+?\] .*painel, (?:seção|seções) (.+)\)$", roteiro, flags=re.MULTILINE):
        citados += re.findall(r'"([^"]+)"', cab)
    citados += re.findall(r"Painel: seção “([^”]+)”", gs.montar_slides_html(numeros))
    assert len(citados) >= 5
    for nome in citados:
        assert nome in titulos, nome


def test_sem_caminhos_pessoais(gs, numeros) -> None:
    """Textos, script e slides do seminário não contêm caminhos absolutos pessoais."""
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "PIC" + "HAU"]
    padrao = re.compile("|".join(trechos), re.IGNORECASE)
    for arq in ("roteiro_falado.md", "arguicao.md", "ensaios.md"):
        assert not padrao.search((SEM / arq).read_text(encoding="utf-8")), arq
    assert not padrao.search((RAIZ / "scripts" / "gerar_seminario.py").read_text(encoding="utf-8"))
    assert not padrao.search(gs.montar_slides_html(numeros))
