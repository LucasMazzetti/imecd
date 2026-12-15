"""Testes do Passo 3 do Pedido FINAL-4b (DEC-031): dados da Fase EXT e de 2026 em ``docs/dados.js``.

Conferem que a DEC-031 entrou no diário só como linha nova (DEC-001 a DEC-030 intactas, DEC-020
sem uso) e chegou a ``dados.js``; que o adendo da especificação mantém a linha 458 no item 14;
que ``ext_t01`` a ``ext_t04`` foram reexibidos iguais aos CSVs, com a ordem fixa dos modelos;
que o resumo da EXT-3 bate com uma contagem independente feita aqui sobre ``ext_t02``/``ext_t03``;
que a prova de anterioridade de nov/2026 confere com o ``git``; que os alertas são os literais do
CSV, com as explicações aprovadas; que as figuras ``ext_f0X`` têm fonte própria e foram copiadas
sem alteração; e que os textos novos não têm termos proibidos. Cada função nova do exportador
tem também um teste com dados sintéticos.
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
TAB = RAIZ / "results" / "tables"
SEM = "sem evidência de diferença"
GIT = shutil.which("git")
COMMIT_BASE = "5a2dc1d"  # main antes do Pedido FINAL-4b
TEXTO_DEC031 = (
    "Por decisão do autor em 15/12/2026, o painel passa a apresentar a Fase EXT e a avaliação de 2026 para o "
    "seminário (Pedido FINAL-4b, entre o FINAL-4 e o FINAL-5). Identidade visual (estilo, cores, fontes, navegação) "
    "mantida. Só é permitido acrescentar seções, componentes e figuras. Todos os números vêm de results/tables/ via "
    "dados.js, gerado por script. Revoga a linha 458 da v1.2 só nesse escopo."
)
SIMPLES_APROVADOS = (
    "(i) em 1 mês, o Focus já conhece quase todo o mês que está prevendo, então essa vantagem não conta como "
    "previsão de verdade",
    "(ii) duas variáveis usam dados já revisados, que não estavam disponíveis na época",
)
# Montados por concatenação para que os próprios termos não apareçam literalmente neste arquivo.
TERMOS_VEDADOS = ("melhor " + "modelo", "2026 mede o " + "viés", "não se " + "aplica", "testado em Python 3." + "13",
                  "isola a classe " + "de modelo", "quase " + "linear", "centenas de " + "séries", "DEC-0" + "20")
RE_VEDADOS = re.compile(r"\bven(ce|ceu|cem|cedor)\b|\bcausa(l|lidade|r|m|ram)?\b", re.IGNORECASE)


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


@pytest.fixture(scope="module")
def csv() -> dict:
    """Os 4 CSVs da Fase EXT e de 2026, lidos direto de ``results/tables/``."""
    return {
        "t01": pd.read_csv(TAB / "ext_t01_avaliacao_2026_jan_out.csv"),
        "t02": pd.read_csv(TAB / "ext_t02_metricas_dec026.csv"),
        "t03": pd.read_csv(TAB / "ext_t03_dm_holm_dec026.csv"),
        "t04": pd.read_csv(TAB / "ext_t04_prospectiva_nov2026.csv", dtype={"origem": str, "mes_alvo": str}),
    }


def _git(*args: str) -> str:
    """Saída de um comando ``git`` só de leitura na raiz do repositório."""
    return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def _celulas(linha: str) -> list[str]:
    """Células de uma linha de tabela Markdown."""
    return [c.strip() for c in linha.strip().strip("|").split("|")]


# =================================================================================== DEC-031
def test_dec031_no_diario_com_texto_aprovado() -> None:
    """A DEC-031 aparece uma única vez, com o texto aprovado literal na coluna "Decisão Atual"; DEC-020 segue sem uso."""
    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    linhas = [l for l in diario.splitlines() if l.startswith("| DEC-031 |")]
    assert len(linhas) == 1
    cab = _celulas(next(l for l in diario.splitlines() if l.startswith("| ID |")))
    cel = _celulas(linhas[0])
    assert len(cel) == len(cab) == 12
    assert cel[1] == "2026-12-15" and cel[cab.index("Decisão Atual")] == TEXTO_DEC031
    assert cel[cab.index("Responsável")] == "Lucas Sanábio Mazzetti Ferreira" and cel[cab.index("Status")] == "aprovada"
    assert "| DEC-020 |" not in diario


@pytest.mark.skipif(GIT is None, reason="git não instalado")
def test_diario_so_ganhou_a_linha_da_dec031() -> None:
    """Em relação ao ``main`` de base, o diário só ganhou a linha da DEC-031 (DEC-001 a DEC-030 intactas)."""
    antes = _git("show", f"{COMMIT_BASE}:docs/diario_decisoes.md").splitlines()
    depois = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8").splitlines()
    assert [l for l in depois if not l.startswith("| DEC-031 |")] == antes


def test_dec031_chega_a_dados_js(dados) -> None:
    """A lista de DECs do painel termina na DEC-031, sem DEC-020."""
    ids = [d["id"] for d in dados["decs"]]
    assert ids[-2:] == ["DEC-030", "DEC-031"] and "DEC-020" not in ids
    assert dados["decs"][-1]["data"] == "2026-12-15"


def test_adendo_da_especificacao_mantem_a_linha_458() -> None:
    """O adendo registra o FINAL-4b entre o FINAL-4 e o FINAL-5 e a linha 458 continua sendo o item 14 (painel)."""
    linhas = (DOCS / "ESPECIFICACAO_IMECD.md").read_text(encoding="utf-8").splitlines()
    assert linhas[457].startswith("| 14 | Painel mínimo")
    texto = "\n".join(linhas)
    adendo = texto.split("**Adendo de 15/12/2026 — DEC-031 e Pedido FINAL-4b", 1)[1].split("\n### ", 1)[0]
    for trecho in ("**entre o FINAL-4 e o FINAL-5**", "identidade visual do painel continua congelada",
                   "só é permitido acrescentar seções, componentes e figuras", "revogada só nesse escopo"):
        assert trecho in adendo, trecho
    assert texto.index("### 11.1") < texto.index("**Adendo de 15/12/2026 — DEC-031") < texto.index("### 11.2")


# ========================================================================= tabelas × CSVs
def test_fontes_ext_so_csvs_da_fase_ext(exp, dados) -> None:
    """``FONTES_EXT`` lista só os 4 CSVs ``ext_t0X`` de ``results/tables/`` e vai para ``dados.js``; ``FONTES`` fica só com a Etapa 3."""
    assert sorted(p.as_posix() for p in exp.FONTES_EXT.values()) == sorted(
        f"results/tables/{p.name}" for p in TAB.glob("ext_t0*.csv"))
    assert dados["fontes_ext"] == {k: v.as_posix() for k, v in exp.FONTES_EXT.items()}
    assert not any("ext_" in p.as_posix() for p in exp.FONTES.values())



@pytest.mark.parametrize("chave, arq", [("ext_avaliacao_2026", "t01"), ("ext_metricas", "t02"), ("ext_pares", "t03")])
def test_tabelas_ext_iguais_aos_csvs(dados, csv, chave: str, arq: str) -> None:
    """``ext_t01``, ``ext_t02`` e ``ext_t03`` reexibidos linha a linha, na ordem do CSV, com igualdade exata."""
    df = csv[arq]
    exportado = pd.DataFrame(dados[chave])
    assert list(exportado.columns) == list(df.columns)
    pd.testing.assert_frame_equal(exportado, df, check_dtype=False, check_exact=True)


def test_ext_t01_na_ordem_fixa_sem_ranking(dados, exp) -> None:
    """Jan–out/2026: em cada (janela, h), os 7 modelos aparecem na ordem fixa do P3, nunca ordenados pelo erro."""
    df = pd.DataFrame(dados["ext_avaliacao_2026"])
    assert len(df) == 70
    for _, g in df.groupby(["janela", "h"], sort=False):
        assert list(g["modelo"]) == list(exp.MODELOS_P3)


def test_ext_t02_tem_h12_de_focus_arx_e_ridge_g2(dados) -> None:
    """``ext_t02`` exportado tem o RMSE de h = 12 do Focus, do ARX (G2) e do Ridge (G2) nas duas janelas."""
    df = pd.DataFrame(dados["ext_metricas"])
    for janela in ("expansiva", "deslizante96"):
        for conjunto, modelo in (("Focus", "focus"), ("G2", "arx"), ("G2", "ridge")):
            sel = df[(df["janela"] == janela) & (df["h"] == 12) & (df["conjunto"] == conjunto) & (df["modelo"] == modelo)]
            assert len(sel) == 1 and sel["RMSE"].iloc[0] > 0


def test_ext_t03_tem_os_170_pares_com_as_colunas_pedidas(dados) -> None:
    """Os 170 pares trazem razão RMSE e MAE, p de Holm, veredito literal, ``mae_rmse_divergem`` e alertas."""
    df = pd.DataFrame(dados["ext_pares"])
    assert len(df) == 170
    for col in ("razao_rmse", "razao_mae", "p_holm", "veredito", "mae_rmse_divergem", "alertas"):
        assert col in df.columns, col


# =============================================================================== resumo EXT-3
def test_resumo_ext_confere_com_contagem_independente(dados, csv) -> None:
    """O resumo exportado bate com uma contagem feita aqui, direto sobre os CSVs (e com os números do artigo)."""
    t02, t03, r = csv["t02"], csv["t03"], dados["ext_resumo"]
    vered = t03[t03["veredito"] != SEM]
    assert (r["n_pares"], r["n_vereditos"]) == (len(t03), len(vered)) == (170, 17)
    fam = {f["familia"]: (f["n_pares"], f["n_vereditos"]) for f in r["por_familia"]}
    assert fam == {"extensao": (80, 12), "extensao_secundaria": (90, 5)}
    for g in r["vereditos_por_familia_h"]:
        sel = vered[(vered["familia"] == g["familia"]) & (vered["h"] == g["h"])]["razao_rmse"]
        assert (g["n"], g["min"], g["max"]) == (len(sel), sel.min(), sel.max())
    arx = {g["h"]: g for g in r["arx_x_ar_sazonal"]}
    assert set(arx) == {1, 2} and arx[1]["n"] == 4 and arx[2]["n"] == 3
    assert (round(arx[1]["min"], 3), round(arx[1]["max"], 3)) == (0.545, 0.560)
    assert (round(arx[2]["min"], 3), round(arx[2]["max"], 3)) == (0.874, 0.893)
    ml = r["ml_x_arx_mesmo_conjunto"]
    assert (ml["n_pares"], ml["n_vereditos"], ml["n_vereditos_razao_abaixo_de_1"], ml["n_vereditos_razao_acima_de_1"]) \
        == (60, 5, 0, 5)
    assert ml["h_com_veredito"] == [1]
    assert (round(ml["faixa_vereditos"]["min"], 3), round(ml["faixa_vereditos"]["max"], 3)) == (1.129, 1.320)
    assert [round(f["razao_rmse"], 3) for f in r["focus_x_ar_sazonal"]] == [0.560, 0.556]
    assert len(r["focus_h12"]) == 3
    for p in r["focus_h12"]:
        rm = lambda c, m: t02[(t02["janela"] == p["janela"]) & (t02["h"] == 12) & (t02["conjunto"] == c)  # noqa: E731
                              & (t02["modelo"] == m)]["RMSE"].iloc[0]
        assert p["rmse_A"] == rm(p["conjunto_A"], p["modelo_A"]) and p["rmse_B"] == rm("Focus", "focus")
        assert p["rmse_A"] > p["rmse_B"] and p["razao_rmse"] > 1 and p["veredito"].startswith("focus(Focus) supera")
    assert sorted(round(p["razao_rmse"], 2) for p in r["focus_h12"]) == [1.10, 1.13, 1.26]
    assert r["mae_rmse_divergem"] == {"n": 20, "n_com_veredito": 0}


# ============================================================================ nov/2026 e prova
def test_prospectiva_nov2026_igual_ao_csv(dados, csv, exp) -> None:
    """Observado, commit, data, SHA-256, nota e as 14 previsões de ``ext_t04``, na ordem fixa (janela × modelo)."""
    t04, p = csv["t04"], dados["ext_prospectiva"]
    for c in exp.COLUNAS_UNICAS_T04:
        assert p[c] == t04[c].iloc[0], c
    assert p["ipca_observado"] == 0.36 and p["horizonte"] == 1 and p["mes_alvo"] == "2026-11"
    prev = pd.DataFrame(p["previsoes"])
    pd.testing.assert_frame_equal(prev, t04[list(exp.COLUNAS_MODELO_T04)], check_dtype=False, check_exact=True)
    assert list(zip(prev["janela"], prev["modelo"])) == [(j, m) for j in exp.JANELAS for m in exp.MODELOS_P3]


@pytest.mark.skipif(GIT is None, reason="git não instalado")
def test_commit_pre_divulgacao_confere_com_o_git(dados) -> None:
    """O commit exportado existe, tem a data exportada (anterior a 2026-12-11) e gravou ``e3_prospectiva_2026.csv``."""
    p = dados["ext_prospectiva"]
    data = _git("show", "-s", "--format=%cI", p["commit_pre_divulgacao"]).strip()
    assert data == p["data_commit_pre_divulgacao"] and data < "2026-12-11"
    arquivos = _git("show", "--name-only", "--format=", p["commit_pre_divulgacao"]).split()
    assert "results/predictions/e3_prospectiva_2026.csv" in arquivos


# ========================================================================= textos e figuras
def test_alertas_literais_e_explicacoes_aprovadas(dados, csv) -> None:
    """Os 2 alertas são os textos literais da coluna ``alertas`` de ``ext_t03``, com as explicações aprovadas."""
    t = dados["ext_textos"]
    literais = [a["literal"] for a in t["alertas"]]
    assert [a["rotulo"] for a in t["alertas"]] == ["alerta (i)", "alerta (ii)"]
    celulas = " ; ".join(csv["t03"]["alertas"].dropna().astype(str))
    assert all(l in celulas for l in literais)
    assert literais[0].startswith("alerta (i): em h=1 o Focus") and "2026-11-02" in literais[1]
    assert tuple(a["simples"] for a in t["alertas"]) == SIMPLES_APROVADOS
    assert t["prefixo_simples"] == "Em palavras simples:"
    assert t["referencia_razao"] == "abaixo de 1 = o ARX erra menos que o AR-sazonal"


def test_figuras_ext_com_fonte_propria_e_copiadas(dados, exp) -> None:
    """As 3 figuras ``ext_f0X`` têm legenda e fonte próprias (não só IBGE/SIDRA) e estão iguais em ``docs/figuras/``."""
    figs = dados["figuras_ext"]
    assert [f["chave"] for f in figs] == ["ext_f01", "ext_f02", "ext_f03"]
    mod = exp._modulo_figuras_ext(RAIZ)
    for f in figs:
        nome = Path(f["arquivo"]).name
        assert f["arquivo"] == f"figuras/{mod.ARQUIVOS_EXT[f['chave']]}"
        assert (DOCS / "figuras" / nome).read_bytes() == (RAIZ / "results" / "figures" / nome).read_bytes()
        assert f["fonte"].startswith("Fonte: ") and f["fonte"] != exp.NOTA_FONTE and f["legenda"]
    assert "BCB" in figs[0]["fonte"] and "ext_t04" in figs[2]["fonte"]
    assert all(f["fonte"] == exp.NOTA_FONTE for f in dados["figuras"]) and len(dados["figuras"]) == 6


def test_textos_novos_sem_termos_proibidos(dados) -> None:
    """Resumo, textos, prospectiva, figuras e a linha da DEC-031 sem termos vedados nem linguagem causal."""
    blocos = [json.dumps(dados[k], ensure_ascii=False) for k in ("ext_resumo", "ext_textos", "ext_prospectiva",
                                                                 "figuras_ext")]
    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    blocos.append(next(l for l in diario.splitlines() if l.startswith("| DEC-031 |")))
    for texto in blocos:
        for termo in TERMOS_VEDADOS:
            assert termo.lower() not in texto.lower(), termo
        assert not RE_VEDADOS.search(texto), RE_VEDADOS.search(texto).group(0)


# ===================================================================== funções novas (sintético)
def test_alertas_ext_exige_os_dois_alertas(exp) -> None:
    """``alertas_ext`` separa as células com "; " e recusa quando falta um dos alertas."""
    t = pd.DataFrame({"alertas": ["alerta (i): a; alerta (ii): b (x, y)", "alerta (i): a", None]})
    assert [a["literal"] for a in exp.alertas_ext(t)] == ["alerta (i): a", "alerta (ii): b (x, y)"]
    with pytest.raises(AssertionError):
        exp.alertas_ext(pd.DataFrame({"alertas": ["alerta (i): a"]}))


def test_faixa_vazia_e_preenchida(exp) -> None:
    """``_faixa`` devolve n, mínimo e máximo, ou nulos para um recorte vazio."""
    assert exp._faixa(pd.DataFrame({"razao_rmse": [1.2, 0.8]})) == {"n": 2, "min": 0.8, "max": 1.2}
    assert exp._faixa(pd.DataFrame({"razao_rmse": []})) == {"n": 0, "min": None, "max": None}


def test_resumo_ext_sintetico(exp) -> None:
    """``resumo_ext`` conta vereditos e separa ML × ARX pela razão RMSE, sem recalcular métricas."""
    t03 = pd.DataFrame([
        {"familia": "extensao", "janela": "expansiva", "h": 1, "modelo_A": "rf", "conjunto_A": "G1", "modelo_B": "arx",
         "conjunto_B": "G1", "razao_rmse": 1.3, "razao_mae": 1.2, "p_holm": 0.01, "veredito": "arx(G1) supera rf(G1)",
         "mae_rmse_divergem": False},
        {"familia": "extensao", "janela": "expansiva", "h": 1, "modelo_A": "arx", "conjunto_A": "G1",
         "modelo_B": "ar_sazonal", "conjunto_B": "G0", "razao_rmse": 0.9, "razao_mae": 1.1, "p_holm": 0.5,
         "veredito": SEM, "mae_rmse_divergem": True},
        {"familia": "extensao_secundaria", "janela": "expansiva", "h": 12, "modelo_A": "arx", "conjunto_A": "G2",
         "modelo_B": "focus", "conjunto_B": "Focus", "razao_rmse": 1.1, "razao_mae": 1.1, "p_holm": 0.001,
         "veredito": "focus(Focus) supera arx(G2)", "mae_rmse_divergem": False},
    ])
    t02 = pd.DataFrame([{"janela": "expansiva", "h": 12, "conjunto": "G2", "modelo": "arx", "RMSE": 0.44},
                        {"janela": "expansiva", "h": 12, "conjunto": "Focus", "modelo": "focus", "RMSE": 0.40}])
    r = exp.resumo_ext(t02, t03)
    assert (r["n_pares"], r["n_vereditos"]) == (3, 2)
    assert r["ml_x_arx_mesmo_conjunto"]["n_vereditos_razao_acima_de_1"] == 1
    assert r["arx_x_ar_sazonal"] == [] and r["mae_rmse_divergem"] == {"n": 1, "n_com_veredito": 0}
    assert r["focus_h12"][0]["rmse_A"] == 0.44 and r["focus_h12"][0]["rmse_B"] == 0.40


def test_prospectiva_recusa_ordem_trocada(exp, csv) -> None:
    """``prospectiva_nov2026`` recusa linhas fora da ordem fixa e campos que deveriam ter valor único."""
    t04 = csv["t04"]
    assert len(exp.prospectiva_nov2026(t04)["previsoes"]) == 14
    with pytest.raises(AssertionError):
        exp.prospectiva_nov2026(t04.iloc[::-1].reset_index(drop=True))
    outro = t04.copy()
    outro.loc[0, "ipca_observado"] = 0.0
    with pytest.raises(AssertionError):
        exp.prospectiva_nov2026(outro)


def test_figuras_ext_lidas_do_gerador(exp) -> None:
    """``figuras_ext`` usa os títulos e as fontes do gerador ``scripts/ext_gerar_figuras.py``."""
    mod = exp._modulo_figuras_ext(RAIZ)
    figs = exp.figuras_ext(RAIZ)
    assert [f["legenda"] for f in figs] == [mod.TITULO_F01, mod.TITULO_F02, mod.TITULO_F03]
    assert [f["fonte"] for f in figs] == [mod.FONTE_EXT, mod.FONTE_EXT, mod.FONTE_F03]
