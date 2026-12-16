"""Testes dos Passos 3 a 6 do Pedido FINAL-4b (DEC-031): dados da Fase EXT e de 2026 em ``docs/dados.js``,
as seções ``#variaveis-economicas`` (Passo 4), ``#ano-2026`` (Passo 5) e ``#conclusoes`` (Passo 6), a frase
da extensão em ``#resposta`` e as figuras com fonte própria na lista de download (Passo 6).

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
NODE = shutil.which("node")
COMMIT_BASE = "5a2dc1d"  # main antes do Pedido FINAL-4b
TEXTO_DEC031 = (
    "Por decisão do autor em 15/12/2026, o painel passa a apresentar a Fase EXT e a avaliação de 2026 para o "
    "seminário (Pedido FINAL-4b, entre o FINAL-4 e o FINAL-5). Identidade visual (estilo, cores, fontes, navegação) "
    "mantida. Só é permitido acrescentar seções, componentes e figuras. Todos os números vêm de results/tables/ via "
    "dados.js, gerado por script. Revoga a linha 458 da v1.2 só nesse escopo."
)
# Redações fiéis à DEC-029 (correção pedida pelo Codex): Focus até o dia 14 do mês-alvo em h = 1 e safra única de
# IBC-Br e EPU (02/11/2026) sem vintages, com valores possivelmente revisados depois de cada origem.
SIMPLES_APROVADOS = (
    "(i) em h = 1, o Focus é coletado até o dia 14 do próprio mês-alvo, quando parte das coletas de preços do mês "
    "já ocorreu; por isso essa vantagem não vale como previsão pura",
    "(ii) IBC-Br e EPU vêm de uma única safra, extraída em 02/11/2026, sem séries históricas não revisadas "
    "(vintages); seus valores podem ter sido revisados depois de cada origem",
)
RESUMOS_APROVADOS = (
    "alerta (i): em h = 1, o Focus é coletado até o dia 14 do próprio mês-alvo, e essa vantagem não vale como "
    "previsão pura",
    "alerta (ii): IBC-Br e EPU vêm de uma única extração (02/11/2026), sem vintages, e seus valores podem ter sido "
    "revisados depois de cada origem",
)
# Frase que acompanha toda menção aos resultados da EXT-3 / G2 (os dois alertas juntos).
FRASE_ALERTAS = "Valem os dois alertas obrigatórios da extensão: " + " e ".join(RESUMOS_APROVADOS) + "."
# Textos antigos recusados pelo Codex (não podem voltar).
SIMPLES_ANTIGOS = ("já conhece quase todo o mês", "não estavam disponíveis na época", "publicada em")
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
        assert p["h"] == 12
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
    assert tuple(a["resumo"] for a in t["alertas"]) == RESUMOS_APROVADOS
    # o dia 14 e a data da safra batem com o literal do CSV (DEC-029)
    assert "dia 14" in literais[0] and "dia 14" in SIMPLES_APROVADOS[0] and "dia 14" in RESUMOS_APROVADOS[0]
    assert "2026-11-02" in literais[1] and "02/11/2026" in SIMPLES_APROVADOS[1] and "02/11/2026" in RESUMOS_APROVADOS[1]
    # DEC-029: 02/11/2026 é a data da extração única (safra sem vintages), não de publicação
    assert "extraída em 02/11/2026" in t["alertas"][1]["simples"]
    for antigo in SIMPLES_ANTIGOS:
        assert all(antigo not in a["simples"] + a["resumo"] for a in t["alertas"]), antigo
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
                                                                 "figuras_ext", "ext_ano2026")]
    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    blocos.append(next(l for l in diario.splitlines() if l.startswith("| DEC-031 |")))
    for texto in blocos:
        for termo in TERMOS_VEDADOS:
            assert termo.lower() not in texto.lower(), termo
        assert not RE_VEDADOS.search(texto), RE_VEDADOS.search(texto).group(0)


# ===================================================================== funções novas (sintético)
def test_alertas_ext_exige_os_dois_alertas(exp) -> None:
    """``alertas_ext`` separa as células com "; " e recusa quando falta um dos alertas."""
    t = pd.DataFrame({"alertas": ["alerta (i): até o dia 14; alerta (ii): safra 2026-11-02 (x, y)",
                                  "alerta (i): até o dia 14", None]})
    saida = exp.alertas_ext(t)
    assert [a["literal"] for a in saida] == ["alerta (i): até o dia 14", "alerta (ii): safra 2026-11-02 (x, y)"]
    assert [a["resumo"] for a in saida] == list(RESUMOS_APROVADOS)
    with pytest.raises(AssertionError):
        exp.alertas_ext(pd.DataFrame({"alertas": ["alerta (i): até o dia 14"]}))
    # literal do CSV sem o dia 14 ou sem a data da safra: os textos aprovados deixariam de ser fiéis
    with pytest.raises(AssertionError):
        exp.alertas_ext(pd.DataFrame({"alertas": ["alerta (i): a; alerta (ii): safra 2026-11-02"]}))
    with pytest.raises(AssertionError):
        exp.alertas_ext(pd.DataFrame({"alertas": ["alerta (i): dia 14; alerta (ii): b"]}))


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


def test_cores_ext_iguais_as_das_figuras(dados, exp) -> None:
    """``ext_cores`` repete ``CORES_F01`` e ``CORES_F02`` do gerador das figuras: o painel não cria cores novas."""
    mod = exp._modulo_figuras_ext(RAIZ)
    assert dados["ext_cores"] == {"razao": dict(mod.CORES_F01), "focus": dict(mod.CORES_F02)} == exp.cores_ext(RAIZ)


# =========================================================== Passo 4: seção #variaveis-economicas
def _funcao_js() -> str:
    """Corpo de ``variaveisEconomicas`` em ``docs/caderno.js``."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    return js.split("function variaveisEconomicas()", 1)[1].split("function ano2026()", 1)[0]


def test_secao_variaveis_economicas_no_html() -> None:
    """A seção nova fica entre a âncora e a extensão futura, com o subtítulo pedido e os alertas antes dos números."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert html.index('<section id="ancora"') < html.index('<section id="variaveis-economicas"') < html.index(
        '<section id="extensao"')
    secao = html.split('<section id="variaveis-economicas"', 1)[1].split("</section>", 1)[0]
    assert '<p class="sobre">O mercado e as variáveis econômicas ajudam a prever a inflação?</p>' in secao
    assert '<h2 id="t-variaveis-economicas">Extensão: Focus e variáveis exógenas</h2>' in secao
    assert secao.index('id="alertas-ext"') < secao.index('id="frase-ext"') < secao.index('id="grafico-ext-razao"')
    assert 'class="regra" id="alertas-ext"' in secao and "<details>" in secao
    assert html.index('<section id="variaveis-economicas"') < html.index('<section id="conclusoes"')   # Passo 6


def test_js_da_secao_sem_numeros_digitados_nem_termos_vedados() -> None:
    """``variaveisEconomicas`` lê tudo de ``dados.js``: nenhum resultado escrito no código e nenhum termo vedado."""
    corpo = _funcao_js()
    assert not re.search(r"\d+[.,]\d+", corpo), re.findall(r".{20}\d+[.,]\d+.{10}", corpo)
    for numero in ("170", "17 ", "80", "90", "60", "153", "0,545", "0,560", "1,129", "1,320", "0,387", "1,10", "20 pares"):
        assert numero not in corpo, numero
    for chave in ("D.ext_resumo", "D.ext_textos", "D.ext_cores", "D.fontes_ext", "D.ext_metricas", "L.parExt",
                  "L.vereditosExt", "L.paresExt", "L.metricaExt"):
        assert chave in corpo, chave
    assert "graficoLinhas(\"grafico-ext-razao\"" in corpo and "referencia: 1, nomeReferencia: T.referencia_razao" in corpo
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in corpo.lower(), termo
    assert not RE_VEDADOS.search(corpo)


@pytest.mark.skipif(GIT is None, reason="git não instalado")
def test_css_e_figuras_antigas_inalterados() -> None:
    """Nenhum CSS novo: ``caderno.css`` e as 6 figuras de ``docs/figuras/`` iguais às do ``main`` de base."""
    alterados = _git("diff", "--name-only", COMMIT_BASE, "--", "docs/caderno.css", "docs/figuras").split()
    assert [a for a in alterados if not Path(a).name.startswith("ext_f0")] == []


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_ext_via_node(tmp_path: Path, dados, csv) -> None:
    """As funções da extensão em ``caderno_logica.js`` acham os pares e as métricas certos e montam os rótulos do artigo."""
    script = """
globalThis.window = globalThis;
require(process.argv[2]);
const L = require(process.argv[3]);
const D = window.DADOS_CADERNO;
const par = L.parExt(D, "expansiva", 1, "arx", "G1", "ar_sazonal", "G0");
let erro = null;
try { L.parExt(D, "expansiva", 1, "arx", "G9", "ar_sazonal", "G0"); } catch (e) { erro = String(e); }
console.log(JSON.stringify({
  par: [par.razao_rmse, par.p_holm, par.veredito],
  rmse: L.metricaExt(D, "deslizante96", 12, "Focus", "focus", "RMSE"),
  nomes: [L.nomeExt(D, "arx", "G2"), L.nomeExt(D, "focus", "Focus"), L.nomeExt(D, "rf", "G1"), L.nomeExt(D, "lasso", "G1"),
          L.nomeExt(D, "ar_sazonal", "G0")],
  vered: L.vereditosExt(D).length, celula: L.paresExt(D, "expansiva", 2).length,
  fora: L.horizontesFora(D, D.ext_resumo.arx_x_ar_sazonal), lista: [L.juntarLista(["a"]), L.juntarLista(["a", "b", "c"])],
  erro,
}));
"""
    caminho = tmp_path / "teste_ext.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "dados.js"), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    t02, t03 = csv["t02"], csv["t03"]
    linha = t03[(t03["janela"] == "expansiva") & (t03["h"] == 1) & (t03["modelo_A"] == "arx") & (t03["conjunto_A"] == "G1")
                & (t03["modelo_B"] == "ar_sazonal")].iloc[0]
    assert out["par"] == [linha["razao_rmse"], linha["p_holm"], linha["veredito"]]
    assert out["rmse"] == t02[(t02["janela"] == "deslizante96") & (t02["h"] == 12) & (t02["modelo"] == "focus")]["RMSE"].iloc[0]
    assert out["nomes"] == ["ARX (G2)", "Focus", "Random Forest (G1)", "LASSO (G1)", "AR-sazonal (G0)"]
    assert out["vered"] == 17 and out["celula"] == len(t03[(t03["janela"] == "expansiva") & (t03["h"] == 2)])
    assert out["fora"] == [3, 6, 12] and out["lista"] == ["a", "a, b e c"]
    assert out["erro"] and "ausente ou repetido" in out["erro"]


def _f(x: float, casas: int) -> str:
    """Número com vírgula decimal, como ``L.fmt`` do painel."""
    return f"{x:.{casas}f}".replace(".", ",")


def _edge():
    """Caminho do Edge (``localizar_edge`` de ``scripts/paginar_artigo.py``) ou ``None``."""
    spec = importlib.util.spec_from_file_location("paginar_artigo_ext", RAIZ / "scripts" / "paginar_artigo.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.localizar_edge()


@pytest.fixture(scope="module")
def dom() -> str:
    """DOM do painel aberto em ``#variaveis-economicas`` no Edge sem interface (pula se o Edge não existir)."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    url = (DOCS / "index.html").resolve().as_uri() + "#variaveis-economicas"
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=10000", "--dump-dom", url],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    return r.stdout


def _texto(trecho: str) -> str:
    """Texto visível de um trecho de HTML (sem os SVG), com espaços normalizados."""
    import html as html_mod

    # <wbr> é só um ponto de quebra de linha (sem texto): sai sem deixar espaço no lugar
    sem_svg = re.sub(r"<svg.*?</svg>", " ", trecho.replace("<wbr>", ""), flags=re.DOTALL)
    return re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", sem_svg)))


def test_secao_renderizada_no_navegador(dom, dados) -> None:
    """No Edge: alertas literais e "Em palavras simples:" no topo, números de ``ext_resumo`` e tabelas com 17 e 170 pares."""
    secao = dom.split('id="variaveis-economicas"', 1)[1].split("</section>", 1)[0]
    assert 'class="secao ativa"' in dom.split('id="variaveis-economicas"', 1)[0][-80:] + secao[:80]
    txt = _texto(secao)
    t, r = dados["ext_textos"], dados["ext_resumo"]
    pos = [txt.index(a["literal"]) for a in t["alertas"]] + [txt.index("Em palavras simples:")] + [
        txt.index(a["simples"]) for a in t["alertas"]]
    assert pos == sorted(pos) and pos[-1] < txt.index(str(r["n_pares"]))
    assert f"{r['n_vereditos']} dos {r['n_pares']} pares" in txt
    for g in r["arx_x_ar_sazonal"]:
        assert f"h = {g['h']}, {g['n']} pares, razão RMSE de {_f(g['min'], 3)} a {_f(g['max'], 3)}" in txt
    assert f"Em h = 3, 6 e 12: {SEM}" in txt
    # os dois alertas juntos na abertura (frase-ext) e em cada leitura de resultados (razão e Focus)
    frase = _texto(secao.split('id="frase-ext"', 1)[1].split("</p>", 1)[0])
    assert FRASE_ALERTAS in frase
    for bloco in ("leitura-ext-razao", "leitura-ext-focus"):
        trecho = _texto(secao.split(f'id="{bloco}"', 1)[1].split("</div>", 1)[0])
        assert FRASE_ALERTAS in trecho, bloco
    # as legendas das duas tabelas (vereditos e todos os pares) trazem o texto completo dos dois alertas juntos
    assert "Valem os alertas (i) e (ii) do início da seção." not in txt
    for tab in ("tabela-ext-vereditos", "tabela-ext-pares"):
        legenda = _texto(secao.split(f'id="{tab}"', 1)[1].split("</caption>", 1)[0].split("<caption>", 1)[1])
        assert FRASE_ALERTAS in legenda, tab
        assert all(r in legenda for r in RESUMOS_APROVADOS), tab
    ml = r["ml_x_arx_mesmo_conjunto"]
    assert (f"{ml['n_vereditos']} dos {ml['n_pares']} pares tiveram veredito, todos com RMSE menor do ARX "
            f"(razão A/B de {_f(ml['faixa_vereditos']['min'], 3)} a {_f(ml['faixa_vereditos']['max'], 3)}") in txt
    assert f"{ml['n_vereditos_razao_abaixo_de_1']} com veredito favorável a Ridge, LASSO ou Random Forest" in txt
    for p in r["focus_h12"]:
        assert f"{_f(p['rmse_A'], 3)} × {_f(p['rmse_B'], 3)} p.p. (razão A/B {_f(p['razao_rmse'], 2)})" in txt
    assert f"em {r['mae_rmse_divergem']['n']} pares da extensão, a razão RMSE e a razão MAE apontam em direções opostas" in txt
    assert t["referencia_razao"] in txt
    vered = secao.split('id="tabela-ext-vereditos"', 1)[1].split("</table>", 1)[0]
    assert vered.count("<tr") == 1 + r["n_vereditos"]
    pares = secao.split('id="tabela-ext-pares"', 1)[1].split("</table>", 1)[0]
    celula = [p for p in dados["ext_pares"] if p["janela"] == dados["janelas"][0] and p["h"] == dados["horizontes"][0]]
    assert pares.count("<tr") == 1 + len(celula)
    for grafico in ("grafico-ext-razao", "grafico-ext-focus"):
        assert "<svg" in secao.split(f'id="{grafico}"', 1)[1][:400]
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in txt.lower(), termo
    assert not re.search(r"\bven(ce|ceu|cem|cedor)\b|\bcausa", txt, re.IGNORECASE)


def test_extensao_futura_renderizada_com_selo(dom) -> None:
    """No Edge, a seção ``#extensao`` mostra o título novo, o selo e o aviso; o resto da página continua montado."""
    secao = dom.split('<section id="extensao"', 1)[1].split("</section>", 1)[0]
    assert "Extensão futura: território e renda" in secao and "Extensão exploratória — não avaliada" in secao
    assert "Pesos ilustrativos" in _texto(secao)
    assert re.search(r'id="frase-reprodutibilidade">Todos os números', dom)   # funções depois da seção nova rodaram


# ====================================================== Passo 5: seção #ano-2026 (avaliação e nov/2026)
REFERENCIA_IBGE = (
    "IBGE. Índice Nacional de Preços ao Consumidor Amplo – IPCA: novembro 2026. Rio de Janeiro: IBGE, 11 dez. 2026. "
    "Disponível em: https://ftp.ibge.gov.br/Precos_Indices_de_Precos_ao_Consumidor/IPCA/Fasciculo_Indicadores_IBGE/"
    "ipca-inpc_202611caderno.pdf. Acesso em: 15 dez. 2026."
)
TITULO_2026 = "2026: avaliação e previsão de nov/2026"
SUBTITULO_2026 = "Fora do recorte 2005–2025: avaliação descritiva e confronto prospectivo"


def _funcao_2026() -> str:
    """Corpo de ``ano2026`` em ``docs/caderno.js``, sem os comentários de linha."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    corpo = js.split("function ano2026()", 1)[1].split("const hsLista", 1)[0]
    return re.sub(r"^\s*//.*$", "", corpo, flags=re.MULTILINE)


def test_ano_2026_exportado_com_referencia_e_datas_dos_documentos(dados, exp) -> None:
    """``ext_ano2026``: referência aprovada literal, URL oficial, divulgação lida da nota de ``ext_t04``, desenho lido
    da DEC-027 e o commit curto; a ordem é desenho < commit < divulgação."""
    a, p = dados["ext_ano2026"], dados["ext_prospectiva"]
    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    assert a == exp.ano_2026(p, diario)
    assert a["referencia_ibge"] == REFERENCIA_IBGE == exp.REFERENCIA_IBGE_NOV2026
    assert a["url_ibge"] in a["referencia_ibge"] and a["url_ibge"].startswith("https://ftp.ibge.gov.br/")
    assert a["data_divulgacao"] == "2026-12-11" and f"divulgação de {a['data_divulgacao']}" in p["nota"]
    linha_027 = next(l for l in diario.splitlines() if l.startswith("| DEC-027 |"))
    assert a["data_desenho"] == "2026-11-25" and "desenho de 25/11/2026" in linha_027
    assert a["commit_curto"] == p["commit_pre_divulgacao"][:7] == "946c81c"
    assert a["data_desenho"] < p["data_commit_pre_divulgacao"][:10] < a["data_divulgacao"]


def test_ano_2026_sintetico_recusa_datas_incoerentes(exp) -> None:
    """``ano_2026`` recusa nota sem data, data da nota diferente da referência, commit depois da divulgação e
    diário sem a data do desenho na DEC-027."""
    diario = "| DEC-027 | 2026-12-08 | x | y | z | desenho de 25/11/2026. |\n"
    p = {"nota": "antes da divulgação de 2026-12-11.", "commit_pre_divulgacao": "abcdef0123",
         "data_commit_pre_divulgacao": "2026-12-09T01:19:12-03:00"}
    assert exp.ano_2026(p, diario)["commit_curto"] == "abcdef0"
    for nota in ("sem data", "antes da divulgação de 2026-12-12."):
        with pytest.raises(AssertionError):
            exp.ano_2026({**p, "nota": nota}, diario)
    with pytest.raises(AssertionError):
        exp.ano_2026({**p, "data_commit_pre_divulgacao": "2026-12-11T09:00:00-03:00"}, diario)
    with pytest.raises(AssertionError):
        exp.ano_2026(p, diario.replace("desenho de 25/11/2026", "desenho"))


def test_prospectiva_recusa_erro_fora_da_definicao(exp, csv) -> None:
    """``prospectiva_nov2026`` exige erro = observado − previsto e erro absoluto = |erro|."""
    t04 = csv["t04"].copy()
    t04["erro"] = -t04["erro"]
    with pytest.raises(AssertionError):
        exp.prospectiva_nov2026(t04)


def test_titulo_e_subtitulo_de_2026_conferem_com_os_dados(dados) -> None:
    """Os únicos dígitos admitidos no HTML da seção (título e subtítulo pedidos) batem com ``dados.js``: o mês-alvo
    da prospectiva e os anos do recorte da série."""
    p, serie = dados["ext_prospectiva"], dados["periodos"]["serie"]
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    ano, mes = p["mes_alvo"].split("-")
    assert TITULO_2026 == f"{ano}: avaliação e previsão de {meses[int(mes) - 1]}/{ano}"
    assert SUBTITULO_2026 == (f"Fora do recorte {serie[0][:4]}–{serie[1][:4]}: avaliação descritiva e "
                              "confronto prospectivo")


def test_secao_ano_2026_no_html() -> None:
    """A seção fica entre ``#variaveis-economicas`` e ``#extensao``, com o subtítulo e o título pedidos, o bloco de
    nov/2026 antes da avaliação descritiva e gráfico só no bloco de nov/2026; ``#conclusoes`` vem logo depois."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert html.index('<section id="variaveis-economicas"') < html.index('<section id="ano-2026"') < html.index(
        '<section id="extensao"')
    secao = html.split('<section id="ano-2026"', 1)[1].split("</section>", 1)[0]
    assert f'<p class="sobre">{SUBTITULO_2026}</p>' in secao and f'<h2 id="t-ano-2026">{TITULO_2026}</h2>' in secao
    ordem = ["frase-nov2026", "tabela-hashes-nov2026", "nota-nov2026", "grafico-nov2026", "tabela-nov2026",
             "frase-aval2026", "aval2026-janela", "aval2026-h", "tabela-aval2026"]
    pos = [secao.index(f'id="{i}"') for i in ordem]
    assert pos == sorted(pos)
    bloco2 = secao.split('id="frase-aval2026"', 1)[1]
    assert "grafico" not in bloco2 and "<svg" not in bloco2
    assert html.index('<section id="ano-2026"') < html.index('<section id="conclusoes"') < html.index(
        '<section id="extensao"')
    repro = html.split('<section id="reprodutibilidade"', 1)[1].split("</section>", 1)[0]
    assert repro.index('id="referencia-ibge"') < repro.index('id="tabela-fontes"')


def test_js_ano2026_sem_numeros_sem_destaque_cor_unica_e_ordem_fixa() -> None:
    """``ano2026`` lê tudo de ``dados.js``: nenhum número ou data digitado, nenhum destaque, nenhuma ordenação,
    uma única cor para todas as barras e os modelos sempre na ordem de ``D.modelos``."""
    corpo = _funcao_2026()
    assert not re.search(r"\d+[.,]\d+", corpo), re.findall(r".{20}\d+[.,]\d+.{10}", corpo)
    # números de dois ou mais dígitos fora de identificadores (ids, chaves e "SHA-256")
    soltos = re.findall(r"(?<![\w#.-])\d{2,}(?!\w)", corpo)
    assert soltos == [], soltos
    for literal in ("0,36", "0.36", "946c81c", "09/12", "11/12", "25/11", "01:19", "-03:00", "2005", "2025",
                    "\"2026", "/2026", "nov/", "out/", "10 alvos", "7 modelos", "ftp.ibge", "IBGE, 11"):
        assert literal not in corpo, literal
    for chave in ("D.ext_prospectiva", "D.ext_ano2026", "D.ext_avaliacao_2026", "D.fontes_ext", "D.modelos",
                  "L.prospectivaJanela", "L.avaliacao2026", "L.fmtDataHora", "L.fmtData", "P.nota",
                  "A.referencia_ibge", "A.data_desenho", "A.data_divulgacao", "A.commit_curto"):
        assert chave in corpo, chave
    assert "destaque" not in corpo and ".sort(" not in corpo and "Math.min" not in corpo and "Math.max" not in corpo
    assert "reduce(" not in corpo and "D.cores" not in corpo
    series = corpo.split('graficoBarras("grafico-nov2026"', 1)[1].split("dica:", 1)[0]
    assert series.count("cor: D.cor_observado") == 1 and "grupos: D.modelos.map(nomeC)" in series
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in corpo.lower(), termo
    assert not RE_VEDADOS.search(corpo) and "supera" not in corpo and "melhor" not in corpo.lower()


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_logica_2026_via_node(tmp_path: Path, dados, csv) -> None:
    """``ano``, ``fmtData``, ``fmtDataHora``, ``porModelo``, ``prospectivaJanela`` e ``avaliacao2026``: datas no formato
    brasileiro e linhas sempre na ordem fixa dos modelos (mesmo com a entrada embaralhada)."""
    script = """
globalThis.window = globalThis;
require(process.argv[2]);
const L = require(process.argv[3]);
const D = window.DADOS_CADERNO;
const erros = [];
for (const f of [() => L.fmtData("11/12/2026"), () => L.fmtDataHora("2026-12-09 01:19"),
                 () => L.porModelo(D, D.ext_prospectiva.previsoes),
                 () => L.porModelo(D, D.ext_prospectiva.previsoes.slice(1, 7))]) {
  try { f(); erros.push(null); } catch (e) { erros.push(String(e)); }
}
const embaralhadas = D.ext_prospectiva.previsoes.filter((p) => p.janela === "expansiva").slice().reverse();
console.log(JSON.stringify({
  ano: L.ano("2005-01"), data: L.fmtData("2026-12-11"), dh: L.fmtDataHora(D.ext_prospectiva.data_commit_pre_divulgacao),
  ordem: L.porModelo(D, embaralhadas).map((p) => p.modelo),
  pro: D.janelas.map((j) => L.prospectivaJanela(D, j).map((p) => [p.modelo, p.ipca_previsto, p.erro])),
  aval: L.avaliacao2026(D, "deslizante96", 12).map((r) => [r.modelo, r.RMSE, r.MAE, r.razao_RMSE_ingenuo]),
  erros,
}));
"""
    caminho = tmp_path / "teste_2026.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "dados.js"), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["ano"] == "2005" and out["data"] == "11/12/2026"
    assert out["dh"] == {"data": "09/12/2026", "hora": "01:19", "fuso": "-03:00"}
    assert out["ordem"] == dados["modelos"]
    t04 = csv["t04"]
    for j, linhas in zip(dados["janelas"], out["pro"]):
        g = t04[t04["janela"] == j]
        assert linhas == [[m, prev, e] for m, prev, e in zip(g["modelo"], g["ipca_previsto"], g["erro"])]
        assert [l[0] for l in linhas] == dados["modelos"]
    t01 = csv["t01"]
    g = t01[(t01["janela"] == "deslizante96") & (t01["h"] == 12)]
    assert out["aval"] == g[["modelo", "RMSE", "MAE", "razao_RMSE_ingenuo"]].values.tolist()
    assert out["erros"][0] and out["erros"][1]
    assert "Linhas com modelo fora" in out["erros"][2] or "repetido" in out["erros"][2]
    assert "ausente ou repetido" in out["erros"][3]


@pytest.fixture(scope="module")
def dom_2026() -> str:
    """DOM do painel aberto em ``#ano-2026`` no Edge sem interface (pula se o Edge não existir)."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    url = (DOCS / "index.html").resolve().as_uri() + "#ano-2026"
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=10000", "--dump-dom", url],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    return r.stdout


def test_ano_2026_renderizado_no_navegador(dom_2026, dados) -> None:
    """No Edge: o texto do registro anterior à divulgação, a nota literal seguida da fonte do IBGE, 14 barras numa
    única cor na ordem fixa, tabelas sem destaque e na ordem fixa, e a avaliação descritiva sem gráfico."""
    dom = dom_2026
    secao = dom.split('id="ano-2026"', 1)[1].split("</section>", 1)[0]
    assert 'class="secao ativa"' in dom.split('id="ano-2026"', 1)[0][-80:] + secao[:80]
    txt = _texto(secao)
    p, a = dados["ext_prospectiva"], dados["ext_ano2026"]
    assert ("A previsão de nov/2026 (origem out/2026, h = 1) dos 7 modelos foi registrada no commit 946c81c em "
            "09/12/2026 às 01:19 (-03:00), antes da divulgação oficial do IBGE em 11/12/2026") in txt
    assert re.search(r"O IPCA observado foi 0,36% ?\.", txt)   # o valor fica em <strong>, daí o espaço opcional
    assert p["sha256_prospectiva"] in txt and p["sha256_extracao_observado"] in txt
    assert txt.index(p["nota"]) < txt.index("Fonte oficial: " + REFERENCIA_IBGE)
    # gráfico: 7 modelos × 2 janelas, todas as barras com a mesma cor (a 2ª janela só hachurada nessa cor)
    svg = secao.split('id="grafico-nov2026"', 1)[1].split("</svg>", 1)[0]
    barras = re.findall(r"<rect [^>]*stroke-width=\"1.2\"[^>]*>", svg)
    assert len(barras) == len(dados["modelos"]) * len(dados["janelas"])
    cor = dados["cor_observado"]
    assert {re.search(r'stroke="([^"]+)"', b).group(1) for b in barras} == {cor}
    assert {re.search(r'fill="([^"]+)"', b).group(1) for b in barras} == {cor, f"url(#hachura-{cor[1:]})"}
    nomes = [dados["nomes_curtos"][m] for m in dados["modelos"]]
    rotulos = [html_unescape(t) for t in re.findall(r"<text[^>]*>([^<]+)</text>", svg)]
    assert [r for r in rotulos if r in nomes] == nomes
    # tabelas: ordem fixa, sem destaque de mínimo
    for tab in ("tabela-nov2026", "tabela-aval2026"):
        trecho = secao.split(f'id="{tab}"', 1)[1].split("</table>", 1)[0]
        assert trecho.count("<tr") == 1 + len(nomes) and "destaque" not in trecho
        primeiras = [html_unescape(c) for c in re.findall(r"<tr><td[^>]*>([^<]+)</td>", trecho)]
        assert primeiras == nomes, primeiras
    nov = secao.split('id="tabela-nov2026"', 1)[1].split("</table>", 1)[0]
    for linha in p["previsoes"]:
        assert f"<td>{_f(linha['ipca_previsto'], 3)}</td>" in nov
        assert f"<td>{_f(linha['erro'], 3).replace('-', '−')}</td>" in nov
    aval = secao.split('id="tabela-aval2026"', 1)[1].split("</table>", 1)[0]
    j, h = dados["janelas"][0], dados["horizontes"][0]
    for r in [r for r in dados["ext_avaliacao_2026"] if r["janela"] == j and r["h"] == h]:
        assert f"<td>{_f(r['RMSE'], 3)}</td><td>{_f(r['MAE'], 3)}</td><td>{_f(r['razao_RMSE_ingenuo'], 3)}</td>" in aval
    assert ("Avaliação descritiva de 10 alvos fora do recorte 2005–2025" in txt
            and "sem teste de Diebold-Mariano, sem correção de Holm e sem veredito" in txt
            and "não mede o viés da avaliação pseudo-fora-da-amostra" in txt and "desenho de 25/11/2026" in txt)
    assert "<svg" not in secao.split('id="frase-aval2026"', 1)[1]
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in txt.lower(), termo
    assert not re.search(r"\bven(ce|ceu|cem|cedor)\b|\bcausa|supera|melhor", txt, re.IGNORECASE)
    repro = dom.split('id="referencia-ibge"', 1)[1].split("</p>", 1)[0]
    assert html_unescape(repro.split(">", 1)[1].replace("<wbr>", "")) == a["referencia_ibge"] == REFERENCIA_IBGE
    assert "<wbr>" in repro   # a URL longa pode quebrar a linha (sem isso a página alargava e cortava o rodapé)


def html_unescape(s: str) -> str:
    """Desfaz as entidades HTML de um trecho do DOM."""
    import html as html_mod

    return html_mod.unescape(s)


# ====================================================== Passo 6: #conclusoes, #resposta e figuras com fonte
URL_REPOSITORIO = "https://github.com/LucasMazzetti/imecd"
TITULOS_CONCLUSOES = ["Disputa justa, sem vazamento", "Machine learning × séries temporais",
                      "Informação econômica no curto prazo", "Focus em h = 12", "nov/2026 registrado antes do dado",
                      "Limitações e trabalho futuro"]


def _funcao_conclusoes() -> str:
    """Trecho de ``caderno.js`` com ``fraseExtensao`` e ``conclusoes`` (do ``const hsLista`` até ``extensao``), sem comentários."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    corpo = js.split("const hsLista", 1)[1].split("function extensao()", 1)[0]
    return re.sub(r"^\s*//.*$", "", corpo, flags=re.MULTILINE)


def test_conclusoes_exportadas_conferem_com_contagem_independente(dados, csv, exp) -> None:
    """``conclusoes`` em ``dados.js`` = ``sintese_conclusoes`` e bate com contagens feitas aqui sobre os CSVs, o
    diário (DEC-027) e o README."""
    c = dados["conclusoes"]
    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    assert c == exp.sintese_conclusoes(dados, diario, readme)
    # (2) família primária: e3_t02 + e3_t01 pela DEC-016, já reexibidos em veredito_dec016
    v = pd.DataFrame(dados["veredito_dec016"])
    assert c["primaria"] == {"modelos": ["ridge", "rf"], "n_pares": 20, "n_sem_evidencia": 20,
                             "razao_rmse_min": v["RMSE_rel_ar"].min(), "razao_rmse_max": v["RMSE_rel_ar"].max()}
    # (3) ARX × AR-sazonal (G0) com veredito só em h = 1 e 2, todos com razão < 1; ML × ARX sem veredito pró-ML
    t03 = csv["t03"]
    arx = t03[(t03["modelo_A"] == "arx") & (t03["modelo_B"] == "ar_sazonal") & (t03["veredito"] != SEM)]
    assert sorted(arx["h"].unique()) == c["extensao"]["h_arx_veredito_favoravel"] == [1, 2]
    assert (arx["razao_rmse"] < 1).all()
    assert c["extensao"]["h_arx_sem_veredito"] == [3, 6, 12]
    todos_arx = t03[(t03["modelo_A"] == "arx") & (t03["modelo_B"] == "ar_sazonal")]
    assert c["extensao"]["n_pares_arx_favoraveis"] == len(arx) == 7
    assert c["extensao"]["n_pares_arx_nesses_h"] == int(todos_arx["h"].isin([1, 2]).sum()) == 8
    # razão < 1 sem veredito (Codex: h = 3 com 0,983003, 0,987334 e 0,983080; h = 2 deslizante G2 com 0,912364)
    abaixo = todos_arx[(todos_arx["veredito"] == SEM) & (todos_arx["razao_rmse"] < 1)]
    assert sorted(abaixo["h"].unique()) == c["extensao"]["h_arx_razao_abaixo_de_1_sem_veredito"] == [2, 3]
    assert sorted(round(x, 6) for x in abaixo[abaixo["h"] == 3]["razao_rmse"]) == [0.983003, 0.98308, 0.987334]
    assert "h_arx_rmse_menor" not in c["extensao"]
    mlx = t03[t03["modelo_A"].isin(["ridge", "lasso", "rf"]) & (t03["modelo_B"] == "arx")
              & (t03["conjunto_A"] == t03["conjunto_B"])]
    com = mlx[mlx["veredito"] != SEM]
    assert c["extensao"]["ml_x_arx"] == {"n_pares": len(mlx), "n_vereditos": len(com), "n_favoraveis_ml": 0}
    assert (com["razao_rmse"] > 1).all()
    # (4) Focus em h = 12: 16 pares, 3 com veredito, todos com RMSE menor do Focus
    f12 = t03[(t03["h"] == 12) & (t03["modelo_B"] == "focus")]
    f12v = f12[f12["veredito"] != SEM]
    assert (c["focus_hmax"]["h"], c["focus_hmax"]["n_pares"], c["focus_hmax"]["n_vereditos"]) == (12, len(f12), len(f12v))
    assert (len(f12), len(f12v)) == (16, 3) and (f12v["razao_rmse"] > 1).all()
    assert [(p["janela"], p["modelo"], p["conjunto"]) for p in c["focus_hmax"]["pares"]] == list(
        zip(f12v["janela"], f12v["modelo_A"], f12v["conjunto_A"]))
    # (5) nov/2026 e (6) período descritivo e links
    assert c["nov2026"] == {"mes_alvo": "2026-11", "commit_curto": "946c81c", "data_divulgacao": "2026-12-11",
                            "ipca_observado": 0.36}
    assert c["periodo_2026"] == {"inicio": "2026-01", "fim": "2026-10", "n_alvos": 10}
    assert "(jan–out/2026)" in next(l for l in diario.splitlines() if l.startswith("| DEC-027 |"))
    assert c["repositorio"] == URL_REPOSITORIO and f"**Repositório público:** {URL_REPOSITORIO}." in readme
    assert c["artigo"] == "article/artigo_final.pdf"
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in json.dumps(c, ensure_ascii=False).lower(), termo


def test_sintese_conclusoes_recusa_frase_que_deixaria_de_valer(dados, exp) -> None:
    """``sintese_conclusoes`` para a exportação se um veredito pró-ML aparecesse, se a família primária ganhasse
    veredito ou se o Focus perdesse em h = 12; ``repositorio_readme`` e ``periodo_dec027`` exigem as linhas."""
    import copy

    diario = (DOCS / "diario_decisoes.md").read_text(encoding="utf-8")
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    d = copy.deepcopy(dados)
    d["ext_resumo"]["ml_x_arx_mesmo_conjunto"]["n_vereditos_razao_abaixo_de_1"] = 1
    with pytest.raises(AssertionError):
        exp.sintese_conclusoes(d, diario, readme)
    d = copy.deepcopy(dados)
    d["veredito_dec016"][0]["veredito"] = "rf supera ar_sazonal"
    with pytest.raises(AssertionError):
        exp.sintese_conclusoes(d, diario, readme)
    d = copy.deepcopy(dados)
    for p in d["ext_pares"]:
        if p["h"] == 12 and p["modelo_B"] == "focus" and p["veredito"] != SEM:
            p["razao_rmse"] = 0.9
    with pytest.raises(AssertionError):
        exp.sintese_conclusoes(d, diario, readme)
    assert exp.repositorio_readme("- **Repositório público:** https://github.com/a/b.\n") == "https://github.com/a/b"
    with pytest.raises(AssertionError):
        exp.repositorio_readme("sem a linha")
    assert exp.periodo_dec027("| DEC-027 | x | já publicados (fev–mai/2027): |") == {"inicio": "2027-02", "fim": "2027-05"}
    with pytest.raises(AssertionError):
        exp.periodo_dec027("| DEC-027 | x | sem período |")


def test_js_conclusoes_e_resposta_sem_numeros_digitados() -> None:
    """``fraseExtensao`` e ``conclusoes`` leem tudo de ``D.conclusoes`` (a mesma fonte), reaproveitam os cartões
    ``c6 cartao leitura`` e não têm número, data, endereço nem termo vedado escritos no código."""
    corpo = _funcao_conclusoes()
    assert not re.search(r"\d+[.,]\d+", corpo), re.findall(r".{20}\d+[.,]\d+.{10}", corpo)
    soltos = re.findall(r"(?<![\w#.-])\d{2,}(?!\w)", corpo)
    assert soltos == [], soltos
    for literal in ("20 pares", "0,36", "946c81c", "11/12", "jan–out", "h = 1 e", "h = 12",
                    "github", "artigo_final", "1,009", "1,087"):
        assert literal not in corpo, literal
    assert not re.search(r"(?<![\w-])20\d\d", corpo), "ano escrito no código (fora de ids como ano-2026)"
    for chave in ("D.conclusoes", "C.primaria", "C.extensao", "C.focus_hmax", "C.nov2026", "C.periodo_2026",
                  "C.repositorio", "C.artigo", "L.fmtPeriodo", 'class: "c6 cartao leitura"', "leitura(id, titulo, itens)",
                  'href="#conclusoes"', 'href="#extensao"', "D.ext_textos.alertas"):
        assert chave in corpo, chave
    assert corpo.index("function fraseExtensao()") < corpo.index("function conclusoes()")
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    resposta = js.split("function resposta() {", 1)[1].split("\n  }\n", 1)[0]
    assert '$("frase-resposta-extensao").innerHTML = fraseExtensao();' in resposta
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in corpo.lower(), termo
    assert not RE_VEDADOS.search(corpo) and "supera" not in corpo and "melhor" not in corpo.lower()


def test_figuras_com_fonte_individual_e_as_tres_da_extensao_no_download() -> None:
    """``figuras()`` usa o campo ``fonte`` de cada figura e junta ``D.figuras_ext``: a fonte fixa do IBGE/SIDRA saiu
    do código, e o subtítulo da lista não diz mais "do artigo" (a ``ext_f02`` saiu do PDF)."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    corpo = js.split("function figuras(id, chaves, comDownload) {", 1)[1].split("\n  }\n", 1)[0]
    assert "D.figuras.concat(D.figuras_ext)" in corpo and 'f.legenda + ". " + f.fonte + " "' in corpo
    assert "IBGE/SIDRA" not in corpo
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert "<h3>Figuras do estudo (download)</h3>" in html and "Figuras do artigo (download)" not in html


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_fmt_periodo_via_node(tmp_path: Path) -> None:
    """``fmtPeriodo``: mesmo ano → "jan–out/2026"; anos diferentes → "nov/2025–fev/2026"."""
    script = """
const L = require(process.argv[2]);
console.log(JSON.stringify([L.fmtPeriodo("2026-01", "2026-10"), L.fmtPeriodo("2025-11", "2026-02")]));
"""
    caminho = tmp_path / "periodo.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "caderno_logica.js")], capture_output=True, text=True,
                       encoding="utf-8", check=True)
    assert json.loads(r.stdout) == ["jan–out/2026", "nov/2025–fev/2026"]


@pytest.fixture(scope="module")
def dom_conclusoes() -> str:
    """DOM do painel aberto em ``#conclusoes`` no Edge sem interface (pula se o Edge não existir)."""
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    url = (DOCS / "index.html").resolve().as_uri() + "#conclusoes"
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=10000", "--dump-dom", url],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    return r.stdout


def test_conclusoes_renderizadas_no_navegador(dom_conclusoes, dados) -> None:
    """No Edge: os 6 cartões ``c6 cartao leitura`` na ordem aprovada, com os números de ``dados.js``, as remissões
    internas e o fechamento com o repositório (link) e o caminho do artigo (texto)."""
    dom = dom_conclusoes
    secao = dom.split('<section id="conclusoes"', 1)[1].split("</section>", 1)[0]
    assert 'class="secao ativa"' in secao[:120]
    cartoes = re.findall(r'<div class="c6 cartao leitura" id="conclusao-\d"><h4>([^<]+)</h4>', secao)
    assert [html_unescape(c) for c in cartoes] == TITULOS_CONCLUSOES
    txt = _texto(secao)
    for trecho in (
        "7 modelos, 5 horizontes (h = 1 a 12 meses) e 2 janelas (expansiva e deslizante (96 meses))",
        "só a informação disponível na origem m(t)",
        f"Ridge e Random Forest ficaram {SEM} em relação ao AR-sazonal nos 20 pares da família primária (DEC-016)",
        "Razão RMSE / AR-sazonal entre 1,009 e 1,087 no recorte completo",
        "os vereditos favoráveis ao ARX contra o AR-sazonal (G0) pela DEC-016 ficaram só em h = 1 e 2 (7 dos 8 pares "
        "desses horizontes)",
        f"Nos demais pares, inclusive os com razão RMSE abaixo de 1 em h = 2 e 3: {SEM}; em h = 3, 6 e 12, nenhum par "
        "teve veredito",
        "Ridge, LASSO e Random Forest não tiveram veredito favorável contra o ARX: 5 dos 60 pares tiveram veredito, "
        "todos com RMSE menor do ARX",
        "As expectativas do Focus tiveram RMSE menor que ARX (G2) e Ridge (G2) nos 3 pares com veredito pela DEC-016 em "
        "h = 12",
        f"Nos outros 13 pares com o Focus em h = 12: {SEM}",
        "foi gravada no commit 946c81c , antes da divulgação do IBGE de 11/12/2026; o IPCA observado foi 0,36%",
        "Confronto descritivo de um único mês",
        "IBC-Br e EPU numa safra única revisada, sem vintages (alerta (ii))",
        "Avaliação de jan–out/2026 curta e descritiva (10 alvos)",
        "Intervalo de confiança de ΔMSE (precisão do resultado nulo): robustez futura",
        "Impacto por faixa de renda e por região: extensão futura",
        "article/artigo_final.pdf",
    ):
        assert trecho in txt, trecho
    for alvo in ("#previsao-feita", "#significancia", "#variaveis-economicas", "#ano-2026", "#extensao"):
        assert f'href="{alvo}"' in secao, alvo
    # cartões com resultados da EXT-3 / G2 (3: informação econômica; 4: Focus em h = 12) citam os dois alertas
    for n in (3, 4):
        cartao = _texto(secao.split(f'id="conclusao-{n}"', 1)[1].split('id="conclusao-', 1)[0])
        assert FRASE_ALERTAS in cartao, n
    assert "RMSE menor que o AR-sazonal só em" not in txt
    assert f'<a href="{URL_REPOSITORIO}" rel="noopener">{URL_REPOSITORIO}</a>' in secao
    for termo in TERMOS_VEDADOS:
        assert termo.lower() not in txt.lower(), termo
    assert not re.search(r"\bven(ce|ceu|cem|cedor)\b|\bcausa|supera|melhor", txt, re.IGNORECASE)


def test_resposta_e_download_renderizados_no_navegador(dom_conclusoes, dados) -> None:
    """No Edge: a frase da extensão em ``#resposta`` (mesma fonte, com link para ``#conclusoes``) e as 9 figuras do
    download, cada uma com a sua fonte; as figuras da seção da série continuam 2."""
    dom = dom_conclusoes
    frase = dom.split('id="frase-resposta-extensao">', 1)[1].split("</p>", 1)[0]
    txt = _texto(frase)
    assert ("os vereditos favoráveis ao ARX contra o AR-sazonal pela DEC-016 (razão RMSE < 1 e p de Holm < 0,05) "
            "ficaram só em h = 1 e 2; nos demais pares, inclusive os com razão RMSE abaixo de 1 em h = 2 e 3, o "
            f"veredito foi “{SEM}”. Em h = 12, o Focus teve RMSE menor que ARX (G2) e Ridge (G2) nos 3 pares com "
            "veredito") in txt
    assert FRASE_ALERTAS in txt
    assert "teve RMSE menor que o AR-sazonal só em" not in txt
    assert '<a href="#conclusoes">Principais conclusões</a>' in frase
    download = dom.split('id="figuras-download"', 1)[1].split("</h3>", 1)[0]
    legendas = [html_unescape(c) for c in re.findall(r"<figcaption>([^<]+)<a ", download)]
    todas = dados["figuras"] + dados["figuras_ext"]
    assert len(todas) == 9 and legendas == [f"{f['legenda']}. {f['fonte']} " for f in todas]
    assert [f["chave"] for f in dados["figuras_ext"]] == ["ext_f01", "ext_f02", "ext_f03"]
    for f in dados["figuras_ext"]:
        assert f'src="{f["arquivo"]}"' in download and f['fonte'] != dados["figuras"][0]["fonte"]
    assert download.count("Baixar PNG") == 9
    serie = dom.split('id="figuras-serie"', 1)[1].split("</div>", 1)[0]
    assert serie.count("<figure") == 2


# ============================ Correção pós-Passo 6: URL longa alargava a página e cortava o rodapé à esquerda
@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_partes_quebraveis_via_node(tmp_path: Path, dados) -> None:
    """``partesQuebraveis`` só divide palavras longas, depois de "/", "_", "." ou "-", e juntar as partes devolve o
    texto original; a referência do IBGE ganha pontos de quebra dentro da URL."""
    script = """
globalThis.window = globalThis;
require(process.argv[2]);
const L = require(process.argv[3]);
const D = window.DADOS_CADERNO;
const ref = D.ext_ano2026.referencia_ibge;
console.log(JSON.stringify({ curto: L.partesQuebraveis("texto curto, sem quebra"), ref: L.partesQuebraveis(ref),
  caminho: L.partesQuebraveis("Fonte: results/tables/ext_t01_avaliacao_2026_jan_out.csv") }));
"""
    caminho = tmp_path / "quebra.js"
    caminho.write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, str(caminho), str(DOCS / "dados.js"), str(DOCS / "caderno_logica.js")],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(r.stdout)
    assert out["curto"] == ["texto curto, sem quebra"]
    assert "".join(out["ref"]) == dados["ext_ano2026"]["referencia_ibge"] and len(out["ref"]) > 5
    assert all(p[-1] in "/_.-" for p in out["ref"][:-1])
    assert "".join(out["caminho"]) == "Fonte: results/tables/ext_t01_avaliacao_2026_jan_out.csv"
    assert out["caminho"][0] == "Fonte: results/"


def test_referencia_do_ibge_escrita_com_pontos_de_quebra() -> None:
    """As duas referências do IBGE (nota de ``#ano-2026`` e ``#reprodutibilidade``) usam ``textoQuebravel``; o CSS
    congelado não mudou."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert 'nota.appendChild(textoQuebravel(el("p"), "Fonte oficial: " + A.referencia_ibge));' in js
    assert 'textoQuebravel($("referencia-ibge"), D.ext_ano2026.referencia_ibge);' in js
    assert 'if (i) no.appendChild(el("wbr"));' in js and "L.partesQuebraveis(texto)" in js
    assert _git("diff", "--name-only", COMMIT_BASE, "--", "docs/caderno.css").strip() == ""


def test_nota_de_nov2026_com_quebras_no_navegador(dom_2026) -> None:
    """No Edge, o parágrafo da fonte oficial em ``#ano-2026`` tem ``<wbr>`` dentro da URL e o mesmo texto literal."""
    secao = dom_2026.split('id="nota-nov2026"', 1)[1].split("</div>", 1)[0]
    fonte = [p for p in re.findall(r"<p>(.*?)</p>", secao, re.DOTALL) if p.startswith("Fonte oficial: ")]
    assert len(fonte) == 1 and "<wbr>" in fonte[0]
    assert html_unescape(fonte[0].replace("<wbr>", "")) == "Fonte oficial: " + REFERENCIA_IBGE


def test_ressalvas_do_codex_sobre_e_dica_de_nov2026() -> None:
    """"Sobre o estudo" delimita "só a história do IPCA" ao protocolo principal P3 (há também G1/G2), e a dica do
    gráfico de nov/2026 tem espaço entre o nome do modelo e "janela"."""
    js = (DOCS / "caderno.js").read_text(encoding="utf-8")
    assert "No protocolo principal (${esc(D.protocolo.rotulo_principal)}), todos os modelos recebem só a história do IPCA" in js
    assert '"Todos os modelos recebem só a história do IPCA' not in js
    assert 'D.ext_metricas.filter((r) => r.modelo === "arx")' in js and "é apresentada à parte" in js
    assert "</b> janela ${esc(nomeJ(p.janela))} · previsto" in js and "</b>janela" not in js


def test_sobre_renderizado_delimita_ao_p3(dados) -> None:
    """No Edge: "Sobre o estudo" diz que a restrição à história do IPCA vale para o protocolo principal (P3, Etapa 3)
    e que a extensão G1/G2 é apresentada à parte; o rótulo vem de ``regras_protocolo`` (constante do exportador)."""
    assert dados["protocolo"]["rotulo_principal"] == "P3, Etapa 3"
    edge = _edge()
    if edge is None:
        pytest.skip("Microsoft Edge não instalado")
    url = (DOCS / "index.html").resolve().as_uri() + "#sobre"
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--virtual-time-budget=10000", "--dump-dom", url],
                       capture_output=True, timeout=180, encoding="utf-8", errors="replace")
    secao = r.stdout.split('<section id="sobre"', 1)[1].split("</section>", 1)[0]
    txt = _texto(secao)
    assert ("No protocolo principal (P3, Etapa 3), todos os modelos recebem só a história do IPCA; esse protocolo não "
            "testa ambientes ricos em dados. A extensão com o Focus e variáveis exógenas (G1 e G2) é apresentada à "
            "parte, com os seus alertas.") in txt
