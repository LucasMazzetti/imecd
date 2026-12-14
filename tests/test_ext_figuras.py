"""Testes das figuras estáticas da Fase EXT (Pedido FINAL-2, ``scripts/ext_gerar_figuras.py``).

Conferem: os 3 PNG em ``results/figures/`` (não vazios, 200 dpi, largura ≥ 905 px); os valores
plotados contra ``ext_t02``, ``ext_t03`` e ``ext_t04`` (lidos de novo aqui, sem passar pelo script);
o numerador explícito no título da ``ext_f01``; os dois alertas da EXT-3; a ordem fixa do P3 na
``ext_f03``; a ausência de termos vedados no script, nos textos das figuras e neste arquivo; e que a
geração numa raiz temporária não reestima nada (só lê os CSVs).
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from imecd.avaliacao import MODELOS_P3
from imecd.figuras import DPI, LARGURA_MIN_PX, NOMES_ARTIGO

RAIZ = Path(__file__).resolve().parents[1]
SCRIPT = RAIZ / "scripts" / "ext_gerar_figuras.py"
TAB = RAIZ / "results" / "tables"
FIGS = RAIZ / "results" / "figures"
NOMES_PNG = {
    "ext_f01": "ext_f01_razao_rmse_arx_ar_sazonal.png",
    "ext_f02": "ext_f02_focus_arx_ridge_g2.png",
    "ext_f03": "ext_f03_erros_prospectiva_nov2026.png",
}
ORDEM_P3 = ["ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"]
HS = [1, 2, 3, 6, 12]
JANELAS = ["expansiva", "deslizante96"]
SEM = "sem evidência de diferença"
# Montados por concatenação para que os próprios termos não apareçam literalmente neste arquivo.
TERMOS_VEDADOS = ["ven" + "ce", "melhor " + "modelo", "cau" + "sa", "cau" + "sal", "2026 mede o " + "viés"]
TERMOS_VEDADOS_F03 = TERMOS_VEDADOS + ["su" + "pera", "melhor", "pior"]


def _carregar_script():
    """Importa ``scripts/ext_gerar_figuras.py`` como módulo."""
    spec = importlib.util.spec_from_file_location("ext_gerar_figuras", SCRIPT)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def ext():
    """Módulo do script."""
    return _carregar_script()


@pytest.fixture(scope="module")
def tabelas() -> dict[str, pd.DataFrame]:
    """As três tabelas lidas diretamente de ``results/tables/`` (sem passar pelo script)."""
    return {
        "t02": pd.read_csv(TAB / "ext_t02_metricas_dec026.csv"),
        "t03": pd.read_csv(TAB / "ext_t03_dm_holm_dec026.csv"),
        "t04": pd.read_csv(TAB / "ext_t04_prospectiva_nov2026.csv", dtype={"origem": str, "mes_alvo": str}),
    }


@pytest.fixture(scope="module")
def figuras(ext):
    """As três figuras montadas a partir das tabelas do repositório (fechadas ao fim do módulo)."""
    figs = ext.construir_figuras_ext(ext.carregar_tabelas(RAIZ))
    yield figs
    for fig in figs.values():
        plt.close(fig)


def _linhas_por_gid(fig, prefixo: str) -> dict[str, object]:
    """Linhas (``Line2D``) da figura cujo ``gid`` começa com ``prefixo``, indexadas pelo ``gid``."""
    return {ln.get_gid(): ln for ax in fig.axes for ln in ax.get_lines()
            if ln.get_gid() and ln.get_gid().startswith(prefixo)}


def _painel(fig, janela: str):
    """Eixo da figura cujo título é o nome da janela."""
    titulos = {"expansiva": "Janela expansiva", "deslizante96": "Janela deslizante (96 meses)"}
    (ax,) = [ax for ax in fig.axes if ax.get_title(loc="left") == titulos[janela]]
    return ax


# =========================================================================== PNG gravados
@pytest.mark.parametrize("nome", list(NOMES_PNG.values()))
def test_png_existe_com_200_dpi_e_largura_minima(nome: str) -> None:
    """Cada PNG existe em ``results/figures/``, tem tamanho > 0, 200 dpi e largura entre 905 px e 13 cm."""
    caminho = FIGS / nome
    assert caminho.exists() and caminho.stat().st_size > 10_000, nome
    with Image.open(caminho) as img:
        assert img.format == "PNG"
        largura, altura = img.size
        dpi = img.info.get("dpi")
    assert dpi is not None and round(dpi[0]) == DPI and round(dpi[1]) == DPI, (nome, dpi)
    assert LARGURA_MIN_PX <= largura and largura / DPI * 2.54 <= 13.0, (nome, largura)
    assert altura > 0


def test_nomes_seguem_o_padrao_ext_f0x(ext) -> None:
    """O script grava exatamente ``ext_f01``…``ext_f03`` com os nomes esperados."""
    assert ext.ARQUIVOS_EXT == NOMES_PNG
    assert [v.split("_")[1] for v in NOMES_PNG.values()] == ["f01", "f02", "f03"]


# =========================================================================== ext_f01
def test_f01_valores_batem_com_t02_e_t03(figuras, tabelas) -> None:
    """Valores plotados = ``RMSE_rel_ar`` do ``arx`` em ``ext_t02``; marcadores cheios = pares com veredito em ``ext_t03``."""
    t02, t03 = tabelas["t02"], tabelas["t03"]
    linhas = _linhas_por_gid(figuras["ext_f01"], "razao|")
    assert len(linhas) == 4
    for janela in JANELAS:
        for conjunto in ("G1", "G2"):
            esperado = (t02[(t02["janela"] == janela) & (t02["conjunto"] == conjunto) & (t02["modelo"] == "arx")]
                        .set_index("h").loc[HS, "RMSE_rel_ar"].to_numpy())
            ln = linhas[f"razao|{janela}|{conjunto}"]
            assert list(ln.get_xdata()) == list(range(5))
            np.testing.assert_array_equal(np.asarray(ln.get_ydata(), dtype=float), esperado)
            pares = t03[(t03["familia"] == "extensao") & (t03["janela"] == janela) & (t03["modelo_A"] == "arx")
                        & (t03["conjunto_A"] == conjunto) & (t03["modelo_B"] == "ar_sazonal")].set_index("h").loc[HS]
            np.testing.assert_allclose(pares["razao_rmse"].to_numpy(), esperado, rtol=0, atol=1e-12)
            hs_veredito = [i for i, h in enumerate(HS) if pares.loc[h, "veredito"] != SEM]
            cheio = _linhas_por_gid(figuras["ext_f01"], f"veredito|{janela}|{conjunto}")
            assert list(cheio[f"veredito|{janela}|{conjunto}"].get_xdata()) == hs_veredito


def test_f01_titulo_numerador_e_referencia(figuras, ext) -> None:
    """O título explicita ``ARX / AR-sazonal (G0)`` e o sentido; há linha de referência em 1,0 nos 2 painéis."""
    fig = figuras["ext_f01"]
    titulo = fig._suptitle.get_text()
    assert titulo == "Razão RMSE: ARX / AR-sazonal (G0) — valores < 1 favorecem o ARX"
    assert "ARX / AR-sazonal" in titulo
    for janela in JANELAS:
        refs = [ln for ln in _painel(fig, janela).get_lines() if list(ln.get_ydata()) == [1.0, 1.0]]
        assert len(refs) == 1


@pytest.mark.parametrize("chave", ["ext_f01", "ext_f02"])
def test_alertas_obrigatorios_da_ext3(figuras, ext, chave: str) -> None:
    """As notas de ``ext_f01`` e ``ext_f02`` trazem os dois alertas da EXT-3 (nowcast em h = 1; safra 2026-11-02)."""
    texto = " ".join(ext.textos_da_figura(figuras[chave])).replace("\n", " ")
    assert "quase nowcast" in texto and "dia 14 de m(t)+1" in texto and "h = 1" in texto
    assert "IBC-Br e EPU" in texto and "safra única revisada de 2026-11-02" in texto


# =========================================================================== ext_f02
def test_f02_valores_batem_com_t02_e_t03(figuras, tabelas) -> None:
    """RMSE plotado = ``RMSE`` de ``ext_t02`` (Focus, arx G2, ridge G2); vereditos = pares com o Focus em ``ext_t03``."""
    t02, t03 = tabelas["t02"], tabelas["t03"]
    fig = figuras["ext_f02"]
    linhas = _linhas_por_gid(fig, "rmse|")
    assert len(linhas) == 6
    for janela in JANELAS:
        for modelo, conjunto in (("focus", "Focus"), ("arx", "G2"), ("ridge", "G2")):
            esperado = (t02[(t02["janela"] == janela) & (t02["conjunto"] == conjunto) & (t02["modelo"] == modelo)]
                        .set_index("h").loc[HS, "RMSE"].to_numpy())
            np.testing.assert_array_equal(np.asarray(linhas[f"rmse|{janela}|{modelo}"].get_ydata(), dtype=float),
                                          esperado)
            if modelo == "focus":
                continue
            pares = t03[(t03["familia"] == "extensao_secundaria") & (t03["janela"] == janela)
                        & (t03["modelo_A"] == modelo) & (t03["conjunto_A"] == "G2")
                        & (t03["modelo_B"] == "focus")].set_index("h").loc[HS]
            hs_veredito = [i for i, h in enumerate(HS) if pares.loc[h, "veredito"] != SEM]
            cheio = _linhas_por_gid(fig, f"veredito|{janela}|{modelo}")[f"veredito|{janela}|{modelo}"]
            assert list(cheio.get_xdata()) == hs_veredito
    # vereditos com o Focus no repositório: só em h = 12 (posição 4), nos 3 pares abaixo
    cheios = {g: list(ln.get_xdata()) for g, ln in _linhas_por_gid(fig, "veredito|").items()}
    assert cheios == {"veredito|expansiva|arx": [4], "veredito|expansiva|ridge": [],
                      "veredito|deslizante96|arx": [4], "veredito|deslizante96|ridge": [4]}


def test_f02_unidade_no_titulo_e_eixo(figuras) -> None:
    """A ``ext_f02`` usa RMSE em p.p.: unidade explícita no título e no eixo y; nota de h = 12 presente."""
    fig = figuras["ext_f02"]
    assert "RMSE (p.p.)" in fig._suptitle.get_text()
    assert _painel(fig, "expansiva").get_ylabel() == "RMSE (p.p.)"
    nota = " ".join(t.get_text() for t in fig.texts).replace("\n", " ")
    assert "Em h = 12" in nota and "efeito pequeno" in nota


# =========================================================================== ext_f03
def test_f03_valores_e_ordem_fixa_do_p3(figuras, tabelas) -> None:
    """Barras = ``erro`` de ``ext_t04`` na ordem fixa do P3 (não ordenada pelo erro), nas duas janelas."""
    t04 = tabelas["t04"]
    assert list(MODELOS_P3) == ORDEM_P3
    fig = figuras["ext_f03"]
    for janela in JANELAS:
        ax = _painel(fig, janela)
        esperado = t04[t04["janela"] == janela].set_index("modelo").loc[ORDEM_P3, "erro"].to_numpy()
        alturas = np.array([p.get_height() for p in ax.patches])
        np.testing.assert_array_equal(alturas, esperado)
        assert [p.get_gid() for p in ax.patches] == [f"erro|{janela}|{m}" for m in ORDEM_P3]
        assert [t.get_text() for t in ax.get_xticklabels()] == [NOMES_ARTIGO[m] for m in ORDEM_P3]
        xs = [p.get_x() + p.get_width() / 2 for p in ax.patches]
        assert xs == sorted(xs)
        # a ordem não coincide com nenhuma ordenação pelo erro (crescente ou decrescente)
        assert list(esperado) != sorted(esperado) and list(esperado) != sorted(esperado, reverse=True)
        assert any(list(ln.get_ydata()) == [0.0, 0.0] for ln in ax.get_lines())
    np.testing.assert_allclose(t04["erro"], t04["ipca_observado"] - t04["ipca_previsto"], rtol=0, atol=1e-9)


def test_f03_nota_descritiva(figuras, ext) -> None:
    """Nota da ``ext_f03``: 1 único mês, origem/alvo, sem inferência/DM/ranking, G1/G2 fora, observado 0,36%."""
    texto = " ".join(ext.textos_da_figura(figuras["ext_f03"])).replace("\n", " ")
    for trecho in ("puramente descritivo de 1 único mês", "Origem 2026-10, alvo 2026-11", "sem inferência",
                   "sem DM", "sem ranking", "ordem fixa do P3", "G1 e G2 ficam fora como limitação declarada",
                   "Observado de nov/2026 = 0,36%", "observado − previsto"):
        assert trecho in texto, trecho


# =========================================================================== termos vedados
def test_sem_termos_vedados_no_script_nas_figuras_e_nos_testes(figuras, ext) -> None:
    """Nenhum termo vedado no script, nos textos das 3 figuras ou neste arquivo de teste."""
    fontes = {"script": SCRIPT.read_text(encoding="utf-8"), "teste": Path(__file__).read_text(encoding="utf-8")}
    for chave, fig in figuras.items():
        fontes[chave] = " ".join(ext.textos_da_figura(fig))
    for nome, texto in fontes.items():
        for termo in TERMOS_VEDADOS:
            assert termo not in texto.lower(), (nome, termo)
    texto_f03 = fontes["ext_f03"].lower()
    for termo in TERMOS_VEDADOS_F03:
        assert termo not in texto_f03, termo


# =========================================================================== geração isolada
def test_gera_em_raiz_temporaria_so_com_os_csvs(tmp_path: Path, ext) -> None:
    """Numa raiz que só tem os 3 CSVs, o script grava os 3 PNG e não toca nas tabelas (nada é reestimado)."""
    (tmp_path / "results" / "tables").mkdir(parents=True)
    for nome in ("ext_t02_metricas_dec026.csv", "ext_t03_dm_holm_dec026.csv", "ext_t04_prospectiva_nov2026.csv"):
        shutil.copy(TAB / nome, tmp_path / "results" / "tables" / nome)
    antes = {p.name: p.read_bytes() for p in (tmp_path / "results" / "tables").iterdir()}
    mensagens: list[str] = []
    caminhos = ext.gerar_figuras_ext(tmp_path, informar=mensagens.append)
    assert sorted(p.name for p in (tmp_path / "results" / "figures").iterdir()) == sorted(NOMES_PNG.values())
    assert {k: v.name for k, v in caminhos.items()} == NOMES_PNG
    assert mensagens == [f"[gravado] results/figures/{v}" for v in NOMES_PNG.values()]
    assert {p.name: p.read_bytes() for p in (tmp_path / "results" / "tables").iterdir()} == antes


def test_falta_de_csv_para_a_geracao(tmp_path: Path, ext) -> None:
    """Sem ``ext_t04`` a geração para com ``FileNotFoundError`` (as tabelas nunca são recalculadas)."""
    (tmp_path / "results" / "tables").mkdir(parents=True)
    for nome in ("ext_t02_metricas_dec026.csv", "ext_t03_dm_holm_dec026.csv"):
        shutil.copy(TAB / nome, tmp_path / "results" / "tables" / nome)
    with pytest.raises(FileNotFoundError):
        ext.gerar_figuras_ext(tmp_path, informar=lambda _m: None)
    assert not (tmp_path / "results" / "figures").exists()


def test_dados_param_com_tabela_incompleta(tabelas, ext) -> None:
    """Se faltar um par em ``ext_t03`` ou um modelo em ``ext_t04``, as funções de dados param com ``AssertionError``."""
    t03 = tabelas["t03"]
    sem_par = t03.drop(t03[(t03["familia"] == "extensao") & (t03["modelo_A"] == "arx")
                           & (t03["modelo_B"] == "ar_sazonal")].index[:1])
    with pytest.raises(AssertionError):
        ext.dados_f01(tabelas["t02"], sem_par)
    with pytest.raises(AssertionError):
        ext.dados_f03(tabelas["t04"].iloc[1:])
