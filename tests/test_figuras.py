"""Testes das figuras do artigo (WP-10, ``imecd.figuras``).

Conferem a paleta fixa por modelo, a regra da DEC-016 para o ML da Figura 4, a ausência
de eixo duplo, a presença de legenda e de nota de fonte, e os PNG gravados (6 arquivos,
200 dpi, largura ≥ 905 px, isto é, ≥ 11,5 cm a 200 dpi), numa raiz temporária e em
``results/figures/``.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image

from imecd.avaliacao import MODELOS_P3
from imecd.dados import carregar_ipca
from imecd.figuras import (
    ARQUIVOS_FIGURAS,
    COR_OBSERVADO,
    CORES_MODELOS,
    DPI,
    LARGURA_MIN_PX,
    NOMES_ARTIGO,
    NOTA_FONTE,
    _decimal,
    construir_figuras,
    escolher_ml_figura4,
    figura_heatmap_rmse,
    figura_observado_previsto,
    gerar_figuras,
    possui_eixo_duplo,
    salvar_figura,
)

RAIZ = Path(__file__).resolve().parents[1]
FIGS = RAIZ / "results" / "figures"
TAB = RAIZ / "results" / "tables"
ENTRADAS = [
    "data/raw/ipca_sidra_t1737_raw_20261017.json",
    "data/raw/ipca_sidra_t1737_metadata_20261017.json",
    "results/predictions/e3_previsoes.csv",
    "results/tables/e3_t01_metricas.csv",
    "results/tables/e3_t02_dm.csv",
    "results/tables/e3_t06_extrapolacao_rf.csv",
]


@pytest.fixture(scope="module")
def dados() -> dict:
    """Série, previsões e tabelas usadas pelas figuras."""
    return {
        "serie": carregar_ipca(),
        "previsoes": pd.read_csv(RAIZ / ENTRADAS[2], dtype={"origem_m_t": str, "alvo": str, "parametros": str}),
        "metricas": pd.read_csv(TAB / "e3_t01_metricas.csv"),
        "dm": pd.read_csv(TAB / "e3_t02_dm.csv"),
        "t06": pd.read_csv(TAB / "e3_t06_extrapolacao_rf.csv"),
    }


@pytest.fixture(scope="module")
def figuras(dados):
    """As 6 figuras construídas em memória (fechadas ao fim do módulo)."""
    figs = construir_figuras(dados["serie"], dados["previsoes"], dados["metricas"], dados["dm"], dados["t06"])
    yield figs
    for f in figs.values():
        plt.close(f)


def _copiar_entradas(destino: Path) -> None:
    """Copia para ``destino`` os dados brutos, as previsões e as tabelas lidas pelas figuras."""
    for rel in ENTRADAS:
        (destino / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAIZ / rel, destino / rel)


def _conferir_png(caminho: Path) -> None:
    """Confere arquivo não vazio, 200 dpi gravados no PNG e largura ≥ 905 px (≥ 11,5 cm a 200 dpi)."""
    assert caminho.stat().st_size > 10_000, caminho.name
    with Image.open(caminho) as img:
        assert img.format == "PNG"
        largura, _ = img.size
        dpi = img.info.get("dpi")
    assert dpi is not None and round(dpi[0]) >= DPI and round(dpi[1]) >= DPI, (caminho.name, dpi)
    assert largura >= LARGURA_MIN_PX, (caminho.name, largura)
    assert largura / DPI * 2.54 <= 13.0, "figura larga demais: letras encolheriam a 11,5 cm"


# ================================================================================ paleta
def test_paleta_cobre_os_7_modelos_com_cores_distintas() -> None:
    """``CORES_MODELOS`` tem exatamente os 7 modelos da Seção 6.4, com cores distintas entre si e do observado."""
    assert set(CORES_MODELOS) == set(MODELOS_P3) == set(NOMES_ARTIGO)
    rgb = [mcolors.to_rgb(c) for c in [*CORES_MODELOS.values(), COR_OBSERVADO]]
    assert len(set(rgb)) == 8
    for i in range(len(rgb)):
        for j in range(i + 1, len(rgb)):
            assert sum(abs(a - b) for a, b in zip(rgb[i], rgb[j])) > 0.25, "cores próximas demais"


def test_paleta_preserva_cores_da_semana10() -> None:
    """Ingênuo, AR-sazonal (ARIMA), Ridge e Random Forest mantêm as cores do notebook da Semana 10."""
    assert CORES_MODELOS["ingenuo"] == "#8a8a85"
    assert CORES_MODELOS["ar_sazonal"] == "#2a78d6"
    assert CORES_MODELOS["ridge"] == "#eb6834"
    assert CORES_MODELOS["rf"] == "#1baf7a"
    assert COR_OBSERVADO == "#2b2b2b"


def test_decimal_com_virgula_e_menos() -> None:
    """``_decimal`` usa vírgula decimal e o sinal de menos tipográfico."""
    assert _decimal(1.6234) == "1,62" and _decimal(-0.68) == "−0,68" and _decimal(0.3361, 3) == "0,336"


# ============================================================================== DEC-016
def test_ml_da_figura4_sem_vencedor_e_ridge(dados) -> None:
    """Com o resultado atual da DEC-016 (sem evidência de diferença), a Figura 4 usa a Ridge."""
    assert escolher_ml_figura4(dados["metricas"], dados["dm"]) == "ridge"


def test_ml_da_figura4_segue_vencedor_unico(dados) -> None:
    """Se só o rf cumprir a DEC-016 (RMSE_rel < 1 e p de Holm < 0,05) em h = 1, ele é escolhido; com dois vencedores, Ridge."""
    m, d = dados["metricas"].copy(), dados["dm"].copy()
    sel_m = (m["janela"] == "expansiva") & (m["h"] == 1) & (m["recorte"] == "completo") & (m["modelo"] == "rf")
    m.loc[sel_m, ["RMSE_rel_ar", "MAE_rel_ar"]] = 0.9
    sel_d = (d["janela"] == "expansiva") & (d["h"] == 1) & (d["familia"] == "primaria") & (d["modelo_A"] == "rf")
    d.loc[sel_d, "p_holm"] = 0.01
    assert escolher_ml_figura4(m, d) == "rf"
    sel_m2 = (m["janela"] == "expansiva") & (m["h"] == 6) & (m["recorte"] == "completo") & (m["modelo"] == "ridge")
    m.loc[sel_m2, ["RMSE_rel_ar", "MAE_rel_ar"]] = 0.9
    d.loc[(d["janela"] == "expansiva") & (d["h"] == 6) & (d["familia"] == "primaria") & (d["modelo_A"] == "ridge"), "p_holm"] = 0.01
    assert escolher_ml_figura4(m, d) == "ridge"


def test_figura4_exibe_observado_ar_sazonal_e_ridge(figuras) -> None:
    """Os dois painéis da Figura 4 (h = 1 e h = 6) têm só Observado, AR-sazonal e Ridge."""
    fig = figuras["fig4"]
    assert len(fig.axes) == 2
    for ax in fig.axes:
        rotulos = [ln.get_label() for ln in ax.get_lines() if not ln.get_label().startswith("_")]
        assert rotulos == ["Observado", "AR-sazonal", "Ridge"]
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a) h = 1", "(b) h = 6"]


def test_figura4_rejeita_alvos_desalinhados(dados) -> None:
    """A Figura 4 exige os mesmos alvos para observado e modelos (assert de pareamento)."""
    prev = dados["previsoes"].copy()
    idx = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "ridge")].index[:2]
    prev.loc[idx, "alvo"] = prev.loc[idx[::-1], "alvo"].to_numpy()
    with pytest.raises(AssertionError):
        figura_observado_previsto(prev, dados["metricas"])
    plt.close("all")


# ========================================================================= regras visuais
@pytest.mark.parametrize("nome", list(ARQUIVOS_FIGURAS))
def test_figura_sem_eixo_duplo_com_legenda_e_fonte(figuras, nome: str) -> None:
    """Cada figura: sem eixo duplo, com legenda (na figura ou num eixo) e com a nota de fonte oficial."""
    fig = figuras[nome]
    assert not possui_eixo_duplo(fig)
    assert fig.legends or any(ax.get_legend() is not None for ax in fig.axes) or nome == "fig5"
    assert any(t.get_text().startswith(NOTA_FONTE) for t in fig.texts)


def test_figura5_escala_sequencial_e_valores_anotados(figuras, dados) -> None:
    """A Figura 5 usa ``YlOrRd`` (sequencial), uma barra de cor e 4 painéis com 20 valores anotados cada."""
    fig = figuras["fig5"]
    imagens = [im for ax in fig.axes for im in ax.get_images()]
    assert len(imagens) == 4 and all(im.get_cmap().name == "YlOrRd" for im in imagens)
    assert len({im.get_clim() for im in imagens}) == 1, "escala de cor deve ser comum"
    paineis = [ax for ax in fig.axes if ax.get_images()]
    assert [ax.get_title(loc="left") for ax in paineis] == ["AR-sazonal", "SARIMA (MV exata)", "Ridge", "Random Forest"]
    assert all(len(ax.texts) == 20 for ax in paineis)
    with pytest.raises(AssertionError):
        figura_heatmap_rmse(dados["metricas"][dados["metricas"]["recorte"] != "2020-2022"])
    plt.close("all")


def test_eixo_duplo_detectado_e_recusado(tmp_path: Path) -> None:
    """``possui_eixo_duplo`` detecta um ``twinx`` e ``salvar_figura`` recusa gravá-lo."""
    fig, ax = plt.subplots()
    assert not possui_eixo_duplo(fig)
    ax.twinx()
    assert possui_eixo_duplo(fig)
    with pytest.raises(ValueError):
        salvar_figura(fig, tmp_path / "duplo.png")
    plt.close(fig)


# =========================================================================== PNG gravados
def test_gerar_figuras_em_raiz_temporaria(tmp_path: Path) -> None:
    """``gerar_figuras`` grava as 6 figuras oficiais em ``results/figures`` da raiz, em PNG de 200 dpi e ≥ 905 px."""
    _copiar_entradas(tmp_path)
    caminhos = gerar_figuras(tmp_path)
    assert list(caminhos) == list(ARQUIVOS_FIGURAS)
    for chave, caminho in caminhos.items():
        assert caminho == tmp_path / "results" / "figures" / ARQUIVOS_FIGURAS[chave]
        _conferir_png(caminho)


def test_gerar_figuras_exige_entradas(tmp_path: Path) -> None:
    """Sem ``e3_t06_extrapolacao_rf.csv`` a geração para com ``FileNotFoundError`` (não recalcula tabelas)."""
    _copiar_entradas(tmp_path)
    (tmp_path / "results" / "tables" / "e3_t06_extrapolacao_rf.csv").unlink()
    with pytest.raises(FileNotFoundError):
        gerar_figuras(tmp_path)


def test_script_gera_figuras_e_opcoes_exclusivas(tmp_path: Path) -> None:
    """O script expõe ``gerar_figuras`` para uma raiz qualquer e recusa ``--apenas-tabelas`` com ``--apenas-figuras``."""
    spec = importlib.util.spec_from_file_location("gerar_tabelas_figuras", RAIZ / "scripts" / "gerar_tabelas_figuras.py")
    gerar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gerar)
    _copiar_entradas(tmp_path)
    mensagens: list[str] = []
    caminhos = gerar.gerar_figuras(tmp_path, informar=mensagens.append)
    assert len(caminhos) == 6 and len(mensagens) == 6
    assert all(m.startswith("[gravado] results/figures/fig") for m in mensagens)
    with pytest.raises(SystemExit):
        gerar.main(["--apenas-tabelas", "--apenas-figuras"])


@pytest.mark.parametrize("nome", list(ARQUIVOS_FIGURAS.values()))
def test_figuras_oficiais_em_results(nome: str) -> None:
    """As 6 figuras oficiais existem em ``results/figures/`` com 200 dpi e largura ≥ 905 px."""
    _conferir_png(FIGS / nome)


def test_nomes_das_figuras_seguem_a_rastreabilidade() -> None:
    """Os arquivos são ``fig1``…``fig6`` na ordem da Seção 9.3; em ``results/figures/`` só há essas 6 figuras e
    as 3 figuras estáticas da Fase EXT (``ext_f01``…``ext_f03``, Pedido FINAL-2, ``scripts/ext_gerar_figuras.py``)."""
    figuras_ext = [
        "ext_f01_razao_rmse_arx_ar_sazonal.png",
        "ext_f02_focus_arx_ridge_g2.png",
        "ext_f03_erros_prospectiva_nov2026.png",
    ]
    assert [v.split("_")[0] for v in ARQUIVOS_FIGURAS.values()] == [f"fig{i}" for i in range(1, 7)]
    assert sorted(p.name for p in FIGS.glob("*.png")) == sorted([*ARQUIVOS_FIGURAS.values(), *figuras_ext])


def test_sem_caminhos_pessoais_no_modulo() -> None:
    """``figuras.py`` e o script não contêm caminhos absolutos pessoais."""
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "/" + "Users/", "PIC" + "HAU", "entrega_" + "semana10/"]
    padrao = re.compile("|".join(trechos), re.IGNORECASE)
    for arq in (RAIZ / "src" / "imecd" / "figuras.py", RAIZ / "scripts" / "gerar_tabelas_figuras.py"):
        assert not padrao.search(arq.read_text(encoding="utf-8")), arq.name
