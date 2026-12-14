"""Pedido FINAL-2: figuras estáticas da Fase EXT (``ext_f01`` a ``ext_f03``) para o artigo e os slides.

As três figuras só leem CSVs já gravados; nada é reestimado e nenhum número novo é criado:

* ``ext_f01`` — razão RMSE ``ARX / AR-sazonal (G0)`` por horizonte, G1 e G2, nas duas janelas
  (coluna ``RMSE_rel_ar`` de ``ext_t02_metricas_dec026.csv``), com marcador cheio nos pares com
  veredito pela DEC-016 em ``ext_t03_dm_holm_dec026.csv`` (família ``extensao``);
* ``ext_f02`` — RMSE (p.p.) do Focus puro, do ``arx(G2)`` e do ``ridge(G2)`` por horizonte
  (coluna ``RMSE`` de ``ext_t02``), com marcador cheio nos pares com o Focus que têm veredito pela
  DEC-016 em ``ext_t03`` (família ``extensao_secundaria``);
* ``ext_f03`` — erro (observado − previsto, p.p.) do confronto descritivo de nov/2026
  (``ext_t04_prospectiva_nov2026.csv``), na ordem fixa dos 7 modelos do P3.

Os dois alertas obrigatórios da EXT-3 vão nas notas de ``ext_f01`` e ``ext_f02``: (i) em h = 1 o
Focus coletado até o dia 14 de m(t)+1 é quase *nowcast*; (ii) IBC-Br e EPU (só em G2) estão na safra
única revisada de 2026-11-02. A ``ext_f03`` é um confronto de um único mês, sem inferência.

As figuras seguem o estilo do artigo (``imecd.figuras``: 200 dpi, cerca de 11,5 cm de largura,
sem eixo duplo) e são gravadas em ``results/figures/``. As figuras oficiais ``fig1``…``fig6`` e o
painel (``docs/``) não são tocados.

Uso: ``.\\.venv\\Scripts\\python.exe scripts\\ext_gerar_figuras.py``
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from imecd.avaliacao import MODELOS_P3  # noqa: E402
from imecd.figuras import (  # noqa: E402
    COR_REFERENCIA,
    COR_TEXTO_SECUNDARIO,
    CORES_MODELOS,
    ESTILO_RC,
    HORIZONTES,
    LARGURA_POL,
    NOMES_ARTIGO,
    NOMES_JANELAS,
    _decimal,
    salvar_figura,
)

TAB = Path("results") / "tables"
ARQ_T02 = TAB / "ext_t02_metricas_dec026.csv"
ARQ_T03 = TAB / "ext_t03_dm_holm_dec026.csv"
ARQ_T04 = TAB / "ext_t04_prospectiva_nov2026.csv"
PASTA_FIGURAS = Path("results") / "figures"
ARQUIVOS_EXT = {
    "ext_f01": "ext_f01_razao_rmse_arx_ar_sazonal.png",
    "ext_f02": "ext_f02_focus_arx_ridge_g2.png",
    "ext_f03": "ext_f03_erros_prospectiva_nov2026.png",
}

JANELAS = tuple(NOMES_JANELAS)  # ("expansiva", "deslizante96")
CONJUNTOS_F01 = ("G1", "G2")
SERIES_F02 = (("focus", "Focus"), ("arx", "G2"), ("ridge", "G2"))
SEM_DIFERENCA = "sem evidência de diferença"

TITULO_F01 = "Razão RMSE: ARX / AR-sazonal (G0) — valores < 1 favorecem o ARX"
TITULO_F02 = "RMSE (p.p.) do Focus puro, do ARX (G2) e do Ridge (G2) por horizonte"
TITULO_F03 = "Erro de previsão de nov/2026 (p.p.) = observado − previsto, h = 1"
ROTULOS_F01 = {"G1": "ARX (G1) / AR-sazonal (G0)", "G2": "ARX (G2) / AR-sazonal (G0)"}
ROTULOS_F02 = {"focus": "Focus puro", "arx": "ARX (G2)", "ridge": "Ridge (G2)"}
CORES_F01 = {"G1": "#0f766e", "G2": "#b45309"}
ESTILOS_F01 = {"G1": "-", "G2": "--"}
CORES_F02 = {"focus": "#2b2b2b", "arx": "#0f766e", "ridge": CORES_MODELOS["ridge"]}
ESTILOS_F02 = {"focus": ":", "arx": "-", "ridge": "--"}
MARCADORES_F02 = {"focus": "s", "arx": "o", "ridge": "^"}

ALERTA_I = ("Alerta (i): em h = 1, o Focus coletado até o dia 14 de m(t)+1 é quase nowcast do mês-alvo; "
            "a vantagem em h = 1 de modelos com Focus, ou do próprio Focus, não vale como previsão pura.")
ALERTA_II = ("Alerta (ii): em G2, IBC-Br e EPU estão na safra única revisada de 2026-11-02, sem vintages "
             "(limitação declarada, DEC-026 item 7).")
REGRA_DEC016 = ("Marcador cheio: par com veredito pela DEC-016 (razão RMSE < 1 a favor de um dos dois modelos e "
                "p de Holm < 0,05); vazio: sem evidência de diferença.")
FONTE_EXT = ("Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737), do BCB (Focus e SGS) e do "
             "índice EPU de Baker, Bloom e Davis; ext_t02 e ext_t03 (DEC-026, DEC-029 e DEC-030).")
FONTE_F03 = "Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737); ext_t04 (DEC-027 b)."
LARGURA_NOTA = 110  # caracteres por linha nas notas de rodapé


# ============================================================================ leitura
def carregar_tabelas(raiz: Path = RAIZ) -> dict[str, pd.DataFrame]:
    """Lê ``ext_t02``, ``ext_t03`` e ``ext_t04`` de ``results/tables/`` e confere as colunas usadas.

    Para com ``FileNotFoundError`` se algum CSV faltar (as tabelas nunca são recalculadas aqui).
    """
    raiz = Path(raiz)
    t02 = pd.read_csv(raiz / ARQ_T02)
    t03 = pd.read_csv(raiz / ARQ_T03)
    t04 = pd.read_csv(raiz / ARQ_T04, dtype={"origem": str, "mes_alvo": str})
    assert {"janela", "h", "conjunto", "modelo", "RMSE", "RMSE_rel_ar"} <= set(t02.columns)
    assert {"familia", "janela", "h", "modelo_A", "conjunto_A", "modelo_B", "conjunto_B", "razao_rmse",
            "p_holm", "veredito"} <= set(t03.columns)
    assert {"janela", "modelo", "horizonte", "origem", "mes_alvo", "ipca_observado", "ipca_previsto",
            "erro"} <= set(t04.columns)
    return {"t02": t02, "t03": t03, "t04": t04}


def _uma_linha(df: pd.DataFrame, descricao: str) -> pd.Series:
    """Devolve a única linha de ``df``; para com ``AssertionError`` se houver 0 ou mais de 1."""
    assert len(df) == 1, f"{descricao}: esperada 1 linha, encontradas {len(df)}"
    return df.iloc[0]


# ============================================================================ dados das figuras
def dados_f01(t02: pd.DataFrame, t03: pd.DataFrame) -> pd.DataFrame:
    """Dados da ``ext_f01``: razão RMSE ARX / AR-sazonal (G0) por (janela, conjunto, h).

    ``razao_rmse`` é a coluna ``RMSE_rel_ar`` do ``arx`` em ``ext_t02`` (já relativa ao AR-sazonal G0);
    ``veredito`` vem do par ``arx(Gk)`` × ``ar_sazonal(G0)`` da família ``extensao`` em ``ext_t03``.
    Confere que as duas tabelas trazem a mesma razão (diferença < 1e-12).
    """
    linhas = []
    for janela in JANELAS:
        for conjunto in CONJUNTOS_F01:
            for h in HORIZONTES:
                m = _uma_linha(t02[(t02["janela"] == janela) & (t02["h"] == h) & (t02["conjunto"] == conjunto)
                                   & (t02["modelo"] == "arx")], f"t02 arx {janela} {conjunto} h={h}")
                p = _uma_linha(t03[(t03["familia"] == "extensao") & (t03["janela"] == janela) & (t03["h"] == h)
                                   & (t03["modelo_A"] == "arx") & (t03["conjunto_A"] == conjunto)
                                   & (t03["modelo_B"] == "ar_sazonal") & (t03["conjunto_B"] == "G0")],
                               f"t03 arx×ar_sazonal {janela} {conjunto} h={h}")
                assert abs(float(m["RMSE_rel_ar"]) - float(p["razao_rmse"])) < 1e-12
                linhas.append({"janela": janela, "conjunto": conjunto, "h": h,
                               "razao_rmse": float(m["RMSE_rel_ar"]), "p_holm": float(p["p_holm"]),
                               "veredito": p["veredito"], "com_veredito": p["veredito"] != SEM_DIFERENCA})
    return pd.DataFrame(linhas)


def dados_f02(t02: pd.DataFrame, t03: pd.DataFrame) -> pd.DataFrame:
    """Dados da ``ext_f02``: RMSE (p.p.) do Focus puro, do ``arx(G2)`` e do ``ridge(G2)`` por (janela, h).

    ``RMSE`` vem de ``ext_t02``. Para ``arx(G2)`` e ``ridge(G2)``, ``veredito`` é o do par com o Focus
    (família ``extensao_secundaria`` em ``ext_t03``); a linha do Focus fica sem veredito próprio.
    Confere que a razão RMSE de ``ext_t03`` é a razão dos RMSE de ``ext_t02`` (diferença < 1e-12).
    """
    linhas = []
    for janela in JANELAS:
        for h in HORIZONTES:
            rmse = {}
            for modelo, conjunto in SERIES_F02:
                m = _uma_linha(t02[(t02["janela"] == janela) & (t02["h"] == h) & (t02["conjunto"] == conjunto)
                                   & (t02["modelo"] == modelo)], f"t02 {modelo} {conjunto} {janela} h={h}")
                rmse[modelo] = float(m["RMSE"])
            for modelo, conjunto in SERIES_F02:
                veredito, p_holm = "", np.nan
                if modelo != "focus":
                    p = _uma_linha(t03[(t03["familia"] == "extensao_secundaria") & (t03["janela"] == janela)
                                       & (t03["h"] == h) & (t03["modelo_A"] == modelo)
                                       & (t03["conjunto_A"] == conjunto) & (t03["modelo_B"] == "focus")],
                                   f"t03 {modelo}×focus {janela} h={h}")
                    assert abs(rmse[modelo] / rmse["focus"] - float(p["razao_rmse"])) < 1e-12
                    veredito, p_holm = p["veredito"], float(p["p_holm"])
                linhas.append({"janela": janela, "h": h, "modelo": modelo, "conjunto": conjunto,
                               "RMSE": rmse[modelo], "p_holm": p_holm, "veredito": veredito,
                               "com_veredito": bool(veredito) and veredito != SEM_DIFERENCA})
    return pd.DataFrame(linhas)


def dados_f03(t04: pd.DataFrame) -> pd.DataFrame:
    """Dados da ``ext_f03``: erro de nov/2026 por janela, na ordem fixa ``MODELOS_P3`` (nunca pelo erro).

    Confere que há 7 modelos × 2 janelas, um único observado, origem 2026-10, alvo 2026-11, h = 1 e
    ``erro = observado − previsto`` (diferença < 1e-9).
    """
    assert len(t04) == len(JANELAS) * len(MODELOS_P3)
    assert t04["ipca_observado"].nunique() == 1
    assert set(t04["origem"]) == {"2026-10"} and set(t04["mes_alvo"]) == {"2026-11"}
    assert set(t04["horizonte"]) == {1}
    assert np.allclose(t04["erro"], t04["ipca_observado"] - t04["ipca_previsto"], atol=1e-9, rtol=0)
    linhas = []
    for janela in JANELAS:
        for modelo in MODELOS_P3:
            r = _uma_linha(t04[(t04["janela"] == janela) & (t04["modelo"] == modelo)], f"t04 {janela} {modelo}")
            linhas.append({"janela": janela, "modelo": modelo, "ipca_observado": float(r["ipca_observado"]),
                           "ipca_previsto": float(r["ipca_previsto"]), "erro": float(r["erro"])})
    return pd.DataFrame(linhas)


# ============================================================================ figuras
def _nota(fig, *paragrafos: str) -> None:
    """Escreve a nota de rodapé (um parágrafo por linha lógica, quebrado em ``LARGURA_NOTA`` caracteres)."""
    texto = "\n".join(textwrap.fill(p, LARGURA_NOTA) for p in paragrafos)
    fig.text(0.0, 0.0, texto, fontsize=5.6, color=COR_TEXTO_SECUNDARIO, ha="left", va="top")


def _eixo_h(ax) -> dict[int, int]:
    """Coloca os horizontes 1, 2, 3, 6 e 12 como categorias igualmente espaçadas e devolve as posições."""
    pos = {h: i for i, h in enumerate(HORIZONTES)}
    ax.set_xticks(list(pos.values()), [str(h) for h in pos])
    ax.set_xlabel("horizonte h (meses)")
    return pos


def _marcadores(ax, x, y, com_veredito, cor: str, marcador: str, gid: str) -> None:
    """Marcadores cheios (com veredito pela DEC-016) e vazios (sem evidência de diferença) sobre a linha."""
    x, y, cv = np.asarray(x), np.asarray(y), np.asarray(com_veredito, dtype=bool)
    ax.plot(x[cv], y[cv], ls="none", marker=marcador, ms=4.2, color=cor, mfc=cor, gid=f"veredito|{gid}")
    ax.plot(x[~cv], y[~cv], ls="none", marker=marcador, ms=4.2, color=cor, mfc="white", gid=f"sem|{gid}")


def figura_f01(dados: pd.DataFrame):
    """``ext_f01``: razão RMSE ARX / AR-sazonal (G0) por horizonte, G1 e G2, um painel por janela.

    Linha de referência em 1,0; marcador cheio nos pares com veredito pela DEC-016. Cada linha leva o
    ``gid`` ``"razao|<janela>|<conjunto>"`` (usado pelos testes para conferir os valores plotados).
    """
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.75), sharey=True)
        for ax, janela in zip(eixos, JANELAS):
            pos = _eixo_h(ax)
            ax.axhline(1.0, color=COR_REFERENCIA, lw=0.9, label="AR-sazonal (G0) = 1,0")
            for conjunto in CONJUNTOS_F01:
                g = dados[(dados["janela"] == janela) & (dados["conjunto"] == conjunto)].sort_values("h")
                x = [pos[h] for h in g["h"]]
                ax.plot(x, g["razao_rmse"], color=CORES_F01[conjunto], ls=ESTILOS_F01[conjunto], lw=1.1,
                        label=ROTULOS_F01[conjunto], gid=f"razao|{janela}|{conjunto}")
                _marcadores(ax, x, g["razao_rmse"], g["com_veredito"], CORES_F01[conjunto], "o",
                            f"{janela}|{conjunto}")
            ax.set_title(NOMES_JANELAS[janela], loc="left")
        eixos[0].set_ylabel("razão RMSE")
        fig.suptitle(TITULO_F01, fontsize=7.5, fontweight="bold", x=0.0, ha="left")
        handles, rotulos = eixos[0].get_legend_handles_labels()
        fig.legend(handles, rotulos, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.08, 1, 0.97))
        _nota(fig, FONTE_EXT + " Família extensao: Holm por (janela, h, conjunto); alvos de 2014-01 a 2025-12.",
              REGRA_DEC016, ALERTA_I, ALERTA_II)
    return fig


def figura_f02(dados: pd.DataFrame):
    """``ext_f02``: RMSE (p.p.) do Focus puro, do ``arx(G2)`` e do ``ridge(G2)`` por horizonte, um painel por janela.

    Marcador cheio em ``arx(G2)``/``ridge(G2)`` quando o par com o Focus tem veredito pela DEC-016
    (família ``extensao_secundaria``). Cada linha leva o ``gid`` ``"rmse|<janela>|<modelo>"``.
    """
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.75), sharey=True)
        for ax, janela in zip(eixos, JANELAS):
            pos = _eixo_h(ax)
            for modelo, _ in SERIES_F02:
                g = dados[(dados["janela"] == janela) & (dados["modelo"] == modelo)].sort_values("h")
                x = [pos[h] for h in g["h"]]
                ax.plot(x, g["RMSE"], color=CORES_F02[modelo], ls=ESTILOS_F02[modelo], lw=1.1,
                        label=ROTULOS_F02[modelo], gid=f"rmse|{janela}|{modelo}")
                if modelo == "focus":
                    ax.plot(x, g["RMSE"], ls="none", marker=MARCADORES_F02[modelo], ms=3.4,
                            color=CORES_F02[modelo], gid=f"focus|{janela}")
                else:
                    _marcadores(ax, x, g["RMSE"], g["com_veredito"], CORES_F02[modelo], MARCADORES_F02[modelo],
                                f"{janela}|{modelo}")
            ax.set_title(NOMES_JANELAS[janela], loc="left")
        eixos[0].set_ylabel("RMSE (p.p.)")
        fig.suptitle(TITULO_F02, fontsize=7.5, fontweight="bold", x=0.0, ha="left")
        handles, rotulos = eixos[0].get_legend_handles_labels()
        fig.legend(handles, rotulos, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.08, 1, 0.97))
        _nota(fig, FONTE_EXT + " Família extensao_secundaria: Holm por (janela, h); pares ARX (G2) × Focus e "
                               "Ridge (G2) × Focus.",
              REGRA_DEC016 + " Em h = 12, os pares com veredito (o Focus com RMSE menor) são de efeito pequeno e "
                             "envolvem G2.",
              ALERTA_I, ALERTA_II)
    return fig


def figura_f03(dados: pd.DataFrame):
    """``ext_f03``: erro de nov/2026 (observado − previsto, p.p.) dos 7 modelos do P3, um painel por janela.

    As barras seguem a ordem fixa ``MODELOS_P3`` (nunca ordenadas pelo erro), com linha de referência em
    0,0. Cada barra leva o ``gid`` ``"erro|<janela>|<modelo>"``.
    """
    observado = float(dados["ipca_observado"].iloc[0])
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.9), sharey=True)
        for ax, janela in zip(eixos, JANELAS):
            g = dados[dados["janela"] == janela].set_index("modelo").loc[list(MODELOS_P3)]
            x = np.arange(len(MODELOS_P3))
            barras = ax.bar(x, g["erro"], width=0.65, color=[CORES_MODELOS[m] for m in MODELOS_P3])
            for barra, modelo in zip(barras, MODELOS_P3):
                barra.set_gid(f"erro|{janela}|{modelo}")
            ax.bar_label(barras, labels=[_decimal(v, 3) for v in g["erro"]], fontsize=5.4, padding=1.5,
                         color=COR_TEXTO_SECUNDARIO)
            ax.axhline(0.0, color=COR_REFERENCIA, lw=0.9)
            ax.set_xticks(x, [NOMES_ARTIGO[m] for m in MODELOS_P3], rotation=40, ha="right")
            ax.set_title(NOMES_JANELAS[janela], loc="left")
            ax.grid(axis="x", visible=False)
            ax.set_axisbelow(True)
            ax.margins(y=0.16)
        eixos[0].set_ylabel("erro (p.p.)")
        fig.suptitle(TITULO_F03, fontsize=7.5, fontweight="bold", x=0.0, ha="left")
        fig.tight_layout(rect=(0, 0.0, 1, 0.97))
        _nota(fig, FONTE_F03,
              f"Observado de nov/2026 = {_decimal(observado)}%. Origem 2026-10, alvo 2026-11, h = 1. Confronto "
              "puramente descritivo de 1 único mês: sem inferência, sem DM, sem Holm e sem ranking; os modelos "
              "seguem a ordem fixa do P3. G1 e G2 ficam fora como limitação declarada (não foram congelados "
              "antes da divulgação).")
    return fig


# ============================================================================ textos e gravação
def textos_da_figura(fig) -> list[str]:
    """Todos os textos visíveis da figura: título geral, títulos e rótulos dos eixos, marcas, legendas e notas."""
    textos = [t.get_text() for t in fig.texts]
    if fig._suptitle is not None:
        textos.append(fig._suptitle.get_text())
    for ax in fig.axes:
        textos += [ax.get_title(loc=lado) for lado in ("left", "center", "right")]
        textos += [ax.get_xlabel(), ax.get_ylabel()]
        textos += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
        textos += [t.get_text() for t in ax.texts]
        if ax.get_legend() is not None:
            textos += [t.get_text() for t in ax.get_legend().get_texts()]
    for leg in fig.legends:
        textos += [t.get_text() for t in leg.get_texts()]
    return [t for t in textos if t]


def construir_figuras_ext(tabelas: dict[str, pd.DataFrame]) -> dict:
    """Monta as três figuras (objetos ``Figure``) a partir das tabelas lidas por ``carregar_tabelas``."""
    return {
        "ext_f01": figura_f01(dados_f01(tabelas["t02"], tabelas["t03"])),
        "ext_f02": figura_f02(dados_f02(tabelas["t02"], tabelas["t03"])),
        "ext_f03": figura_f03(dados_f03(tabelas["t04"])),
    }


def gerar_figuras_ext(raiz: Path = RAIZ, informar=print) -> dict[str, Path]:
    """Lê as tabelas de ``raiz``, monta as 3 figuras e grava os PNG (200 dpi) em ``raiz/results/figures/``."""
    raiz = Path(raiz)
    figuras = construir_figuras_ext(carregar_tabelas(raiz))
    caminhos = {}
    for chave, fig in figuras.items():
        caminhos[chave] = salvar_figura(fig, raiz / PASTA_FIGURAS / ARQUIVOS_EXT[chave])
        informar(f"[gravado] {(PASTA_FIGURAS / ARQUIVOS_EXT[chave]).as_posix()}")
    return caminhos


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada: grava ``ext_f01`` a ``ext_f03`` em ``results/figures/``."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    gerar_figuras_ext(RAIZ)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
