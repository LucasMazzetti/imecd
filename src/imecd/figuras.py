"""Figuras do artigo (WP-10): F1 a F6 em PNG de 200 dpi, legíveis em 11,5 cm de largura.

Todas as figuras são construídas só a partir de arquivos já gravados (série congelada
de ``data/raw/``, ``e3_previsoes.csv`` e tabelas ``e3_t01``, ``e3_t02`` e ``e3_t06``);
nenhuma previsão ou métrica é recalculada aqui, exceto as estatísticas descritivas da
série usadas em F1 e F2 (médias e desvios móveis, ACF e PACF), como na Semana 10.

Arquivos (``results/figures/``), na ordem da matriz de rastreabilidade (Seção 9.3):

- ``fig1_serie_volatilidade.png`` (F1): IPCA mensal, média móvel e desvio-padrão móvel
  de 12 meses (redesenho da ``fig1_evolucao_volatilidade`` da Semana 10);
- ``fig2_sazonalidade_acf_pacf.png`` (F2): distribuição por mês do ano, ACF e PACF
  (redesenho da ``fig2_sazonalidade_acf_pacf`` da Semana 10);
- ``fig3_rmse_relativo_horizonte.png`` (F3): RMSE/AR-sazonal por h, um painel por janela;
- ``fig4_observado_previsto_h1_h6.png`` (F4): observado × AR-sazonal × ML escolhido pela
  DEC-016 (sem vencedor: Ridge), h = 1 e h = 6, janela expansiva;
- ``fig5_heatmap_rmse_subperiodos.png`` (F5): RMSE por subperíodo e h, escala sequencial;
- ``fig6_extrapolacao_rf.png`` (F6): RMSE de rf e ar_sazonal com o observado dentro e
  fora do intervalo dos rótulos de treino (``e3_t06``).

Regras visuais (WP-10): cor fixa por modelo (``CORES_MODELOS``, as da Semana 10
estendidas aos modelos novos), nomes do artigo (Seção 6.4), sem eixo duplo, legenda e
nota de fonte (``NOTA_FONTE``) em todas as figuras. Largura de ``LARGURA_POL`` polegadas
(cerca de 11,8 cm, ≥ 11,5 cm depois do recorte) e fontes de 6 a 7,5 pt, de modo que a figura impressa a 11,5 cm mantém o
tamanho das letras.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402

DPI = 200
LARGURA_CM = 11.5
LARGURA_MIN_PX = int(np.ceil(LARGURA_CM / 2.54 * DPI))  # 905 px = 11,5 cm a 200 dpi
LARGURA_POL = 4.65  # figura antes do recorte "tight"; o PNG final fica com cerca de 11,5 a 12 cm
NOTA_FONTE = "Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737)."

# Semana 10 (notebook, célula 1.2): Observado, Ingênuo, ARIMA (= ar_sazonal), Ridge e
# Random Forest. Modelos novos do P3 com cores distintas e de mesma saturação.
COR_OBSERVADO = "#2b2b2b"
CORES_MODELOS = {
    "ingenuo": "#8a8a85",
    "media12": "#b58b00",
    "sazonal": "#c2477f",
    "ar_sazonal": "#2a78d6",
    "sarima": "#7b52ae",
    "ridge": "#eb6834",
    "rf": "#1baf7a",
}
ESTILOS_MODELOS = {
    "ingenuo": ":", "media12": ":", "sazonal": ":", "ar_sazonal": "-", "sarima": "-", "ridge": "--", "rf": "-.",
}
MARCADORES_MODELOS = {
    "ingenuo": "v", "media12": "s", "sazonal": "D", "ar_sazonal": "o", "sarima": "P", "ridge": "^", "rf": "X",
}
NOMES_ARTIGO = {  # Seção 6.4 (forma curta para legendas; a forma longa do AR-sazonal vai no texto)
    "ingenuo": "Ingênuo",
    "media12": "Média de 12 meses",
    "sazonal": "Sazonal",
    "ar_sazonal": "AR-sazonal",
    "sarima": "SARIMA (MV exata)",
    "ridge": "Ridge",
    "rf": "Random Forest",
}
NOMES_JANELAS = {"expansiva": "Janela expansiva", "deslizante96": "Janela deslizante (96 meses)"}
HORIZONTES = (1, 2, 3, 6, 12)
SUBPERIODOS = ("2014-2016", "2017-2019", "2020-2022", "2023-2025")
MODELOS_F5 = ("ar_sazonal", "sarima", "ridge", "rf")
MESES_PT = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
COR_TEXTO_SECUNDARIO = "#55554f"
COR_REFERENCIA = "#7a7a75"
ESTILO_RC = {  # Semana 10, reduzido para 11,5 cm
    "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.5,
    "axes.edgecolor": COR_REFERENCIA, "axes.titleweight": "bold", "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.1,
}
ARQUIVOS_FIGURAS = {
    "fig1": "fig1_serie_volatilidade.png",
    "fig2": "fig2_sazonalidade_acf_pacf.png",
    "fig3": "fig3_rmse_relativo_horizonte.png",
    "fig4": "fig4_observado_previsto_h1_h6.png",
    "fig5": "fig5_heatmap_rmse_subperiodos.png",
    "fig6": "fig6_extrapolacao_rf.png",
}


def _decimal(x: float, casas: int = 2) -> str:
    """Formata um número com vírgula decimal e sinal de menos tipográfico (ex.: 1,62; −0,68)."""
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


def _nota_fonte(fig, complemento: str = "") -> None:
    """Escreve a nota de fonte (``NOTA_FONTE`` e, se houver, um complemento) no rodapé da figura."""
    texto = NOTA_FONTE + (f" {complemento}" if complemento else "")
    fig.text(0.0, 0.0, texto, fontsize=6, color=COR_TEXTO_SECUNDARIO, ha="left", va="top", wrap=True)


def possui_eixo_duplo(fig) -> bool:
    """``True`` se dois eixos da figura ocupam a mesma posição (o que um ``twinx``/``twiny`` produz)."""
    posicoes = [tuple(np.round(ax.get_position().bounds, 6)) for ax in fig.axes]
    return len(posicoes) != len(set(posicoes))


def salvar_figura(fig, caminho: Path) -> Path:
    """Grava a figura em PNG com 200 dpi e ``bbox_inches="tight"``, fecha-a e devolve o caminho.

    Levanta ``ValueError`` se a figura tiver eixo duplo (regra do WP-10).
    """
    if possui_eixo_duplo(fig):
        raise ValueError("Figura com eixo duplo (proibido pelo WP-10).")
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return caminho


# ================================================================== F1 e F2 (Semana 10)
def figura_serie_volatilidade(serie: pd.Series):
    """F1: IPCA mensal com média móvel de 12 meses (a) e desvio-padrão móvel de 12 meses (b), 2005–2025.

    Redesenho da ``fig1_evolucao_volatilidade`` da Semana 10 (mesmos elementos, cores e
    anotações, com os rótulos calculados da série) para 11,5 cm. A faixa sombreada marca
    o período de avaliação do P3 (alvos de 2014-01 a 2025-12). Devolve a ``Figure``.
    """
    y = serie
    media12, dp12 = y.rolling(12).mean(), y.rolling(12).std()
    with plt.rc_context(ESTILO_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(LARGURA_POL, 3.3), sharex=True,
                                       gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.axhline(0, color=COR_REFERENCIA, lw=0.7)
        ax1.plot(y.index, y, color=COR_OBSERVADO, lw=0.8, label="IPCA mensal")
        ax1.plot(media12.index, media12, color=CORES_MODELOS["ar_sazonal"], lw=1.4, label="Média móvel de 12 meses")
        ax1.axvspan(pd.Timestamp("2014-01-01"), y.index.max(), color="#f1f0ec", zorder=0)
        ax1.text(pd.Timestamp("2014-03-01"), -0.98, "avaliação fora da amostra (alvos 2014–2025)",
                 fontsize=6, color=COR_TEXTO_SECUNDARIO, va="bottom")
        for data, rotulo, dx, ha, va in [("2022-03-01", "mar/2022", 5, "left", "center"),
                                         ("2022-07-01", "jul/2022", -5, "right", "center"),
                                         ("2020-05-01", "mai/2020", -5, "right", "top")]:
            d = pd.Timestamp(data)
            ax1.annotate(f"{rotulo}: {_decimal(y[d])}%", (d, y[d]), xytext=(dx, 0), textcoords="offset points",
                         ha=ha, va=va, fontsize=6, color=COR_TEXTO_SECUNDARIO)
        ax1.set_ylim(-1.02, 1.95)
        ax1.set_ylabel("variação mensal (%)")
        ax1.set_title("(a) Variação mensal e média móvel de 12 meses", loc="left")
        ax1.legend(loc="upper left", ncol=2)
        ax2.plot(dp12.index, dp12, color=CORES_MODELOS["ridge"], lw=1.2, label="Desvio-padrão móvel de 12 meses")
        ax2.set_ylabel("DP móvel 12m (p.p.)")
        ax2.set_title("(b) Desvio-padrão móvel de 12 meses", loc="left")
        ax2.legend(loc="upper left")
        fig.tight_layout(h_pad=0.6)
        _nota_fonte(fig)
    return fig


def figura_sazonalidade_acf_pacf(serie: pd.Series):
    """F2: distribuição por mês do ano (a), ACF (b) e PACF (c) com 36 defasagens, 2005–2025.

    Redesenho da ``fig2_sazonalidade_acf_pacf`` da Semana 10: boxplots por mês com a
    média do mês e a média geral; ``plot_acf`` e ``plot_pacf`` (``ywadjusted``) com
    intervalo de 95% sob ausência de autocorrelação. Devolve a ``Figure``.
    """
    y = serie
    por_mes = y.groupby(y.index.month).mean()
    azul, laranja = CORES_MODELOS["ar_sazonal"], CORES_MODELOS["ridge"]
    with plt.rc_context(ESTILO_RC):
        fig = plt.figure(figsize=(LARGURA_POL, 3.9))
        g = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28)
        ax0 = fig.add_subplot(g[0, :])
        dados_mes = [y[y.index.month == m].values for m in range(1, 13)]
        ax0.boxplot(dados_mes, tick_labels=MESES_PT, widths=0.5, patch_artist=True,
                    boxprops={"facecolor": "#d6e6f9", "edgecolor": azul, "linewidth": 0.7},
                    whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7},
                    medianprops={"color": COR_OBSERVADO, "linewidth": 0.9},
                    flierprops={"marker": "o", "ms": 2.5, "mfc": laranja, "mec": "white", "mew": 0.4})
        ax0.plot(range(1, 13), por_mes.values, "o-", color=laranja, lw=1.0, ms=3, label="média do mês")
        ax0.axhline(y.mean(), color=COR_REFERENCIA, lw=0.7, ls="--", label=f"média geral ({_decimal(y.mean())}%)")
        ax0.set_ylabel("variação mensal (%)")
        ax0.legend(loc="upper right", ncol=2)
        ax0.set_title("(a) Distribuição por mês do ano, 2005–2025", loc="left")
        ax1, ax2 = fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])
        estilo = {"color": azul, "vlines_kwargs": {"colors": azul, "linewidth": 0.8}, "markersize": 2.5}
        plot_acf(y, lags=36, ax=ax1, zero=False, alpha=0.05, **estilo)
        plot_pacf(y, lags=36, ax=ax2, zero=False, method="ywadjusted", alpha=0.05, **estilo)
        for ax, titulo in [(ax1, "(b) ACF, defasagens 1–36"), (ax2, "(c) PACF, defasagens 1–36")]:
            ax.set_title("")
            ax.set_title(titulo, loc="left")
            ax.set_xlabel("defasagem (meses)")
            ax.set_ylim(-0.45, 0.85)
        ax1.legend(handles=[Patch(color=azul, alpha=0.25, label="IC de 95% (sem autocorrelação)")], loc="upper right")
        _nota_fonte(fig, "Faixa sombreada: intervalo de 95% sob ausência de autocorrelação.")
    return fig


# ============================================================================== F3 a F6
def _posicoes_h(horizontes=HORIZONTES) -> dict[int, int]:
    """Posição no eixo x de cada horizonte (espaçamento uniforme: 1, 2, 3, 6 e 12 como categorias)."""
    return {h: i for i, h in enumerate(horizontes)}


def figura_rmse_relativo(metricas: pd.DataFrame, modelos=None):
    """F3: RMSE/RMSE do AR-sazonal por horizonte (recorte completo, alvos 2014–2025), um painel por janela.

    Lê ``RMSE_rel_ar`` de ``e3_t01_metricas.csv``. Linha de referência em 1,00 (o
    AR-sazonal); abaixo dela, o modelo teve RMSE menor que o AR-sazonal. A figura é
    descritiva: a significância das diferenças está em ``e3_t02`` (DEC-016).
    """
    modelos = [m for m in (modelos or CORES_MODELOS) if m != "ar_sazonal"]
    comp = metricas[metricas["recorte"] == "completo"]
    pos = _posicoes_h()
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.75), sharey=True)
        for ax, janela in zip(eixos, NOMES_JANELAS):
            ax.axhline(1.0, color=COR_REFERENCIA, lw=0.9, label="AR-sazonal (= 1,00)")
            for m in modelos:
                g = comp[(comp["janela"] == janela) & (comp["modelo"] == m)].sort_values("h")
                ax.plot([pos[h] for h in g["h"]], g["RMSE_rel_ar"], color=CORES_MODELOS[m], ls=ESTILOS_MODELOS[m],
                        marker=MARCADORES_MODELOS[m], ms=3, lw=1.0, label=NOMES_ARTIGO[m])
            ax.set_xticks(list(pos.values()), [str(h) for h in pos])
            ax.set_xlabel("horizonte h (meses)")
            ax.set_title(NOMES_JANELAS[janela], loc="left")
        eixos[0].set_ylabel("RMSE / RMSE do AR-sazonal")
        handles, rotulos = eixos[0].get_legend_handles_labels()
        fig.legend(handles, rotulos, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
                   handlelength=2.2, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        _nota_fonte(fig, "Recorte completo (alvos de 2014-01 a 2025-12, N = 144).")
    return fig


def escolher_ml_figura4(metricas: pd.DataFrame, dm: pd.DataFrame, janela: str = "expansiva", horizontes=(1, 6)) -> str:
    """Modelo de ML da F4 pela regra do WP-10: o vencedor pela DEC-016 ou, sem vencedor, ``ridge``.

    Aplica ``veredito_dec016`` (família primária, recorte completo) na janela e nos
    horizontes da figura. Se exatamente um modelo de ML "supera o AR-sazonal" em algum
    desses horizontes, ele é escolhido; se nenhum (ou mais de um) vencer, usa-se
    ``ridge``.
    """
    from imecd.avaliacao import veredito_dec016

    vered = veredito_dec016(metricas, dm)
    sel = vered[(vered["janela"] == janela) & vered["h"].isin(horizontes)]
    vencedores = {r["modelo"] for _, r in sel.iterrows() if r["veredito"] == f"{r['modelo']} supera o AR-sazonal"}
    return vencedores.pop() if len(vencedores) == 1 else "ridge"


def figura_observado_previsto(previsoes: pd.DataFrame, metricas: pd.DataFrame, modelo_ml: str = "ridge",
                              janela: str = "expansiva", horizontes=(1, 6)):
    """F4: observado × AR-sazonal × ``modelo_ml`` em h = 1 e h = 6 (janela expansiva, alvos 2014–2025).

    Um painel por horizonte, eixo x no mês-alvo. A caixa de texto de cada painel traz o
    RMSE do recorte completo lido de ``e3_t01_metricas.csv``. ``modelo_ml`` deve vir de
    ``escolher_ml_figura4`` (DEC-016; sem vencedor, Ridge).
    """
    modelos = ["ar_sazonal", modelo_ml]
    comp = metricas[(metricas["recorte"] == "completo") & (metricas["janela"] == janela)].set_index(["h", "modelo"])
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(len(horizontes), 1, figsize=(LARGURA_POL, 3.6), sharex=True, sharey=True)
        for ax, h in zip(np.atleast_1d(eixos), horizontes):
            bloco = previsoes[(previsoes["janela"] == janela) & (previsoes["h"] == h)]
            ref = bloco[bloco["modelo"] == "ar_sazonal"]
            datas = pd.to_datetime(ref["alvo"])
            ax.axhline(0, color=COR_REFERENCIA, lw=0.6)
            ax.plot(datas, ref["observado"], color=COR_OBSERVADO, lw=1.0, label="Observado")
            for m in modelos:
                g = bloco[bloco["modelo"] == m]
                assert list(g["alvo"]) == list(ref["alvo"]), "Alvos diferentes entre modelos"
                ax.plot(pd.to_datetime(g["alvo"]), g["previsto"], color=CORES_MODELOS[m], ls=ESTILOS_MODELOS[m],
                        lw=1.1, label=NOMES_ARTIGO[m])
            texto = " | ".join(f"{NOMES_ARTIGO[m]}: RMSE = {_decimal(comp.loc[(h, m), 'RMSE'], 3)} p.p." for m in modelos)
            ax.text(0.01, 0.97, texto, transform=ax.transAxes, fontsize=6, color=COR_OBSERVADO, va="top")
            ax.set_title(f"({'ab'[list(horizontes).index(h)]}) h = {h}", loc="left")
            ax.set_ylabel("% ao mês")
            ax.set_ylim(-0.85, 2.2)
        handles, rotulos = np.atleast_1d(eixos)[0].get_legend_handles_labels()
        fig.legend(handles, rotulos, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        np.atleast_1d(eixos)[-1].set_xlabel("mês-alvo")
        fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.5)
        _nota_fonte(fig, f"{NOMES_JANELAS[janela]}; ML exibido pela DEC-016 (sem vencedor: Ridge).")
    return fig


def figura_heatmap_rmse(metricas: pd.DataFrame, modelos=MODELOS_F5, janela: str = "expansiva", cmap: str = "YlOrRd"):
    """F5: mapa de calor do RMSE (p.p.) por subperíodo (linhas) e horizonte (colunas), um painel por modelo.

    Lê ``e3_t01_metricas.csv`` (recortes ``2014-2016`` a ``2023-2025``) na janela
    pedida. Escala de cor sequencial única para todos os painéis (``YlOrRd``), com o
    valor anotado em cada célula. Devolve a ``Figure``.
    """
    sub = metricas[(metricas["janela"] == janela) & metricas["recorte"].isin(SUBPERIODOS) & metricas["modelo"].isin(modelos)]
    vmin, vmax = float(sub["RMSE"].min()), float(sub["RMSE"].max())
    ncols = 2
    nlin = int(np.ceil(len(modelos) / ncols))
    with plt.rc_context({**ESTILO_RC, "axes.grid": False}):
        fig, eixos = plt.subplots(nlin, ncols, figsize=(LARGURA_POL, 1.45 * nlin + 0.6), squeeze=False)
        imagem = None
        for k, (ax, m) in enumerate(zip(eixos.flat, modelos)):
            tab = (sub[sub["modelo"] == m].pivot(index="recorte", columns="h", values="RMSE")
                   .reindex(index=list(SUBPERIODOS), columns=list(HORIZONTES)))
            assert not tab.isna().any(axis=None), f"RMSE ausente para {m}"
            imagem = ax.imshow(tab.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(tab.shape[0]):
                for j in range(tab.shape[1]):
                    v = tab.iat[i, j]
                    claro = (v - vmin) / (vmax - vmin) > 0.6
                    ax.text(j, i, _decimal(v), ha="center", va="center", fontsize=5.8,
                            color="white" if claro else COR_OBSERVADO)
            ax.set_xticks(range(len(HORIZONTES)), [str(h) for h in HORIZONTES])
            ax.set_yticks(range(len(SUBPERIODOS)), [s.replace("-", "–") for s in SUBPERIODOS] if k % ncols == 0 else [])
            ax.set_title(NOMES_ARTIGO[m], loc="left", color=CORES_MODELOS[m])
            if k // ncols == nlin - 1:
                ax.set_xlabel("horizonte h (meses)")
            for lado in ax.spines.values():
                lado.set_visible(False)
            ax.tick_params(length=0)
        for ax in list(eixos.flat)[len(modelos):]:
            ax.set_visible(False)
        fig.tight_layout(rect=(0, 0, 0.88, 1), w_pad=0.6, h_pad=0.8)
        barra = fig.add_axes((0.90, 0.18, 0.025, 0.68))
        cb = fig.colorbar(imagem, cax=barra)
        cb.set_label("RMSE (p.p.)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
        _nota_fonte(fig, f"{NOMES_JANELAS[janela]}; escala de cor comum aos quatro painéis.")
    return fig


def figura_extrapolacao_rf(t06: pd.DataFrame, modelos=("ar_sazonal", "rf")):
    """F6: RMSE de AR-sazonal e Random Forest com o observado dentro e fora de [mín., máx.] dos rótulos de treino.

    Lê ``e3_t06_extrapolacao_rf.csv``: um painel por janela, barras agrupadas por h
    (cor = modelo; barra cheia = dentro do intervalo, hachurada = fora). O rótulo de
    cada h traz o número de alvos fora do intervalo. Descritiva: não estabelece
    causalidade.
    """
    pos = _posicoes_h()
    largura = 0.2
    deslocamentos = {(False, modelos[0]): -1.5, (False, modelos[1]): -0.5, (True, modelos[0]): 0.5, (True, modelos[1]): 1.5}
    with plt.rc_context(ESTILO_RC):
        fig, eixos = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.8), sharey=True)
        for ax, janela in zip(eixos, NOMES_JANELAS):
            bloco = t06[(t06["janela"] == janela) & t06["modelo"].isin(modelos)]
            for (fora, m), d in deslocamentos.items():
                g = bloco[(bloco["modelo"] == m) & (bloco["fora_intervalo_treino"] == fora)].sort_values("h")
                ax.bar([pos[h] + d * largura for h in g["h"]], g["RMSE"], width=largura,
                       color=CORES_MODELOS[m] if not fora else "white", edgecolor=CORES_MODELOS[m],
                       hatch="////" if fora else None, linewidth=0.8)
            n_fora = (bloco[(bloco["modelo"] == modelos[0]) & bloco["fora_intervalo_treino"]]
                      .set_index("h")["N"].reindex(list(HORIZONTES)).fillna(0).astype(int))
            ax.set_xticks(list(pos.values()), [f"{h}\n(n={n_fora[h]})" for h in pos])
            ax.set_xlabel("horizonte h (meses)")
            ax.set_title(NOMES_JANELAS[janela], loc="left")
        eixos[0].set_ylabel("RMSE (p.p.)")
        legenda = [Patch(facecolor=CORES_MODELOS[m], edgecolor=CORES_MODELOS[m], label=f"{NOMES_ARTIGO[m]}, dentro")
                   for m in modelos] + [
                   Patch(facecolor="white", edgecolor=CORES_MODELOS[m], hatch="////", label=f"{NOMES_ARTIGO[m]}, fora")
                   for m in modelos]
        fig.legend(handles=legenda, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.15, 1, 1))
        _nota_fonte(fig, "Fora = observado fora de [mín., máx.] dos rótulos de treino do ML na origem; "
                         "n = número de alvos fora (de 144).")
    return fig


# ================================================================================= geração
def construir_figuras(serie: pd.Series, previsoes: pd.DataFrame, metricas: pd.DataFrame, dm: pd.DataFrame,
                      t06: pd.DataFrame) -> dict[str, object]:
    """Constrói as 6 figuras (``Figure`` não gravadas) a partir dos dados já carregados, na ordem fig1…fig6."""
    modelo_ml = escolher_ml_figura4(metricas, dm)
    return {
        "fig1": figura_serie_volatilidade(serie),
        "fig2": figura_sazonalidade_acf_pacf(serie),
        "fig3": figura_rmse_relativo(metricas),
        "fig4": figura_observado_previsto(previsoes, metricas, modelo_ml=modelo_ml),
        "fig5": figura_heatmap_rmse(metricas),
        "fig6": figura_extrapolacao_rf(t06),
    }


def gerar_figuras(raiz: Path, pasta_saida: Path | None = None) -> dict[str, Path]:
    """Lê os dados de ``raiz`` e grava as 6 figuras em ``pasta_saida`` (padrão ``raiz/results/figures``).

    Entradas: ``data/raw/`` (via ``carregar_ipca``, com SHA-256), ``e3_previsoes.csv``,
    ``e3_t01_metricas.csv``, ``e3_t02_dm.csv`` e ``e3_t06_extrapolacao_rf.csv``; levanta
    ``FileNotFoundError`` se alguma faltar. Devolve ``{"fig1": caminho, …}``.
    """
    from imecd.dados import carregar_ipca

    raiz = Path(raiz)
    pasta_saida = raiz / "results" / "figures" if pasta_saida is None else Path(pasta_saida)
    entradas = {
        "previsoes": raiz / "results" / "predictions" / "e3_previsoes.csv",
        "t01": raiz / "results" / "tables" / "e3_t01_metricas.csv",
        "t02": raiz / "results" / "tables" / "e3_t02_dm.csv",
        "t06": raiz / "results" / "tables" / "e3_t06_extrapolacao_rf.csv",
    }
    for nome, arq in entradas.items():
        if not arq.exists():
            raise FileNotFoundError(f"Entrada das figuras ausente ({nome}): {arq.relative_to(raiz).as_posix()}")
    previsoes = pd.read_csv(entradas["previsoes"], dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    figuras = construir_figuras(
        carregar_ipca(raiz), previsoes, pd.read_csv(entradas["t01"]), pd.read_csv(entradas["t02"]),
        pd.read_csv(entradas["t06"]),
    )
    return {k: salvar_figura(fig, pasta_saida / ARQUIVOS_FIGURAS[k]) for k, fig in figuras.items()}
