"""Monta as tabelas em Markdown do rascunho (`article/rascunho_etapa3.md`) e do artigo final (`article/artigo_final.md`) a partir dos CSVs.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\montar_tabelas_rascunho.py

A Tabela 1 vem de ``results/semana10/t01_estatisticas_descritivas.csv`` (Semana 10,
somente leitura) e, só no artigo final, a Tabela 2 é copiada de
``article/literatura_comparada.md``. Cada tabela fica entre os marcadores ``<!-- NOME -->`` e ``<!-- /NOME -->`` do rascunho e é
regravada a cada execução; a prosa fora dos marcadores não é tocada. Os números vêm só de
``e3_t01_metricas.csv``, ``e3_t02_dm.csv``, ``e3_t03_vies_regime.csv`` e
``e3_t06_extrapolacao_rf.csv`` (vírgula decimal; o veredito da DEC-016 vem de
``imecd.avaliacao.veredito_dec016``). Nenhuma previsão ou tabela é recalculada.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402

from imecd.avaliacao import veredito_dec016  # noqa: E402
from imecd.figuras import NOMES_ARTIGO  # noqa: E402

ARQ_RASCUNHO = Path("article") / "rascunho_etapa3.md"
ARQ_ARTIGO_FINAL = Path("article") / "artigo_final.md"
ARQ_LITERATURA = Path("article") / "literatura_comparada.md"
ARQ_T01_SEMANA10 = Path("results") / "semana10" / "t01_estatisticas_descritivas.csv"
PASTA_TABELAS = Path("results") / "tables"
ORDEM_MODELOS = list(NOMES_ARTIGO)
HORIZONTES = (1, 2, 3, 6, 12)
RECORTES = ("2014-2016", "2017-2019", "2020-2022", "2023-2025", "sem_2020_2022")
MODELOS_PRINCIPAIS = ("ar_sazonal", "sarima", "ridge", "rf")


def numero(x: float, casas: int = 4) -> str:
    """Formata um número com vírgula decimal e sinal de menos tipográfico; p-valores < 0,001 em notação científica."""
    if casas == 3 and 0 <= x < 0.001:
        return f"{x:.2e}".replace(".", ",")
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


def tabela_metrica(t01: pd.DataFrame, janela: str, metrica: str, razao: str) -> str:
    """Tabela modelo × h com ``metrica`` (4 casas) e, entre parênteses, ``razao`` ao AR-sazonal (3 casas), recorte completo."""
    c = t01[(t01["janela"] == janela) & (t01["recorte"] == "completo")].set_index(["modelo", "h"])
    linhas = ["| Modelo | " + " | ".join(f"h = {h}" for h in HORIZONTES) + " |", "|---|" + "---|" * len(HORIZONTES)]
    for m in ORDEM_MODELOS:
        celulas = [f"{numero(c.loc[(m, h), metrica])} ({numero(c.loc[(m, h), razao], 3)})" for h in HORIZONTES]
        linhas.append(f"| {NOMES_ARTIGO[m]} | " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def tabela_dm(t01: pd.DataFrame, t02: pd.DataFrame) -> str:
    """Tabela da família primária: razões, Δ perda, p principal, p de Holm, sensibilidades e veredito literal da DEC-016."""
    vered = veredito_dec016(t01, t02).set_index(["janela", "h", "modelo"])
    linhas = [
        "| Janela | h | Modelo | RMSE rel. | MAE rel. | Δ perda | p principal | p Holm | p Bartlett | p NW(4) | p perda abs. | DEC-016 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t02[t02["familia"] == "primaria"].iterrows():
        v = vered.loc[(r["janela"], r["h"], r["modelo_A"])]
        linhas.append(
            f"| {r['janela']} | {r['h']} | {NOMES_ARTIGO[r['modelo_A']]} | {numero(v['RMSE_rel_ar'], 3)} | "
            f"{numero(v['MAE_rel_ar'], 3)} | {numero(r['delta_perda'])} | {numero(r['p_principal'], 3)} | "
            f"{numero(r['p_holm'], 3)} | {numero(r['p_bartlett_hm1'], 3)} | {numero(r['p_nw4'], 3)} | "
            f"{numero(r['p_perda_absoluta'], 3)} | {v['veredito']} |"
        )
    return "\n".join(linhas)


def tabela_subperiodos(t01: pd.DataFrame, janela: str) -> str:
    """RMSE (4 casas) e razão ao AR-sazonal (3 casas) por recorte, para AR-sazonal, SARIMA, Ridge e Random Forest."""
    s = t01[(t01["janela"] == janela) & (t01["recorte"] != "completo")].set_index(["recorte", "modelo", "h"])
    linhas = ["| Recorte | Modelo | " + " | ".join(f"h = {h}" for h in HORIZONTES) + " |",
              "|---|---|" + "---|" * len(HORIZONTES)]
    for rec in RECORTES:
        for m in MODELOS_PRINCIPAIS:
            celulas = [f"{numero(s.loc[(rec, m, h), 'RMSE'])} ({numero(s.loc[(rec, m, h), 'RMSE_rel_ar'], 3)})"
                       for h in HORIZONTES]
            linhas.append(f"| {rec} | {NOMES_ARTIGO[m]} | " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def tabela_vies(t03: pd.DataFrame) -> str:
    """Viés (observado − previsto, 3 casas) por recorte para AR-sazonal, Ridge e Random Forest, janela expansiva, h = 1, 3 e 12."""
    s = t03[t03["janela"] == "expansiva"].set_index(["recorte", "modelo", "h"])
    linhas = ["| Recorte | Modelo | h = 1 | h = 3 | h = 12 |", "|---|---|---|---|---|"]
    for rec in ("2014-2016", "2017-2019", "2020-2022", "2023-2025", "completo"):
        for m in ("ar_sazonal", "ridge", "rf"):
            linhas.append(f"| {rec} | {NOMES_ARTIGO[m]} | " + " | ".join(numero(s.loc[(rec, m, h), "vies"], 3) for h in (1, 3, 12)) + " |")
    return "\n".join(linhas)


def tabela_extrapolacao(t06: pd.DataFrame) -> str:
    """RMSE de AR-sazonal e Random Forest dentro e fora do intervalo dos rótulos de treino, com N fora e razões RF/AR."""
    s = t06[t06["modelo"].isin(["ar_sazonal", "rf"])].set_index(["janela", "h", "fora_intervalo_treino", "modelo"])
    linhas = ["| Janela | h | N fora | RMSE AR-sazonal dentro | RMSE RF dentro | RF/AR dentro | RMSE AR-sazonal fora | RMSE RF fora | RF/AR fora |",
              "|---|---|---|---|---|---|---|---|---|"]
    for j in ("expansiva", "deslizante96"):
        for h in HORIZONTES:
            d_ar, d_rf = s.loc[(j, h, False, "ar_sazonal")], s.loc[(j, h, False, "rf")]
            f_ar, f_rf = s.loc[(j, h, True, "ar_sazonal")], s.loc[(j, h, True, "rf")]
            linhas.append(f"| {j} | {h} | {int(f_rf['N'])} | {numero(d_ar['RMSE'], 3)} | {numero(d_rf['RMSE'], 3)} | "
                          f"{numero(d_rf['RMSE_rel_ar'], 3)} | {numero(f_ar['RMSE'], 3)} | {numero(f_rf['RMSE'], 3)} | "
                          f"{numero(f_rf['RMSE_rel_ar'], 3)} |")
    return "\n".join(linhas)


def tabela_descritiva(t01_semana10: pd.DataFrame) -> str:
    """Tabela 1: estatísticas descritivas da Semana 10 (``results/semana10/t01``), N inteiro e demais com 4 casas."""
    df = t01_semana10.set_index(t01_semana10.columns[0])
    linhas = ["| Estatística | " + " | ".join(df.columns) + " |", "|---|" + "---|" * len(df.columns)]
    for estat, valores in df.iterrows():
        celulas = [str(int(v)) if estat == "N" else numero(float(v)) for v in valores]
        linhas.append(f"| {estat} | " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def tabela_literatura(texto_literatura: str) -> str:
    """Tabela 2: a tabela comparativa da Seção 2 de ``article/literatura_comparada.md``, copiada sem alteração (com os NV)."""
    secao = texto_literatura.split("## 2. Tabela 2", 1)[1]
    linhas = secao.splitlines()
    inicio = next((i for i, l in enumerate(linhas) if l.startswith("|")), None)
    if inicio is None:
        raise ValueError("Tabela 2 não encontrada em literatura_comparada.md.")
    fim = next((i for i in range(inicio, len(linhas)) if not linhas[i].startswith("|")), len(linhas))
    if fim - inicio < 3:
        raise ValueError("Tabela 2 incompleta em literatura_comparada.md.")
    return "\n".join(linhas[inicio:fim])


def montar_tabelas(raiz: Path = RAIZ) -> dict[str, str]:
    """Lê os CSVs de ``raiz/results/tables`` e devolve ``{marcador: tabela em Markdown}``."""
    t = raiz / PASTA_TABELAS
    t01, t02 = pd.read_csv(t / "e3_t01_metricas.csv"), pd.read_csv(t / "e3_t02_dm.csv")
    return {
        "TAB1_DESC": tabela_descritiva(pd.read_csv(raiz / ARQ_T01_SEMANA10)),
        "TAB3_RMSE": tabela_metrica(t01, "expansiva", "RMSE", "RMSE_rel_ar"),
        "TAB3_MAE": tabela_metrica(t01, "expansiva", "MAE", "MAE_rel_ar"),
        "TAB4_DM": tabela_dm(t01, t02),
        "TAB5_SUB": tabela_subperiodos(t01, "expansiva"),
        "TAB6_DESL": tabela_metrica(t01, "deslizante96", "RMSE", "RMSE_rel_ar"),
        "TAB6_DESL_SUB": tabela_subperiodos(t01, "deslizante96"),
        "TAB7_VIES": tabela_vies(pd.read_csv(t / "e3_t03_vies_regime.csv")),
        "TAB_EXTRAP": tabela_extrapolacao(pd.read_csv(t / "e3_t06_extrapolacao_rf.csv")),
    }


def tabelas_artigo_final(raiz: Path = RAIZ) -> dict[str, str]:
    """Tabelas do artigo final: as do rascunho (``montar_tabelas``) mais a Tabela 2 de ``literatura_comparada.md``."""
    tabelas = montar_tabelas(raiz)
    tabelas["TAB2_LIT"] = tabela_literatura((raiz / ARQ_LITERATURA).read_text(encoding="utf-8"))
    return tabelas


def inserir_tabelas(texto: str, tabelas: dict[str, str]) -> str:
    """Substitui o conteúdo entre ``<!-- NOME -->`` e ``<!-- /NOME -->`` por cada tabela; exige cada marcador uma única vez."""
    for nome, tabela in tabelas.items():
        padrao = re.compile(rf"(<!-- {nome} -->\n)(.*?)(<!-- /{nome} -->)", re.DOTALL)
        if len(padrao.findall(texto)) != 1:
            raise ValueError(f"Marcador {nome} ausente ou repetido no rascunho.")
        texto = padrao.sub(lambda m: m.group(1) + tabela + "\n" + m.group(3), texto)
    return texto


def tabelas_do_rascunho(texto: str) -> dict[str, str]:
    """Extrai do rascunho o conteúdo atual de cada bloco de tabela marcado (sem a quebra de linha final)."""
    return {m.group(1): m.group(2).rstrip("\n")
            for m in re.finditer(r"<!-- (\w+) -->\n(.*?)<!-- /\1 -->", texto, re.DOTALL)}


def main(raiz: Path = RAIZ, informar=print) -> int:
    """Regrava as tabelas do rascunho e, se existir, do artigo final (WP-15) a partir dos CSVs; devolve 0."""
    for rel, montar in ((ARQ_RASCUNHO, montar_tabelas), (ARQ_ARTIGO_FINAL, tabelas_artigo_final)):
        arq = raiz / rel
        if not arq.exists():
            continue
        tabelas = montar(raiz)
        arq.write_text(inserir_tabelas(arq.read_text(encoding="utf-8"), tabelas), encoding="utf-8", newline="\n")
        informar(f"[gravado] {rel.as_posix()}: {len(tabelas)} tabelas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
