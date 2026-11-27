"""Exporta os dados do Caderno do IPCA v2 (WP-13) para `docs/dados.js` e copia as figuras para `docs/figuras/`.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\exportar_painel.py

Fonte única de verdade (Seção 10.3 do plano): lê **somente** os arquivos de ``FONTES``
(``results/`` da Etapa 3 e ``data/raw/`` congelado, com SHA-256 conferido). Não lê nada do
V6 e não recalcula modelos nem métricas: o painel só reexibe os números dos CSVs. O
veredito da DEC-016 é aplicado aqui por ``imecd.avaliacao.veredito_dec016`` e gravado como
texto; o JavaScript apenas o mostra.

Antes de gravar, ``conferir_dados`` faz o teste do exportador pedido no plano: SHA-256 da
base, N = 252 na série, N = 144 por (janela, h, modelo), cada observado igual ao bruto e
métricas reexibidas iguais aos CSVs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from imecd.avaliacao import MODELOS_P3, veredito_dec016  # noqa: E402
from imecd.dados import carregar_ipca  # noqa: E402
from imecd.figuras import ARQUIVOS_FIGURAS, CORES_MODELOS, COR_OBSERVADO, NOMES_ARTIGO  # noqa: E402

PRED = Path("results") / "predictions"
TAB = Path("results") / "tables"
FIG = Path("results") / "figures"
FONTES = {
    "previsoes": PRED / "e3_previsoes.csv",
    "ancora": PRED / "e3_ancora_h1_2013_2025.csv",
    "log": PRED / "e3_log_execucao.csv",
    "t01": TAB / "e3_t01_metricas.csv",
    "t02": TAB / "e3_t02_dm.csv",
    "t01_ancora": TAB / "e3_t01_ancora_h1.csv",
    "t02_ancora": TAB / "e3_t02_ancora_h1.csv",
    "t03": TAB / "e3_t03_vies_regime.csv",
    "t04": TAB / "e3_t04_coef_ridge.csv",
    "t05": TAB / "e3_t05_importancia_rf.csv",
    "t06": TAB / "e3_t06_extrapolacao_rf.csv",
    "t07": TAB / "e3_t07_ar_vs_ml_amostra84.csv",
    "sha256sums": Path("data") / "raw" / "SHA256SUMS.txt",
    "bruto": Path("data") / "raw" / "ipca_sidra_t1737_raw_20261017.json",
    "metadados": Path("data") / "raw" / "ipca_sidra_t1737_metadata_20261017.json",
}
DESTINO = Path("docs")
ARQ_DADOS_JS = DESTINO / "dados.js"
PASTA_FIGURAS_PAINEL = DESTINO / "figuras"
JANELAS = ("expansiva", "deslizante96")
HORIZONTES = (1, 2, 3, 6, 12)
# Seção 6.4: nome no artigo (forma completa) e forma curta usada nas legendas das figuras
NOMES_SECAO_6_4 = {
    "ingenuo": "Ingênuo",
    "media12": "Média de 12 meses",
    "sazonal": "Sazonal",
    "ar_sazonal": "AR-sazonal (ARIMA(p,0,0) com dummies)",
    "sarima": "SARIMA (MV exata)",
    "ridge": "Ridge",
    "rf": "Random Forest",
}
DESCRICOES_SECAO_6_4 = {
    "ingenuo": "último valor publicado",
    "media12": "média dos últimos 12 meses publicados",
    "sazonal": "mesmo mês do ano anterior",
    "ar_sazonal": "modelo da Semana 10; referência primária",
    "sarima": "robustez econométrica",
    "ridge": "ML linear regularizado",
    "rf": "ML não linear",
}
AVISO_EXTENSAO = (
    "Exercício exploratório, fora da pergunta de pesquisa e não avaliado. Pesos ilustrativos, sem fonte "
    "publicada verificada. Para municípios sem índice próprio, os preços vêm da área de divulgação do IBGE indicada."
)
LEGENDAS_FIGURAS = {
    "fig1": "Figura 1 — Série do IPCA e volatilidade (2005–2025)",
    "fig2": "Figura 2 — Sazonalidade, ACF e PACF",
    "fig3": "Figura 3 — Razão RMSE/AR-sazonal por horizonte e janela",
    "fig4": "Figura 4 — Observado × previsto, h = 1 e h = 6 (janela expansiva)",
    "fig5": "Figura 5 — RMSE por subperíodo e horizonte",
    "fig6": "Figura 6 — Extrapolação do Random Forest",
}


def sha256_arquivo(caminho: Path) -> str:
    """SHA-256 em hexadecimal do conteúdo de um arquivo."""
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def ler_fontes(raiz: Path = RAIZ) -> dict:
    """Lê os CSVs de ``FONTES`` (só ``results/``) e a série congelada (``carregar_ipca``, que confere o SHA-256)."""
    faltando = [rel.as_posix() for rel in FONTES.values() if not (raiz / rel).exists()]
    if faltando:
        raise FileNotFoundError(f"Fontes do painel ausentes: {faltando}")
    dtype = {"origem_m_t": str, "alvo": str, "parametros": str}
    fontes = {nome: pd.read_csv(raiz / rel, dtype=dtype) for nome, rel in FONTES.items() if rel.suffix == ".csv"}
    fontes["serie"] = carregar_ipca(raiz)
    return fontes


def _registros(df: pd.DataFrame) -> list[dict]:
    """Converte um DataFrame em lista de dicionários com tipos nativos (NaN vira ``None``)."""
    limpo = df.astype(object).where(pd.notna(df), None)
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()} for r in limpo.to_dict("records")]


def _colunas(df: pd.DataFrame) -> dict[str, list]:
    """Formato colunar ``{coluna: [valores]}`` com tipos nativos, para tabelas longas."""
    return {c: [v.item() if isinstance(v, np.generic) else v for v in df[c].tolist()] for c in df.columns}


def montar_dados(fontes: dict, raiz: Path = RAIZ) -> dict:
    """Monta o dicionário exportado para ``docs/dados.js`` a partir das fontes já lidas, sem recalcular métricas.

    Previsões em formato colunar por janela, h e modelo (``previsto`` e ``n_treino`` na
    ordem dos 144 alvos comuns); métricas, DM, âncora e diagnósticos como registros iguais
    aos CSVs; vereditos da DEC-016 (``veredito_dec016``) como texto pronto.
    """
    prev, serie = fontes["previsoes"], fontes["serie"]
    alvos = sorted(prev["alvo"].unique())
    referencia = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "ar_sazonal")]
    observado = referencia.set_index("alvo").loc[alvos, "observado"].tolist()
    previsoes = {}
    for janela in JANELAS:
        previsoes[janela] = {}
        for h in HORIZONTES:
            bloco = prev[(prev["janela"] == janela) & (prev["h"] == h)]
            previsoes[janela][str(h)] = {
                "origens": bloco[bloco["modelo"] == "ar_sazonal"]["origem_m_t"].tolist(),
                "modelos": {
                    m: {
                        "previsto": [float(x) for x in bloco[bloco["modelo"] == m].set_index("alvo").loc[alvos, "previsto"]],
                        "n_treino": [int(x) for x in bloco[bloco["modelo"] == m].set_index("alvo").loc[alvos, "n_treino"]],
                    }
                    for m in MODELOS_P3
                },
            }
    sums = {}
    for linha in (raiz / FONTES["sha256sums"]).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            h, nome = linha.split()
            sums[nome] = h
    return {
        "versao": "Caderno do IPCA v2 (Etapa 3, protocolo P3)",
        "modelos": list(MODELOS_P3),
        "nomes": NOMES_SECAO_6_4,
        "nomes_curtos": dict(NOMES_ARTIGO),
        "descricoes": DESCRICOES_SECAO_6_4,
        "cores": dict(CORES_MODELOS),
        "cor_observado": COR_OBSERVADO,
        "janelas": list(JANELAS),
        "horizontes": list(HORIZONTES),
        "recortes": ["completo", "2014-2016", "2017-2019", "2020-2022", "2023-2025", "sem_2020_2022"],
        "serie": {"datas": [f"{d:%Y-%m}" for d in serie.index], "valores": [float(v) for v in serie.values]},
        "alvos": alvos,
        "observado": [float(x) for x in observado],
        "previsoes": previsoes,
        "metricas": _registros(fontes["t01"]),
        "dm": _registros(fontes["t02"]),
        "veredito_dec016": _registros(veredito_dec016(fontes["t01"], fontes["t02"])),
        "ancora_metricas": _registros(fontes["t01_ancora"]),
        "ancora_dm": _registros(fontes["t02_ancora"]),
        "vies_regime": _registros(fontes["t03"]),
        "coef_ridge": _colunas(fontes["t04"]),
        "importancia_rf": _colunas(fontes["t05"]),
        "extrapolacao_rf": _registros(fontes["t06"]),
        "ar_amostra_ml": _registros(fontes["t07"]),
        "log_sarima": _registros(fontes["log"][fontes["log"]["modelo"] == "sarima"][
            ["protocolo", "janela", "h", "n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"]]),
        "sha256": sums,
        "fontes": {nome: rel.as_posix() for nome, rel in FONTES.items()},
        "figuras": [{"chave": k, "arquivo": f"figuras/{v}", "legenda": LEGENDAS_FIGURAS[k]} for k, v in ARQUIVOS_FIGURAS.items()],
        "aviso_extensao": AVISO_EXTENSAO,
    }


def conferir_dados(dados: dict, fontes: dict, raiz: Path = RAIZ) -> None:
    """Teste do exportador (Seção 10.3): SHA-256 da base, N = 252, N = 144 por combinação, observado = bruto e métricas = CSVs.

    Levanta ``AssertionError`` na primeira divergência.
    """
    for nome in ("bruto", "metadados"):
        arq = raiz / FONTES[nome]
        assert sha256_arquivo(arq) == dados["sha256"][arq.name], f"SHA-256 divergente: {arq.name}"
    assert len(dados["serie"]["valores"]) == 252 and dados["serie"]["datas"][0] == "2005-01"
    assert len(dados["alvos"]) == 144 and dados["alvos"][0] == "2014-01" and dados["alvos"][-1] == "2025-12"
    serie = fontes["serie"]
    bruto = dict(zip(dados["serie"]["datas"], dados["serie"]["valores"]))
    assert all(bruto[a] == o for a, o in zip(dados["alvos"], dados["observado"])), "observado diferente do bruto"
    prev = fontes["previsoes"]
    for janela in JANELAS:
        for h in HORIZONTES:
            for m in MODELOS_P3:
                p = dados["previsoes"][janela][str(h)]["modelos"][m]
                g = prev[(prev["janela"] == janela) & (prev["h"] == h) & (prev["modelo"] == m)]
                assert len(p["previsto"]) == len(p["n_treino"]) == len(g) == 144, (janela, h, m)
                assert np.array_equal(g.sort_values("alvo")["previsto"].to_numpy(), np.array(p["previsto"]))
                assert np.array_equal(g.sort_values("alvo")["observado"].to_numpy(), serie.loc[pd.to_datetime(g.sort_values("alvo")["alvo"])].to_numpy())
    for chave, df in (("metricas", fontes["t01"]), ("dm", fontes["t02"]), ("vies_regime", fontes["t03"]),
                      ("extrapolacao_rf", fontes["t06"]), ("ar_amostra_ml", fontes["t07"]),
                      ("ancora_metricas", fontes["t01_ancora"]), ("ancora_dm", fontes["t02_ancora"])):
        reexibido = pd.DataFrame(dados[chave])[list(df.columns)]
        pd.testing.assert_frame_equal(reexibido.reset_index(drop=True), df.reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    assert set(dados["nomes"]) == set(MODELOS_P3)


def escrever_dados_js(dados: dict, destino: Path) -> Path:
    """Grava ``window.DADOS_CADERNO = {...};`` em ``destino`` (UTF-8, JSON compacto e determinístico)."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    corpo = json.dumps(dados, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    destino.write_text(
        "// Gerado por scripts/exportar_painel.py a partir de results/ e data/raw/. Não editar à mão.\n"
        f"window.DADOS_CADERNO = {corpo};\n",
        encoding="utf-8", newline="\n",
    )
    return destino


def copiar_figuras(raiz: Path = RAIZ, destino: Path | None = None) -> list[Path]:
    """Copia as 6 figuras de ``results/figures/`` para ``docs/figuras/`` (o GitHub Pages só serve ``docs/``)."""
    destino = raiz / PASTA_FIGURAS_PAINEL if destino is None else Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    copias = []
    for nome in ARQUIVOS_FIGURAS.values():
        copias.append(Path(shutil.copyfile(raiz / FIG / nome, destino / nome)))
    return copias


def exportar(raiz: Path = RAIZ, destino: Path | None = None, informar=print) -> dict:
    """Lê as fontes, monta e confere os dados, grava ``dados.js`` e copia as figuras; devolve os dados."""
    destino = raiz / DESTINO if destino is None else Path(destino)
    fontes = ler_fontes(raiz)
    dados = montar_dados(fontes, raiz)
    conferir_dados(dados, fontes, raiz)
    escrever_dados_js(dados, destino / ARQ_DADOS_JS.name)
    copiar_figuras(raiz, destino / PASTA_FIGURAS_PAINEL.name)
    informar(f"[gravado] {ARQ_DADOS_JS.as_posix()} e {len(ARQUIVOS_FIGURAS)} figuras em {PASTA_FIGURAS_PAINEL.as_posix()}/")
    return dados


if __name__ == "__main__":
    exportar()
