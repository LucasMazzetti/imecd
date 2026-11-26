"""Verificação independente de integridade e reprodutibilidade do repositório IMECD.

Uso, a partir da raiz do repositório:
    python verificar_resultados.py

Etapas executadas:
1. Confere o SHA-256 dos arquivos brutos em data/raw/ contra data/raw/SHA256SUMS.txt,
   contra results/semana10/SHA256SUMS.txt e contra o campo sha256_bruto dos metadados.
2. Confere a existência e o SHA-256 de notebooks/01_semana10_EDA_modelagem.ipynb.
3. Recalcula MAE, RMSE e a razão RMSE/ARIMA diretamente das 156 previsões de
   results/semana10/t05_previsoes_fora_da_amostra.csv e compara com t06_metricas_2013_2025.csv
   e com os valores de referência da Seção 3.1 do plano (tolerância < 5e-5).
4. Recalcula a estatística e o p-valor do teste de Diebold-Mariano (HLN, h = 1) e
   compara com results/semana10/t07_diebold_mariano.csv (tolerância < 5e-4).
5. Etapa 3 (a partir do WP-08): exige results/predictions/e3_previsoes.csv,
   results/tables/e3_t01_metricas.csv e results/tables/e3_t02_dm.csv juntos; valida as
   previsões (esquema da Seção 6.5, 144 por (janela, h, modelo), índices idênticos entre
   modelos) e recalcula aqui, sem o pacote imecd, todas as métricas (< 5e-5) e todos os
   DM, Holm e sensibilidades (< 5e-4, NaN == NaN), inclusive da âncora h = 1 2013–2025.

Imprime 'TUDO CONFERE' e encerra com código 0 se todas as verificações passarem;
em caso de falha, imprime o erro específico e encerra com código 1.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PASTA_RAIZ = Path(__file__).resolve().parent
PASTA_RAW = PASTA_RAIZ / "data" / "raw"
PASTA_S10 = PASTA_RAIZ / "results" / "semana10"

# Hash SHA-256 da cópia congelada do notebook da Semana 10 após a reexecução independente
# em Python 3.15 / correção da defasagem 4 (25/11/2026), além do hash do manifesto original.
HASH_NOTEBOOK_REEXECUCAO_S10 = (
    "91cdc7a323f54863be31a90f92972b75e0494c35e47608c002473cb592c49275"
)

REFERENCIAS_SEMANA10: dict[str, dict[str, float]] = {
    "Ingênuo": {"MAE": 0.2771, "RMSE": 0.3657, "RMSE_ARIMA": 1.1249},
    "ARIMA": {"MAE": 0.2431, "RMSE": 0.3251, "RMSE_ARIMA": 1.0000},
    "Ridge": {"MAE": 0.2424, "RMSE": 0.3253, "RMSE_ARIMA": 1.0005},
    "Random Forest": {"MAE": 0.2401, "RMSE": 0.3288, "RMSE_ARIMA": 1.0114},
}


def calcular_sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 em hexadecimal de um arquivo."""
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def ler_manifesto_sha256(caminho_manifesto: Path) -> dict[str, str]:
    """Lê um arquivo SHA256SUMS.txt e retorna um dicionário {caminho_relativo: hash}."""
    hashes: dict[str, str] = {}
    for linha in caminho_manifesto.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        esperado, nome = linha.split(maxsplit=1)
        hashes[nome.lstrip("*").strip()] = esperado.strip().lower()
    return hashes


def registrar_verificacao(condicao: bool, mensagem: str, falhas: list[str]) -> None:
    """Registra e imprime o resultado de uma verificação individual."""
    prefixo = "[ok]   " if condicao else "[FALHA] "
    print(prefixo + mensagem)
    if not condicao:
        falhas.append(mensagem)


def verificar_dados_brutos_e_notebook(pasta_raiz: Path, falhas: list[str]) -> None:
    """Confere os hashes SHA-256 de data/raw/ e do notebook congelado da Semana 10."""
    manifesto_raw = pasta_raiz / "data" / "raw" / "SHA256SUMS.txt"
    manifesto_s10 = pasta_raiz / "results" / "semana10" / "SHA256SUMS.txt"

    if not manifesto_raw.exists():
        registrar_verificacao(False, "Existência de data/raw/SHA256SUMS.txt", falhas)
        return
    if not manifesto_s10.exists():
        registrar_verificacao(
            False, "Existência de results/semana10/SHA256SUMS.txt", falhas
        )
        return

    hashes_raw = ler_manifesto_sha256(manifesto_raw)
    hashes_s10 = ler_manifesto_sha256(manifesto_s10)

    for nome_arq, hash_esperado in hashes_raw.items():
        arq = pasta_raiz / "data" / "raw" / Path(nome_arq).name
        ok_raw = arq.exists() and calcular_sha256(arq) == hash_esperado
        registrar_verificacao(
            ok_raw,
            f"SHA-256 de data/raw/{arq.name} confere com data/raw/SHA256SUMS.txt",
            falhas,
        )
        chave_s10 = f"data/raw/{arq.name}"
        if chave_s10 in hashes_s10:
            registrar_verificacao(
                hash_esperado == hashes_s10[chave_s10],
                f"SHA-256 de {chave_s10} confere com results/semana10/SHA256SUMS.txt",
                falhas,
            )

    caminho_meta = (
        pasta_raiz / "data" / "raw" / "ipca_sidra_t1737_metadata_20261017.json"
    )
    caminho_bruto = pasta_raiz / "data" / "raw" / "ipca_sidra_t1737_raw_20261017.json"
    if caminho_meta.exists() and caminho_bruto.exists():
        meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
        registrar_verificacao(
            calcular_sha256(caminho_bruto) == meta.get("sha256_bruto", "").lower(),
            "Extração bruta SIDRA 1737 idêntica ao campo sha256_bruto dos metadados",
            falhas,
        )
    else:
        registrar_verificacao(
            False, "Arquivos JSON brutos e metadados presentes em data/raw/", falhas
        )

    caminho_nb = pasta_raiz / "notebooks" / "01_semana10_EDA_modelagem.ipynb"
    hash_s10_nb = hashes_s10.get("IMECD_Semana10_EDA_Modelagem_IPCA.ipynb", "")
    nb_existe = caminho_nb.exists()
    registrar_verificacao(
        nb_existe,
        "Existência de notebooks/01_semana10_EDA_modelagem.ipynb",
        falhas,
    )
    if nb_existe:
        hash_nb_atual = calcular_sha256(caminho_nb)
        hashes_validos_nb = {hash_s10_nb, HASH_NOTEBOOK_REEXECUCAO_S10}
        registrar_verificacao(
            hash_nb_atual in hashes_validos_nb,
            "SHA-256 de notebooks/01_semana10_EDA_modelagem.ipynb confere com a referência congelada da Semana 10",
            falhas,
        )


def verificar_metricas_semana10(pasta_raiz: Path, falhas: list[str]) -> None:
    """Recalcula MAE, RMSE, razão RMSE/ARIMA e DM da Semana 10 e compara com as referências."""
    caminho_t05 = (
        pasta_raiz / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv"
    )
    caminho_t06 = pasta_raiz / "results" / "semana10" / "t06_metricas_2013_2025.csv"
    caminho_t07 = pasta_raiz / "results" / "semana10" / "t07_diebold_mariano.csv"

    if not (caminho_t05.exists() and caminho_t06.exists() and caminho_t07.exists()):
        registrar_verificacao(
            False,
            "Existência de t05, t06 e t07 em results/semana10/",
            falhas,
        )
        return

    prev = pd.read_csv(caminho_t05, index_col=0, parse_dates=True)
    t06 = pd.read_csv(caminho_t06, index_col=0)
    modelos = ["Ingênuo", "ARIMA", "Ridge", "Random Forest"]

    cond_amostra = (
        len(prev) == 156
        and str(prev.index.min())[:7] == "2013-01"
        and str(prev.index.max())[:7] == "2025-12"
    )
    registrar_verificacao(
        cond_amostra,
        "Semana 10: 156 previsões fora da amostra, alvos de 2013-01 a 2025-12",
        falhas,
    )

    erros = {m: prev["observado"] - prev[m] for m in modelos}
    maes: dict[str, float] = {}
    rmses: dict[str, float] = {}

    for m in modelos:
        maes[m] = float(erros[m].abs().mean())
        rmses[m] = float(np.sqrt((erros[m] ** 2).mean()))

    rmse_arima = rmses["ARIMA"]

    print("\nModelo          MAE (p.p.)  RMSE (p.p.)  RMSE/ARIMA")
    for m in modelos:
        mae = maes[m]
        rmse = rmses[m]
        razao_rmse = rmse / rmse_arima
        ref = REFERENCIAS_SEMANA10[m]
        print(f"{m:<15} {mae:10.4f} {rmse:12.4f} {razao_rmse:11.4f}")

        ok_t06 = (
            abs(mae - float(t06.loc[m, "MAE (p.p.)"])) < 5e-5
            and abs(rmse - float(t06.loc[m, "RMSE (p.p.)"])) < 5e-5
            and abs(razao_rmse - float(t06.loc[m, "RMSE / ARIMA"])) < 5e-5
        )
        ok_ref = (
            abs(mae - ref["MAE"]) < 5e-5
            and abs(rmse - ref["RMSE"]) < 5e-5
            and abs(razao_rmse - ref["RMSE_ARIMA"]) < 5e-5
        )
        registrar_verificacao(
            ok_t06 and ok_ref,
            f"MAE, RMSE e RMSE/ARIMA de {m} conferem com t06 e com a Seção 3.1 (< 5e-5)",
            falhas,
        )

    t07 = pd.read_csv(caminho_t07, index_col=[0, 1])
    print()
    for (modelo_a, modelo_b), linha in t07.iterrows():
        d = (erros[modelo_a] ** 2 - erros[modelo_b] ** 2).values
        n_obs = len(d)
        estat = (
            np.sqrt((n_obs - 1) / n_obs)
            * d.mean()
            / np.sqrt(((d - d.mean()) ** 2).mean() / n_obs)
        )
        p_val = float(2 * stats.t.sf(abs(estat), df=n_obs - 1))
        registrar_verificacao(
            abs(p_val - float(linha["p-valor (bilateral)"])) < 5e-4,
            f"DM {modelo_a} vs. {modelo_b}: p = {p_val:.4f}",
            falhas,
        )


def verificar_gancho_etapa3(pasta_raiz: Path, falhas: list[str]) -> None:
    """Valida as saídas da Etapa 3: previsões (WP-06/07) e tabelas de métricas e DM (WP-08), recalculadas aqui.

    - Sem nenhum arquivo da Etapa 3: apenas informa.
    - Com qualquer um deles: exige ``e3_previsoes.csv``, ``e3_t01_metricas.csv`` e
      ``e3_t02_dm.csv`` juntos; valida as previsões (``verificar_previsoes_etapa3``) e
      recalcula de forma independente, a partir das previsões, todas as linhas das duas
      tabelas (``verificar_tabelas_etapa3``).
    - Se a âncora ``e3_ancora_h1_2013_2025.csv`` existir, exige e recalcula
      ``e3_t01_ancora_h1.csv`` e ``e3_t02_ancora_h1.csv``.
    """
    arq_prev = pasta_raiz / "results" / "predictions" / "e3_previsoes.csv"
    arq_m = pasta_raiz / "results" / "tables" / "e3_t01_metricas.csv"
    arq_dm = pasta_raiz / "results" / "tables" / "e3_t02_dm.csv"
    arq_anc = pasta_raiz / "results" / "predictions" / "e3_ancora_h1_2013_2025.csv"
    arq_anc_m = pasta_raiz / "results" / "tables" / "e3_t01_ancora_h1.csv"
    arq_anc_dm = pasta_raiz / "results" / "tables" / "e3_t02_ancora_h1.csv"

    if not (arq_prev.exists() or arq_m.exists() or arq_dm.exists()):
        print(
            "\n[info] Gancho Etapa 3 (P3): arquivos e3_previsoes.csv, e3_t01_metricas.csv "
            "e e3_t02_dm.csv ainda não gerados (esperados a partir do WP-06/WP-08)."
        )
        return

    print()
    juntos = arq_prev.exists() and arq_m.exists() and arq_dm.exists()
    registrar_verificacao(
        juntos,
        "Etapa 3: presença conjunta de e3_previsoes.csv, e3_t01_metricas.csv e e3_t02_dm.csv",
        falhas,
    )
    if arq_prev.exists():
        verificar_previsoes_etapa3(arq_prev, falhas)
    if juntos:
        verificar_tabelas_etapa3(arq_prev, arq_m, arq_dm, "P3", falhas)
    if arq_anc.exists():
        ok_anc = arq_anc_m.exists() and arq_anc_dm.exists()
        registrar_verificacao(ok_anc, "Âncora h = 1: e3_t01_ancora_h1.csv e e3_t02_ancora_h1.csv presentes", falhas)
        if ok_anc:
            verificar_tabelas_etapa3(arq_anc, arq_anc_m, arq_anc_dm, "semana10", falhas)


COLUNAS_PREVISOES_E3 = [
    "protocolo",
    "janela",
    "h",
    "modelo",
    "origem_m_t",
    "alvo",
    "observado",
    "previsto",
    "erro",
    "n_treino",
    "parametros",
]
MODELOS_E3 = ["ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"]
HORIZONTES_E3 = [1, 2, 3, 6, 12]
JANELAS_E3 = ["expansiva", "deslizante96"]


def verificar_previsoes_etapa3(arq_prev: Path, falhas: list[str]) -> None:
    """Confere e3_previsoes.csv contra a Seção 6.5 e a regra 6.3.6, sem depender do pacote imecd.

    Exige: as 11 colunas da Seção 6.5 na ordem; ``protocolo`` = "P3"; janelas, horizontes
    e modelos válidos (Seção 6.4); para cada (janela, h, modelo), 144 linhas com alvos
    2014-01 a 2025-12 em ordem e sem repetição e ``alvo`` = ``origem_m_t`` + h; para cada
    (janela, h), origens, alvos e observados idênticos entre modelos; valores finitos e
    ``erro`` = ``observado`` − ``previsto`` (|diferença| ≤ 1e-12).
    """
    df = pd.read_csv(arq_prev, dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    registrar_verificacao(
        list(df.columns) == COLUNAS_PREVISOES_E3,
        "Etapa 3: e3_previsoes.csv com as 11 colunas da Seção 6.5, na ordem",
        falhas,
    )
    if list(df.columns) != COLUNAS_PREVISOES_E3 or df.empty:
        registrar_verificacao(not df.empty, "Etapa 3: e3_previsoes.csv não vazio", falhas)
        return

    registrar_verificacao(
        bool((df["protocolo"] == "P3").all()
             and df["janela"].isin(JANELAS_E3).all()
             and df["h"].isin(HORIZONTES_E3).all()
             and df["modelo"].isin(MODELOS_E3).all()),
        "Etapa 3: protocolo P3, janelas, horizontes e modelos válidos (Seções 6.4 e 6.5)",
        falhas,
    )
    numeros = df[["observado", "previsto", "erro"]].to_numpy(dtype=float)
    finitos = bool(np.isfinite(numeros).all())
    registrar_verificacao(finitos, "Etapa 3: observado, previsto e erro finitos", falhas)
    if finitos:
        dif = float(np.abs(df["erro"] - (df["observado"] - df["previsto"])).max())
        registrar_verificacao(dif <= 1e-12, f"Etapa 3: erro = observado − previsto (max|dif| = {dif:.1e})", falhas)

    alvos_esperados = [f"{d:%Y-%m}" for d in pd.date_range("2014-01-01", "2025-12-01", freq="MS")]
    problemas_n, problemas_idx = [], []
    for (janela, h), bloco in df.groupby(["janela", "h"], sort=False):
        referencia = None
        for modelo, g in bloco.groupby("modelo", sort=False):
            chave = f"{janela}/h={h}/{modelo}"
            origem = pd.to_datetime(g["origem_m_t"], format="%Y-%m")
            alvo = pd.to_datetime(g["alvo"], format="%Y-%m")
            passo = (alvo.dt.year - origem.dt.year) * 12 + alvo.dt.month - origem.dt.month
            if list(g["alvo"]) != alvos_esperados or not bool((passo == h).all()):
                problemas_n.append(chave)
            atual = (list(g["origem_m_t"]), list(g["alvo"]), g["observado"].to_list())
            if referencia is None:
                referencia = atual
            elif atual != referencia:
                problemas_idx.append(chave)
        print(f"[info] Etapa 3: {janela} h = {h}: {bloco['modelo'].nunique()} modelo(s) × {len(bloco) // max(bloco['modelo'].nunique(), 1)} previsões")
    registrar_verificacao(
        not problemas_n,
        "Etapa 3: 144 previsões por (janela, h, modelo), alvos 2014-01 a 2025-12 e alvo = origem + h"
        + (f" — divergências: {problemas_n}" if problemas_n else ""),
        falhas,
    )
    registrar_verificacao(
        not problemas_idx,
        "Etapa 3: origens, alvos e observados idênticos entre modelos em cada (janela, h) (regra 6.3.6)"
        + (f" — divergências: {problemas_idx}" if problemas_idx else ""),
        falhas,
    )


COLUNAS_METRICAS_E3 = ["janela", "h", "recorte", "modelo", "N", "MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]
COLUNAS_DM_E3 = [
    "janela", "h", "familia", "modelo_A", "modelo_B", "delta_perda", "dm_hln", "p_principal",
    "p_holm", "p_bartlett_hm1", "p_nw4", "p_perda_absoluta", "variancia_fallback",
]
# DEC-013: recortes (alvos inclusive) e tamanhos esperados
RECORTES_E3 = {
    "completo": (("2014-01", "2025-12"), None, 144),
    "2014-2016": (("2014-01", "2016-12"), None, 36),
    "2017-2019": (("2017-01", "2019-12"), None, 36),
    "2020-2022": (("2020-01", "2022-12"), None, 36),
    "2023-2025": (("2023-01", "2025-12"), None, 36),
    "sem_2020_2022": (("2014-01", "2025-12"), ("2020-01", "2022-12"), 108),
}
RECORTES_ANCORA_E3 = {"ancora_2013_2025": (("2013-01", "2025-12"), None, 156)}
# DEC-015: famílias (modelo A = candidato, modelo B = referência)
FAMILIAS_E3 = {
    "primaria": [("ridge", "ar_sazonal"), ("rf", "ar_sazonal")],
    "secundaria": [("media12", "ingenuo"), ("sazonal", "ingenuo"), ("ar_sazonal", "ingenuo"),
                   ("sarima", "ingenuo"), ("ridge", "ingenuo"), ("rf", "ingenuo"),
                   ("ridge", "sarima"), ("rf", "sarima"), ("ar_sazonal", "sarima")],
}
TOL_METRICAS_E3 = 5e-5
TOL_DM_E3 = 5e-4


def _dm_independente(d: np.ndarray, h: int, defasagens: int, pesos: str) -> tuple[float, float, bool]:
    """DM-HLN recalculado sem o pacote imecd: devolve (estatística, p-valor, usou_fallback).

    Autocovariâncias com divisor T (DEC-018). ``pesos="nenhum"``: γ0 + 2 Σ_{k≤L} γk, com
    fallback para Bartlett se ≤ 0 (DEC-015); ``pesos="bartlett"``: γ0 + 2 Σ (1 − k/(L+1)) γk.
    Diferencial nulo ou constante → (NaN, NaN, False) (DEC-018).
    """
    T = len(d)
    if np.all(d == 0) or np.ptp(d) <= 1e-15 * max(1.0, float(np.max(np.abs(d)))):
        return np.nan, np.nan, False
    u = d - d.mean()
    gama = [float(np.dot(u[k:], u[: T - k]) / T) for k in range(defasagens + 1)]
    bartlett = gama[0] + 2 * sum((1 - k / (defasagens + 1)) * gama[k] for k in range(1, defasagens + 1))
    fallback = False
    if pesos == "bartlett":
        var = bartlett
    else:
        var = gama[0] + 2 * sum(gama[1:])
        if var <= 0:
            var, fallback = bartlett, True
    if not np.isfinite(var) or var <= 0:
        return np.nan, np.nan, fallback
    fator = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    estat = fator * d.mean() / np.sqrt(var / T)
    return float(estat), float(2 * stats.t.sf(abs(estat), df=T - 1)), fallback


def _holm_independente(p: list[float]) -> list[float]:
    """Holm passo a passo descendente sobre os p-valores finitos; NaN permanece NaN (DEC-018)."""
    validos = sorted((v, i) for i, v in enumerate(p) if not np.isnan(v))
    m, acumulado, saida = len(validos), 0.0, [np.nan] * len(p)
    for ordem, (v, i) in enumerate(validos):
        acumulado = max(acumulado, (m - ordem) * v)
        saida[i] = min(1.0, acumulado)
    return saida


def _iguais(a: float, b: float, tol: float) -> bool:
    """Compara dois números com tolerância absoluta, tratando NaN == NaN como igual."""
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    return abs(a - b) < tol


def verificar_tabelas_etapa3(arq_prev: Path, arq_m: Path, arq_dm: Path, protocolo: str, falhas: list[str]) -> None:
    """Recalcula todas as linhas de métricas (< 5e-5) e de DM (< 5e-4) a partir das previsões e compara com as tabelas.

    ``protocolo="P3"``: 6 recortes da DEC-013 (420 linhas de métricas e 110 de DM para 2
    janelas × 5 h × 7 modelos). ``protocolo="semana10"``: âncora h = 1 2013–2025 (7 e 11
    linhas). Confere esquemas, contagens, N por recorte, famílias, valores, ``p_holm`` e
    ``variancia_fallback``, e informa quantos casos usaram o fallback de Bartlett.
    """
    rotulo = "Etapa 3" if protocolo == "P3" else "Âncora h = 1"
    recortes = RECORTES_E3 if protocolo == "P3" else RECORTES_ANCORA_E3
    prev = pd.read_csv(arq_prev, dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    tm = pd.read_csv(arq_m, dtype={"recorte": str})
    td = pd.read_csv(arq_dm)
    ok_esq = list(tm.columns) == COLUNAS_METRICAS_E3 and list(td.columns) == COLUNAS_DM_E3
    registrar_verificacao(ok_esq, f"{rotulo}: colunas de métricas e DM conforme Seção 6.5", falhas)
    if not ok_esq or not (prev["protocolo"] == protocolo).all():
        registrar_verificacao(False, f"{rotulo}: protocolo {protocolo!r} nas previsões", falhas)
        return

    combinacoes = prev[["janela", "h"]].drop_duplicates().itertuples(index=False)
    combinacoes = sorted(combinacoes, key=lambda c: (JANELAS_E3.index(c.janela), c.h))
    n_modelos = prev["modelo"].nunique()
    esperado_m = len(combinacoes) * len(recortes) * n_modelos
    esperado_dm = len(combinacoes) * sum(len(p) for p in FAMILIAS_E3.values())
    registrar_verificacao(
        len(tm) == esperado_m and len(td) == esperado_dm,
        f"{rotulo}: {len(tm)} linhas de métricas (esperadas {esperado_m}) e {len(td)} de DM (esperadas {esperado_dm})",
        falhas,
    )

    dif_m, ruins_m, dif_dm, ruins_dm, n_fallback = 0.0, [], 0.0, [], 0
    tm_idx = tm.set_index(["janela", "h", "recorte", "modelo"])
    td_idx = td.set_index(["janela", "h", "familia", "modelo_A", "modelo_B"])
    for c in combinacoes:
        bloco = prev[(prev["janela"] == c.janela) & (prev["h"] == c.h)]
        erros = {m: g.set_index("alvo")["erro"] for m, g in bloco.groupby("modelo")}
        alvos = next(iter(erros.values())).index
        if any(not e.index.equals(alvos) for e in erros.values()):
            ruins_m.append(f"{c.janela}/h={c.h}: alvos diferentes entre modelos")
            continue
        for recorte, ((ini, fim), excl, n_esp) in recortes.items():
            dentro = (alvos >= ini) & (alvos <= fim)
            if excl is not None:
                dentro &= ~((alvos >= excl[0]) & (alvos <= excl[1]))
            if int(dentro.sum()) != n_esp:
                ruins_m.append(f"{c.janela}/h={c.h}/{recorte}: N = {int(dentro.sum())}")
                continue
            ref = erros["ar_sazonal"][dentro].to_numpy()
            mae_ar, rmse_ar = np.abs(ref).mean(), np.sqrt((ref ** 2).mean())
            for m, e in erros.items():
                v = e[dentro].to_numpy()
                calc = {"MAE": np.abs(v).mean(), "RMSE": np.sqrt((v ** 2).mean()), "vies": v.mean()}
                calc["RMSE_rel_ar"], calc["MAE_rel_ar"] = calc["RMSE"] / rmse_ar, calc["MAE"] / mae_ar
                chave = (c.janela, c.h, recorte, m)
                if chave not in tm_idx.index or int(tm_idx.loc[chave, "N"]) != n_esp:
                    ruins_m.append(f"{chave}: ausente ou N divergente")
                    continue
                for col, val in calc.items():
                    d_abs = abs(float(tm_idx.loc[chave, col]) - float(val))
                    dif_m = max(dif_m, d_abs)
                    if not d_abs < TOL_METRICAS_E3:
                        ruins_m.append(f"{chave}/{col}")
        for familia, pares in FAMILIAS_E3.items():
            p_princ = []
            linhas = []
            for a, b in pares:
                ea, eb = erros[a].to_numpy(), erros[b].to_numpy()
                d_quad, d_abs = ea ** 2 - eb ** 2, np.abs(ea) - np.abs(eb)
                L, T = c.h - 1, len(d_quad)
                nw = int(np.floor(4 * (T / 100) ** (2 / 9)))
                est, p, fb = _dm_independente(d_quad, c.h, L, "nenhum")
                calc = {
                    "delta_perda": float(d_quad.mean()), "dm_hln": est, "p_principal": p,
                    "p_bartlett_hm1": _dm_independente(d_quad, c.h, L, "bartlett")[1],
                    "p_nw4": _dm_independente(d_quad, c.h, nw, "bartlett")[1],
                    "p_perda_absoluta": _dm_independente(d_abs, c.h, L, "nenhum")[1],
                }
                p_princ.append(p)
                linhas.append(((c.janela, c.h, familia, a, b), calc, fb))
            for (chave, calc, fb), ph in zip(linhas, _holm_independente(p_princ)):
                calc["p_holm"] = ph
                if chave not in td_idx.index:
                    ruins_dm.append(f"{chave}: ausente")
                    continue
                linha = td_idx.loc[chave]
                for col, val in calc.items():
                    tab = float(linha[col])
                    if not _iguais(tab, float(val), TOL_DM_E3):
                        ruins_dm.append(f"{chave}/{col}")
                    elif not (np.isnan(tab) or np.isnan(val)):
                        dif_dm = max(dif_dm, abs(tab - float(val)))
                if str(linha["variancia_fallback"]).strip().lower() not in ("true", "false") or (
                    str(linha["variancia_fallback"]).strip().lower() == "true"
                ) != fb:
                    ruins_dm.append(f"{chave}/variancia_fallback")
                n_fallback += int(fb)
    registrar_verificacao(
        not ruins_m,
        f"{rotulo}: métricas recalculadas das previsões conferem (< 5e-5; max|dif| = {dif_m:.1e})"
        + (f" — divergências: {ruins_m[:10]}" if ruins_m else ""),
        falhas,
    )
    registrar_verificacao(
        not ruins_dm,
        f"{rotulo}: DM, Holm e sensibilidades recalculados conferem (< 5e-4; max|dif| = {dif_dm:.1e}; NaN preservado)"
        + (f" — divergências: {ruins_dm[:10]}" if ruins_dm else ""),
        falhas,
    )
    n_nan = int(td["p_principal"].isna().sum())
    print(f"[info] {rotulo}: variancia_fallback == True em {n_fallback} de {len(td)} comparações; "
          f"{n_nan} comparação(ões) não aplicável(is) (p = NaN, DEC-018)")


def main() -> int:
    """Executa todas as verificações do repositório e retorna o código de saída."""
    falhas: list[str] = []
    verificar_dados_brutos_e_notebook(PASTA_RAIZ, falhas)
    verificar_metricas_semana10(PASTA_RAIZ, falhas)
    verificar_gancho_etapa3(PASTA_RAIZ, falhas)

    if not falhas:
        print("\nResultado: TUDO CONFERE")
        return 0

    print(f"\nResultado: FALHA ({len(falhas)} divergência(s) encontrada(s)):")
    for erro in falhas:
        print(f" - {erro}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
