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
5. Valida results/predictions/e3_previsoes.csv quando existir (WP-06 em diante: esquema
   da Seção 6.5, 144 previsões por (janela, h, modelo), índices idênticos entre modelos)
   e exige results/tables/e3_t01_metricas.csv e e3_t02_dm.csv juntos com as previsões
   quando qualquer tabela existir (WP-08 em diante).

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
    """Valida as saídas da Etapa 3 que já existirem (previsões a partir do WP-06; tabelas a partir do WP-08).

    - Sem nenhum arquivo da Etapa 3: apenas informa.
    - ``e3_previsoes.csv`` sozinho é um estado legítimo (WP-06/WP-07, antes do WP-08): é
      validado por ``verificar_previsoes_etapa3``.
    - Se ``e3_t01_metricas.csv`` ou ``e3_t02_dm.csv`` existir, exige os três arquivos juntos
      (as tabelas dependem das previsões).
    """
    arq_prev = pasta_raiz / "results" / "predictions" / "e3_previsoes.csv"
    arq_m = pasta_raiz / "results" / "tables" / "e3_t01_metricas.csv"
    arq_dm = pasta_raiz / "results" / "tables" / "e3_t02_dm.csv"

    if not (arq_prev.exists() or arq_m.exists() or arq_dm.exists()):
        print(
            "\n[info] Gancho Etapa 3 (P3): arquivos e3_previsoes.csv, e3_t01_metricas.csv "
            "e e3_t02_dm.csv ainda não gerados (esperados a partir do WP-06/WP-08)."
        )
        return

    print()
    if arq_m.exists() or arq_dm.exists():
        registrar_verificacao(
            arq_prev.exists() and arq_m.exists() and arq_dm.exists(),
            "Etapa 3: presença conjunta de e3_previsoes.csv, e3_t01_metricas.csv e e3_t02_dm.csv",
            falhas,
        )
    else:
        print(
            "[info] Etapa 3: e3_previsoes.csv presente; e3_t01_metricas.csv e e3_t02_dm.csv "
            "ainda não gerados (esperados a partir do WP-08)."
        )
    if arq_prev.exists():
        verificar_previsoes_etapa3(arq_prev, falhas)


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
