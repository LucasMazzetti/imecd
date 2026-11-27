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
   modelos, grade completa de 2 janelas × 5 h × 7 modelos, n_treino inteiro e parametros
   em JSON válido) e recalcula aqui, sem o pacote imecd, todas as métricas (< 5e-5) e todos
   os DM, Holm e sensibilidades (< 5e-4, NaN == NaN). A âncora h = 1 2013–2025 é um grupo
   próprio de três arquivos que precisam existir juntos e passam pelos mesmos controles.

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
    """Valida as saídas da Etapa 3 por grupo de arquivos, recalculando as tabelas a partir das previsões.

    - Grupo principal (P3): ``e3_previsoes.csv``, ``e3_t01_metricas.csv`` e ``e3_t02_dm.csv``.
      Sem nenhum deles, apenas informa; com qualquer um, exige os três e a grade completa
      (2 janelas × 5 h × 7 modelos; 420 linhas de métricas; 110 de DM).
    - Grupo da âncora (h = 1, 2013–2025): ``e3_ancora_h1_2013_2025.csv``,
      ``e3_t01_ancora_h1.csv`` e ``e3_t02_ancora_h1.csv``. Com qualquer um, exige os três
      (uma tabela da âncora sem as previsões da âncora é falha) e aplica os mesmos
      controles (7 linhas de métricas, 11 de DM, recálculo independente).
    """
    grupos = {
        "P3": (
            pasta_raiz / "results" / "predictions" / "e3_previsoes.csv",
            pasta_raiz / "results" / "tables" / "e3_t01_metricas.csv",
            pasta_raiz / "results" / "tables" / "e3_t02_dm.csv",
        ),
        "semana10": (
            pasta_raiz / "results" / "predictions" / "e3_ancora_h1_2013_2025.csv",
            pasta_raiz / "results" / "tables" / "e3_t01_ancora_h1.csv",
            pasta_raiz / "results" / "tables" / "e3_t02_ancora_h1.csv",
        ),
    }
    if not any(a.exists() for arqs in grupos.values() for a in arqs):
        print(
            "\n[info] Gancho Etapa 3 (P3): arquivos e3_previsoes.csv, e3_t01_metricas.csv "
            "e e3_t02_dm.csv ainda não gerados (esperados a partir do WP-06/WP-08)."
        )
        return
    print()
    for protocolo, (arq_prev, arq_m, arq_dm) in grupos.items():
        if not (arq_prev.exists() or arq_m.exists() or arq_dm.exists()):
            continue
        rotulo = GRADES_E3[protocolo]["rotulo"]
        juntos = arq_prev.exists() and arq_m.exists() and arq_dm.exists()
        registrar_verificacao(
            juntos,
            f"{rotulo}: presença conjunta de {arq_prev.name}, {arq_m.name} e {arq_dm.name}"
            + ("" if juntos else " — ausente(s): " + ", ".join(a.name for a in (arq_prev, arq_m, arq_dm) if not a.exists())),
            falhas,
        )
        previsoes_ok = verificar_previsoes_etapa3(arq_prev, falhas, protocolo) if arq_prev.exists() else False
        if juntos:
            verificar_tabelas_etapa3(arq_prev, arq_m, arq_dm, protocolo, falhas, recalcular=previsoes_ok)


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
# chaves obrigatórias do JSON da coluna parametros, por modelo (Seção 6.5; ingenuo = "{}")
CHAVES_PARAMETROS_E3 = {
    "ingenuo": set(),
    "media12": {"janela_media"},
    "sazonal": {"defasagem_sazonal"},
    "ar_sazonal": {"p", "sazonal"},
    "sarima": {"order", "seasonal_order", "fallback", "convergiu"},
    "ridge": {"alpha"},
    "rf": {"max_features", "min_samples_leaf"},
}


def _alvos_mensais(inicio: str, fim: str) -> list[str]:
    """Lista de meses "AAAA-MM" de ``inicio`` a ``fim``, inclusive."""
    return [f"{d:%Y-%m}" for d in pd.date_range(f"{inicio}-01", f"{fim}-01", freq="MS")]


def _parametros_validos(texto, modelo: str) -> bool:
    """Indica se ``parametros`` é um JSON de objeto não vazio como texto e com as chaves exigidas do modelo."""
    if not isinstance(texto, str) or not texto.strip():
        return False
    try:
        valor = json.loads(texto)
    except ValueError:
        return False
    return isinstance(valor, dict) and set(valor) == CHAVES_PARAMETROS_E3.get(modelo, {None})


def verificar_previsoes_etapa3(arq_prev: Path, falhas: list[str], protocolo: str = "P3") -> bool:
    """Confere um arquivo de previsões da Etapa 3 contra a Seção 6.5 e a regra 6.3.6, sem depender do pacote imecd.

    ``protocolo="P3"`` (``e3_previsoes.csv``): grade completa de 2 janelas × 5 h × 7 modelos,
    144 alvos 2014-01 a 2025-12 por combinação. ``protocolo="semana10"`` (âncora): janela
    expansiva, h = 1, 7 modelos, 156 alvos 2013-01 a 2025-12. Em ambos exige: as 11 colunas
    na ordem; rótulo de protocolo; nenhuma combinação ausente, extra ou duplicada; ``alvo`` =
    ``origem_m_t`` + h; origens, alvos e observados idênticos entre modelos de cada
    (janela, h); valores finitos; ``erro`` = ``observado`` − ``previsto`` (≤ 1e-12);
    ``n_treino`` inteiro, não nulo e positivo; ``parametros`` JSON válido com as chaves do
    modelo. Devolve ``True`` se tudo conferiu.
    """
    grade = GRADES_E3[protocolo]
    rotulo, nome = grade["rotulo"], arq_prev.name
    n_falhas = len(falhas)
    df = pd.read_csv(arq_prev, dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    colunas_ok = list(df.columns) == COLUNAS_PREVISOES_E3 and not df.empty
    registrar_verificacao(colunas_ok, f"{rotulo}: {nome} não vazio e com as 11 colunas da Seção 6.5, na ordem", falhas)
    if not colunas_ok:
        return False

    esperadas = {(j, h, m) for j in grade["janelas"] for h in grade["horizontes"] for m in MODELOS_E3}
    presentes = set(df[["janela", "h", "modelo"]].drop_duplicates().itertuples(index=False, name=None))
    faltando, extras = sorted(esperadas - presentes), sorted(presentes - esperadas)
    registrar_verificacao(
        bool((df["protocolo"] == protocolo).all()) and not faltando and not extras,
        f"{rotulo}: protocolo {protocolo!r} e grade completa de {len(grade['janelas'])} janela(s) × "
        f"{len(grade['horizontes'])} h × {len(MODELOS_E3)} modelos"
        + (f" — faltando: {faltando[:8]}" if faltando else "") + (f" — extras: {extras[:8]}" if extras else ""),
        falhas,
    )
    numeros = df[["observado", "previsto", "erro"]].to_numpy(dtype=float)
    finitos = bool(np.isfinite(numeros).all())
    registrar_verificacao(finitos, f"{rotulo}: observado, previsto e erro finitos", falhas)
    if finitos:
        dif = float(np.abs(df["erro"] - (df["observado"] - df["previsto"])).max())
        registrar_verificacao(dif <= 1e-12, f"{rotulo}: erro = observado − previsto (max|dif| = {dif:.1e})", falhas)
    n_treino_ok = bool(
        pd.api.types.is_integer_dtype(df["n_treino"]) and df["n_treino"].notna().all() and (df["n_treino"] > 0).all()
    )
    registrar_verificacao(n_treino_ok, f"{rotulo}: n_treino inteiro, não nulo e positivo", falhas)
    invalidos = [
        f"{r.janela}/h={r.h}/{r.modelo}/{r.alvo}"
        for r in df.itertuples(index=False)
        if not _parametros_validos(r.parametros, r.modelo)
    ]
    registrar_verificacao(
        not invalidos,
        f"{rotulo}: parametros em JSON válido com as chaves de cada modelo"
        + (f" — inválidos: {len(invalidos)} (ex.: {invalidos[:3]})" if invalidos else ""),
        falhas,
    )

    alvos_esperados = _alvos_mensais(*grade["alvos"])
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
        print(f"[info] {rotulo}: {janela} h = {h}: {bloco['modelo'].nunique()} modelo(s) × "
              f"{len(bloco) // max(bloco['modelo'].nunique(), 1)} previsões")
    registrar_verificacao(
        not problemas_n,
        f"{rotulo}: {grade['n']} previsões por (janela, h, modelo), alvos {grade['alvos'][0]} a "
        f"{grade['alvos'][1]} e alvo = origem + h" + (f" — divergências: {problemas_n}" if problemas_n else ""),
        falhas,
    )
    registrar_verificacao(
        not problemas_idx,
        f"{rotulo}: origens, alvos e observados idênticos entre modelos em cada (janela, h) (regra 6.3.6)"
        + (f" — divergências: {problemas_idx}" if problemas_idx else ""),
        falhas,
    )
    return len(falhas) == n_falhas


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
# grade esperada de cada grupo de arquivos (independente do conteúdo dos arquivos)
GRADES_E3 = {
    "P3": {"rotulo": "Etapa 3", "janelas": JANELAS_E3, "horizontes": HORIZONTES_E3,
           "alvos": ("2014-01", "2025-12"), "n": 144, "recortes": RECORTES_E3},
    "semana10": {"rotulo": "Âncora h = 1", "janelas": ["expansiva"], "horizontes": [1],
                 "alvos": ("2013-01", "2025-12"), "n": 156, "recortes": RECORTES_ANCORA_E3},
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


def verificar_tabelas_etapa3(
    arq_prev: Path, arq_m: Path, arq_dm: Path, protocolo: str, falhas: list[str], recalcular: bool = True
) -> None:
    """Recalcula todas as linhas de métricas (< 5e-5) e de DM (< 5e-4) a partir das previsões e compara com as tabelas.

    A grade esperada vem de ``GRADES_E3`` (nunca do conteúdo dos arquivos): ``"P3"`` = 2
    janelas × 5 h × 6 recortes × 7 modelos (420 linhas de métricas) e 2 × 5 × 11
    comparações (110 de DM); ``"semana10"`` = âncora h = 1 2013–2025 (7 e 11 linhas).
    Exige exatamente essas chaves (sem ausentes, extras ou duplicadas), N por recorte,
    valores, ``p_holm`` e ``variancia_fallback``; informa quantos casos usaram o fallback
    de Bartlett. Esquema e grade das tabelas são sempre conferidos; com
    ``recalcular=False`` (previsões inválidas em ``verificar_previsoes_etapa3``) o recálculo
    numérico não é feito e isso é registrado como falha.
    """
    grade = GRADES_E3[protocolo]
    rotulo, recortes = grade["rotulo"], grade["recortes"]
    prev = pd.read_csv(arq_prev, dtype={"origem_m_t": str, "alvo": str, "parametros": str})
    tm = pd.read_csv(arq_m, dtype={"recorte": str})
    td = pd.read_csv(arq_dm)
    ok_esq = list(tm.columns) == COLUNAS_METRICAS_E3 and list(td.columns) == COLUNAS_DM_E3
    registrar_verificacao(ok_esq, f"{rotulo}: colunas de métricas e DM conforme Seção 6.5", falhas)
    if not ok_esq:
        return

    combinacoes = [(j, h) for j in grade["janelas"] for h in grade["horizontes"]]
    chaves_m = {(j, h, r, m) for j, h in combinacoes for r in recortes for m in MODELOS_E3}
    chaves_dm = {(j, h, f, a, b) for j, h in combinacoes for f, pares in FAMILIAS_E3.items() for a, b in pares}
    lidas_m = list(tm[["janela", "h", "recorte", "modelo"]].itertuples(index=False, name=None))
    lidas_dm = list(td[["janela", "h", "familia", "modelo_A", "modelo_B"]].itertuples(index=False, name=None))
    completo_m = set(lidas_m) == chaves_m and len(lidas_m) == len(chaves_m)
    completo_dm = set(lidas_dm) == chaves_dm and len(lidas_dm) == len(chaves_dm)
    registrar_verificacao(
        completo_m and completo_dm,
        f"{rotulo}: grade completa — {len(tm)} linhas de métricas (esperadas {len(chaves_m)}) e "
        f"{len(td)} de DM (esperadas {len(chaves_dm)}), sem ausentes, extras ou duplicadas"
        + (f" — métricas ausentes: {sorted(chaves_m - set(lidas_m))[:5]}" if chaves_m - set(lidas_m) else "")
        + (f" — DM ausentes: {sorted(chaves_dm - set(lidas_dm))[:5]}" if chaves_dm - set(lidas_dm) else ""),
        falhas,
    )
    if not recalcular:
        registrar_verificacao(False, f"{rotulo}: tabelas não recalculadas porque as previsões são inválidas", falhas)
        return
    if not (completo_m and completo_dm):
        return

    dif_m, ruins_m, dif_dm, ruins_dm, n_fallback = 0.0, [], 0.0, [], 0
    tm_idx = tm.set_index(["janela", "h", "recorte", "modelo"])
    td_idx = td.set_index(["janela", "h", "familia", "modelo_A", "modelo_B"])
    for janela, h in combinacoes:
        bloco = prev[(prev["janela"] == janela) & (prev["h"] == h)]
        erros = {m: g.set_index("alvo")["erro"] for m, g in bloco.groupby("modelo")}
        if set(erros) != set(MODELOS_E3):
            ruins_m.append(f"{janela}/h={h}: modelos ausentes nas previsões")
            continue
        alvos = erros[MODELOS_E3[0]].index
        if any(not e.index.equals(alvos) for e in erros.values()):
            ruins_m.append(f"{janela}/h={h}: alvos diferentes entre modelos")
            continue
        for recorte, ((ini, fim), excl, n_esp) in recortes.items():
            dentro = (alvos >= ini) & (alvos <= fim)
            if excl is not None:
                dentro &= ~((alvos >= excl[0]) & (alvos <= excl[1]))
            if int(dentro.sum()) != n_esp:
                ruins_m.append(f"{janela}/h={h}/{recorte}: N = {int(dentro.sum())}")
                continue
            ref = erros["ar_sazonal"][dentro].to_numpy()
            mae_ar, rmse_ar = np.abs(ref).mean(), np.sqrt((ref ** 2).mean())
            for m, e in erros.items():
                v = e[dentro].to_numpy()
                calc = {"MAE": np.abs(v).mean(), "RMSE": np.sqrt((v ** 2).mean()), "vies": v.mean()}
                calc["RMSE_rel_ar"], calc["MAE_rel_ar"] = calc["RMSE"] / rmse_ar, calc["MAE"] / mae_ar
                chave = (janela, h, recorte, m)
                if int(tm_idx.loc[chave, "N"]) != n_esp:
                    ruins_m.append(f"{chave}: N divergente")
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
                L, T = h - 1, len(d_quad)
                nw = int(np.floor(4 * (T / 100) ** (2 / 9)))
                est, p, fb = _dm_independente(d_quad, h, L, "nenhum")
                calc = {
                    "delta_perda": float(d_quad.mean()), "dm_hln": est, "p_principal": p,
                    "p_bartlett_hm1": _dm_independente(d_quad, h, L, "bartlett")[1],
                    "p_nw4": _dm_independente(d_quad, h, nw, "bartlett")[1],
                    "p_perda_absoluta": _dm_independente(d_abs, h, L, "nenhum")[1],
                }
                p_princ.append(p)
                linhas.append(((janela, h, familia, a, b), calc, fb))
            for (chave, calc, fb), ph in zip(linhas, _holm_independente(p_princ)):
                calc["p_holm"] = ph
                linha = td_idx.loc[chave]
                for col, val in calc.items():
                    tab = float(linha[col])
                    if not _iguais(tab, float(val), TOL_DM_E3):
                        ruins_dm.append(f"{chave}/{col}")
                    elif not (np.isnan(tab) or np.isnan(val)):
                        dif_dm = max(dif_dm, abs(tab - float(val)))
                texto_fb = str(linha["variancia_fallback"]).strip().lower()
                if texto_fb not in ("true", "false") or (texto_fb == "true") != fb:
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
