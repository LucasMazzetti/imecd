"""Executor da Etapa 3 (protocolo P3) com cache por (janela, h, modelo) — WP-06.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\rodar_etapa3.py --janela expansiva --h 1 2 3 6 12

Opções:

- ``--janela expansiva|deslizante96`` (padrão ``expansiva``);
- ``--h`` um ou mais de 1 2 3 6 12 (padrão: todos);
- ``--modelos`` um ou mais dos 7 nomes da Seção 6.4 (padrão: todos);
- ``--com-ancora`` (padrão) / ``--sem-ancora``: âncora com a Semana 10;
- ``--recalcular``: ignora o cache e recalcula tudo o que foi pedido.

Recortes (nunca misturados):

- **Principal (P3):** alvos 2014-01 a 2025-12, N = 144 por (janela, h, modelo), rótulo
  ``protocolo = "P3"``, gravado em ``results/predictions/e3_previsoes.csv``.
- **Âncora com a Semana 10:** só h = 1 e janela ``expansiva``, alvos 2013-01 a 2025-12,
  N = 156 por modelo, executada no modo de compatibilidade ``semana10`` dos módulos
  (``TimeSeriesSplit(5)`` no ML, como na Etapa 2), rótulo ``protocolo = "semana10"``,
  gravada à parte em ``results/predictions/e3_ancora_h1_2013_2025.csv``. Só roda quando
  ``--janela expansiva``, 1 está em ``--h`` e ``--sem-ancora`` não foi passado.

Cache: cada (protocolo, janela, h, modelo) é gravado em
``results/predictions/.cache_p3/`` como CSV + manifesto JSON. O manifesto guarda o
SHA-256 da configuração (dados brutos, regras do protocolo, grades, sementes, número de
árvores, código-fonte dos módulos usados e versões das bibliotecas) e do próprio CSV. Se
os dois conferem, o resultado é reaproveitado; qualquer mudança invalida e recalcula.
Os arquivos consolidados são montados só a partir de caches válidos para a
configuração atual (nunca de linhas antigas de outra configuração).

Também grava ``results/predictions/e3_log_execucao.csv`` (tempo de cálculo, origem do
resultado e diagnósticos de fallback e convergência do ``sarima``). Não calcula
métricas nem testes (WP-08).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import statsmodels  # noqa: E402

import imecd  # noqa: E402
import imecd.atributos as atributos  # noqa: E402
import imecd.benchmarks as benchmarks  # noqa: E402
import imecd.dados as dados  # noqa: E402
import imecd.econometria as econometria  # noqa: E402
import imecd.ml as ml  # noqa: E402
import imecd.protocolo as protocolo  # noqa: E402

VERSAO_EXECUTOR = "wp06-v1"
MODELOS = ("ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf")  # Seção 6.4
MODELOS_BENCHMARK = ("ingenuo", "media12", "sazonal")
MODELOS_ECONOMETRIA = ("ar_sazonal", "sarima")
MODELOS_ML = ("ridge", "rf")

PASTA_PREVISOES = Path("results") / "predictions"
PASTA_CACHE = PASTA_PREVISOES / ".cache_p3"
ARQ_PREVISOES = PASTA_PREVISOES / "e3_previsoes.csv"
ARQ_ANCORA = PASTA_PREVISOES / "e3_ancora_h1_2013_2025.csv"
ARQ_LOG = PASTA_PREVISOES / "e3_log_execucao.csv"

MODULO_DO_MODELO = {
    **{m: "benchmarks.py" for m in MODELOS_BENCHMARK},
    **{m: "econometria.py" for m in MODELOS_ECONOMETRIA},
    **{m: "ml.py" for m in MODELOS_ML},
}
DTYPES_CSV = {"protocolo": str, "janela": str, "h": int, "modelo": str, "origem_m_t": str,
              "alvo": str, "n_treino": int, "parametros": str}
COLUNAS_LOG = ["protocolo", "janela", "h", "modelo", "situacao", "segundos_calculo",
               "horizontes_calculados_juntos", "n_linhas", "n_fallbacks", "n_nao_convergidas",
               "n_avisos_convergencia", "hash_configuracao"]
TOLERANCIA_ERRO = 1e-12


# ============================================================================ configuração
def _sha256_bytes(conteudo: bytes) -> str:
    """SHA-256 em hexadecimal de um conteúdo binário."""
    return hashlib.sha256(conteudo).hexdigest()


def _sha256_codigo(caminho: Path) -> str:
    """SHA-256 de um arquivo de código com finais de linha normalizados (CRLF e LF dão o mesmo hash)."""
    return _sha256_bytes(caminho.read_bytes().replace(b"\r\n", b"\n"))


def configuracao_modelo(modelo: str) -> dict:
    """Parâmetros fixos do modelo que entram no hash (grades, sementes, árvores, ordens do SARIMA)."""
    if modelo in MODELOS_BENCHMARK:
        return {"parametros": benchmarks.PARAMETROS_BENCHMARK[modelo]}
    if modelo == "ar_sazonal":
        return {"p_max": econometria.P_MAX_AR, "hold_back": econometria.P_MAX_AR, "trend": "c"}
    if modelo == "sarima":
        return {
            "grade": econometria.GRADE_SARIMA,
            "ordem_fallback": econometria.ORDEM_FALLBACK,
            "maxiter_grade": econometria.MAXITER_GRADE,
            "maxiter_fallback": econometria.MAXITER_FALLBACK,
            "passos_validacao": econometria.PASSOS_VALIDACAO,
            "limite_abs_previsao": econometria.LIMITE_ABS_PREVISAO,
            "min_obs": econometria.MIN_OBS_SARIMA,
            "periodo_selecao": econometria.PERIODO_SELECAO_SARIMA,
        }
    if modelo == "ridge":
        return {"grade_alpha": [float(a) for a in ml.GRADE_ALPHA_RIDGE], "semente": ml.SEMENTE}
    if modelo == "rf":
        return {
            "grade": ml.GRADE_RF,
            "n_arvores_busca": ml.N_ARVORES_RF_BUSCA,
            "n_arvores_final": ml.N_ARVORES_RF,
            "periodo_busca": ml.PERIODO_BUSCA_RF,
            "semente": ml.SEMENTE,
        }
    raise ValueError(f"Modelo desconhecido: {modelo!r}; use um de {MODELOS}.")


def configuracao(raiz: Path, modo: str, janela: str, h: int, modelo: str) -> dict:
    """Monta a configuração completa de um (modo, janela, h, modelo) para o hash do cache.

    Inclui: SHA-256 dos arquivos brutos do IPCA; modo, janela, h e modelo; regras do
    protocolo (amostra, alvos, W = 96, treino do ML, validação interna, atributos e
    esquema da Seção 6.5); parâmetros do modelo; SHA-256 do código de ``dados``,
    ``atributos``, ``protocolo``, do módulo do modelo e deste próprio script; versões de
    Python e bibliotecas.
    """
    pasta_src = Path(imecd.__file__).resolve().parent
    modulos = ["dados.py", "atributos.py", "protocolo.py", MODULO_DO_MODELO[modelo]]
    return {
        "versao_executor": VERSAO_EXECUTOR,
        "dados": {
            "sha256_bruto": _sha256_bytes((raiz / dados.ARQ_BRUTO).read_bytes()),
            "sha256_metadados": _sha256_bytes((raiz / dados.ARQ_META).read_bytes()),
        },
        "tarefa": {"modo": modo, "janela": janela, "h": int(h), "modelo": modelo},
        "protocolo": {
            "inicio_amostra": f"{protocolo.INICIO_AMOSTRA:%Y-%m}",
            "fim_amostra": f"{protocolo.FIM_AMOSTRA:%Y-%m}",
            "primeiro_alvo": f"{protocolo.PRIMEIRO_ALVO[modo]:%Y-%m}",
            "n_alvos": protocolo.N_ALVOS[modo],
            "w_deslizante": protocolo.W_DESLIZANTE,
            "primeira_linha_ml": f"{protocolo.PRIMEIRA_LINHA_ML:%Y-%m}",
            "n_dobras_p3": protocolo.N_DOBRAS_P3,
            "n_dobras_semana10": protocolo.N_DOBRAS_SEMANA10,
            "tamanho_validacao_p3": protocolo.TAMANHO_VALIDACAO_P3,
            "min_subtreino_p3": protocolo.MIN_SUBTREINO_P3,
            "atributos": list(atributos.ATRIBUTOS),
            "colunas_previsoes": list(protocolo.COLUNAS_PREVISOES),
        },
        "modelo": configuracao_modelo(modelo),
        "codigo": {
            **{m: _sha256_codigo(pasta_src / m) for m in modulos},
            "scripts/rodar_etapa3.py": _sha256_codigo(Path(__file__).resolve()),
        },
        "ambiente": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def hash_configuracao(config: dict) -> str:
    """SHA-256 determinístico de uma configuração (JSON com chaves ordenadas)."""
    texto = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=True)
    return _sha256_bytes(texto.encode("utf-8"))


# ================================================================================ cache
def _nome_base(modo: str, janela: str, h: int, modelo: str) -> str:
    """Nome-base dos arquivos de cache de um (modo, janela, h, modelo)."""
    return f"{modo}_{janela}_h{int(h):02d}_{modelo}"


CHAVES_MANIFESTO = ("hash_configuracao", "sha256_csv", "n_linhas", "segundos_calculo", "horizontes_calculados_juntos")


def ler_cache(raiz: Path, modo: str, janela: str, h: int, modelo: str, hash_atual: str) -> tuple[pd.DataFrame, dict] | None:
    """Devolve ``(previsões, manifesto)`` do cache se o hash da configuração e o do CSV conferirem; senão ``None``.

    Manifesto ilegível, que não seja um objeto JSON, sem alguma chave de
    ``CHAVES_MANIFESTO`` ou com tipos inesperados, e CSV ilegível ou com colunas ou
    número de linhas divergentes são tratados como cache ausente (nunca interrompem a
    execução): a combinação é recalculada.
    """
    base = raiz / PASTA_CACHE / _nome_base(modo, janela, h, modelo)
    arq_csv, arq_json = base.with_suffix(".csv"), base.with_suffix(".json")
    if not (arq_csv.exists() and arq_json.exists()):
        return None
    try:
        manifesto = json.loads(arq_json.read_text(encoding="utf-8"))
        if not isinstance(manifesto, dict) or any(c not in manifesto for c in CHAVES_MANIFESTO):
            return None
        if not isinstance(manifesto["n_linhas"], int) or not isinstance(manifesto["horizontes_calculados_juntos"], list):
            return None
        float(manifesto["segundos_calculo"])
        if manifesto["hash_configuracao"] != hash_atual:
            return None
        if manifesto["sha256_csv"] != _sha256_bytes(arq_csv.read_bytes()):
            return None
        df = pd.read_csv(arq_csv, dtype=DTYPES_CSV)
    except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError):
        return None
    if list(df.columns) != protocolo.COLUNAS_PREVISOES or len(df) != manifesto["n_linhas"]:
        return None
    return df, manifesto


def gravar_cache(raiz: Path, modo: str, janela: str, h: int, modelo: str, df: pd.DataFrame,
                 config: dict, hash_atual: str, segundos: float, horizontes_juntos: tuple[int, ...],
                 diagnostico: dict | None) -> dict:
    """Grava CSV + manifesto do (modo, janela, h, modelo) e confere que o CSV relido é idêntico ao calculado."""
    pasta = raiz / PASTA_CACHE
    pasta.mkdir(parents=True, exist_ok=True)
    base = pasta / _nome_base(modo, janela, h, modelo)
    arq_csv = base.with_suffix(".csv")
    df.to_csv(arq_csv, index=False, lineterminator="\n")
    relido = pd.read_csv(arq_csv, dtype=DTYPES_CSV)
    pd.testing.assert_frame_equal(relido, df.reset_index(drop=True), check_exact=True, check_dtype=False)
    manifesto = {
        "hash_configuracao": hash_atual,
        "sha256_csv": _sha256_bytes(arq_csv.read_bytes()),
        "n_linhas": int(len(df)),
        "segundos_calculo": round(float(segundos), 3),
        "horizontes_calculados_juntos": list(horizontes_juntos),
        "diagnostico": diagnostico,
        "configuracao": config,
    }
    base.with_suffix(".json").write_text(
        json.dumps(manifesto, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifesto


# ============================================================================== cálculo
def _diagnosticos(diag: pd.DataFrame, h: int) -> dict:
    """Extrai o diagnóstico de um h do DataFrame de diagnósticos da econometria."""
    linha = diag[diag["h"] == h].iloc[0]
    return {c: int(linha[c]) for c in ("n_origens", "n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia")}


def calcular(serie: pd.Series, modo: str, janela: str, modelo: str, horizontes: tuple[int, ...]) -> dict[int, tuple[pd.DataFrame, dict | None]]:
    """Calcula o modelo nos horizontes pedidos reutilizando os orquestradores de ``imecd`` e separa por h.

    Benchmarks, ``ar_sazonal`` e ``sarima`` são calculados numa única chamada para todos
    os h (no ``sarima`` a especificação de cada origem não depende dos h pedidos,
    DEC-019); ``ridge`` e ``rf`` (previsão direta) são chamados h a h pelo executor.
    Devolve ``{h: (previsões, diagnóstico ou None)}``.
    """
    if modelo in MODELOS_BENCHMARK:
        df = benchmarks.executar_benchmarks_p3(serie, horizontes, janela, modo)
        df = df[df["modelo"] == modelo]
        return {h: (df[df["h"] == h].reset_index(drop=True), None) for h in horizontes}
    if modelo in MODELOS_ECONOMETRIA:
        executar = econometria.executar_ar_sazonal_p3 if modelo == "ar_sazonal" else econometria.executar_sarima_p3
        df, diag = executar(serie, horizontes, janela, modo)
        return {h: (df[df["h"] == h].reset_index(drop=True), _diagnosticos(diag, h)) for h in horizontes}
    if modelo == "ridge":
        df = ml.executar_ridge_p3(serie, horizontes, janela, modo)
    elif modelo == "rf":
        df = ml.executar_rf_p3(serie, horizontes, janela, modo)
    else:
        raise ValueError(f"Modelo desconhecido: {modelo!r}; use um de {MODELOS}.")
    return {h: (df[df["h"] == h].reset_index(drop=True), None) for h in horizontes}


# ============================================================================ validação
def validar_previsoes(df: pd.DataFrame, modo: str) -> None:
    """Asserts do arquivo consolidado (Seções 6.3.6 e 6.5) para o modo (``"P3"`` ou ``"semana10"``).

    Exige as 11 colunas na ordem; rótulo de protocolo do modo; para cada (janela, h,
    modelo), exatamente as origens e alvos de ``gerar_origens_alvos`` (N = 144 no P3,
    156 na âncora), sem repetição; para cada (janela, h), origens, alvos e observados
    idênticos entre todos os modelos; valores finitos; ``erro`` = ``observado`` −
    ``previsto`` com |diferença| ≤ 1e-12.
    """
    assert list(df.columns) == protocolo.COLUNAS_PREVISOES, "Colunas fora da Seção 6.5"
    assert len(df) > 0, "Arquivo de previsões vazio"
    rotulo = "P3" if modo == "P3" else modo
    assert (df["protocolo"] == rotulo).all(), f"Protocolo diferente de {rotulo!r}"
    assert df["modelo"].isin(MODELOS).all() and df["janela"].isin(protocolo.JANELAS).all()
    numeros = df[["observado", "previsto", "erro"]].to_numpy(dtype=float)
    assert np.isfinite(numeros).all(), "Valores não finitos"
    assert float(np.abs(df["erro"] - (df["observado"] - df["previsto"])).max()) <= TOLERANCIA_ERRO
    assert not df.duplicated(["janela", "h", "modelo", "alvo"]).any(), "Alvo repetido"
    for (janela, h), bloco in df.groupby(["janela", "h"]):
        tabela = protocolo.gerar_origens_alvos(modo=modo, h=int(h))
        origens = [f"{d:%Y-%m}" for d in tabela["origem_m_t"]]
        alvos = [f"{d:%Y-%m}" for d in tabela["alvo"]]
        assert len(alvos) == protocolo.N_ALVOS[modo]
        referencia = None
        for modelo, g in bloco.groupby("modelo"):
            assert list(g["origem_m_t"]) == origens, f"Origens fora do protocolo em {janela}/h={h}/{modelo}"
            assert list(g["alvo"]) == alvos, f"Alvos fora do protocolo em {janela}/h={h}/{modelo}"
            observados = g["observado"].to_list()
            if referencia is None:
                referencia = observados
            assert observados == referencia, f"Observados divergentes em {janela}/h={h}/{modelo}"


def _ordenar(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por janela (expansiva antes de deslizante96), h, modelo (ordem da Seção 6.4) e alvo."""
    chave = df.assign(
        _j=df["janela"].map({j: i for i, j in enumerate(protocolo.JANELAS)}),
        _m=df["modelo"].map({m: i for i, m in enumerate(MODELOS)}),
    )
    chave = chave.sort_values(["_j", "h", "_m", "alvo"], kind="mergesort")
    return chave.drop(columns=["_j", "_m"]).reset_index(drop=True)


# ============================================================================= execução
def tarefas(janela: str, horizontes: tuple[int, ...], modelos: tuple[str, ...], com_ancora: bool) -> list[tuple[str, str, int, str]]:
    """Lista de (modo, janela, h, modelo) pedidos; a âncora (modo ``semana10``) só entra com expansiva e h = 1."""
    lista = [("P3", janela, h, m) for h in horizontes for m in modelos]
    if com_ancora and janela == "expansiva" and 1 in horizontes:
        lista += [("semana10", "expansiva", 1, m) for m in modelos]
    return lista


def _todas_combinacoes(modo: str) -> list[tuple[str, str, int, str]]:
    """Todas as combinações possíveis do modo (para consolidar caches válidos de execuções anteriores)."""
    if modo == "P3":
        return [("P3", j, h, m) for j in protocolo.JANELAS for h in protocolo.HORIZONTES_P3 for m in MODELOS]
    return [("semana10", "expansiva", 1, m) for m in MODELOS]


def executar(raiz: Path = RAIZ, janela: str = "expansiva", horizontes=protocolo.HORIZONTES_P3,
             modelos=MODELOS, com_ancora: bool = True, recalcular: bool = False, informar=print) -> dict:
    """Executa as tarefas pedidas com cache e regrava os arquivos consolidados a partir dos caches válidos.

    Lê o IPCA com conferência de SHA-256 (``carregar_ipca``). Para cada (modo, janela, h,
    modelo), reaproveita o cache se o hash conferir ou calcula com os orquestradores de
    ``imecd``. Depois monta ``e3_previsoes.csv`` (P3) e ``e3_ancora_h1_2013_2025.csv``
    (âncora) com todos os caches válidos para a configuração atual, valida
    (``validar_previsoes``) e grava, junto com ``e3_log_execucao.csv``.

    Avisos (``[aviso]`` e lista ``avisos`` do retorno): se um consolidado já existente
    perder combinações (janela, h, modelo) que tinha — porque os caches delas ficaram
    inválidos, por exemplo após mudança de código —, ou se não restar nenhum cache válido
    para ele (o arquivo antigo é mantido sem regravar). Devolve
    ``{"situacao": {(modo, janela, h, modelo): "calculado" | "cache"}, "segundos": total,
    "avisos": [...]}``.
    """
    protocolo._validar_janela(janela)
    horizontes = tuple(sorted({int(h) for h in horizontes}))
    for h in horizontes:
        protocolo._validar_modo_h("P3", h)
    modelos = tuple(m for m in MODELOS if m in set(modelos))
    if not modelos or not horizontes:
        raise ValueError("Informe pelo menos um horizonte e um modelo.")
    inicio_total = time.perf_counter()
    serie = dados.carregar_ipca(raiz)

    pedidas = tarefas(janela, horizontes, modelos, com_ancora)
    hashes = {t: hash_configuracao(configuracao(raiz, *t)) for t in pedidas}
    situacao: dict[tuple, str] = {}
    pendentes: dict[tuple[str, str, str], list[int]] = {}
    for t in pedidas:
        modo, jan, h, modelo = t
        if not recalcular and ler_cache(raiz, modo, jan, h, modelo, hashes[t]) is not None:
            situacao[t] = "cache"
            informar(f"[cache]     {modo:8s} {jan:12s} h={h:2d} {modelo}")
        else:
            pendentes.setdefault((modo, jan, modelo), []).append(h)

    for (modo, jan, modelo), hs in pendentes.items():
        grupos = [tuple(hs)] if modelo not in MODELOS_ML else [(h,) for h in hs]
        for grupo in grupos:
            t0 = time.perf_counter()
            resultado = calcular(serie, modo, jan, modelo, grupo)
            segundos = time.perf_counter() - t0
            for h in grupo:
                df, diag = resultado[h]
                t = (modo, jan, h, modelo)
                gravar_cache(raiz, modo, jan, h, modelo, df, configuracao(raiz, *t), hashes[t], segundos, grupo, diag)
                situacao[t] = "calculado"
            extra = f" (diagnóstico h={grupo[0]}: {resultado[grupo[0]][1]})" if resultado[grupo[0]][1] else ""
            informar(f"[calculado] {modo:8s} {jan:12s} h={','.join(map(str, grupo)):>10s} {modelo}: {segundos:.1f} s{extra}")

    log, avisos = [], []
    for modo, destino in (("P3", ARQ_PREVISOES), ("semana10", ARQ_ANCORA)):
        partes = []
        for t in _todas_combinacoes(modo):
            hash_t = hashes.get(t) or hash_configuracao(configuracao(raiz, *t))
            lido = ler_cache(raiz, *t, hash_t)
            if lido is None:
                continue
            df, manifesto = lido
            partes.append(df)
            diag = manifesto.get("diagnostico") or {}
            log.append({
                "protocolo": "P3" if t[0] == "P3" else t[0], "janela": t[1], "h": t[2], "modelo": t[3],
                "situacao": situacao.get(t, "cache (não pedido nesta execução)"),
                "segundos_calculo": manifesto["segundos_calculo"],
                "horizontes_calculados_juntos": " ".join(map(str, manifesto["horizontes_calculados_juntos"])),
                "n_linhas": manifesto["n_linhas"],
                "n_fallbacks": diag.get("n_fallbacks"),
                "n_nao_convergidas": diag.get("n_nao_convergidas"),
                "n_avisos_convergencia": diag.get("n_avisos_convergencia"),
                "hash_configuracao": hash_t,
            })
        antigas = _combinacoes_do_arquivo(raiz / destino)
        if not partes:
            if antigas:
                avisos.append(
                    f"{destino.as_posix()} já existe, mas nenhuma das suas {len(antigas)} combinações tem cache "
                    "válido para a configuração atual: o arquivo foi mantido como estava (não regravado); "
                    "recalcule para atualizá-lo."
                )
                informar(f"[aviso]     {avisos[-1]}")
            continue
        consolidado = _ordenar(pd.concat(partes, ignore_index=True))
        perdidas = sorted(antigas - set(consolidado[["janela", "h", "modelo"]].drop_duplicates().itertuples(index=False, name=None)))
        if perdidas:
            avisos.append(
                f"{destino.as_posix()} perdeu {len(perdidas)} combinação(ões) (janela, h, modelo) sem cache válido "
                f"para a configuração atual: {perdidas[:6]}{' …' if len(perdidas) > 6 else ''}"
            )
            informar(f"[aviso]     {avisos[-1]}")
        validar_previsoes(consolidado, modo)
        (raiz / destino).parent.mkdir(parents=True, exist_ok=True)
        consolidado.to_csv(raiz / destino, index=False, lineterminator="\n")
        validar_previsoes(pd.read_csv(raiz / destino, dtype=DTYPES_CSV), modo)
        informar(f"[gravado]   {destino.as_posix()}: {len(consolidado)} linhas")
    if log:
        _gravar_log(raiz, log)
        informar(f"[gravado]   {ARQ_LOG.as_posix()}: {len(log)} linhas")

    total = time.perf_counter() - inicio_total
    informar(f"[total]     {total:.1f} s")
    return {"situacao": situacao, "segundos": total, "avisos": avisos}


def _combinacoes_do_arquivo(arq: Path) -> set[tuple[str, int, str]]:
    """Conjunto de (janela, h, modelo) presentes num consolidado existente (vazio se o arquivo não existe ou é ilegível)."""
    if not arq.exists():
        return set()
    try:
        df = pd.read_csv(arq, usecols=["janela", "h", "modelo"], dtype={"janela": str, "h": int, "modelo": str})
    except (OSError, ValueError, pd.errors.ParserError):
        return set()
    return set(df.drop_duplicates().itertuples(index=False, name=None))


def _gravar_log(raiz: Path, linhas: list[dict]) -> None:
    """Regrava ``e3_log_execucao.csv`` com uma linha por cache válido (tempo de cálculo, situação e diagnósticos)."""
    arq = raiz / ARQ_LOG
    novo = pd.DataFrame(linhas, columns=COLUNAS_LOG)
    novo = novo.assign(
        _p=novo["protocolo"].map({"P3": 0, "semana10": 1}),
        _j=novo["janela"].map({j: i for i, j in enumerate(protocolo.JANELAS)}),
        _m=novo["modelo"].map({m: i for i, m in enumerate(MODELOS)}),
    ).sort_values(["_p", "_j", "h", "_m"]).drop(columns=["_p", "_j", "_m"])
    for c in ("n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"):
        novo[c] = novo[c].astype("Int64")
    novo.to_csv(arq, index=False, lineterminator="\n")


# ================================================================================== CLI
def interpretar_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Interpreta a linha de comando (``--janela``, ``--h``, ``--modelos``, âncora e ``--recalcular``).

    Sem argumentos, pede o protocolo P3 completo: as duas janelas (``expansiva`` e
    ``deslizante96``), os 5 horizontes, os 7 modelos e a âncora h = 1 — é o que o terceiro
    comando do README precisa para reproduzir ``results/`` num clone novo, sem cache.
    """
    p = argparse.ArgumentParser(description="Executor da Etapa 3 (protocolo P3) com cache por (janela, h, modelo).")
    p.add_argument("--janela", nargs="+", choices=protocolo.JANELAS, default=list(protocolo.JANELAS),
                   help="uma ou mais janelas (padrão: as duas)")
    p.add_argument("--h", type=int, nargs="+", choices=protocolo.HORIZONTES_P3, default=list(protocolo.HORIZONTES_P3))
    p.add_argument("--modelos", nargs="+", choices=MODELOS, default=list(MODELOS))
    ancora = p.add_mutually_exclusive_group()
    ancora.add_argument("--com-ancora", dest="ancora", action="store_true", default=True,
                        help="inclui a âncora h = 1, alvos 2013-01 a 2025-12 (só com --janela expansiva e h = 1)")
    ancora.add_argument("--sem-ancora", dest="ancora", action="store_false")
    p.add_argument("--recalcular", action="store_true", help="ignora o cache e recalcula o que foi pedido")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada da linha de comando: executa cada janela pedida, na ordem do protocolo; devolve 0.

    A âncora h = 1 só acompanha a janela ``expansiva``. Cada chamada de ``executar`` regrava
    os consolidados com todos os caches válidos, de modo que, ao fim da última janela, os
    arquivos contêm todas as combinações calculadas ou em cache.
    """
    args = interpretar_argumentos(argv)
    for janela in [j for j in protocolo.JANELAS if j in set(args.janela)]:
        executar(RAIZ, janela, tuple(args.h), tuple(args.modelos), args.ancora and janela == "expansiva", args.recalcular)
    return 0


if __name__ == "__main__":
    sys.exit(main())
