"""Previsão prospectiva de nov/2026 (DEC-027 b; Pedido 6 da especificação v1.2). Caráter estritamente descritivo.

Uso (PowerShell, na raiz do repositório):
    .\\.venv\\Scripts\\python.exe scripts\\prever_prospectiva_2026.py --baixar   # uma vez: extração nova do SIDRA
    .\\.venv\\Scripts\\python.exe scripts\\prever_prospectiva_2026.py            # previsões na origem 2026-10

O que faz:

1. ``--baixar`` grava em ``data/raw_extensao/`` uma extração nova do IPCA mensal (SIDRA,
   Tabela 1737, variável 63), com metadados e ``SHA256SUMS.txt``. Antes de gravar, confere
   que o último mês é exatamente 2026-10, que 2026-11 e os meses seguintes não estão
   presentes e que 2005-01 a 2025-12 coincide com ``data/raw/``. Recusa sobrescrever.
2. Sem opção, lê a extração (SHA-256 conferido) e prevê, na origem m(t) = 2026-10, os 7
   modelos congelados do protocolo P3 nas 2 janelas e nos 5 horizontes. O alvo em h é a
   variação mensal pontual de 2026-10 + h. Grava ``results/predictions/e3_prospectiva_2026.csv``
   no esquema da Seção 9, com ``observado`` e ``erro`` vazios. Recusa sobrescrever.

Nenhum modelo, variável, grade ou hiperparâmetro novo: as funções de origem única de
``src/imecd`` são chamadas como no P3 (asserts anti-vazamento da DEC-014 incluídos).

DEC-028 (complemento da DEC-027 b, 09/12/2026): "Na prospectiva (DEC-027 b), o P3 continua
até a origem 2026-10 com a mesma grade e as mesmas regras da DEC-019: o SARIMA revê a grade a
cada 12 origens contadas desde 2013-01, o RF refaz a busca a cada 12 origens da sequência de
cada h, e o Ridge e o AR-sazonal selecionam na origem. Nenhuma grade ou espaço de busca foi
ampliado."

Origens das buscas:

- SARIMA: revisão da grade completa em 2026-01, partindo da ordem gravada no P3 na origem
  2025-11; nas demais origens até 2026-10, só a ordem vigente é reestimada;
- RF: 2025-12 em h=1, 2025-11 em h=2, 2026-10 em h=3, 2026-07 em h=6 e 2026-01 em h=12,
  cada busca só com o treino da sua origem.

O JSON bruto em ``data/raw_extensao/`` começa em 1979-12 (registro sem valor, "...") e vai
até 2026-10; o campo ``primeiro_mes = 2005-01`` dos metadados é o início do recorte usado
pelos modelos, não o início do arquivo.

``data/raw_extensao/`` contém apenas a variável 63 (a prospectiva não usa a 2266);
``data/raw/`` fica intocado. O ``.gitattributes`` protege ``data/raw_extensao/**`` com
``-text``, para preservar o SHA-256 registrado em ``data/raw_extensao/SHA256SUMS.txt``.

A data e o link oficiais do calendário de divulgação do IBGE ficam como NÃO VERIFICADO.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from imecd import dados  # noqa: E402
from imecd.atributos import COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos, validar_calendario_mensal  # noqa: E402
from imecd.benchmarks import parametros_benchmark, prever_benchmark_origem  # noqa: E402
from imecd.econometria import (  # noqa: E402
    GRADE_SARIMA,
    PERIODO_SELECAO_SARIMA,
    estimar_ar_sazonal_origem,
    selecionar_e_ajustar_sarima_origem,
    sequencia_origens,
)
from imecd.ml import (  # noqa: E402
    PERIODO_BUSCA_RF,
    escolher_params_rf,
    parametros_rf_json,
    prever_ridge,
    prever_rf,
)
from imecd.protocolo import (  # noqa: E402
    COLUNAS_PREVISOES,
    HORIZONTES_P3,
    JANELAS,
    gerar_origens_alvos,
    linha_teste,
    recortar_serie_origem,
    treino_ml,
)

URL_SIDRA = "https://apisidra.ibge.gov.br/values/t/1737/n1/all/v/63/p/all"
PASTA_EXTENSAO = Path("data") / "raw_extensao"
ARQ_SHA = PASTA_EXTENSAO / "SHA256SUMS.txt"
PREFIXO_BRUTO = "ipca_sidra_t1737_v63_raw_"
PREFIXO_META = "ipca_sidra_t1737_v63_metadata_"
ARQ_P3 = Path("results") / "predictions" / "e3_previsoes.csv"
ARQ_SAIDA = Path("results") / "predictions" / "e3_prospectiva_2026.csv"

ORIGEM = pd.Timestamp("2026-10-01")  # m(t): último mês publicado antes da divulgação de nov/2026
ULTIMO_MES = ORIGEM
INICIO = pd.Timestamp("2005-01-01")
FIM_OFICIAL = pd.Timestamp("2025-12-01")
PROTOCOLO = "P3_prospectiva"
BENCHMARKS = ("ingenuo", "media12", "sazonal")
MODELOS = (*BENCHMARKS, "ar_sazonal", "sarima", "ridge", "rf")
CALENDARIO_IBGE = "NÃO VERIFICADO (Lucas insere o link oficial do calendário do IBGE na mensagem de commit)"


# ================================================================ extração (data/raw_extensao)
def sha256(conteudo: bytes) -> str:
    """Hash SHA-256 (hexadecimal, minúsculo) de uma sequência de bytes."""
    return hashlib.sha256(conteudo).hexdigest()


def serie_da_extracao(conteudo: bytes, serie_oficial: pd.Series) -> pd.Series:
    """Converte a extração nova na série 2005-01 a 2026-10 e confere as travas do Pedido 6.

    Asserts: nenhum mês de 2026-11 em diante na extração (nem com valor vazio); último mês
    com valor exatamente 2026-10; calendário mensal contíguo de 2005-01 a 2026-10 sem
    ausentes; e 2005-01 a 2025-12 idêntico, valor a valor, à série de ``data/raw/``.
    """
    largo = dados.tabela_larga(conteudo)
    assert "var_mensal_pct" in largo.columns, "Extração sem a variável 63"
    assert largo.index.max() <= ULTIMO_MES, (
        f"A extração tem o mês {largo.index.max():%Y-%m}: 2026-11 ou posterior presente (Pedido 6 exige parar)"
    )
    y = largo["var_mensal_pct"].dropna()
    assert y.index.max() == ULTIMO_MES, f"Último mês da extração é {y.index.max():%Y-%m}, não 2026-10"
    assert not (y.index >= ULTIMO_MES + pd.DateOffset(months=1)).any(), "2026-11 ou posterior presente"
    y = y.loc[INICIO:ULTIMO_MES].asfreq("MS")
    y.name = "ipca_mensal_pct"
    validar_calendario_mensal(y.index)
    assert y.index[0] == INICIO and y.index[-1] == ULTIMO_MES and len(y) == 262
    assert not y.isna().any(), "Mês sem valor entre 2005-01 e 2026-10"
    comum = y.loc[INICIO:FIM_OFICIAL]
    assert comum.index.equals(serie_oficial.index), "Calendário 2005–2025 diferente de data/raw/"
    assert (comum.to_numpy() == serie_oficial.to_numpy()).all(), "Valores de 2005-01 a 2025-12 diferem de data/raw/"
    return y


def baixar_extracao(raiz: Path = RAIZ, obter=None, agora: datetime | None = None) -> dict:
    """Baixa a Tabela 1737 (variável 63) do SIDRA e grava bruto, metadados e ``SHA256SUMS.txt`` em ``data/raw_extensao/``.

    O conteúdo é conferido por ``serie_da_extracao`` ANTES de gravar: se a extração já
    tiver 2026-11 (ou não terminar em 2026-10, ou divergir de ``data/raw/``), nada é
    gravado. Recusa sobrescrever uma extração existente. ``obter(url) -> bytes`` permite
    testes sem rede. Devolve o resumo gravado nos metadados.
    """
    pasta = raiz / PASTA_EXTENSAO
    if pasta.exists() and any(pasta.iterdir()):
        raise FileExistsError(f"{PASTA_EXTENSAO.as_posix()} já tem arquivos; a extração é congelada.")
    if obter is None:
        def obter(url: str) -> bytes:
            pedido = urllib.request.Request(url, headers={"User-Agent": "imecd-previsao-ipca"})
            with urllib.request.urlopen(pedido, timeout=120) as resp:
                return resp.read()
    agora = agora or datetime.now(timezone.utc)
    conteudo = obter(URL_SIDRA)
    y = serie_da_extracao(conteudo, dados.carregar_ipca(raiz))
    carimbo = f"{agora:%Y%m%d}"
    nome_bruto, nome_meta = f"{PREFIXO_BRUTO}{carimbo}.json", f"{PREFIXO_META}{carimbo}.json"
    meta = {
        "fonte_oficial": "IBGE - Sistema IBGE de Recuperação Automática (SIDRA)",
        "tabela": "1737",
        "variaveis_solicitadas": ["63"],
        "url_consulta": URL_SIDRA,
        "data_hora_extracao_utc": agora.isoformat(),
        "arquivo_bruto": nome_bruto,
        "sha256_bruto": sha256(conteudo),
        "total_registros_json": len(json.loads(conteudo.decode("utf-8"))),
        "primeiro_mes": f"{y.index[0]:%Y-%m}",
        "ultimo_mes": f"{y.index[-1]:%Y-%m}",
        "finalidade": "DEC-027 (b): previsão prospectiva de nov/2026, origem m(t) = 2026-10",
        "calendario_divulgacao_ibge": CALENDARIO_IBGE,
    }
    texto_meta = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / nome_bruto).write_bytes(conteudo)
    (pasta / nome_meta).write_bytes(texto_meta)
    (raiz / ARQ_SHA).write_bytes(
        f"{sha256(conteudo)}  {nome_bruto}\n{sha256(texto_meta)}  {nome_meta}\n".encode("utf-8")
    )
    return meta


def ler_extracao_verificada(raiz: Path = RAIZ) -> tuple[bytes, dict]:
    """Lê a extração de ``data/raw_extensao/`` e confere o SHA-256 contra ``SHA256SUMS.txt`` e os metadados.

    Exige exatamente um par bruto/metadados, todos os arquivos do manifesto presentes e com
    o hash registrado e ``sha256_bruto`` igual ao hash do bruto. Levanta ``ValueError``
    na divergência. Devolve ``(bytes do bruto, metadados)``.
    """
    pasta = raiz / PASTA_EXTENSAO
    manifesto = {}
    for linha in (raiz / ARQ_SHA).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            h, nome = linha.split(maxsplit=1)
            manifesto[nome.strip()] = h.lower()
    metas = sorted(pasta.glob(f"{PREFIXO_META}*.json"))
    if len(metas) != 1:
        raise ValueError(f"Esperado 1 arquivo de metadados em {PASTA_EXTENSAO.as_posix()}, há {len(metas)}.")
    for nome, h in manifesto.items():
        if sha256((pasta / nome).read_bytes()) != h:
            raise ValueError(f"SHA-256 de {nome} diverge de SHA256SUMS.txt.")
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    conteudo = (pasta / meta["arquivo_bruto"]).read_bytes()
    if meta["arquivo_bruto"] not in manifesto or metas[0].name not in manifesto:
        raise ValueError("Bruto ou metadados fora de SHA256SUMS.txt.")
    if sha256(conteudo) != str(meta["sha256_bruto"]).lower():
        raise ValueError("SHA-256 do bruto diverge do campo sha256_bruto dos metadados.")
    return conteudo, meta


def carregar_serie_extensao(raiz: Path = RAIZ) -> pd.Series:
    """Série 2005-01 a 2026-10 da extração nova, com SHA-256 e travas do Pedido 6 conferidos."""
    conteudo, _ = ler_extracao_verificada(raiz)
    return serie_da_extracao(conteudo, dados.carregar_ipca(raiz))


# ================================================================ previsões numa origem
def _alvo(m_t: pd.Timestamp, h: int) -> pd.Timestamp:
    """Mês-alvo m(t) + h (variação mensal pontual, não acumulada)."""
    return pd.Timestamp(m_t) + pd.DateOffset(months=h)


def prever_benchmark(serie: pd.Series, m_t: pd.Timestamp, janela: str, modelo: str, h: int) -> tuple[float, int, str]:
    """Benchmark (ingênuo, média de 12 meses ou sazonal) na origem ``m_t``; devolve ``(previsto, n_treino, parametros)``."""
    info = recortar_serie_origem(serie, m_t, janela=janela)
    return float(prever_benchmark_origem(info, modelo, h)), len(info), parametros_benchmark(modelo)


def prever_ar_sazonal(serie: pd.Series, m_t: pd.Timestamp, janela: str, horizontes) -> tuple[dict, int, str]:
    """AR-sazonal (p e dummies por AIC na origem, previsão iterada); devolve ``(previsões por h, n_treino, parametros)``."""
    info = recortar_serie_origem(serie, m_t, janela=janela)
    r = estimar_ar_sazonal_origem(info, tuple(horizontes))
    return r.previsoes, len(info), json.dumps({"p": r.p, "sazonal": r.sazonal}, sort_keys=True, separators=(",", ":"))


def prever_sarima(serie: pd.Series, m_t: pd.Timestamp, janela: str, horizontes, grade) -> tuple[object, int, str]:
    """SARIMA na origem com a ``grade`` dada (completa na revisão; só a ordem vigente nas demais).

    Devolve ``(resultado de selecionar_e_ajustar_sarima_origem, n_treino, parametros)``.
    """
    info = recortar_serie_origem(serie, m_t, janela=janela)
    r = selecionar_e_ajustar_sarima_origem(info, grade=grade, horizontes=tuple(horizontes))
    parametros = json.dumps(
        {"order": list(r.order), "seasonal_order": list(r.seasonal_order), "fallback": r.fallback, "convergiu": r.convergiu},
        sort_keys=True, separators=(",", ":"),
    )
    return r, len(info), parametros


def origem_busca_rf(h: int, m_t: pd.Timestamp = ORIGEM) -> pd.Timestamp:
    """Origem da última busca de grade do RF até ``m_t``: a cada 12 origens da sequência do P3 para h (DEC-014/019)."""
    primeira = pd.Timestamp(gerar_origens_alvos(modo="P3", h=h)["origem_m_t"].iloc[0])
    k = (m_t.year - primeira.year) * 12 + (m_t.month - primeira.month)
    assert k >= 0
    return primeira + pd.DateOffset(months=PERIODO_BUSCA_RF * (k // PERIODO_BUSCA_RF))


def prever_ml(serie: pd.Series, m_t: pd.Timestamp, janela: str, modelo: str, h: int,
              params_rf: dict | None = None) -> tuple[float, int, str]:
    """Ridge ou RF diretos para h na origem ``m_t``, com ``treino_ml`` e ``linha_teste`` (asserts da DEC-014).

    Ridge escolhe α por validação temporal na própria origem. RF usa ``params_rf`` se
    dado; senão faz a busca na origem ``origem_busca_rf(h, m_t)`` com o treino daquela
    origem. Devolve ``(previsto, n_treino, parametros)``.
    """
    base = construir_atributos(serie, h=h)
    tr = treino_ml(base, m_t, h=h, janela=janela)
    te = linha_teste(base, m_t, h=h)
    assert tr[COLUNA_DATA_ALVO].max() <= m_t and te.index[0] == m_t
    if modelo == "ridge":
        previsto, alpha = prever_ridge(tr, te, h=h, janela=janela, modo="P3")
        return previsto, len(tr), json.dumps({"alpha": float(alpha)}, sort_keys=True, separators=(",", ":"))
    if modelo != "rf":
        raise ValueError(f"Modelo de ML desconhecido: {modelo!r}")
    if params_rf is None:
        m_b = origem_busca_rf(h, m_t)
        params_rf = escolher_params_rf(treino_ml(base, m_b, h=h, janela=janela), h=h, janela=janela, modo="P3")
    return prever_rf(tr, te, params_rf, h=h, janela=janela), len(tr), parametros_rf_json(params_rf)


def ordem_sarima_p3(prev_p3: pd.DataFrame, janela: str) -> tuple[tuple, tuple]:
    """Ordem SARIMA vigente no fim do P3: a gravada na última origem da sequência (2025-11) da janela."""
    ultima = f"{sequencia_origens('P3')[-1]:%Y-%m}"
    assert ultima == "2025-11"
    linhas = prev_p3[(prev_p3["janela"] == janela) & (prev_p3["modelo"] == "sarima") & (prev_p3["origem_m_t"] == ultima)]
    assert len(linhas) >= 1
    p = json.loads(linhas["parametros"].iloc[0])
    return tuple(p["order"]), tuple(p["seasonal_order"])


def prever_sarima_prospectivo(serie: pd.Series, janela: str, vigente: tuple) -> tuple[dict, int, str]:
    """Continua o calendário do SARIMA de 2025-12 até a origem 2026-10 e devolve a previsão na origem.

    A contagem segue a sequência do P3 (2013-01 = índice 0): revisão da grade completa
    quando o índice é múltiplo de 12 (2026-01) e, nas demais origens, reestimação só da
    ordem vigente; a ordem usada passa a ser a vigente, como no P3. Cada origem usa só os
    dados até ela (``recortar_serie_origem``).
    """
    seq = sequencia_origens("P3")
    idx = len(seq)
    for m in pd.date_range(seq[-1] + pd.DateOffset(months=1), ORIGEM, freq="MS"):
        grade = GRADE_SARIMA if idx % PERIODO_SELECAO_SARIMA == 0 else (vigente,)
        hs = HORIZONTES_P3 if m == ORIGEM else (1,)
        r, n, parametros = prever_sarima(serie, m, janela, hs, grade)
        vigente = (r.order, r.seasonal_order)
        idx += 1
    return r.previsoes, n, parametros


def _linha(janela: str, h: int, modelo: str, previsto: float, n_treino: int, parametros: str) -> dict:
    """Uma linha do esquema da Seção 9, com ``observado`` e ``erro`` vazios (previsão prospectiva)."""
    return {"protocolo": PROTOCOLO, "janela": janela, "h": int(h), "modelo": modelo,
            "origem_m_t": f"{ORIGEM:%Y-%m}", "alvo": f"{_alvo(ORIGEM, h):%Y-%m}",
            "observado": math.nan, "previsto": float(previsto), "erro": math.nan,
            "n_treino": int(n_treino), "parametros": parametros}


def conferir_prospectiva(df: pd.DataFrame) -> None:
    """Asserts do esquema de ``e3_prospectiva_2026.csv``: 70 linhas, chaves únicas, alvos e campos vazios."""
    assert list(df.columns) == COLUNAS_PREVISOES
    assert len(df) == len(MODELOS) * len(JANELAS) * len(HORIZONTES_P3) == 70
    assert not df.duplicated(["janela", "h", "modelo"]).any()
    assert set(df["modelo"]) == set(MODELOS) and set(df["janela"]) == set(JANELAS) and set(df["h"]) == set(HORIZONTES_P3)
    assert (df["protocolo"] == PROTOCOLO).all() and (df["origem_m_t"] == f"{ORIGEM:%Y-%m}").all()
    assert (df["alvo"] == df["h"].map(lambda h: f"{_alvo(ORIGEM, int(h)):%Y-%m}")).all()
    assert (df["alvo"] > f"{ULTIMO_MES:%Y-%m}").all(), "Alvo já publicado"
    assert df["observado"].isna().all() and df["erro"].isna().all()
    assert np.isfinite(df["previsto"].to_numpy(dtype=float)).all() and (df["n_treino"] > 0).all()


def montar_prospectiva(serie: pd.Series, prev_p3: pd.DataFrame) -> pd.DataFrame:
    """Previsões dos 7 modelos congelados × 2 janelas × 5 horizontes na origem 2026-10 (70 linhas, esquema da Seção 9)."""
    assert serie.index[-1] == ORIGEM and not (serie.index > ORIGEM).any(), "Série com mês posterior à origem"
    linhas = []
    for janela in JANELAS:
        for modelo in BENCHMARKS:
            for h in HORIZONTES_P3:
                linhas.append(_linha(janela, h, modelo, *prever_benchmark(serie, ORIGEM, janela, modelo, h)))
        prev, n, par = prever_ar_sazonal(serie, ORIGEM, janela, HORIZONTES_P3)
        linhas += [_linha(janela, h, "ar_sazonal", prev[h], n, par) for h in HORIZONTES_P3]
        prev, n, par = prever_sarima_prospectivo(serie, janela, ordem_sarima_p3(prev_p3, janela))
        linhas += [_linha(janela, h, "sarima", prev[h], n, par) for h in HORIZONTES_P3]
        for modelo in ("ridge", "rf"):
            for h in HORIZONTES_P3:
                linhas.append(_linha(janela, h, modelo, *prever_ml(serie, ORIGEM, janela, modelo, h)))
    df = pd.DataFrame(linhas, columns=COLUNAS_PREVISOES)
    ordem = {m: i for i, m in enumerate(MODELOS)}
    df = df.sort_values(["janela", "modelo", "h"], key=lambda s: s.map(ordem) if s.name == "modelo" else
                        (s.map({j: i for i, j in enumerate(JANELAS)}) if s.name == "janela" else s),
                        kind="mergesort").reset_index(drop=True)
    conferir_prospectiva(df)
    return df


def main(argv=None) -> int:
    """Ponto de entrada: ``--baixar`` grava a extração; sem opção, grava ``e3_prospectiva_2026.csv``."""
    p = argparse.ArgumentParser(description="Previsão prospectiva de nov/2026 (DEC-027 b).")
    p.add_argument("--baixar", action="store_true", help="baixa a extração nova do SIDRA em data/raw_extensao/")
    args = p.parse_args(argv)
    if args.baixar:
        meta = baixar_extracao(RAIZ)
        print(f"[gravado] {PASTA_EXTENSAO.as_posix()}/{meta['arquivo_bruto']} ({meta['primeiro_mes']} a "
              f"{meta['ultimo_mes']}; SHA-256 {meta['sha256_bruto']})")
        return 0
    destino = RAIZ / ARQ_SAIDA
    if destino.exists():
        raise FileExistsError(f"{ARQ_SAIDA.as_posix()} já existe; a previsão prospectiva é congelada.")
    serie = carregar_serie_extensao(RAIZ)
    prev_p3 = pd.read_csv(RAIZ / ARQ_P3, dtype={"origem_m_t": str, "alvo": str})
    df = montar_prospectiva(serie, prev_p3)
    df.to_csv(destino, index=False, lineterminator="\n")
    print(f"[gravado] {ARQ_SAIDA.as_posix()}: {len(df)} previsões, origem {ORIGEM:%Y-%m}, alvos "
          f"{df['alvo'].min()} a {df['alvo'].max()} (observado e erro vazios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
