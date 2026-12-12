"""Confronto descritivo da previsão prospectiva congelada de nov/2026 (DEC-027 b; Pedido EXT-0).

Uso (PowerShell, na raiz do repositório):
    .\\.venv\\Scripts\\python.exe scripts\\ext_confronto_nov2026.py --baixar   (grava a extração nova; só uma vez)
    .\\.venv\\Scripts\\python.exe scripts\\ext_confronto_nov2026.py            (gera a tabela do confronto)

O que faz:

1. ``--baixar``: consulta o SIDRA (Tabela 1737, variável 63, a mesma URL do Pedido 6) e
   grava em ``data/raw_extensao/nov2026/`` o bruto, os metadados e um ``SHA256SUMS.txt``
   próprio. TRAVA: se 2026-11 não estiver na resposta, para sem gravar nada e mostra o fim
   literal da resposta. Antes de gravar, exige também último mês = 2026-11, 2005-01 a
   2025-12 idêntico a ``data/raw/`` e 2005-01 a 2026-10 idêntico à extração do Pedido 6
   (``data/raw_extensao/ipca_sidra_t1737_v63_raw_20261209.json``). A extração do Pedido 6
   e o seu ``SHA256SUMS.txt`` não são alterados: a nova fica numa subpasta, também
   protegida pela regra ``data/raw_extensao/** -text`` do ``.gitattributes``.
2. Sem argumento: confere a anterioridade de ``results/predictions/e3_prospectiva_2026.csv``
   (um único commit no ``git log``, anterior a 2026-12-11, sem alteração depois; SHA-256 da
   cópia de trabalho igual ao do arquivo naquele commit), lê as 14 previsões de h = 1 para
   o mês-alvo 2026-11 (7 modelos do P3 × 2 janelas) sem alterar o arquivo e grava
   ``results/tables/ext_t04_prospectiva_nov2026.csv`` (LF, recusa sobrescrever).

Caráter (DEC-027 b): confronto PURAMENTE DESCRITIVO de um único mês. Não há inferência,
teste de Diebold-Mariano, correção para comparações múltiplas nem ordenação dos modelos; a
tabela segue a ordem fixa dos modelos do P3. G1 e G2 (DEC-026, DEC-029 e DEC-030) ficam fora,
como limitação declarada, porque não foram congelados antes da divulgação de 2026-12-11.

A data de divulgação 2026-12-11 é a informada no Pedido EXT-0; o calendário oficial do IBGE
não foi consultado por este script (NÃO VERIFICADO aqui).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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

URL_SIDRA = "https://apisidra.ibge.gov.br/values/t/1737/n1/all/v/63/p/all"
PASTA_NOVA = Path("data") / "raw_extensao" / "nov2026"
ARQ_SHA_NOVO = PASTA_NOVA / "SHA256SUMS.txt"
PREFIXO_BRUTO = "ipca_sidra_t1737_v63_raw_"
PREFIXO_META = "ipca_sidra_t1737_v63_metadata_"
ARQ_EXTRACAO_P6 = Path("data") / "raw_extensao" / "ipca_sidra_t1737_v63_raw_20261209.json"
SHA_EXTRACAO_P6 = "6d9c1869506aa1581528c28e2a182d80e62c70ccfaf039b88858cb2dd57ac9cf"
ARQ_PROSPECTIVA = Path("results") / "predictions" / "e3_prospectiva_2026.csv"
ARQ_SAIDA = Path("results") / "tables" / "ext_t04_prospectiva_nov2026.csv"

MES_ALVO = pd.Timestamp("2026-11-01")
ORIGEM = pd.Timestamp("2026-10-01")
DIVULGACAO = "2026-12-11"
JANELAS = ("expansiva", "deslizante96")
MODELOS = ("ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf")
CALENDARIO_IBGE = "NÃO VERIFICADO (data de divulgação 2026-12-11 informada no Pedido EXT-0)"

NOTA = ("Confronto puramente descritivo de 1 único mês (2026-11): sem inferência estatística, sem teste de "
        "Diebold-Mariano, sem correção para comparações múltiplas e sem ordenação dos modelos. G1 e G2 "
        "(DEC-026, DEC-029 e DEC-030) ficam fora como limitação declarada, pois não foram congelados antes da "
        "divulgação de 2026-12-11.")
COLUNAS = ["janela", "modelo", "horizonte", "origem", "mes_alvo", "ipca_observado", "ipca_previsto", "erro",
           "erro_absoluto", "commit_pre_divulgacao", "data_commit_pre_divulgacao", "sha256_prospectiva",
           "extracao_observado", "sha256_extracao_observado", "nota"]


def sha256(conteudo: bytes) -> str:
    """Hash SHA-256 (hexadecimal, minúsculo) de uma sequência de bytes."""
    return hashlib.sha256(conteudo).hexdigest()


# ================================================================ extração nova (data/raw_extensao/nov2026)
def ultimos_registros(conteudo: bytes, n: int = 3) -> str:
    """Texto literal dos ``n`` últimos registros da resposta do SIDRA (para relatar quando a trava dispara)."""
    regs = json.loads(conteudo.decode("utf-8"))
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in regs[-n:])


def serie_com_nov2026(conteudo: bytes, serie_oficial: pd.Series, conteudo_p6: bytes) -> pd.Series:
    """Série 2005-01 a 2026-11 da resposta do SIDRA, com as travas do EXT-0.

    Asserts: 2026-11 presente e com valor numérico (senão: parar e relatar a resposta);
    último mês exatamente 2026-11; calendário 2005-01 a 2026-11 sem lacunas nem ausentes;
    2005-01 a 2025-12 idêntico a ``data/raw/``; 2005-01 a 2026-10 idêntico à extração do
    Pedido 6.
    """
    largo = dados.tabela_larga(conteudo)
    assert "var_mensal_pct" in largo.columns, "Resposta sem a variável 63"
    y = largo["var_mensal_pct"]
    assert MES_ALVO in y.index and np.isfinite(y.get(MES_ALVO, np.nan)), (
        "2026-11 AUSENTE na resposta do SIDRA 1737/v63: PARAR. Últimos registros:\n" + ultimos_registros(conteudo))
    y = y.dropna()
    assert y.index.max() == MES_ALVO, f"Último mês da extração é {y.index.max():%Y-%m}, não 2026-11"
    y = y.loc["2005-01-01":].asfreq("MS")
    assert y.index[0] == pd.Timestamp("2005-01-01") and len(y) == 263 and not y.isna().any()
    assert (y.loc[:"2025-12-01"].to_numpy() == serie_oficial.to_numpy()).all(), "2005–2025 difere de data/raw/"
    p6 = dados.tabela_larga(conteudo_p6)["var_mensal_pct"].dropna().loc["2005-01-01":]
    assert p6.index[-1] == ORIGEM and (y.loc[:ORIGEM].to_numpy() == p6.to_numpy()).all(), (
        "2005-01 a 2026-10 difere da extração do Pedido 6")
    y.name = "ipca_mensal_pct"
    return y


def _obter_sidra(url: str) -> bytes:
    """GET HTTPS com verificação de certificado (padrão do ``urllib``)."""
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; data-client)"})
    with urllib.request.urlopen(pedido, timeout=120) as resp:
        return resp.read()


def baixar_extracao(raiz: Path = RAIZ, obter=_obter_sidra, agora: datetime | None = None) -> dict:
    """Baixa o SIDRA 1737/v63 e grava bruto, metadados e ``SHA256SUMS.txt`` em ``data/raw_extensao/nov2026/``.

    Confere tudo (``serie_com_nov2026``) ANTES de gravar; se 2026-11 faltar, nada é gravado.
    Recusa sobrescrever. ``obter(url) -> bytes`` permite testes sem rede. Devolve os metadados.
    """
    pasta = raiz / PASTA_NOVA
    if pasta.exists() and any(pasta.iterdir()):
        raise FileExistsError(f"{PASTA_NOVA.as_posix()} já tem arquivos; a extração é congelada.")
    conteudo_p6 = (raiz / ARQ_EXTRACAO_P6).read_bytes()
    assert sha256(conteudo_p6) == SHA_EXTRACAO_P6, "Extração do Pedido 6 alterada"
    agora = agora or datetime.now(timezone.utc)
    conteudo = obter(URL_SIDRA)
    y = serie_com_nov2026(conteudo, dados.carregar_ipca(raiz), conteudo_p6)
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
        "valor_2026_11": float(y.loc[MES_ALVO]),
        "igual_extracao_pedido6_ate_2026_10": True,
        "finalidade": "DEC-027 (b): confronto descritivo da previsão prospectiva de nov/2026 (Pedido EXT-0)",
        "calendario_divulgacao_ibge": CALENDARIO_IBGE,
    }
    texto_meta = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / nome_bruto).write_bytes(conteudo)
    (pasta / nome_meta).write_bytes(texto_meta)
    (raiz / ARQ_SHA_NOVO).write_bytes(
        f"{sha256(conteudo)}  {nome_bruto}\n{sha256(texto_meta)}  {nome_meta}\n".encode("utf-8"))
    return meta


def ler_extracao_nova(raiz: Path = RAIZ) -> tuple[bytes, dict]:
    """Lê a extração de ``data/raw_extensao/nov2026/`` conferindo os 3 arquivos, o manifesto e ``sha256_bruto``.

    Exige exatamente bruto, metadados e ``SHA256SUMS.txt`` na pasta, ambos os arquivos no
    manifesto com o hash registrado e ``sha256_bruto`` igual ao hash do bruto; levanta
    ``ValueError`` na divergência. Devolve ``(bytes do bruto, metadados)``.
    """
    pasta = raiz / PASTA_NOVA
    manifesto = {}
    for linha in (raiz / ARQ_SHA_NOVO).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            h, nome = linha.split(maxsplit=1)
            manifesto[nome.strip()] = h.lower()
    metas = sorted(pasta.glob(f"{PREFIXO_META}*.json"))
    if len(metas) != 1:
        raise ValueError(f"Esperado 1 arquivo de metadados em {PASTA_NOVA.as_posix()}, há {len(metas)}.")
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    esperados = {meta["arquivo_bruto"], metas[0].name}
    if set(manifesto) != esperados or {p.name for p in pasta.iterdir()} != esperados | {"SHA256SUMS.txt"}:
        raise ValueError(f"Arquivos de {PASTA_NOVA.as_posix()} diferentes do manifesto.")
    for nome, h in manifesto.items():
        if sha256((pasta / nome).read_bytes()) != h:
            raise ValueError(f"SHA-256 de {nome} diverge de SHA256SUMS.txt.")
    conteudo = (pasta / meta["arquivo_bruto"]).read_bytes()
    if sha256(conteudo) != meta["sha256_bruto"]:
        raise ValueError("SHA-256 do bruto diverge do campo sha256_bruto dos metadados.")
    return conteudo, meta


def observado_nov2026(raiz: Path = RAIZ) -> tuple[float, dict]:
    """Valor oficial de 2026-11 (% ao mês) da extração nova conferida, com as travas de ``serie_com_nov2026``."""
    conteudo, meta = ler_extracao_nova(raiz)
    y = serie_com_nov2026(conteudo, dados.carregar_ipca(raiz), (raiz / ARQ_EXTRACAO_P6).read_bytes())
    assert float(y.loc[MES_ALVO]) == meta["valor_2026_11"]
    return float(y.loc[MES_ALVO]), meta


# ================================================================ anterioridade (git)
def anterioridade_prospectiva(raiz: Path = RAIZ) -> dict:
    """Prova de anterioridade de ``e3_prospectiva_2026.csv`` pelo ``git log``.

    Exige: exatamente um commit tocou o arquivo, com data anterior a 2026-12-11; a cópia de
    trabalho não tem alteração (``git status``); o SHA-256 da cópia é igual ao do arquivo
    naquele commit. Devolve ``{commit, data, sha256}``.
    """
    def git(*args) -> bytes:
        return subprocess.run(["git", *args], cwd=raiz, capture_output=True, check=True).stdout

    log = git("log", "--format=%H %cI", "--", ARQ_PROSPECTIVA.as_posix()).decode("utf-8").split("\n")
    log = [l for l in log if l.strip()]
    assert len(log) == 1, f"e3_prospectiva_2026.csv foi gravado/alterado em {len(log)} commits"
    commit, data = log[0].split()
    assert pd.Timestamp(data).tz_convert("UTC") < pd.Timestamp(DIVULGACAO, tz="America/Sao_Paulo").tz_convert("UTC"), (
        f"Commit {commit} ({data}) não é anterior a {DIVULGACAO}")
    assert git("status", "--porcelain", "--", ARQ_PROSPECTIVA.as_posix()).strip() == b"", (
        "e3_prospectiva_2026.csv alterado depois do commit")
    atual = sha256((raiz / ARQ_PROSPECTIVA).read_bytes())
    assert atual == sha256(git("show", f"{commit}:{ARQ_PROSPECTIVA.as_posix()}")), "SHA-256 difere do commit"
    return {"commit": commit, "data": data, "sha256": atual}


# ================================================================ tabela do confronto
def montar_confronto(raiz: Path = RAIZ) -> pd.DataFrame:
    """As 14 linhas do confronto (7 modelos do P3 × 2 janelas, h = 1, alvo 2026-11), na ordem fixa dos modelos.

    ``erro = observado − previsto`` e ``erro_absoluto = |observado − previsto|``; previsões
    lidas de ``e3_prospectiva_2026.csv`` (sem alterá-lo); observado da extração nova.
    """
    prova = anterioridade_prospectiva(raiz)
    observado, meta = observado_nov2026(raiz)
    prosp = pd.read_csv(raiz / ARQ_PROSPECTIVA, dtype={"origem_m_t": str, "alvo": str})
    bloco = prosp[(prosp["h"] == 1) & (prosp["alvo"] == f"{MES_ALVO:%Y-%m}")]
    assert len(bloco) == 14 and set(bloco["origem_m_t"]) == {f"{ORIGEM:%Y-%m}"}
    assert bloco["observado"].isna().all() and bloco["erro"].isna().all(), "Prospectiva congelada com observado"
    linhas = []
    for janela in JANELAS:
        for modelo in MODELOS:
            r = bloco[(bloco["janela"] == janela) & (bloco["modelo"] == modelo)]
            assert len(r) == 1, f"{janela}/{modelo} ausente ou repetido"
            previsto = float(r["previsto"].iloc[0])
            linhas.append({
                "janela": janela, "modelo": modelo, "horizonte": 1, "origem": f"{ORIGEM:%Y-%m}",
                "mes_alvo": f"{MES_ALVO:%Y-%m}", "ipca_observado": observado, "ipca_previsto": previsto,
                "erro": observado - previsto, "erro_absoluto": abs(observado - previsto),
                "commit_pre_divulgacao": prova["commit"], "data_commit_pre_divulgacao": prova["data"],
                "sha256_prospectiva": prova["sha256"],
                "extracao_observado": f"{PASTA_NOVA.as_posix()}/{meta['arquivo_bruto']}",
                "sha256_extracao_observado": meta["sha256_bruto"], "nota": NOTA,
            })
    df = pd.DataFrame(linhas, columns=COLUNAS)
    assert len(df) == 14 and not df.isna().any(axis=None)
    return df


def main(argv=None) -> int:
    """``--baixar`` grava a extração nova; sem argumento, grava ``ext_t04_prospectiva_nov2026.csv`` (LF)."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--baixar", action="store_true", help="grava a extração nova do SIDRA em data/raw_extensao/nov2026/")
    if args.parse_args(argv).baixar:
        meta = baixar_extracao(RAIZ)
        print(f"[gravado] {PASTA_NOVA.as_posix()}/{meta['arquivo_bruto']} (SHA-256 {meta['sha256_bruto']}); "
              f"último mês {meta['ultimo_mes']}; 2026-11 = {meta['valor_2026_11']}")
        return 0
    destino = RAIZ / ARQ_SAIDA
    if destino.exists():
        raise FileExistsError(f"{ARQ_SAIDA.as_posix()} já existe; o confronto é congelado.")
    df = montar_confronto(RAIZ)
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False, lineterminator="\n")
    print(f"[ok] anterioridade: commit {df['commit_pre_divulgacao'].iloc[0]} em {df['data_commit_pre_divulgacao'].iloc[0]}")
    print(f"[ok] IPCA 2026-11 (SIDRA 1737/v63) = {df['ipca_observado'].iloc[0]}")
    print(f"[gravado] {ARQ_SAIDA.as_posix()}: {len(df)} linhas, 0 NaN")
    print(NOTA)
    return 0


if __name__ == "__main__":
    sys.exit(main())
