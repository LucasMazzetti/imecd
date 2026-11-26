"""Leitura e validação da extração bruta do IPCA (SIDRA/IBGE Tabela 1737) com conferência de hash SHA-256 e recorte 2005–2025.

Reproduz as seções 1.3, 2.1, 3.1 e 3.2 do notebook congelado da Semana 10
(``notebooks/01_semana10_EDA_modelagem.ipynb``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
ARQ_BRUTO = Path("data") / "raw" / "ipca_sidra_t1737_raw_20261017.json"
ARQ_META = Path("data") / "raw" / "ipca_sidra_t1737_metadata_20261017.json"

INICIO_AMOSTRA = "2005-01-01"
FIM_AMOSTRA = "2025-12-01"
N_MESES_AMOSTRA = 252
VARIAVEL_IPCA_MENSAL = "63"
VARIAVEL_NUMERO_INDICE = "2266"


def calcular_sha256(conteudo: bytes) -> str:
    """Calcula o hash SHA-256 (hexadecimal, minúsculo) de uma sequência de bytes."""
    return hashlib.sha256(conteudo).hexdigest()


def ler_bruto_verificado(raiz: Path | None = None) -> bytes:
    """Lê os bytes da extração bruta congelada e confere o SHA-256 contra os metadados.

    Parâmetros
    ----------
    raiz:
        Pasta raiz do repositório (contém ``data/raw/``). Se ``None``, usa a raiz
        deduzida a partir da localização deste módulo.

    Levanta ``ValueError`` se o hash divergir do campo ``sha256_bruto`` dos metadados
    (regra 8 da Seção 6.3 do plano).
    """
    raiz = RAIZ_REPOSITORIO if raiz is None else Path(raiz)
    conteudo = (raiz / ARQ_BRUTO).read_bytes()
    meta = json.loads((raiz / ARQ_META).read_text(encoding="utf-8"))
    sha = calcular_sha256(conteudo)
    if sha != str(meta["sha256_bruto"]).lower():
        raise ValueError(
            "Hash SHA-256 diverge do registrado nos metadados: arquivo bruto alterado!"
        )
    return conteudo


def tabela_larga(conteudo: bytes) -> pd.DataFrame:
    """Converte o JSON da API SIDRA em tabela larga mensal (var_mensal_pct e numero_indice).

    Segue exatamente as seções 2.1 e 3.1 do notebook da Semana 10: descarta o
    cabeçalho, converte a vírgula decimal, pivota por variável e ordena por mês.
    """
    registros = json.loads(conteudo.decode("utf-8"))
    registros = registros[1:]
    bruto = pd.DataFrame(
        {
            "mes": [r["D3C"] for r in registros],
            "variavel": [r["D2C"] for r in registros],
            "unidade": [r["MN"] for r in registros],
            "valor": [r["V"] for r in registros],
        }
    )
    bruto["valor_num"] = pd.to_numeric(
        bruto["valor"].str.replace(",", "."), errors="coerce"
    )
    largo = bruto.pivot(index="mes", columns="variavel", values="valor_num")
    largo.index = pd.to_datetime(largo.index, format="%Y%m")
    largo = largo.sort_index().rename(
        columns={
            VARIAVEL_IPCA_MENSAL: "var_mensal_pct",
            VARIAVEL_NUMERO_INDICE: "numero_indice",
        }
    )
    return largo


def carregar_ipca(raiz: Path | None = None) -> pd.Series:
    """Retorna a série mensal do IPCA (% ao mês, variável 63) de 2005-01 a 2025-12.

    A extração bruta é lida com conferência obrigatória de SHA-256. A série
    resultante tem frequência ``MS``, 252 observações e nenhum valor ausente
    (asserts idênticos aos da seção 3.2 do notebook da Semana 10).
    """
    largo = tabela_larga(ler_bruto_verificado(raiz))
    y = largo.loc[INICIO_AMOSTRA:FIM_AMOSTRA, "var_mensal_pct"].asfreq("MS")
    y.name = "ipca_mensal_pct"
    assert len(y) == N_MESES_AMOSTRA and y.isna().sum() == 0, (
        "Recorte 2005–2025 incompleto"
    )
    assert y.index.max() <= pd.Timestamp(FIM_AMOSTRA), "Há observações posteriores a 2025"
    return y
