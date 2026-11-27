"""Testes do `.gitattributes` (achado 2 da revisão): quebras de linha não podem alterar arquivos conferidos byte a byte.

Num clone limpo no Windows com ``core.autocrlf=true``, o Git troca LF por CRLF nos arquivos de
texto. Os arquivos conferidos por SHA-256 (``data/raw``, ``results`` e o notebook congelado da
Semana 10) precisam sair do repositório com os bytes exatos, e ``docs/dados.js`` precisa sair
com LF, como o exportador grava. Os testes consultam o próprio Git (``git check-attr``).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (RAIZ / ".git").exists(), reason="git ou repositório ausente"
)


def _atributos(arquivos: list[str]) -> dict[str, dict[str, str]]:
    """Atributos ``text`` e ``eol`` de cada arquivo segundo ``git check-attr``."""
    saida = subprocess.run(["git", "check-attr", "text", "eol", "--", *arquivos], cwd=RAIZ,
                           capture_output=True, text=True, check=True).stdout
    attrs: dict[str, dict[str, str]] = {}
    for linha in saida.splitlines():
        arq, nome, valor = (p.strip() for p in linha.rsplit(":", 2))
        attrs.setdefault(arq, {})[nome] = valor
    return attrs


def _rastreados(prefixo: str) -> list[str]:
    """Arquivos rastreados pelo Git sob ``prefixo``."""
    return subprocess.run(["git", "ls-files", prefixo], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.split()


def test_arquivos_conferidos_por_hash_sem_conversao() -> None:
    """``data/raw``, ``results`` e o notebook congelado são ``-text``: o Git nunca converte as quebras de linha."""
    arquivos = _rastreados("data/raw") + _rastreados("results") + ["notebooks/01_semana10_EDA_modelagem.ipynb"]
    assert len(arquivos) > 10
    for arq, a in _atributos(arquivos).items():
        assert a["text"] == "unset", arq


def test_dados_js_e_codigo_com_lf() -> None:
    """``docs/dados.js`` e os arquivos de código e texto saem com LF em qualquer configuração."""
    arquivos = ["docs/dados.js", "docs/caderno.js", "docs/index.html", "docs/caderno.css",
                "scripts/exportar_painel.py", "README.md"]
    for arq, a in _atributos(arquivos).items():
        assert a["text"] == "set" and a["eol"] == "lf", arq
