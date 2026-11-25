"""Testes automatizados do pacote de trabalho WP-01 (estrutura, hashes, decisões e verificador)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 em hexadecimal de um arquivo."""
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_estrutura_minima_repositorio() -> None:
    """Verifica a existência das pastas, arquivos da raiz e stubs de src/imecd/ da Seção 7."""
    pastas_obrigatorias = [
        "data/raw",
        "src/imecd",
        "scripts",
        "notebooks",
        "results/semana10",
        "results/predictions",
        "results/tables",
        "results/figures",
        "tests",
        "docs",
        "article",
        "extensions",
    ]
    for pasta in pastas_obrigatorias:
        caminho = RAIZ / pasta
        assert caminho.exists() and caminho.is_dir(), f"Pasta obrigatória ausente: {pasta}"

    arquivos_obrigatorios = [
        "README.md",
        "LICENSE",
        "requirements.txt",
        "ambiente_testado.md",
        ".gitignore",
        "verificar_resultados.py",
        "docs/plano_conclusao_imecd.md",
        "docs/diario_decisoes.md",
        "docs/registro_uso_ia.md",
        "data/raw/ipca_sidra_t1737_raw_20261017.json",
        "data/raw/ipca_sidra_t1737_metadata_20261017.json",
        "data/raw/SHA256SUMS.txt",
        "notebooks/01_semana10_EDA_modelagem.ipynb",
        "results/semana10/SHA256SUMS.txt",
        "results/semana10/t05_previsoes_fora_da_amostra.csv",
        "results/semana10/t06_metricas_2013_2025.csv",
        "results/semana10/t07_diebold_mariano.csv",
    ]
    for arq in arquivos_obrigatorios:
        caminho = RAIZ / arq
        assert caminho.exists() and caminho.is_file(), f"Arquivo obrigatório ausente: {arq}"

    modulos_imecd = [
        "__init__.py",
        "dados.py",
        "atributos.py",
        "protocolo.py",
        "benchmarks.py",
        "econometria.py",
        "ml.py",
        "inferencia.py",
        "avaliacao.py",
        "figuras.py",
    ]
    for mod in modulos_imecd:
        caminho_mod = RAIZ / "src" / "imecd" / mod
        assert caminho_mod.exists() and caminho_mod.is_file(), f"Módulo ausente: src/imecd/{mod}"
        conteudo = caminho_mod.read_text(encoding="utf-8").strip()
        assert '"""' in conteudo, f"Módulo src/imecd/{mod} deve conter docstring em português"


def test_diario_decisoes_contem_dec001_a_dec017() -> None:
    """Verifica se docs/diario_decisoes.md preserva DEC-001 a DEC-012 e inclui DEC-013 a DEC-017."""
    diario = (RAIZ / "docs" / "diario_decisoes.md").read_text(encoding="utf-8")
    for numero in range(1, 18):
        codigo = f"DEC-{numero:03d}"
        assert codigo in diario, f"Decisão {codigo} não encontrada em docs/diario_decisoes.md"

    assert "2026-11-25" in diario
    assert "Etapa 3 (pré-registro)" in diario
    assert "antes de ver resultados" in diario
    assert "Lucas Sanábio Mazzetti Ferreira" in diario
    assert "docs/plano_conclusao_imecd.md" in diario


def test_integridade_hashes_dados_brutos_e_notebook() -> None:
    """Verifica o SHA-256 dos arquivos brutos em data/raw/ e do notebook da Semana 10."""
    manifesto_raw = (RAIZ / "data" / "raw" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    linhas = [linha.strip() for linha in manifesto_raw.splitlines() if linha.strip()]
    assert len(linhas) == 2

    for linha in linhas:
        esperado, nome = linha.split(maxsplit=1)
        arq = RAIZ / "data" / "raw" / Path(nome.lstrip("*")).name
        assert arq.exists(), f"Arquivo listado em data/raw/SHA256SUMS.txt não existe: {arq.name}"
        assert _sha256(arq) == esperado.lower()

    meta = json.loads(
        (RAIZ / "data" / "raw" / "ipca_sidra_t1737_metadata_20261017.json").read_text(
            encoding="utf-8"
        )
    )
    bruto = RAIZ / "data" / "raw" / "ipca_sidra_t1737_raw_20261017.json"
    assert _sha256(bruto) == meta["sha256_bruto"].lower()

    nb = RAIZ / "notebooks" / "01_semana10_EDA_modelagem.ipynb"
    assert nb.exists()
    hashes_validos_nb = {
        "c9cd25abc7a2cb6e6adcfe3f6d6d8b56cbc613bfcd0211b8da7c8b236e5fd0e4",
        "91cdc7a323f54863be31a90f92972b75e0494c35e47608c002473cb592c49275",
    }
    assert _sha256(nb) in hashes_validos_nb


def test_ausencia_caminhos_pessoais_no_codigo() -> None:
    """Garante que verificar_resultados.py e src/imecd/*.py não contenham caminhos pessoais."""
    padroes_proibidos = ["C:\\", "c:\\", "Users\\", "users\\", "PICHAU"]
    arquivos_codigo = [RAIZ / "verificar_resultados.py"] + list(
        (RAIZ / "src" / "imecd").glob("*.py")
    )

    for arq in arquivos_codigo:
        texto = arq.read_text(encoding="utf-8")
        for padrao in padroes_proibidos:
            assert padrao not in texto, (
                f"Caminho absoluto/pessoal proibido ({padrao!r}) encontrado em {arq.name}"
            )


def test_execucao_verificar_resultados() -> None:
    """Executa verificar_resultados.py e confirma código de saída 0 e mensagem TUDO CONFERE."""
    resultado = subprocess.run(
        [sys.executable, str(RAIZ / "verificar_resultados.py")],
        cwd=str(RAIZ),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert resultado.returncode == 0, (
        f"verificar_resultados.py falhou com código {resultado.returncode}:\n"
        f"STDOUT:\n{resultado.stdout}\nSTDERR:\n{resultado.stderr}"
    )
    assert "TUDO CONFERE" in resultado.stdout
