"""Testes do Pedido EXT-0 (DEC-027 b): confronto descritivo da previsão prospectiva congelada de nov/2026.

Conferem a anterioridade de ``results/predictions/e3_prospectiva_2026.csv`` (``git log`` e
SHA-256 congelado), a extração nova em ``data/raw_extensao/nov2026/`` (SHA-256, 2026-11
presente, extração do Pedido 6 intocada, trava que impede gravar sem 2026-11), a tabela
``results/tables/ext_t04_prospectiva_nov2026.csv`` (14 linhas, h = 1, alvo 2026-11, 0 NaN,
LF), o recálculo independente dos erros e a ausência de inferência, ordenação e termos
vedados, com a nota de exclusão de G1 e G2.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
ARQ_SCRIPT = RAIZ / "scripts" / "ext_confronto_nov2026.py"
ARQ_TABELA = RAIZ / "results" / "tables" / "ext_t04_prospectiva_nov2026.csv"
ARQ_PROSP = RAIZ / "results" / "predictions" / "e3_prospectiva_2026.csv"
PASTA_NOVA = RAIZ / "data" / "raw_extensao" / "nov2026"

SHA_PROSPECTIVA = "f0af9056ffeba85ecd8e2b943442a183dfb8e500907f2e1d78f2eb779af2c23e"
COMMIT_PROSPECTIVA = "946c81c434bbf352e53b7362fcc38954bb5e5971"
SHA_BRUTO_NOVO = "4f96402847b107f29d18c123fd68bd6aaaa12002b777fb70c27241d0df14a891"
NOME_BRUTO_NOVO = "ipca_sidra_t1737_v63_raw_20261212.json"
SHA_P6 = {
    "ipca_sidra_t1737_v63_raw_20261209.json": "6d9c1869506aa1581528c28e2a182d80e62c70ccfaf039b88858cb2dd57ac9cf",
    "ipca_sidra_t1737_v63_metadata_20261209.json": "6c9e2300c6e5599b6873b0074cd4c21bdc0c7c144204ae0b404fbf7f40892cfb",
}
# termos vedados montados por partes, para não aparecerem escritos nem neste arquivo
TERMOS_VEDADOS = ["su" + "pera", "ven" + "ce", "melhor " + "modelo", "cau" + "sa", "2026 mede o " + "viés"]

git_ausente = pytest.mark.skipif(shutil.which("git") is None or not (RAIZ / ".git").exists(),
                                 reason="git ou repositório ausente")


@pytest.fixture(scope="module")
def cf():
    """Módulo ``scripts/ext_confronto_nov2026.py`` importado pelo caminho."""
    spec = importlib.util.spec_from_file_location("ext_confronto_nov2026", ARQ_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tabela():
    """``ext_t04_prospectiva_nov2026.csv`` gravada."""
    return pd.read_csv(ARQ_TABELA, dtype={"origem": str, "mes_alvo": str})


def _sha(caminho: Path) -> str:
    import hashlib
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


# ================================================================ anterioridade
@git_ausente
def test_prospectiva_congelada_e_anterior_a_divulgacao(cf) -> None:
    """``e3_prospectiva_2026.csv`` mantém o SHA-256 congelado e foi gravado num único commit anterior a 2026-12-11."""
    assert _sha(ARQ_PROSP) == SHA_PROSPECTIVA
    log = subprocess.run(["git", "log", "--format=%H %cI", "--", "results/predictions/e3_prospectiva_2026.csv"],
                         cwd=RAIZ, capture_output=True, text=True, check=True).stdout.split()
    assert log[0] == COMMIT_PROSPECTIVA and len(log) == 2
    assert pd.Timestamp(log[1]) < pd.Timestamp("2026-12-11T00:00:00-03:00")
    assert cf.anterioridade_prospectiva(RAIZ) == {"commit": COMMIT_PROSPECTIVA, "data": log[1], "sha256": SHA_PROSPECTIVA}


# ================================================================ extração nova
def test_extracao_nova_com_2026_11(cf) -> None:
    """A extração nova tem o SHA-256 registrado e 2026-11 = 0,36 no bruto; a extração do Pedido 6 segue intocada."""
    conteudo, meta = cf.ler_extracao_nova(RAIZ)
    assert cf.sha256(conteudo) == SHA_BRUTO_NOVO == meta["sha256_bruto"] and meta["arquivo_bruto"] == NOME_BRUTO_NOVO
    assert meta["ultimo_mes"] == "2026-11" and meta["url_consulta"] == cf.URL_SIDRA
    novembro = [r for r in json.loads(conteudo.decode("utf-8"))[1:] if r["D3C"] == "202611"]
    assert len(novembro) == 1 and novembro[0]["V"] == "0.36" and novembro[0]["D2C"] == "63"
    pasta_p6 = RAIZ / "data" / "raw_extensao"
    for nome, h in SHA_P6.items():
        assert _sha(pasta_p6 / nome) == h
    assert (pasta_p6 / "SHA256SUMS.txt").read_text(encoding="utf-8") == "".join(f"{h}  {n}\n" for n, h in SHA_P6.items())
    assert cf.observado_nov2026(RAIZ) == (0.36, meta)


@git_ausente
def test_extracao_nova_protegida_pelo_gitattributes() -> None:
    """Os 3 arquivos de ``data/raw_extensao/nov2026/`` são ``-text`` (bytes exatos em qualquer checkout)."""
    arquivos = [f"data/raw_extensao/nov2026/{p.name}" for p in PASTA_NOVA.iterdir()]
    saida = subprocess.run(["git", "check-attr", "text", "--", *arquivos], cwd=RAIZ,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(saida) == 3 and all(l.endswith(": text: unset") for l in saida)


def test_extracao_nova_alterada_e_rejeitada(cf, tmp_path) -> None:
    """Um byte a mais no bruto, ou um arquivo extra na pasta, faz a leitura falhar."""
    destino = tmp_path / "data" / "raw_extensao" / "nov2026"
    shutil.copytree(PASTA_NOVA, destino)
    (destino / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifesto"):
        cf.ler_extracao_nova(tmp_path)
    (destino / "extra.json").unlink()
    arq = destino / NOME_BRUTO_NOVO
    arq.write_bytes(arq.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        cf.ler_extracao_nova(tmp_path)


def _raiz_temporaria(tmp_path: Path) -> Path:
    """Raiz temporária com ``data/raw/`` e a extração do Pedido 6 (necessárias à conferência da extração nova)."""
    shutil.copytree(RAIZ / "data" / "raw", tmp_path / "data" / "raw")
    (tmp_path / "data" / "raw_extensao").mkdir(parents=True)
    for nome in SHA_P6:
        shutil.copy2(RAIZ / "data" / "raw_extensao" / nome, tmp_path / "data" / "raw_extensao" / nome)
    return tmp_path


def test_trava_sem_2026_11_nao_grava_nada(cf, tmp_path) -> None:
    """Sem 2026-11 na resposta do SIDRA, ``baixar_extracao`` para (mostrando os últimos registros) e não grava nada."""
    raiz = _raiz_temporaria(tmp_path)
    sem_nov = (RAIZ / "data" / "raw_extensao" / "ipca_sidra_t1737_v63_raw_20261209.json").read_bytes()
    with pytest.raises(AssertionError, match="2026-11 AUSENTE") as erro:
        cf.baixar_extracao(raiz, obter=lambda url: sem_nov)
    assert '"D3C": "202610"' in str(erro.value)
    assert not (raiz / "data" / "raw_extensao" / "nov2026").exists()
    regs = json.loads(sem_nov.decode("utf-8"))
    vazio = json.dumps(regs + [dict(regs[-1], D3C="202611", V="...")], ensure_ascii=False).encode("utf-8")
    with pytest.raises(AssertionError, match="2026-11 AUSENTE"):
        cf.baixar_extracao(raiz, obter=lambda url: vazio)


def test_baixar_grava_confere_e_recusa_sobrescrever(cf, tmp_path) -> None:
    """Com 2026-11 (sem rede): grava bruto, metadados e manifesto conferíveis; a segunda chamada é recusada."""
    raiz = _raiz_temporaria(tmp_path)
    conteudo = (PASTA_NOVA / NOME_BRUTO_NOVO).read_bytes()
    meta = cf.baixar_extracao(raiz, obter=lambda url: conteudo, agora=pd.Timestamp("2026-12-12T04:38:48+00:00"))
    assert meta["valor_2026_11"] == 0.36 and meta["arquivo_bruto"] == NOME_BRUTO_NOVO
    assert cf.ler_extracao_nova(raiz)[0] == conteudo
    with pytest.raises(FileExistsError):
        cf.baixar_extracao(raiz, obter=lambda url: conteudo)


def test_ultimos_registros(cf) -> None:
    """``ultimos_registros`` devolve o texto JSON literal dos n últimos registros."""
    texto = json.dumps([{"a": 1}, {"b": "ç"}, {"c": 3}]).encode("utf-8")
    assert cf.ultimos_registros(texto, 2) == '{"b": "ç"}\n{"c": 3}'


# ================================================================ tabela do confronto
def test_tabela_14_linhas_h1_novembro(cf, tabela) -> None:
    """14 linhas = 7 modelos do P3 × 2 janelas, h = 1, origem 2026-10, alvo 2026-11, 0 NaN, LF, ordem fixa."""
    assert list(tabela.columns) == cf.COLUNAS and len(tabela) == 14
    assert not tabela.isna().any(axis=None)
    assert (tabela["horizonte"] == 1).all() and (tabela["origem"] == "2026-10").all()
    assert (tabela["mes_alvo"] == "2026-11").all()
    assert list(zip(tabela["janela"], tabela["modelo"])) == [
        (j, m) for j in ("expansiva", "deslizante96")
        for m in ("ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf")]
    texto = ARQ_TABELA.read_bytes()
    assert b"\r" not in texto and texto.endswith(b"\n")


def test_erros_recalculados_independentemente(tabela) -> None:
    """``erro`` e ``erro_absoluto`` batem com o observado lido direto do bruto novo e o previsto do arquivo congelado."""
    regs = json.loads((PASTA_NOVA / NOME_BRUTO_NOVO).read_bytes().decode("utf-8"))[1:]
    observado = float(next(r["V"] for r in regs if r["D3C"] == "202611"))
    prosp = pd.read_csv(ARQ_PROSP, dtype={"alvo": str})
    prosp = prosp[(prosp["h"] == 1) & (prosp["alvo"] == "2026-11")].set_index(["janela", "modelo"])
    for _, r in tabela.iterrows():
        previsto = float(prosp.loc[(r["janela"], r["modelo"]), "previsto"])
        assert r["ipca_observado"] == observado == 0.36 and r["ipca_previsto"] == previsto
        assert r["erro"] == observado - previsto and r["erro_absoluto"] == abs(observado - previsto)


def test_metadados_e_nota_na_tabela(tabela) -> None:
    """Hash e data do commit pré-divulgação, SHA-256 do arquivo congelado e da extração, e a nota de exclusão de G1/G2."""
    assert (tabela["commit_pre_divulgacao"] == COMMIT_PROSPECTIVA).all()
    assert (tabela["data_commit_pre_divulgacao"] == "2026-12-09T01:19:12-03:00").all()
    assert (tabela["sha256_prospectiva"] == SHA_PROSPECTIVA).all()
    assert (tabela["extracao_observado"] == f"data/raw_extensao/nov2026/{NOME_BRUTO_NOVO}").all()
    assert (tabela["sha256_extracao_observado"] == SHA_BRUTO_NOVO).all()
    nota = tabela["nota"].iloc[0]
    assert tabela["nota"].nunique() == 1 and "puramente descritivo de 1 único mês" in nota
    assert "G1 e G2" in nota and "limitação declarada" in nota and "não foram congelados antes da divulgação" in nota


def test_sem_inferencia_ordenacao_nem_termos_vedados(cf, tabela) -> None:
    """Nenhuma coluna de DM, Holm, p-valor ou ordenação; script sem funções de inferência; nenhum termo vedado."""
    for c in tabela.columns:
        assert not any(t in c.lower() for t in ("dm", "holm", "p_", "rank", "posicao", "ordem", "veredito")), c
    fonte = ARQ_SCRIPT.read_text(encoding="utf-8")
    assert "imecd.inferencia" not in fonte and "comparar_dm" not in fonte and "ajustar_holm" not in fonte
    for texto in (fonte.lower(), ARQ_TABELA.read_text(encoding="utf-8").lower(),
                  Path(__file__).read_text(encoding="utf-8").lower()):
        for termo in TERMOS_VEDADOS:
            assert termo not in texto, termo


def test_main_recusa_sobrescrever(cf) -> None:
    """Com a tabela já gravada, ``main`` recusa sobrescrevê-la."""
    with pytest.raises(FileExistsError):
        cf.main([])
