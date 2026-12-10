"""Testes do Pedido EXT-2 (DEC-029): dados exógenos da extensão em ``data/raw_exogenas/``.

Conferem o SHA-256 dos 10 arquivos copiados do V6, a proteção ``-text`` no
``.gitattributes``, os asserts de disponibilidade de cada série (testes negativos), a
ausência de colunas em nível bruto, 0 meses m(t) sem Focus com ``Data <= dia 14`` em
h = 1, 2, 3, 6 e 12, e 0 NaN nos 252 meses de ``data/processed/ext_exogenas_alinhadas.csv``.

Os 252 meses (2005-01 a 2025-12) são a grade mensal completa do recorte P3 usada na
preparação das exógenas (treino e avaliação); não são origens de previsão. O P3 tem 155
origens distintas de previsão (2013-01 a 2025-11, DEC-019), todas dentro dessa grade.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "data" / "raw_exogenas"
ARQ_CSV = RAIZ / "data" / "processed" / "ext_exogenas_alinhadas.csv"

# hashes levantados no Pedido EXT-1b (arquivos do V6, extraídos em 2026-11-02)
HASHES_EXT1B = {
    "bcb_olinda_focus_ipca_mensal_raw_20261102.json": "fd59dfc35fc4dbf368ee570d2bd9de1493711812fb5482798febd85591ba9266",
    "bcb_olinda_focus_ipca_mensal_metadata_20261102.json": "2b200888cf118d1d76e8924bada81b0ddf29dfaa7b4b2f98351822b866a4b60d",
    "bcb_sgs_432_selic_meta_raw_20261102.json": "36fc5184f78f41402dddc7f5968019af2ec79b007208fad85887a474ec6b5d3d",
    "bcb_sgs_432_selic_meta_metadata_20261102.json": "2d8e3239d65345377171246ad83baa7e64f1b78096b4912bfa09656832efa79d",
    "bcb_sgs_3698_cambio_ptax_raw_20261102.json": "0dcc8288ed4ea9cd63544f3efd2f1be15585efeb13785301a762b766a9672881",
    "bcb_sgs_3698_cambio_ptax_metadata_20261102.json": "7cc98462847ea5cd2d47fedbf5628e9af9bd49a327fa866f0072db9faaa2ede2",
    "bcb_sgs_24363_ibcbr_raw_20261102.json": "4ba45593d4f40636b33ca80c1dfca0b5e742928666c030412a4396bf6c317464",
    "bcb_sgs_24363_ibcbr_metadata_20261102.json": "6f7bafd5b2178842a3fb1b6dfa13e76e67618045cce3b9f5175956f582545ea1",
    "epu_brasil_baker_bloom_davis_raw_20261102.csv": "00c6d37d10d3539ebd67fd186c3827bec577e6687763e1c22689059be607c5e3",
    "epu_brasil_baker_bloom_davis_metadata_20261102.json": "3bcce6b6176fa73651f9a6d62987e9078e94649e6e31173af397ac28ff84d708",
}
ORIGEM_TESTE = pd.Timestamp("2015-06-01")  # um mês m(t) da grade (também origem do P3)


@pytest.fixture(scope="module")
def px():
    """Módulo ``scripts/preparar_exogenas_ext.py`` importado pelo caminho."""
    spec = importlib.util.spec_from_file_location("preparar_exogenas_ext", RAIZ / "scripts" / "preparar_exogenas_ext.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def brutos(px):
    """Brutos de ``data/raw_exogenas/`` com SHA-256 conferido."""
    return px.ler_brutos_verificados(RAIZ)


@pytest.fixture(scope="module")
def tab(px, brutos):
    """Tabela alinhada recalculada a partir dos brutos."""
    return px.montar_exogenas(brutos)


@pytest.fixture(scope="module")
def csv():
    """Tabela alinhada gravada (texto, sem conversão)."""
    return pd.read_csv(ARQ_CSV, dtype=str, keep_default_na=False)


# ================================================================ SHA-256 e .gitattributes
def test_sha256_de_todos_os_arquivos(px) -> None:
    """Os 10 arquivos têm o SHA-256 do manifesto, que é o mesmo levantado no V6 (EXT-1b)."""
    linhas = (PASTA / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    manifesto = {nome: h for h, nome in (l.split(maxsplit=1) for l in linhas)}
    assert manifesto == HASHES_EXT1B
    assert sorted(p.name for p in PASTA.iterdir()) == sorted([*HASHES_EXT1B, "SHA256SUMS.txt"])
    for nome, h in HASHES_EXT1B.items():
        assert px.sha256((PASTA / nome).read_bytes()) == h, nome
    assert set(px.ler_brutos_verificados(RAIZ)) == {"focus", "selic", "cambio", "ibcbr", "epu"}


def test_arquivo_alterado_ou_extra_e_rejeitado(px, tmp_path) -> None:
    """Um byte a mais num bruto, ou um arquivo fora do manifesto, faz a leitura falhar."""
    destino = tmp_path / "data" / "raw_exogenas"
    shutil.copytree(PASTA, destino)
    (destino / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fora do manifesto"):
        px.ler_brutos_verificados(tmp_path)
    (destino / "extra.json").unlink()
    arq = destino / "bcb_sgs_24363_ibcbr_raw_20261102.json"
    arq.write_bytes(arq.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        px.ler_brutos_verificados(tmp_path)


@pytest.mark.skipif(shutil.which("git") is None or not (RAIZ / ".git").exists(), reason="git ou repositório ausente")
def test_gitattributes_protege_raw_exogenas() -> None:
    """``data/raw_exogenas/**`` é ``-text``: o Git nunca converte as quebras de linha desses arquivos."""
    regras = [l.split() for l in (RAIZ / ".gitattributes").read_text(encoding="utf-8").splitlines()]
    assert ["data/raw_exogenas/**", "-text"] in regras
    arquivos = [f"data/raw_exogenas/{n}" for n in [*HASHES_EXT1B, "SHA256SUMS.txt"]]
    saida = subprocess.run(["git", "check-attr", "text", "--", *arquivos], cwd=RAIZ,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(saida) == 11 and all(l.endswith(": text: unset") for l in saida)


# ================================================================ asserts de disponibilidade (negativos)
def _com(tab: pd.DataFrame, coluna: str, valor) -> pd.DataFrame:
    """Cópia da tabela com ``coluna`` alterada no mês m(t) = 2015-06."""
    t = tab.copy()
    t.loc[t["origem_m_t"] == ORIGEM_TESTE, coluna] = valor
    return t


@pytest.mark.parametrize("coluna, valor, mensagem", [
    ("data_ref_selic", pd.Timestamp("2015-07-15"), "Selic"),
    ("focus_coleta_h1", pd.Timestamp("2015-07-15"), "Focus h=1"),
    ("focus_coleta_h12", pd.Timestamp("2015-07-15"), "Focus h=12"),
    ("data_ref_cambio", pd.Timestamp("2015-07-01"), "Câmbio"),
    ("data_ref_epu", pd.Timestamp("2015-07-01"), "EPU"),
    ("data_ref_ibcbr", pd.Timestamp("2015-05-01"), "IBC-Br"),
])
def test_assert_falha_com_dado_posterior_ao_limite(px, tab, coluna, valor, mensagem) -> None:
    """Para cada série, uma data posterior ao limite (dia 14 de m(t)+1, m(t) ou m(t)−2) faz o assert falhar."""
    px.conferir_disponibilidade(tab)
    with pytest.raises(AssertionError, match=mensagem):
        px.conferir_disponibilidade(_com(tab, coluna, valor))


def test_assert_de_lacuna_nas_series_mensais(px, tab) -> None:
    """Câmbio, EPU ou IBC-Br com mês anterior ao limite (lacuna) também falham."""
    for coluna, valor in (("data_ref_cambio", "2015-05-01"), ("data_ref_epu", "2015-05-01"), ("data_ref_ibcbr", "2015-03-01")):
        with pytest.raises(AssertionError, match="Lacuna"):
            px.conferir_disponibilidade(_com(tab, coluna, pd.Timestamp(valor)))


def _perturbar(brutos: dict, serie: str, depois: pd.Timestamp) -> dict:
    """Troca por 99 todos os valores da ``serie`` com data posterior a ``depois`` (o resto fica igual)."""
    novo = dict(brutos)
    if serie == "focus":
        js = json.loads(brutos["focus"].decode("utf-8"))
        for r in js["value"]:
            if pd.Timestamp(r["Data"]) > depois:
                r["Mediana"] = 99.0
        novo["focus"] = json.dumps(js).encode("utf-8")
    elif serie == "epu":
        df = pd.read_csv(io.StringIO(brutos["epu"].decode("utf-8")))
        datas = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
        df.loc[datas > depois, "Brazil_Policy_Index"] = 99.0
        novo["epu"] = df.to_csv(index=False).encode("utf-8")
    else:
        regs = json.loads(brutos[serie].decode("utf-8"))
        for r in regs:
            if pd.to_datetime(r["data"], format="%d/%m/%Y") > depois:
                r["valor"] = "99"
        novo[serie] = json.dumps(regs).encode("utf-8")
    return novo


@pytest.mark.parametrize("serie, depois", [
    ("focus", pd.Timestamp("2015-07-14")),
    ("selic", pd.Timestamp("2015-07-14")),
    ("cambio", pd.Timestamp("2015-06-01")),
    ("epu", pd.Timestamp("2015-06-01")),
    ("ibcbr", pd.Timestamp("2015-04-01")),
])
def test_dado_posterior_ao_limite_nao_muda_o_mes(px, brutos, tab, serie, depois) -> None:
    """Alterar todos os dados de uma série posteriores ao limite do mês m(t) = 2015-06 não muda a linha desse mês."""
    alterada = px.montar_exogenas(_perturbar(brutos, serie, depois))
    a = tab[tab["origem_m_t"] == ORIGEM_TESTE].reset_index(drop=True)
    b = alterada[alterada["origem_m_t"] == ORIGEM_TESTE].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert not tab.equals(alterada), "a perturbação deveria mudar algum mês posterior"


# ================================================================ colunas, Focus e NaN
def test_grade_de_252_meses_contem_as_155_origens_do_p3(px) -> None:
    """A grade tem 252 meses (2005-01 a 2025-12); as origens de previsão do P3 são outra coisa: 155
    distintas (2013-01 a 2025-11 em ``results/predictions/e3_previsoes.csv``), todas dentro da grade."""
    assert len(px.MESES_GRADE) == 252
    assert (f"{px.MESES_GRADE[0]:%Y-%m}", f"{px.MESES_GRADE[-1]:%Y-%m}") == ("2005-01", "2025-12")
    origens_p3 = pd.read_csv(RAIZ / "results" / "predictions" / "e3_previsoes.csv", usecols=["origem_m_t"],
                             dtype=str)["origem_m_t"].unique()
    assert len(origens_p3) == 155 and (min(origens_p3), max(origens_p3)) == ("2013-01", "2025-11")
    assert set(origens_p3) <= {f"{m:%Y-%m}" for m in px.MESES_GRADE}


def test_sem_colunas_em_nivel_bruto(px, csv) -> None:
    """Só variações (Δ em p.p. ou 100·Δlog) e o Focus do mês-alvo; nenhuma coluna em nível, e IBC-Br sem Δlog de 1 mês."""
    assert list(csv.columns) == px.COLUNAS
    assert px.colunas_em_nivel(csv.columns) == []
    for proibida in ("selic_meta_aa", "cambio_ptax_mensal", "epu_brasil_indice", "epu_brasil_ma3", "ibcbr_indice", "ibcbr_dlog1"):
        assert proibida not in csv.columns
    assert px.colunas_em_nivel(["selic_meta_aa", "cambio_dlog1", "epu_mm3"]) == ["selic_meta_aa", "epu_mm3"]


def test_zero_meses_sem_focus_com_dia_14(px, tab, csv) -> None:
    """Nenhum mês m(t) da grade 2005-01..2025-12 fica sem Focus em h = 1, 2, 3, 6, 12 com ``Data <= dia 14`` de m(t)+1."""
    assert px.meses_sem_focus(tab) == {h: [] for h in (1, 2, 3, 6, 12)}
    for h in (1, 2, 3, 6, 12):
        assert (csv[f"focus_coleta_h{h}"] <= csv["corte"]).all() and (csv["corte"].str[-2:] == "14").all()
    sem = _com(tab, "focus_h6", float("nan"))
    with pytest.raises(AssertionError, match="sem Focus"):
        px.conferir_focus(sem)


def test_zero_nan_nos_252_meses_da_grade(px, tab, csv) -> None:
    """Os 252 meses da grade (2005-01 a 2025-12) sem NaN; o CSV gravado (LF) é exatamente o recalculado."""
    assert len(csv) == 252 and list(csv["origem_m_t"]) == [f"{m:%Y-%m}" for m in px.MESES_GRADE]
    assert not (csv == "").any().any()
    assert not tab.isna().any().any()
    px.conferir_tabela(tab)
    texto = ARQ_CSV.read_bytes()
    assert b"\r" not in texto
    assert px.formatar(tab).to_csv(index=False, lineterminator="\n").encode("utf-8") == texto


# texto literal integral aprovado da DEC-029 (coluna "Decisão Atual")
TEXTO_DEC_029 = (
    "DEC-029 (09/12/2026) — Dados exógenos da DEC-026. Fonte: os 5 brutos do V6 extraídos em 2026-11-02 "
    "(Focus/Olinda ExpectativaMercadoMensais, Mediana, baseCalculo=0; SGS 432; SGS 3698; SGS 24363; EPU "
    "Baker-Bloom-Davis Brasil), copiados sem alteração, com SHA-256, sem download novo. Disponibilidade na "
    "origem m(t), com informação até o dia 14 de m(t)+1: Focus e Selic com data <= dia 14; câmbio e EPU até "
    "m(t); IBC-Br até m(t)-2. Transformações: Selic Δ1 e Δ12 (p.p.); câmbio 100·Δlog 1 e 12; EPU 100·Δlog 1 "
    "e 100·Δlog da MM3; IBC-Br 100·Δlog 12 (e Δlog 1 só se dessazonalizado). Nenhuma variável em nível. "
    "Revisão: Focus, Selic e câmbio não são revisados; EPU e IBC-Br na safra de 2026-11-02 (limitação "
    "declarada, DEC-026 item 7). Cada defasagem é verificada por assert por série."
)
# URLs completas registradas na justificativa: fonte do EPU, conferência 1a (SGS 24363) e conferência 1b (Olinda)
URLS_JUSTIFICATIVA_DEC_029 = [
    "https://www.policyuncertainty.com/media/Brazil_Policy_Uncertainty_Data.csv",
    "https://www3.bcb.gov.br/sgspub/consultarmetadados/consultarMetadadosSeries.do"
    "?method=consultarMetadadosSeriesInternet&hdOidSerieSelecionada=24363",
    "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/swagger-ui3",
    "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/documentacao",
]


def test_dec_029_registrada_com_o_texto_aprovado() -> None:
    """A coluna "Decisão Atual" da DEC-029 é exatamente o texto literal integral aprovado; a coluna
    "Justificativa" registra exatamente as 4 URLs completas (EPU, conferência 1a e conferência 1b);
    a DEC-029 aparece uma única vez e DEC-020 segue sem uso."""
    diario = (RAIZ / "docs" / "diario_decisoes.md").read_text(encoding="utf-8")
    linhas = diario.splitlines()
    cabecalho = [c.strip() for c in next(l for l in linhas if l.startswith("| ID |")).strip().strip("|").split("|")]
    dec = [l for l in linhas if l.startswith("| DEC-029 |")]
    assert len(dec) == 1
    celulas = [c.strip() for c in dec[0].strip().strip("|").split("|")]
    assert len(celulas) == len(cabecalho) == 12
    coluna = dict(zip(cabecalho, celulas))
    assert coluna["Decisão Atual"] == TEXTO_DEC_029
    justificativa = coluna["Justificativa"]
    assert re.findall(r"https?://[^\s`\"),]+", justificativa) == URLS_JUSTIFICATIVA_DEC_029
    for url in URLS_JUSTIFICATIVA_DEC_029:
        assert f"`{url}`" in justificativa, url
    assert "| DEC-020 |" not in diario
