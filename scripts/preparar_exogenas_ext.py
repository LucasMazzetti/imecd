"""Preparação e alinhamento dos dados exógenos da extensão (DEC-026 e DEC-029; Pedido EXT-2).

Uso (PowerShell, na raiz do repositório):
    .\\.venv\\Scripts\\python.exe scripts\\preparar_exogenas_ext.py

O que faz (sem rodar nenhum modelo da DEC-026, que fica para o EXT-3):

1. Lê SOMENTE ``data/raw_exogenas/`` (cópia bit a bit dos 5 brutos do V6 extraídos em
   2026-11-02 e dos 5 metadados), conferindo cada arquivo contra
   ``data/raw_exogenas/SHA256SUMS.txt`` antes de processar. Não baixa nada.
2. Alinha as 5 séries aos 252 meses m(t) de 2005-01 a 2025-12 com a regra da DEC-029:
   informação até o dia 14 de m(t)+1. Esses 252 meses são a grade mensal completa do
   recorte P3, usada na preparação das exógenas (cobre treino e avaliação); NÃO são
   origens de previsão. O P3 tem 155 origens distintas de previsão (2013-01 a 2025-11,
   DEC-019 e ``results/predictions/e3_previsoes.csv``), todas contidas nessa grade. A
   coluna ``origem_m_t`` do CSV guarda o mês m(t) de cada linha da grade: em qualquer
   mês m(t) usado depois como origem ou como linha de treino, a linha só tem informação
   disponível no dia 14 de m(t)+1.

   - Focus (Olinda ``ExpectativaMercadoMensais``, Mediana, ``baseCalculo = 0``): para cada
     h em {1, 2, 3, 6, 12}, a última coleta com ``Data <= dia 14 de m(t)+1`` e
     ``DataReferencia = m(t)+h`` (``merge_asof`` backward).
   - Selic (SGS 432, diária): o valor de ``data <= dia 14 de m(t)+1`` (``merge_asof``
     backward); Δ1 e Δ12 em pontos percentuais entre esse valor e o dos meses m(t)−1 e
     m(t)−12 (cada um no seu próprio corte).
   - Câmbio (SGS 3698, média mensal): até m(t); 100·Δlog de 1 e de 12 meses.
   - EPU (Baker-Bloom-Davis, Brasil): até m(t); 100·Δlog de 1 mês e 100·Δlog de 1 mês da
     média móvel de 3 meses (MM3 de m = média de m−2, m−1 e m).
   - IBC-Br (SGS 24363): até m(t)−2; só 100·Δlog de 12 meses. A ficha oficial do SGS
     (conferida em 2026-12-09) chama a 24363 de "Central Bank Economic Activity Index", sem
     ajuste sazonal, e a 24364 de "... - seasonally adjusted"; por isso o Δlog de 1 mês
     não entra (DEC-029).

   Nenhuma variável entra em nível bruto. Um ``assert`` por série falha se a informação
   usada num mês m(t) tiver data posterior ao limite daquela série
   (``conferir_disponibilidade``), e outro exige que as séries mensais usem exatamente o
   mês-limite (sem lacuna). Checagem obrigatória: 0 meses m(t) sem Focus em cada h e 0
   NaN nos 252 meses da grade; se falhar, nada é gravado.
3. Grava ``data/processed/ext_exogenas_alinhadas.csv`` (LF). Recusa sobrescrever.

Revisão (DEC-029): Focus, Selic e câmbio não são revisados; IBC-Br e EPU ficam na safra
única de 2026-11-02, sem vintages (limitação declarada, DEC-026 item 7).
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PASTA = Path("data") / "raw_exogenas"
ARQ_SHA = PASTA / "SHA256SUMS.txt"
ARQ_SAIDA = Path("data") / "processed" / "ext_exogenas_alinhadas.csv"

BRUTOS = {
    "focus": "bcb_olinda_focus_ipca_mensal_raw_20261102.json",
    "selic": "bcb_sgs_432_selic_meta_raw_20261102.json",
    "cambio": "bcb_sgs_3698_cambio_ptax_raw_20261102.json",
    "ibcbr": "bcb_sgs_24363_ibcbr_raw_20261102.json",
    "epu": "epu_brasil_baker_bloom_davis_raw_20261102.csv",
}
METADADOS = {k: v.replace("_raw_", "_metadata_").rsplit(".", 1)[0] + ".json" for k, v in BRUTOS.items()}

# grade mensal completa do recorte P3 (252 meses, treino e avaliação); não são as 155 origens de previsão do P3
MESES_GRADE = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
DIA_CORTE = 14
HORIZONTES = (1, 2, 3, 6, 12)
DEFASAGEM_IBCBR = 2  # IBC-Br até m(t) − 2

COLUNAS = (
    ["origem_m_t", "corte"]
    + ["data_ref_selic", "selic_d1_pp", "selic_d12_pp"]
    + ["data_ref_cambio", "cambio_dlog1", "cambio_dlog12"]
    + ["data_ref_epu", "epu_dlog1", "epu_mm3_dlog1"]
    + ["data_ref_ibcbr", "ibcbr_dlog12"]
    + [c for h in HORIZONTES for c in (f"focus_h{h}", f"focus_coleta_h{h}", f"focus_ref_h{h}")]
)
COLUNAS_VALOR = [c for c in COLUNAS if c.startswith(("selic_", "cambio_", "epu_", "ibcbr_")) or
                 (c.startswith("focus_h"))]


# ================================================================ leitura conferida
def sha256(conteudo: bytes) -> str:
    """Hash SHA-256 (hexadecimal, minúsculo) de uma sequência de bytes."""
    return hashlib.sha256(conteudo).hexdigest()


def ler_brutos_verificados(raiz: Path = RAIZ) -> dict[str, bytes]:
    """Lê os 5 brutos de ``data/raw_exogenas/`` depois de conferir os 10 arquivos contra ``SHA256SUMS.txt``.

    Exige: manifesto com exatamente os 5 brutos e os 5 metadados; pasta sem arquivo fora do
    manifesto; hash de cada arquivo igual ao registrado; ``sha256_bruto`` e
    ``tamanho_bytes`` dos metadados iguais aos do bruto. Levanta ``ValueError`` na
    divergência. Devolve ``{série: bytes do bruto}``.
    """
    pasta = raiz / PASTA
    manifesto: dict[str, str] = {}
    for linha in (raiz / ARQ_SHA).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            h, nome = linha.split(maxsplit=1)
            manifesto[nome.strip()] = h.lower()
    esperados = set(BRUTOS.values()) | set(METADADOS.values())
    if set(manifesto) != esperados:
        raise ValueError("SHA256SUMS.txt não lista exatamente os 5 brutos e os 5 metadados.")
    presentes = {p.name for p in pasta.iterdir()} - {"SHA256SUMS.txt"}
    if presentes != esperados:
        raise ValueError(f"Arquivos fora do manifesto em {PASTA.as_posix()}: {sorted(presentes ^ esperados)}")
    conteudos = {}
    for nome, h in manifesto.items():
        b = (pasta / nome).read_bytes()
        if sha256(b) != h:
            raise ValueError(f"SHA-256 de {nome} diverge de SHA256SUMS.txt.")
        conteudos[nome] = b
    for serie, nome in BRUTOS.items():
        meta = json.loads(conteudos[METADADOS[serie]].decode("utf-8"))
        if meta["arquivo_bruto"] != nome or meta["sha256_bruto"] != manifesto[nome] \
                or meta["tamanho_bytes"] != len(conteudos[nome]):
            raise ValueError(f"Metadados de {serie} não conferem com o bruto (SHA-256 ou tamanho).")
    return {serie: conteudos[nome] for serie, nome in BRUTOS.items()}


def ler_sgs(conteudo: bytes) -> pd.Series:
    """Série SGS (lista de ``{data: dd/mm/aaaa, valor}``) como ``pd.Series`` ordenada; recusa NaN e datas repetidas."""
    df = pd.DataFrame(json.loads(conteudo.decode("utf-8")))
    datas = pd.to_datetime(df["data"], format="%d/%m/%Y")
    valores = pd.to_numeric(df["valor"].astype(str).str.replace(",", ".", regex=False))
    s = pd.Series(valores.to_numpy(dtype=float), index=pd.DatetimeIndex(datas)).sort_index()
    assert not s.index.duplicated().any() and not s.isna().any(), "SGS com data repetida ou valor ausente"
    return s


def ler_epu(conteudo: bytes) -> pd.Series:
    """EPU Brasil mensal (colunas ``year, month, Brazil_Policy_Index``) indexado no 1º dia do mês."""
    df = pd.read_csv(io.StringIO(conteudo.decode("utf-8")))
    assert list(df.columns[:3]) == ["year", "month", "Brazil_Policy_Index"]
    idx = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    s = pd.Series(df["Brazil_Policy_Index"].to_numpy(dtype=float), index=pd.DatetimeIndex(idx)).sort_index()
    assert not s.index.duplicated().any() and not s.isna().any(), "EPU com mês repetido ou valor ausente"
    return s


def ler_focus(conteudo: bytes) -> pd.DataFrame:
    """Focus mensal do IPCA: colunas ``Data`` (data do cálculo), ``ref`` (mês de referência) e ``Mediana``.

    Exige ``Indicador = IPCA`` e ``baseCalculo = 0`` em todos os registros, e nenhuma
    duplicata (Data, mês de referência).
    """
    regs = json.loads(conteudo.decode("utf-8"))["value"]
    df = pd.DataFrame(regs)
    assert (df["Indicador"] == "IPCA").all() and (df["baseCalculo"] == 0).all(), "Focus fora de IPCA/baseCalculo=0"
    out = pd.DataFrame({
        "Data": pd.to_datetime(df["Data"], format="%Y-%m-%d"),
        "ref": pd.to_datetime("01/" + df["DataReferencia"].astype(str), format="%d/%m/%Y"),
        "Mediana": pd.to_numeric(df["Mediana"]).astype(float),
    })
    assert not out.isna().any().any() and not out.duplicated(["Data", "ref"]).any()
    return out.sort_values(["Data", "ref"]).reset_index(drop=True)


# ================================================================ calendário e limites
def corte(m_t: pd.Timestamp) -> pd.Timestamp:
    """Data de corte do mês m(t): dia 14 de m(t)+1 (DEC-029)."""
    m1 = pd.Timestamp(m_t) + pd.DateOffset(months=1)
    return pd.Timestamp(year=m1.year, month=m1.month, day=DIA_CORTE)


def limites(m_t: pd.Timestamp) -> dict[str, pd.Timestamp]:
    """Limite de disponibilidade de cada série no mês m(t) (DEC-029)."""
    m_t = pd.Timestamp(m_t)
    return {"focus": corte(m_t), "selic": corte(m_t), "cambio": m_t, "epu": m_t,
            "ibcbr": m_t - pd.DateOffset(months=DEFASAGEM_IBCBR)}


def _mensal_ate(serie: pd.Series, limite: pd.Timestamp, rotulo: str) -> pd.Series:
    """Série mensal cortada no limite; exige que o último mês seja exatamente o limite (sem lacuna)."""
    disp = serie.loc[:limite]
    assert disp.index.max() <= limite, f"{rotulo}: dado posterior ao limite"
    assert disp.index.max() == limite, f"{rotulo}: lacuna — último mês {disp.index.max():%Y-%m}, limite {limite:%Y-%m}"
    return disp


def _dlog(disp: pd.Series, k: int, rotulo: str) -> float:
    """100·(log x_m − log x_{m−k}) com m = último mês de ``disp``; exige os dois meses presentes."""
    m = disp.index[-1]
    anterior = m - pd.DateOffset(months=k)
    assert anterior in disp.index, f"{rotulo}: falta o mês {anterior:%Y-%m} para o Δlog de {k}"
    return float(100.0 * (np.log(disp.loc[m]) - np.log(disp.loc[anterior])))


# ================================================================ alinhamento
def selic_no_corte(selic: pd.Series, meses: pd.DatetimeIndex) -> pd.DataFrame:
    """Selic vigente no corte de cada mês m(t) (``data <= dia 14 de m(t)+1``, ``merge_asof`` backward)."""
    esq = pd.DataFrame({"mes": meses, "corte": [corte(m) for m in meses]})
    dir_ = pd.DataFrame({"data_ref": selic.index, "selic": selic.to_numpy()})
    al = pd.merge_asof(esq.sort_values("corte"), dir_, left_on="corte", right_on="data_ref", direction="backward")
    assert al["data_ref"].notna().all() and (al["data_ref"] <= al["corte"]).all(), "Selic: dado posterior ao corte"
    return al.set_index("mes")


def focus_no_corte(focus: pd.DataFrame, meses: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    """Mediana do Focus para m(t)+h na última coleta com ``Data <= dia 14 de m(t)+1`` (``merge_asof`` backward por mês-alvo)."""
    esq = pd.DataFrame({"mes": meses, "corte": [corte(m) for m in meses],
                        "alvo": [m + pd.DateOffset(months=h) for m in meses]}).sort_values("corte")
    dir_ = focus.rename(columns={"Data": "coleta"}).sort_values("coleta")
    al = pd.merge_asof(esq, dir_, left_on="corte", right_on="coleta", left_by="alvo", right_by="ref",
                       direction="backward")
    return al.set_index("mes").sort_index()


def montar_exogenas(brutos: dict[str, bytes], meses: pd.DatetimeIndex = MESES_GRADE) -> pd.DataFrame:
    """Tabela alinhada (uma linha por mês m(t) da grade) com as transformações da DEC-029, sem nível bruto.

    Chama ``conferir_focus``, ``conferir_disponibilidade`` (um assert por série) e
    ``conferir_tabela`` (os 252 meses da grade, 0 NaN) antes de devolver. A grade cobre
    treino e avaliação; as 155 origens de previsão do P3 (2013-01 a 2025-11) são parte dela.
    """
    selic, cambio, ibcbr = ler_sgs(brutos["selic"]), ler_sgs(brutos["cambio"]), ler_sgs(brutos["ibcbr"])
    epu, focus = ler_epu(brutos["epu"]), ler_focus(brutos["focus"])
    for nome, s in (("câmbio", cambio), ("IBC-Br", ibcbr)):
        assert (s.index.day == 1).all(), f"{nome}: datas fora do dia 1º"
    estendidas = pd.date_range(meses[0] - pd.DateOffset(months=12), meses[-1], freq="MS")
    sel = selic_no_corte(selic, estendidas)
    epu_mm3 = epu.rolling(3, min_periods=3).mean().dropna()

    linhas = []
    for m_t in meses:
        lim = limites(m_t)
        cam = _mensal_ate(cambio, lim["cambio"], "câmbio")
        ep = _mensal_ate(epu, lim["epu"], "EPU")
        mm3 = _mensal_ate(epu_mm3, lim["epu"], "EPU MM3")
        ibc = _mensal_ate(ibcbr, lim["ibcbr"], "IBC-Br")
        s0, s1, s12 = (sel.loc[m_t - pd.DateOffset(months=k)] for k in (0, 1, 12))
        linhas.append({
            "origem_m_t": m_t, "corte": corte(m_t),
            "data_ref_selic": s0["data_ref"], "selic_d1_pp": float(s0["selic"] - s1["selic"]),
            "selic_d12_pp": float(s0["selic"] - s12["selic"]),
            "data_ref_cambio": cam.index[-1], "cambio_dlog1": _dlog(cam, 1, "câmbio"),
            "cambio_dlog12": _dlog(cam, 12, "câmbio"),
            "data_ref_epu": ep.index[-1], "epu_dlog1": _dlog(ep, 1, "EPU"), "epu_mm3_dlog1": _dlog(mm3, 1, "EPU MM3"),
            "data_ref_ibcbr": ibc.index[-1], "ibcbr_dlog12": _dlog(ibc, 12, "IBC-Br"),
        })
    tab = pd.DataFrame(linhas).set_index("origem_m_t")
    for h in HORIZONTES:
        f = focus_no_corte(focus, meses, h)
        tab[f"focus_h{h}"] = f["Mediana"]
        tab[f"focus_coleta_h{h}"] = f["coleta"]
        tab[f"focus_ref_h{h}"] = f["ref"]
    tab = tab.reset_index()[COLUNAS]
    conferir_focus(tab)
    conferir_disponibilidade(tab)
    conferir_tabela(tab, meses)
    return tab


# ================================================================ conferências (asserts)
def meses_sem_focus(tab: pd.DataFrame) -> dict[int, list[str]]:
    """Meses m(t) da grade sem Mediana do Focus em cada h (checagem obrigatória do EXT-2; o esperado é nenhum)."""
    return {h: [f"{m:%Y-%m}" for m in tab.loc[tab[f"focus_h{h}"].isna(), "origem_m_t"]] for h in HORIZONTES}


def conferir_focus(tab: pd.DataFrame) -> None:
    """Falha (listando os meses) se algum mês m(t) da grade ficar sem Focus em algum h com ``Data <= dia 14``."""
    faltas = {h: o for h, o in meses_sem_focus(tab).items() if o}
    assert not faltas, f"Meses m(t) sem Focus com Data <= dia {DIA_CORTE}: {faltas}"


def conferir_disponibilidade(tab: pd.DataFrame) -> None:
    """Um assert por série: nenhuma informação usada tem data posterior ao limite da série no mês m(t).

    Focus e Selic: ``data <= dia 14 de m(t)+1`` (e o Focus é do mês-alvo m(t)+h); câmbio e
    EPU: mês ``<= m(t)``; IBC-Br: mês ``<= m(t) − 2``. Depois, exige que câmbio, EPU e IBC-Br
    usem exatamente o mês-limite (sem lacuna).
    """
    m_t = pd.to_datetime(tab["origem_m_t"])
    c = m_t.map(corte)
    assert (pd.to_datetime(tab["corte"]) == c).all(), "Coluna corte diferente do dia 14 de m(t)+1"
    assert (pd.to_datetime(tab["data_ref_selic"]) <= c).all(), "Selic: dado posterior ao dia 14 de m(t)+1"
    for h in HORIZONTES:
        assert (pd.to_datetime(tab[f"focus_coleta_h{h}"]) <= c).all(), f"Focus h={h}: coleta posterior ao dia 14 de m(t)+1"
        assert (pd.to_datetime(tab[f"focus_ref_h{h}"]) == m_t + pd.DateOffset(months=h)).all(), f"Focus h={h}: mês-alvo errado"
    assert (pd.to_datetime(tab["data_ref_cambio"]) <= m_t).all(), "Câmbio: dado posterior a m(t)"
    assert (pd.to_datetime(tab["data_ref_epu"]) <= m_t).all(), "EPU: dado posterior a m(t)"
    lim_ibc = m_t - pd.DateOffset(months=DEFASAGEM_IBCBR)
    assert (pd.to_datetime(tab["data_ref_ibcbr"]) <= lim_ibc).all(), "IBC-Br: dado posterior a m(t)-2"
    assert (pd.to_datetime(tab["data_ref_cambio"]) == m_t).all() and (pd.to_datetime(tab["data_ref_epu"]) == m_t).all() \
        and (pd.to_datetime(tab["data_ref_ibcbr"]) == lim_ibc).all(), "Lacuna: série mensal sem o mês-limite"


def conferir_tabela(tab: pd.DataFrame, meses: pd.DatetimeIndex = MESES_GRADE) -> None:
    """Os 252 meses da grade (2005-01 a 2025-12) em ordem, colunas da DEC-029, 0 NaN e nenhuma coluna em nível bruto."""
    assert list(tab.columns) == COLUNAS
    assert len(tab) == len(meses) == 252 and (pd.to_datetime(tab["origem_m_t"]).to_numpy() == meses.to_numpy()).all()
    assert not tab.isna().any().any(), "NaN na tabela alinhada"
    assert np.isfinite(tab[COLUNAS_VALOR].to_numpy(dtype=float)).all()
    assert not colunas_em_nivel(tab.columns), f"Coluna em nível bruto: {colunas_em_nivel(tab.columns)}"


def colunas_em_nivel(colunas) -> list[str]:
    """Colunas de valor exógeno que não são variação (Δ ou Δlog) nem o Focus do mês-alvo (que já é uma taxa mensal)."""
    return [c for c in colunas if c.startswith(("selic", "cambio", "epu", "ibcbr"))
            and not any(t in c for t in ("_d1_pp", "_d12_pp", "_dlog1", "_dlog12"))]


def formatar(tab: pd.DataFrame) -> pd.DataFrame:
    """Datas como texto ``AAAA-MM`` (meses) ou ``AAAA-MM-DD`` (dias) para gravação."""
    out = tab.copy()
    for c in out.columns:
        if c in ("origem_m_t", "data_ref_cambio", "data_ref_epu", "data_ref_ibcbr") or c.startswith("focus_ref_"):
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m")
        elif c in ("corte", "data_ref_selic") or c.startswith("focus_coleta_"):
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    return out


def main(argv=None) -> int:
    """Ponto de entrada: confere o SHA-256, alinha, faz as checagens e grava ``ext_exogenas_alinhadas.csv``."""
    destino = RAIZ / ARQ_SAIDA
    if destino.exists():
        raise FileExistsError(f"{ARQ_SAIDA.as_posix()} já existe; a tabela é congelada.")
    tab = montar_exogenas(ler_brutos_verificados(RAIZ))
    faltas = meses_sem_focus(tab)
    print("Meses m(t) da grade sem Focus (Data <= dia 14):", {h: len(o) for h, o in faltas.items()})
    destino.parent.mkdir(parents=True, exist_ok=True)
    formatar(tab).to_csv(destino, index=False, lineterminator="\n")
    print(f"[gravado] {ARQ_SAIDA.as_posix()}: {len(tab)} meses da grade ({tab['origem_m_t'].iloc[0]:%Y-%m} a "
          f"{tab['origem_m_t'].iloc[-1]:%Y-%m}; não são origens de previsão), {tab.isna().sum().sum()} NaN, {len(COLUNAS)} colunas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
