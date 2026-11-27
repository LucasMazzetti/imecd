"""Testes do WP-08: métricas (e3_t01), Diebold-Mariano com Holm e sensibilidades (e3_t02), DEC-016 e verificador da Etapa 3.

Divisor: as tabelas do P3 e da âncora (h = 1, N = 156) usam divisor ``T`` em todas as
variantes do DM (DEC-018); a tabela histórica ``t10`` da Semana 10 usou ``T − k`` nas
colunas HAC. ``test_variantes_reproduzem_t10_com_divisor_t_menos_k`` trava essa
diferença: só com ``divisor="T-k"`` as funções reproduzem ``t10``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imecd.avaliacao import (
    COLUNAS_DM,
    COLUNAS_METRICAS,
    N_RECORTES_P3,
    RECORTE_ANCORA,
    RECORTES_P3,
    _metricas_vetor,
    calcular_dm,
    calcular_metricas,
    erros_pareados,
    mascara_recorte,
    veredito_dec016,
)
from imecd.inferencia import (
    FAMILIAS_DM,
    comparar_dm,
    defasagens_newey_west,
    diferencial_perda,
    dm_hln_detalhado,
)

RAIZ = Path(__file__).resolve().parent.parent
S10 = RAIZ / "results" / "semana10"
TAB = RAIZ / "results" / "tables"
PRED = RAIZ / "results" / "predictions"
DTYPES = {"origem_m_t": str, "alvo": str, "parametros": str}
MODELOS_7 = ["ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"]
S10_PARA_P3 = {"Ingênuo": "ingenuo", "ARIMA": "ar_sazonal", "Ridge": "ridge", "Random Forest": "rf"}


def _importar(nome: str, caminho: Path):
    """Importa um script do repositório (fora do pacote imecd) como módulo."""
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def t05() -> pd.DataFrame:
    """Previsões congeladas da Semana 10."""
    return pd.read_csv(S10 / "t05_previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def previsoes() -> pd.DataFrame:
    """Previsões do P3 (10.080 linhas)."""
    return pd.read_csv(PRED / "e3_previsoes.csv", dtype=DTYPES)


@pytest.fixture(scope="module")
def ancora() -> pd.DataFrame:
    """Previsões da âncora h = 1 2013–2025."""
    return pd.read_csv(PRED / "e3_ancora_h1_2013_2025.csv", dtype=DTYPES)


@pytest.fixture(scope="module")
def t01() -> pd.DataFrame:
    """results/tables/e3_t01_metricas.csv."""
    return pd.read_csv(TAB / "e3_t01_metricas.csv")


@pytest.fixture(scope="module")
def t02() -> pd.DataFrame:
    """results/tables/e3_t02_dm.csv."""
    return pd.read_csv(TAB / "e3_t02_dm.csv")


# ============================================================ convenções da Semana 10
def test_vies_e_metricas_convencao_t06(t05: pd.DataFrame, ancora: pd.DataFrame) -> None:
    """vies = média de observado − previsto: reproduz "erro médio" de t06; a âncora reproduz MAE, RMSE e viés de t06."""
    t06 = pd.read_csv(S10 / "t06_metricas_2013_2025.csv", index_col=0)
    t01a = calcular_metricas(ancora, recortes=[RECORTE_ANCORA]).set_index("modelo")
    for nome, modelo in S10_PARA_P3.items():
        mae, rmse, vies = _metricas_vetor((t05["observado"] - t05[nome]).to_numpy())
        assert round(vies, 4) == pytest.approx(t06.loc[nome, "erro médio (p.p.)"], abs=1e-12)
        assert round(t01a.loc[modelo, "vies"], 4) == pytest.approx(t06.loc[nome, "erro médio (p.p.)"], abs=1e-12)
        assert round(t01a.loc[modelo, "MAE"], 4) == pytest.approx(t06.loc[nome, "MAE (p.p.)"], abs=1e-12)
        assert round(t01a.loc[modelo, "RMSE"], 4) == pytest.approx(t06.loc[nome, "RMSE (p.p.)"], abs=1e-12)
        assert round(t01a.loc[modelo, "RMSE_rel_ar"], 4) == pytest.approx(t06.loc[nome, "RMSE / ARIMA"], abs=1e-12)
        assert round(t01a.loc[modelo, "MAE_rel_ar"], 4) == pytest.approx(t06.loc[nome, "MAE / ARIMA"], abs=1e-12)


def test_delta_perda_e_dm_convencao_t07(t05: pd.DataFrame) -> None:
    """delta_perda = média de e_A² − e_B² (A = candidato): reproduz Δ, DM-HLN e p de t07 com divisor T em h = 1."""
    t07 = pd.read_csv(S10 / "t07_diebold_mariano.csv")
    for _, linha in t07.iterrows():
        a, b = linha["modelo A"], linha["modelo B"]
        r = comparar_dm((t05["observado"] - t05[a]).to_numpy(), (t05["observado"] - t05[b]).to_numpy(), 1, "T")
        assert round(r.delta_perda, 4) == pytest.approx(linha["Δ perda média (A−B)"], abs=1e-12)
        assert round(r.dm_hln, 4) == pytest.approx(linha["DM-HLN"], abs=1e-12)
        assert round(r.p_principal, 4) == pytest.approx(linha["p-valor (bilateral)"], abs=1e-12)
        assert r.variancia_fallback is False


def test_variantes_reproduzem_t10_com_divisor_t_menos_k(t05: pd.DataFrame) -> None:
    """Com divisor "T-k" e h = 1, Bartlett com k defasagens e perda absoluta reproduzem as colunas de t10 (trava de convenção)."""
    t10 = pd.read_csv(S10 / "t10_dm_sensibilidade.csv", index_col=[0, 1])
    for (a, b), linha in t10.iterrows():
        ea, eb = (t05["observado"] - t05[a]).to_numpy(), (t05["observado"] - t05[b]).to_numpy()
        for k in (1, 2, 3, 4):
            r = dm_hln_detalhado(ea, eb, 1, "T-k", ponderacao="bartlett", defasagens=k)
            assert round(r.p_valor, 4) == pytest.approx(linha[f"p HAC {k} def."], abs=1e-12), (a, b, k)
        r = dm_hln_detalhado(ea, eb, 1, "T-k", perda="absoluta")
        assert round(r.p_valor, 4) == pytest.approx(linha["p perda absoluta (MAE)"], abs=1e-12)


def test_ancora_dm_reproduz_t07(ancora: pd.DataFrame) -> None:
    """Na âncora (h = 1, 2013–2025) os pares × ingênuo e × ar_sazonal da família reproduzem t07."""
    t07 = pd.read_csv(S10 / "t07_diebold_mariano.csv")
    t02a = calcular_dm(ancora).set_index(["modelo_A", "modelo_B"])
    for _, linha in t07.iterrows():
        par = (S10_PARA_P3[linha["modelo A"]], S10_PARA_P3[linha["modelo B"]])
        if par not in t02a.index:
            continue
        assert round(t02a.loc[par, "p_principal"], 4) == pytest.approx(linha["p-valor (bilateral)"], abs=1e-12)
        assert round(t02a.loc[par, "delta_perda"], 4) == pytest.approx(linha["Δ perda média (A−B)"], abs=1e-12)


# ======================================================================= inferência
def test_variantes_dm_unidades() -> None:
    """Newey-West = 4 em T = 144 e 156; Bartlett com 0 defasagens = principal em h = 1; perdas e ponderação validadas."""
    assert defasagens_newey_west(144) == 4 and defasagens_newey_west(156) == 4 and defasagens_newey_west(100) == 4
    rng = np.random.default_rng(42)
    ea, eb = rng.normal(size=144), rng.normal(size=144)
    principal = dm_hln_detalhado(ea, eb, 1)
    assert dm_hln_detalhado(ea, eb, 1, ponderacao="bartlett", defasagens=0) == principal
    assert np.array_equal(diferencial_perda(ea, eb, "absoluta"), np.abs(ea) - np.abs(eb))
    r = comparar_dm(ea, eb, 6)
    assert all(0 <= p <= 1 for p in (r.p_principal, r.p_bartlett_hm1, r.p_nw4, r.p_perda_absoluta))
    assert r.delta_perda == pytest.approx(float((ea ** 2 - eb ** 2).mean()), abs=1e-15)
    with pytest.raises(ValueError):
        dm_hln_detalhado(ea, eb, 1, ponderacao="parzen")
    with pytest.raises(ValueError):
        diferencial_perda(ea, eb, "huber")
    with pytest.raises(ValueError):
        dm_hln_detalhado(ea, eb, 2, defasagens=-1)
    with pytest.raises(ValueError):
        defasagens_newey_west(0)


def test_comparar_dm_par_degenerado() -> None:
    """Erros idênticos (como sazonal × ingenuo em h = 12): delta 0 e todas as estatísticas e p-valores NaN (DEC-018)."""
    e = np.random.default_rng(1).normal(size=144)
    r = comparar_dm(e, e.copy(), 12)
    assert r.delta_perda == 0.0 and r.situacao == "diferenca_nula" and r.variancia_fallback is False
    assert all(np.isnan(v) for v in (r.dm_hln, r.p_principal, r.p_bartlett_hm1, r.p_nw4, r.p_perda_absoluta))


def test_familias_dec015() -> None:
    """Família primária = {ridge, rf} × ar_sazonal; secundária = 6 modelos × ingenuo + {ridge, rf, ar_sazonal} × sarima."""
    assert FAMILIAS_DM["primaria"] == (("ridge", "ar_sazonal"), ("rf", "ar_sazonal"))
    sec = FAMILIAS_DM["secundaria"]
    assert len(sec) == 9
    assert {a for a, b in sec if b == "ingenuo"} == {"media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"}
    assert {a for a, b in sec if b == "sarima"} == {"ridge", "rf", "ar_sazonal"}


# ========================================================================== e3_t01
def test_mascara_recorte() -> None:
    """Os 6 recortes da DEC-013 têm 144, 36, 36, 36, 36 e 108 alvos; recorte desconhecido é rejeitado."""
    alvos = pd.Series([f"{d:%Y-%m}" for d in pd.date_range("2014-01-01", "2025-12-01", freq="MS")])
    assert {r: int(mascara_recorte(alvos, r).sum()) for r in RECORTES_P3} == N_RECORTES_P3
    sem = alvos[mascara_recorte(alvos, "sem_2020_2022")]
    assert not sem.between("2020-01", "2022-12").any()
    with pytest.raises(ValueError):
        mascara_recorte(alvos, "2010-2012")


def test_e3_t01_metricas(t01: pd.DataFrame, previsoes: pd.DataFrame) -> None:
    """e3_t01: 420 linhas (2 × 5 × 6 × 7), colunas da Seção 6.5, N por recorte, valores finitos, razões = 1 no ar_sazonal e igual ao recálculo."""
    assert list(t01.columns) == COLUNAS_METRICAS and len(t01) == 2 * 5 * 6 * 7
    assert set(t01["modelo"]) == set(MODELOS_7) and set(t01["recorte"]) == set(RECORTES_P3)
    assert (t01["N"] == t01["recorte"].map(N_RECORTES_P3)).all()
    assert np.isfinite(t01[["MAE", "RMSE", "vies", "RMSE_rel_ar", "MAE_rel_ar"]].to_numpy()).all()
    ar = t01[t01["modelo"] == "ar_sazonal"]
    assert (ar["RMSE_rel_ar"] == 1.0).all() and (ar["MAE_rel_ar"] == 1.0).all()
    assert (t01["RMSE"] >= t01["MAE"]).all()
    pd.testing.assert_frame_equal(calcular_metricas(previsoes), t01, check_exact=False, rtol=0, atol=1e-12)


def test_erros_pareados_rejeita_alvos_diferentes(previsoes: pd.DataFrame) -> None:
    """Se um modelo tiver um alvo diferente no mesmo (janela, h), erros_pareados levanta AssertionError."""
    ruim = previsoes.copy()
    idx = ruim.index[(ruim["janela"] == "expansiva") & (ruim["h"] == 1) & (ruim["modelo"] == "rf")][0]
    ruim.loc[idx, "alvo"] = "2013-12"
    with pytest.raises(AssertionError):
        erros_pareados(ruim, "expansiva", 1)


# ========================================================================== e3_t02
def test_e3_t02_dm(t02: pd.DataFrame, previsoes: pd.DataFrame) -> None:
    """e3_t02: 110 linhas (2 × 5 × 11), famílias, p em [0, 1], sazonal × ingenuo em h = 12 com NaN e igual ao recálculo."""
    assert list(t02.columns) == COLUNAS_DM and len(t02) == 2 * 5 * (2 + 9)
    contagem = t02.groupby(["janela", "h", "familia"]).size()
    assert (contagem.xs("primaria", level="familia") == 2).all()
    assert (contagem.xs("secundaria", level="familia") == 9).all()
    for col in ("p_principal", "p_holm", "p_bartlett_hm1", "p_nw4", "p_perda_absoluta"):
        v = t02[col].dropna()
        assert ((v >= 0) & (v <= 1)).all(), col
    degen = t02[(t02["modelo_A"] == "sazonal") & (t02["modelo_B"] == "ingenuo") & (t02["h"] == 12)]
    assert len(degen) == 2 and (degen["delta_perda"] == 0.0).all()
    assert degen[["dm_hln", "p_principal", "p_holm", "p_bartlett_hm1", "p_nw4", "p_perda_absoluta"]].isna().all().all()
    nao_degen = t02.drop(degen.index)
    assert nao_degen[["dm_hln", "p_principal", "p_holm"]].notna().all().all()
    assert t02["variancia_fallback"].dtype == bool
    pd.testing.assert_frame_equal(calcular_dm(previsoes), t02, check_exact=False, rtol=0, atol=1e-12)


def test_holm_monotonico_por_familia(t02: pd.DataFrame) -> None:
    """Holm por (janela, h, família): p_holm ≥ p_principal, ≤ 1, monotônico na ordem dos p e o menor p multiplicado pelo nº de válidos."""
    for _, g in t02.groupby(["janela", "h", "familia"]):
        v = g.dropna(subset=["p_principal"]).sort_values("p_principal", kind="mergesort")
        assert (v["p_holm"] >= v["p_principal"] - 1e-15).all() and (v["p_holm"] <= 1).all()
        assert (np.diff(v["p_holm"].to_numpy()) >= -1e-15).all()
        assert v["p_holm"].iloc[0] == pytest.approx(min(1.0, len(v) * v["p_principal"].iloc[0]), abs=1e-15)
    sec12 = t02[(t02["familia"] == "secundaria") & (t02["h"] == 12)]
    assert (sec12.groupby("janela")["p_principal"].count() == 8).all()  # NaN fora da família de Holm


# ========================================================================== DEC-016
def _linhas_sinteticas(rmse_rel: float, mae_rel: float, p: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métricas e DM mínimos de um par ridge × ar_sazonal para testar o veredito."""
    met = pd.DataFrame([{"janela": "expansiva", "h": 1, "recorte": "completo", "modelo": "ridge",
                         "RMSE_rel_ar": rmse_rel, "MAE_rel_ar": mae_rel}])
    dm = pd.DataFrame([{"janela": "expansiva", "h": 1, "familia": "primaria", "modelo_A": "ridge",
                        "modelo_B": "ar_sazonal", "p_holm": p}])
    return met, dm


@pytest.mark.parametrize(
    "rmse_rel,mae_rel,p,esperado",
    [
        (0.95, 0.97, 0.01, "ridge supera o AR-sazonal"),
        (1.05, 1.02, 0.01, "AR-sazonal supera ridge"),
        (0.95, 0.97, 0.05, "sem evidência de diferença"),
        (0.95, 0.97, 0.30, "sem evidência de diferença"),
        (1.05, 1.02, 0.20, "sem evidência de diferença"),
        (0.95, 1.03, 0.01, "MAE e RMSE divergem: relatar as duas métricas sem eleger vencedor"),
        (0.95, 0.97, np.nan, "comparação não aplicável"),
    ],
)
def test_veredito_dec016_sintetico(rmse_rel: float, mae_rel: float, p: float, esperado: str) -> None:
    """DEC-016: supera só com razão RMSE < 1 e p de Holm < 0,05 (simétrico para o AR-sazonal); p = 0,05 não basta."""
    met, dm = _linhas_sinteticas(rmse_rel, mae_rel, p)
    assert veredito_dec016(met, dm)["veredito"].iloc[0] == esperado


def test_veredito_dec016_resultados_reais(t01: pd.DataFrame, t02: pd.DataFrame) -> None:
    """Sobre as tabelas reais: 20 vereditos (2 janelas × 5 h × {ridge, rf}), cada um coerente com a regra aplicada aos números."""
    v = veredito_dec016(t01, t02)
    assert len(v) == 20 and set(v["modelo"]) == {"ridge", "rf"}
    for _, r in v.iterrows():
        significativo = r["p_holm"] < 0.05
        if not significativo:
            assert r["veredito"] == "sem evidência de diferença"
        elif r["mae_rmse_divergem"]:
            assert r["veredito"].startswith("MAE e RMSE divergem")
        else:
            assert r["veredito"] == (f"{r['modelo']} supera o AR-sazonal" if r["RMSE_rel_ar"] < 1 else f"AR-sazonal supera {r['modelo']}")


# ===================================================================== script e verificador
def test_gerar_tabelas_reproduz_arquivos(tmp_path: Path) -> None:
    """scripts/gerar_tabelas_figuras.py, numa raiz temporária com as mesmas previsões, gera tabelas idênticas às versionadas."""
    gerar = _importar("gerar_tabelas_figuras", RAIZ / "scripts" / "gerar_tabelas_figuras.py")
    (tmp_path / "results" / "predictions").mkdir(parents=True)
    for nome in ("e3_previsoes.csv", "e3_ancora_h1_2013_2025.csv"):
        shutil.copy(PRED / nome, tmp_path / "results" / "predictions" / nome)
    tabelas = gerar.gerar_tabelas(tmp_path, informar=lambda *_: None)
    assert set(tabelas) == {"e3_t01_metricas.csv", "e3_t02_dm.csv", "e3_t01_ancora_h1.csv", "e3_t02_ancora_h1.csv"}
    for nome in tabelas:
        assert (tmp_path / "results" / "tables" / nome).read_bytes() == (TAB / nome).read_bytes(), nome
    vered = gerar.resumir(tabelas, informar=lambda *_: None)
    assert len(vered) == 20


def test_verificador_detecta_tabela_adulterada(tmp_path: Path) -> None:
    """O recálculo independente do verificador acusa um RMSE ou um p-valor alterados e aceita as tabelas originais."""
    ver = _importar("verificar_resultados", RAIZ / "verificar_resultados.py")
    prev = PRED / "e3_previsoes.csv"
    falhas: list[str] = []
    ver.verificar_tabelas_etapa3(prev, TAB / "e3_t01_metricas.csv", TAB / "e3_t02_dm.csv", "P3", falhas)
    assert falhas == []
    t01 = pd.read_csv(TAB / "e3_t01_metricas.csv")
    t01.loc[17, "RMSE"] += 1e-4
    t01.to_csv(tmp_path / "t01.csv", index=False)
    falhas = []
    ver.verificar_tabelas_etapa3(prev, tmp_path / "t01.csv", TAB / "e3_t02_dm.csv", "P3", falhas)
    assert any("métricas" in f for f in falhas)
    t02 = pd.read_csv(TAB / "e3_t02_dm.csv")
    t02.loc[3, "p_nw4"] = min(1.0, t02.loc[3, "p_nw4"] + 1e-3)
    t02.to_csv(tmp_path / "t02.csv", index=False)
    falhas = []
    ver.verificar_tabelas_etapa3(prev, TAB / "e3_t01_metricas.csv", tmp_path / "t02.csv", "P3", falhas)
    assert any("DM" in f for f in falhas)


def test_verificar_resultados_etapa3_tudo_confere() -> None:
    """verificar_resultados.py valida a Semana 10 e a Etapa 3 (previsões, métricas, DM e âncora) e termina com TUDO CONFERE."""
    r = subprocess.run([sys.executable, str(RAIZ / "verificar_resultados.py")], capture_output=True, text=True,
                       encoding="utf-8", cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    for trecho in ("MAE, RMSE e RMSE/ARIMA de ARIMA conferem", "Etapa 3: métricas recalculadas das previsões conferem",
                   "Etapa 3: DM, Holm e sensibilidades recalculados conferem", "Âncora h = 1: DM, Holm",
                   "Resultado: TUDO CONFERE"):
        assert trecho in r.stdout, trecho


# ============================================ revisão WP-05..08: Bloqueante 1 (verificador)
ARQS_E3 = {
    "previsoes": Path("results") / "predictions" / "e3_previsoes.csv",
    "ancora": Path("results") / "predictions" / "e3_ancora_h1_2013_2025.csv",
    "t01": Path("results") / "tables" / "e3_t01_metricas.csv",
    "t02": Path("results") / "tables" / "e3_t02_dm.csv",
    "t01_ancora": Path("results") / "tables" / "e3_t01_ancora_h1.csv",
    "t02_ancora": Path("results") / "tables" / "e3_t02_ancora_h1.csv",
}


def _copiar_entrega(destino: Path) -> dict[str, Path]:
    """Copia as previsões e tabelas da Etapa 3 para uma raiz temporária e devolve os caminhos copiados."""
    caminhos = {}
    for nome, rel in ARQS_E3.items():
        (destino / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAIZ / rel, destino / rel)
        caminhos[nome] = destino / rel
    return caminhos


def _falhas_do_gancho(raiz: Path) -> list[str]:
    """Executa o gancho da Etapa 3 do verificador sobre ``raiz`` e devolve a lista de falhas."""
    ver = _importar("verificar_resultados", RAIZ / "verificar_resultados.py")
    falhas: list[str] = []
    ver.verificar_gancho_etapa3(raiz, falhas)
    return falhas


def test_verificador_aceita_entrega_completa(tmp_path: Path) -> None:
    """Contraprova válida: a cópia integral da entrega (P3 + âncora) passa sem nenhuma falha."""
    _copiar_entrega(tmp_path)
    assert _falhas_do_gancho(tmp_path) == []


def test_verificador_rejeita_entrega_sem_deslizante96(tmp_path: Path) -> None:
    """Previsões e tabelas coerentes entre si, mas sem a janela deslizante96, falham pela grade completa."""
    arqs = _copiar_entrega(tmp_path)
    for nome in ("previsoes", "t01", "t02"):
        df = pd.read_csv(arqs[nome], dtype=DTYPES)
        df[df["janela"] == "expansiva"].to_csv(arqs[nome], index=False)
    falhas = _falhas_do_gancho(tmp_path)
    assert any("grade completa" in f and "faltando" in f for f in falhas)
    assert any("grade completa" in f and "métricas" in f for f in falhas)


def test_verificador_rejeita_comparacao_dm_ausente(tmp_path: Path) -> None:
    """Uma comparação DM a menos (109 de 110 linhas) é acusada como grade incompleta."""
    arqs = _copiar_entrega(tmp_path)
    t02 = pd.read_csv(arqs["t02"])
    t02.drop(index=40).to_csv(arqs["t02"], index=False)
    assert any("grade completa" in f and "DM ausentes" in f for f in _falhas_do_gancho(tmp_path))


def test_verificador_rejeita_tabela_da_ancora_sem_previsoes(tmp_path: Path) -> None:
    """Se e3_t01_ancora_h1.csv existe sem e3_ancora_h1_2013_2025.csv, a verificação da âncora falha."""
    arqs = _copiar_entrega(tmp_path)
    arqs["ancora"].unlink()
    falhas = _falhas_do_gancho(tmp_path)
    assert any(f.startswith("Âncora h = 1: presença conjunta") and "e3_ancora_h1_2013_2025.csv" in f for f in falhas)


@pytest.mark.parametrize("arquivo", ["previsoes", "ancora"])
def test_verificador_rejeita_parametros_e_n_treino_invalidos(tmp_path: Path, arquivo: str) -> None:
    """JSON inválido em parametros, chaves erradas ou n_treino nulo nas previsões (P3 ou âncora) fazem a verificação falhar."""
    arqs = _copiar_entrega(tmp_path)
    original = pd.read_csv(arqs[arquivo], dtype=DTYPES)
    casos = {
        "json invalido": lambda d: d.assign(parametros=d["parametros"].where(d.index != 10, '{"alpha": ')),
        "chaves erradas": lambda d: d.assign(parametros=d["parametros"].where(d.index != 10, '{"outra": 1}')),
        "n_treino nulo": lambda d: d.assign(n_treino=d["n_treino"].astype("float").where(d.index != 10, np.nan)),
    }
    for nome, alterar in casos.items():
        alterar(original).to_csv(arqs[arquivo], index=False)
        falhas = _falhas_do_gancho(tmp_path)
        alvo = "n_treino" if nome == "n_treino nulo" else "parametros"
        assert any(alvo in f for f in falhas), nome
    original.to_csv(arqs[arquivo], index=False)
    assert _falhas_do_gancho(tmp_path) == []
