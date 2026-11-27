"""Testes do WP-06: executor da Etapa 3 (scripts/rodar_etapa3.py), cache por hash e arquivos de previsões gerados."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import imecd.benchmarks as benchmarks
from imecd.protocolo import COLUNAS_PREVISOES, HORIZONTES_P3, gerar_origens_alvos

RAIZ = Path(__file__).resolve().parent.parent
TOLERANCIA_SEMANA10 = 1e-9  # NÃO afrouxar
MODELOS_7 = ["ingenuo", "media12", "sazonal", "ar_sazonal", "sarima", "ridge", "rf"]
BENCH = ("ingenuo", "media12", "sazonal")


def _carregar_executor():
    """Importa scripts/rodar_etapa3.py como módulo (o script não faz parte do pacote imecd)."""
    spec = importlib.util.spec_from_file_location("rodar_etapa3", RAIZ / "scripts" / "rodar_etapa3.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


rodar = _carregar_executor()


@pytest.fixture()
def raiz_temporaria(tmp_path: Path) -> Path:
    """Raiz temporária com cópia de data/raw (o cache e as saídas ficam fora do repositório)."""
    shutil.copytree(RAIZ / "data" / "raw", tmp_path / "data" / "raw")
    return tmp_path


def _silencioso(*_args, **_kwargs) -> None:
    """Substitui o print do executor nos testes."""


# ======================================================================== hash e CLI
def test_hash_configuracao_deterministico_e_sensivel() -> None:
    """O hash é igual para a mesma configuração e muda com dados, janela, h, modelo, grade ou árvores."""
    base = rodar.configuracao(RAIZ, "P3", "expansiva", 6, "rf")
    h0 = rodar.hash_configuracao(base)
    assert h0 == rodar.hash_configuracao(rodar.configuracao(RAIZ, "P3", "expansiva", 6, "rf"))
    assert len(h0) == 64
    variantes = [
        rodar.configuracao(RAIZ, "P3", "deslizante96", 6, "rf"),
        rodar.configuracao(RAIZ, "P3", "expansiva", 12, "rf"),
        rodar.configuracao(RAIZ, "P3", "expansiva", 6, "ridge"),
        rodar.configuracao(RAIZ, "semana10", "expansiva", 1, "rf"),
    ]
    alterada = json.loads(json.dumps(base, default=str))
    alterada["dados"]["sha256_bruto"] = "0" * 64
    variantes.append(alterada)
    arvores = json.loads(json.dumps(base, default=str))
    arvores["modelo"]["n_arvores_final"] = 499
    variantes.append(arvores)
    hashes = {rodar.hash_configuracao(v) for v in variantes}
    assert h0 not in hashes and len(hashes) == len(variantes)
    assert base["modelo"]["n_arvores_busca"] == 200 and base["modelo"]["n_arvores_final"] == 500
    assert base["modelo"]["semente"] == 42
    assert rodar.configuracao(RAIZ, "P3", "expansiva", 1, "sarima")["modelo"]["grade"] == rodar.econometria.GRADE_SARIMA


def test_hash_codigo_ignora_final_de_linha(tmp_path: Path) -> None:
    """O hash do código-fonte é o mesmo com finais de linha LF e CRLF."""
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_bytes(b"x = 1\ny = 2\n")
    b.write_bytes(b"x = 1\r\ny = 2\r\n")
    assert rodar._sha256_codigo(a) == rodar._sha256_codigo(b)


def test_interpretar_argumentos() -> None:
    """Padrões (as duas janelas, 5 horizontes, 7 modelos, com âncora) e rejeição de h, janela e modelo inválidos."""
    a = rodar.interpretar_argumentos([])
    assert a.janela == ["expansiva", "deslizante96"] and a.h == list(HORIZONTES_P3) and a.modelos == MODELOS_7
    assert a.ancora is True and a.recalcular is False
    b = rodar.interpretar_argumentos(["--janela", "deslizante96", "--h", "1", "12", "--sem-ancora", "--modelos", "rf"])
    assert (b.janela, b.h, b.ancora, b.modelos) == (["deslizante96"], [1, 12], False, ["rf"])


def test_main_sem_argumentos_executa_as_duas_janelas(monkeypatch) -> None:
    """Sem argumentos (terceiro comando do README), ``main`` executa expansiva com âncora e depois deslizante96 sem âncora."""
    chamadas = []
    monkeypatch.setattr(rodar, "executar", lambda raiz, janela, h, modelos, ancora, recalcular: chamadas.append(
        (janela, h, len(modelos), ancora, recalcular)))
    assert rodar.main([]) == 0
    assert chamadas == [("expansiva", tuple(HORIZONTES_P3), 7, True, False),
                        ("deslizante96", tuple(HORIZONTES_P3), 7, False, False)]
    chamadas.clear()
    rodar.main(["--janela", "deslizante96", "expansiva", "--h", "1", "--sem-ancora"])
    assert [c[0] for c in chamadas] == ["expansiva", "deslizante96"] and not any(c[3] for c in chamadas)
    for ruim in (["--h", "4"], ["--janela", "rolante"], ["--modelos", "svm"], ["--com-ancora", "--sem-ancora"]):
        with pytest.raises(SystemExit):
            rodar.interpretar_argumentos(ruim)


def test_tarefas_ancora_so_com_expansiva_e_h1() -> None:
    """A âncora (modo semana10) entra só com janela expansiva, h = 1 e sem --sem-ancora."""
    assert ("semana10", "expansiva", 1, "rf") in rodar.tarefas("expansiva", (1, 6), ("rf",), True)
    assert all(t[0] == "P3" for t in rodar.tarefas("expansiva", (1, 6), ("rf",), False))
    assert all(t[0] == "P3" for t in rodar.tarefas("expansiva", (6, 12), ("rf",), True))
    assert all(t[0] == "P3" for t in rodar.tarefas("deslizante96", (1,), ("rf",), True))


# ============================================================================= cache
def test_cache_acerto_e_invalidacao(raiz_temporaria: Path, monkeypatch) -> None:
    """1ª execução calcula; 2ª reaproveita sem chamar os orquestradores; CSV adulterado ou configuração alterada recalcula só o afetado."""
    r1 = rodar.executar(raiz_temporaria, "expansiva", (1, 12), BENCH, True, informar=_silencioso)
    assert set(r1["situacao"].values()) == {"calculado"} and len(r1["situacao"]) == 9
    prev = pd.read_csv(raiz_temporaria / rodar.ARQ_PREVISOES, dtype=rodar.DTYPES_CSV)
    ancora = pd.read_csv(raiz_temporaria / rodar.ARQ_ANCORA, dtype=rodar.DTYPES_CSV)
    assert len(prev) == 3 * 2 * 144 and len(ancora) == 3 * 156

    def proibido(*a, **k):
        """Falha se o orquestrador for chamado (deveria vir do cache)."""
        raise AssertionError("recalculou apesar do cache válido")

    monkeypatch.setattr(rodar.benchmarks, "executar_benchmarks_p3", proibido)
    r2 = rodar.executar(raiz_temporaria, "expansiva", (1, 12), BENCH, True, informar=_silencioso)
    assert set(r2["situacao"].values()) == {"cache"}
    pd.testing.assert_frame_equal(pd.read_csv(raiz_temporaria / rodar.ARQ_PREVISOES, dtype=rodar.DTYPES_CSV), prev)
    monkeypatch.undo()

    # CSV do cache adulterado → hash do CSV não confere → recalcula só esse
    arq = raiz_temporaria / rodar.PASTA_CACHE / "P3_expansiva_h12_media12.csv"
    arq.write_text(arq.read_text(encoding="utf-8").replace(",", ";", 1), encoding="utf-8")
    r3 = rodar.executar(raiz_temporaria, "expansiva", (1, 12), BENCH, True, informar=_silencioso)
    assert r3["situacao"][("P3", "expansiva", 12, "media12")] == "calculado"
    assert sum(v == "calculado" for v in r3["situacao"].values()) == 1

    # mudança de configuração do modelo → hash muda → recalcula o modelo afetado
    monkeypatch.setitem(benchmarks.PARAMETROS_BENCHMARK, "sazonal", {"defasagem_sazonal": 12, "teste": 1})
    r4 = rodar.executar(raiz_temporaria, "expansiva", (1, 12), BENCH, True, informar=_silencioso)
    calculados = {t for t, v in r4["situacao"].items() if v == "calculado"}
    assert calculados == {("P3", "expansiva", 1, "sazonal"), ("P3", "expansiva", 12, "sazonal"), ("semana10", "expansiva", 1, "sazonal")}

    # --recalcular ignora o cache
    r5 = rodar.executar(raiz_temporaria, "expansiva", (12,), ("ingenuo",), True, recalcular=True, informar=_silencioso)
    assert r5["situacao"] == {("P3", "expansiva", 12, "ingenuo"): "calculado"}


def test_consolidado_usa_so_caches_validos(raiz_temporaria: Path, monkeypatch) -> None:
    """O arquivo consolidado inclui caches válidos de execuções anteriores e descarta os de configuração antiga."""
    rodar.executar(raiz_temporaria, "expansiva", (1,), ("ingenuo", "media12"), False, informar=_silencioso)
    rodar.executar(raiz_temporaria, "expansiva", (3,), ("ingenuo",), False, informar=_silencioso)
    prev = pd.read_csv(raiz_temporaria / rodar.ARQ_PREVISOES, dtype=rodar.DTYPES_CSV)
    assert sorted(prev.groupby(["h", "modelo"]).size().index) == [(1, "ingenuo"), (1, "media12"), (3, "ingenuo")]
    log = pd.read_csv(raiz_temporaria / rodar.ARQ_LOG)
    assert len(log) == 3 and "cache (não pedido nesta execução)" in set(log["situacao"])
    # configuração do media12 muda: seu cache antigo deixa de valer e sai do consolidado
    monkeypatch.setitem(benchmarks.PARAMETROS_BENCHMARK, "media12", {"janela_media": 12, "teste": 1})
    rodar.executar(raiz_temporaria, "expansiva", (3,), ("ingenuo",), False, informar=_silencioso)
    prev = pd.read_csv(raiz_temporaria / rodar.ARQ_PREVISOES, dtype=rodar.DTYPES_CSV)
    assert sorted(prev.groupby(["h", "modelo"]).size().index) == [(1, "ingenuo"), (3, "ingenuo")]


def test_executar_rejeita_entradas_invalidas(raiz_temporaria: Path) -> None:
    """Janela, horizonte e lista de modelos inválidos são rejeitados antes de calcular."""
    with pytest.raises(ValueError):
        rodar.executar(raiz_temporaria, "rolante", (1,), BENCH, informar=_silencioso)
    with pytest.raises(ValueError):
        rodar.executar(raiz_temporaria, "expansiva", (4,), BENCH, informar=_silencioso)
    with pytest.raises(ValueError):
        rodar.executar(raiz_temporaria, "expansiva", (1,), ("svm",), informar=_silencioso)
    with pytest.raises(ValueError):
        rodar.configuracao_modelo("svm")


# ====================================================================== validação
def _bloco_sintetico() -> pd.DataFrame:
    """Previsões válidas de dois benchmarks em h = 1 (P3), calculadas pelos orquestradores."""
    from imecd.dados import carregar_ipca

    df = benchmarks.executar_benchmarks_p3(carregar_ipca(), (1,), "expansiva")
    return df[df["modelo"].isin(["ingenuo", "media12"])].reset_index(drop=True)


def test_validar_previsoes_detecta_inconsistencias() -> None:
    """validar_previsoes aceita o bloco válido e rejeita linha faltante, alvo trocado, erro incoerente, NaN e protocolo errado."""
    ok = _bloco_sintetico()
    rodar.validar_previsoes(ok, "P3")
    casos = {
        "linha faltante": ok.drop(index=5),
        "alvo trocado": ok.assign(alvo=ok["alvo"].where(ok.index != 3, "2030-01")),
        "erro incoerente": ok.assign(erro=ok["erro"] + np.where(ok.index == 7, 1e-6, 0.0)),
        "nan": ok.assign(previsto=ok["previsto"].where(ok.index != 2, np.nan)),
        "protocolo": ok.assign(protocolo="semana10"),
        "observado divergente": ok.assign(observado=ok["observado"] + np.where(ok.index == 150, 0.01, 0.0)),
    }
    for nome, ruim in casos.items():
        with pytest.raises(AssertionError):
            rodar.validar_previsoes(ruim, "P3")
            pytest.fail(f"não detectou: {nome}")


def test_ordenar() -> None:
    """Ordem do consolidado: janela (expansiva primeiro), h, modelo na ordem da Seção 6.4, alvo."""
    df = pd.DataFrame({
        "janela": ["deslizante96", "expansiva", "expansiva", "expansiva"],
        "h": [1, 6, 1, 1], "modelo": ["ingenuo", "ingenuo", "rf", "ingenuo"], "alvo": ["2014-01"] * 4,
    })
    ordem = rodar._ordenar(df)
    assert list(zip(ordem["janela"], ordem["h"], ordem["modelo"])) == [
        ("expansiva", 1, "ingenuo"), ("expansiva", 1, "rf"), ("expansiva", 6, "ingenuo"), ("deslizante96", 1, "ingenuo")
    ]


# ======================================================= arquivos gerados no repositório
@pytest.fixture(scope="module")
def previsoes() -> pd.DataFrame:
    """results/predictions/e3_previsoes.csv gerado pelo executor (WP-06)."""
    arq = RAIZ / rodar.ARQ_PREVISOES
    assert arq.exists(), "Rode scripts/rodar_etapa3.py --janela expansiva --h 1 2 3 6 12"
    return pd.read_csv(arq, dtype=rodar.DTYPES_CSV)


@pytest.fixture(scope="module")
def ancora() -> pd.DataFrame:
    """results/predictions/e3_ancora_h1_2013_2025.csv gerado pelo executor (WP-06)."""
    arq = RAIZ / rodar.ARQ_ANCORA
    assert arq.exists(), "Rode scripts/rodar_etapa3.py --janela expansiva (com âncora)"
    return pd.read_csv(arq, dtype=rodar.DTYPES_CSV)


def test_e3_previsoes_expansiva(previsoes: pd.DataFrame) -> None:
    """e3_previsoes.csv: Seção 6.5, 144 previsões por (h, modelo) para os 7 modelos e alvos idênticos entre modelos."""
    assert list(previsoes.columns) == COLUNAS_PREVISOES
    rodar.validar_previsoes(previsoes, "P3")
    exp = previsoes[previsoes["janela"] == "expansiva"]
    contagem = exp.groupby(["h", "modelo"]).size()
    assert set(contagem.index) == {(h, m) for h in HORIZONTES_P3 for m in MODELOS_7}
    assert (contagem == 144).all()
    for h, bloco in exp.groupby("h"):
        alvos = {m: tuple(g["alvo"]) for m, g in bloco.groupby("modelo")}
        assert len(set(alvos.values())) == 1
        assert alvos["rf"] == tuple(f"{d:%Y-%m}" for d in gerar_origens_alvos("P3", int(h))["alvo"])
    assert (exp["erro"] - (exp["observado"] - exp["previsto"])).abs().max() <= 1e-12
    primeira = exp[exp["modelo"].isin(["ridge", "rf"])].groupby(["h", "modelo"])["n_treino"].first()
    assert {h: int(primeira[(h, "ridge")]) for h in HORIZONTES_P3} == {1: 96, 2: 94, 3: 92, 6: 86, 12: 74}
    assert {h: int(primeira[(h, "rf")]) for h in HORIZONTES_P3} == {1: 96, 2: 94, 3: 92, 6: 86, 12: 74}


def test_e3_ancora_h1_2013_2025(ancora: pd.DataFrame) -> None:
    """Âncora: h = 1, alvos 2013-01 a 2025-12, 156 previsões por modelo, rótulo semana10; reproduz t05 (< 1e-9)."""
    rodar.validar_previsoes(ancora, "semana10")
    assert (ancora["h"] == 1).all() and (ancora["janela"] == "expansiva").all()
    assert (ancora.groupby("modelo").size() == 156).all()
    assert set(ancora["modelo"]) == set(MODELOS_7)
    t05 = pd.read_csv(RAIZ / "results" / "semana10" / "t05_previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True)
    for modelo, coluna in {"ingenuo": "Ingênuo", "ar_sazonal": "ARIMA", "ridge": "Ridge", "rf": "Random Forest"}.items():
        g = ancora[ancora["modelo"] == modelo]
        assert np.array_equal(pd.to_datetime(g["alvo"], format="%Y-%m"), t05.index)
        dif = float(np.abs(g["previsto"].to_numpy() - t05[coluna].to_numpy()).max())
        assert dif < TOLERANCIA_SEMANA10, f"{modelo}: max|diff| = {dif}"


def test_log_de_execucao(previsoes: pd.DataFrame) -> None:
    """e3_log_execucao.csv tem uma linha por (protocolo, janela, h, modelo) com tempo e diagnósticos do sarima."""
    log = pd.read_csv(RAIZ / rodar.ARQ_LOG)
    assert list(log.columns) == rodar.COLUNAS_LOG
    p3 = log[(log["protocolo"] == "P3") & (log["janela"] == "expansiva")]
    assert len(p3) == 35 and (p3["n_linhas"] == 144).all() and (p3["segundos_calculo"] > 0).all()
    sarima = log[log["modelo"] == "sarima"]
    assert sarima[["n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"]].notna().all().all()
    assert len(log[log["protocolo"] == "semana10"]) == 7


# ============================================================ WP-07: janela deslizante96
N_TREINO_DESLIZANTE = {1: 84, 2: 83, 3: 82, 6: 79, 12: 73}


def test_e3_previsoes_duas_janelas(previsoes: pd.DataFrame) -> None:
    """e3_previsoes.csv com expansiva e deslizante96: 10.080 linhas, 144 por (janela, h, modelo) e índices idênticos por (janela, h)."""
    assert len(previsoes) == 10_080
    contagem = previsoes.groupby(["janela", "h", "modelo"]).size()
    assert set(contagem.index) == {(j, h, m) for j in ("expansiva", "deslizante96") for h in HORIZONTES_P3 for m in MODELOS_7}
    assert (contagem == 144).all()
    for (janela, h), bloco in previsoes.groupby(["janela", "h"]):
        indices = {tuple(zip(g["origem_m_t"], g["alvo"])) for _, g in bloco.groupby("modelo")}
        assert len(indices) == 1, f"índices diferentes em {janela}/h={h}"
    # mesmas origens e alvos nas duas janelas para cada h
    for h in HORIZONTES_P3:
        exp = previsoes[(previsoes["janela"] == "expansiva") & (previsoes["h"] == h) & (previsoes["modelo"] == "rf")]
        des = previsoes[(previsoes["janela"] == "deslizante96") & (previsoes["h"] == h) & (previsoes["modelo"] == "rf")]
        assert list(exp["alvo"]) == list(des["alvo"]) and list(exp["origem_m_t"]) == list(des["origem_m_t"])


def test_deslizante96_n_treino(previsoes: pd.DataFrame) -> None:
    """deslizante96: ML com 85 − h linhas em toda origem (84, 83, 82, 79, 73 na primeira) e demais modelos com 96 observações."""
    des = previsoes[previsoes["janela"] == "deslizante96"]
    ml_ = des[des["modelo"].isin(["ridge", "rf"])]
    assert (ml_["n_treino"] == 85 - ml_["h"]).all()
    primeira = ml_.groupby(["h", "modelo"])["n_treino"].first()
    for modelo in ("ridge", "rf"):
        assert {h: int(primeira[(h, modelo)]) for h in HORIZONTES_P3} == N_TREINO_DESLIZANTE
    assert (des[~des["modelo"].isin(["ridge", "rf"])]["n_treino"] == 96).all()


@pytest.mark.parametrize("h", HORIZONTES_P3)
def test_recorte_deslizante96_protocolo(h: int) -> None:
    """Recorte estrito: a série da origem vai de m(t) − 95 a m(t) (96 meses) e o treino do ML tem 85 − h linhas, sem dado anterior a m(t) − 95."""
    from imecd.atributos import COLUNA_DATA_ALVO, construir_atributos
    from imecd.dados import carregar_ipca
    from imecd.protocolo import meses, recortar_serie_origem, treino_ml

    y = carregar_ipca()
    base = construir_atributos(y, h)
    origens = gerar_origens_alvos("P3", h)["origem_m_t"]
    for m_t in (origens.iloc[0], origens.iloc[72], origens.iloc[-1]):
        info = recortar_serie_origem(y, m_t, "deslizante96")
        assert len(info) == 96 and info.index[0] == m_t - meses(95) and info.index[-1] == m_t
        tr = treino_ml(base, m_t, h, "deslizante96")
        assert len(tr) == 85 - h
        assert tr.index.min() == m_t - meses(84) and tr.index.max() == m_t - meses(h)
        assert tr.index.min() - meses(11) == m_t - meses(95)  # lag_12 da linha mais antiga = m(t) − 95
        assert pd.DatetimeIndex(tr[COLUNA_DATA_ALVO]).max() == m_t


@pytest.mark.parametrize("h", [1, 6, 12])
def test_deslizante96_reproduz_so_com_96_meses(previsoes: pd.DataFrame, h: int) -> None:
    """Contraprova: recalculando com uma série que contém SÓ os 96 meses m(t) − 95 … m(t), ar_sazonal, ridge, benchmarks e rf reproduzem o arquivo."""
    from imecd.atributos import construir_atributos
    from imecd.benchmarks import prever_benchmark_origem
    from imecd.dados import carregar_ipca
    from imecd.econometria import estimar_ar_sazonal_origem
    from imecd.ml import prever_rf, prever_ridge
    from imecd.protocolo import linha_teste, meses, treino_ml

    y = carregar_ipca()
    des = previsoes[(previsoes["janela"] == "deslizante96") & (previsoes["h"] == h)].set_index(["modelo", "origem_m_t"])
    origens = gerar_origens_alvos("P3", h)["origem_m_t"]
    for i, m_t in enumerate((origens.iloc[0], origens.iloc[71], origens.iloc[-1])):
        so96 = y.loc[m_t - meses(95):m_t]
        assert len(so96) == 96
        chave = f"{m_t:%Y-%m}"
        for b in ("ingenuo", "media12", "sazonal"):
            assert prever_benchmark_origem(so96, b, h) == des.loc[(b, chave), "previsto"]
        assert estimar_ar_sazonal_origem(so96, (h,)).previsoes[h] == des.loc[("ar_sazonal", chave), "previsto"]
        base96 = construir_atributos(so96, h)
        tr, te = treino_ml(base96, m_t, h, "deslizante96"), linha_teste(base96, m_t, h)
        previsto, alpha = prever_ridge(tr, te, h, "deslizante96")
        assert previsto == des.loc[("ridge", chave), "previsto"]
        assert json.loads(des.loc[("ridge", chave), "parametros"])["alpha"] == alpha
        if i == 0:  # RF final (500 árvores) com os hiperparâmetros vigentes registrados no arquivo
            params = json.loads(des.loc[("rf", chave), "parametros"])
            assert prever_rf(tr, te, params, h, "deslizante96") == des.loc[("rf", chave), "previsto"]


def test_log_deslizante96() -> None:
    """e3_log_execucao.csv traz as 35 combinações de cada janela, com tempos positivos e diagnósticos do sarima na deslizante96."""
    log = pd.read_csv(RAIZ / rodar.ARQ_LOG)
    p3 = log[log["protocolo"] == "P3"]
    assert p3.groupby("janela").size().to_dict() == {"deslizante96": 35, "expansiva": 35}
    des = p3[p3["janela"] == "deslizante96"]
    assert (des["n_linhas"] == 144).all() and (des["segundos_calculo"] > 0).all()
    sarima = des[des["modelo"] == "sarima"]
    assert len(sarima) == 5
    assert sarima[["n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"]].notna().all().all()


# ================================================== revisão WP-05..08: melhorias do executor
def test_hash_inclui_o_proprio_script() -> None:
    """A configuração do cache inclui o SHA-256 de scripts/rodar_etapa3.py, além dos módulos de imecd."""
    cfg = rodar.configuracao(RAIZ, "P3", "expansiva", 1, "ridge")
    assert "scripts/rodar_etapa3.py" in cfg["codigo"]
    assert cfg["codigo"]["scripts/rodar_etapa3.py"] == rodar._sha256_codigo(RAIZ / "scripts" / "rodar_etapa3.py")
    assert {"dados.py", "atributos.py", "protocolo.py", "ml.py"} <= set(cfg["codigo"])


@pytest.mark.parametrize(
    "conteudo",
    ["{isto não é json", "[]", '{"hash_configuracao": 1}', '{"hash_configuracao": "x", "sha256_csv": "y", '
     '"n_linhas": "144", "segundos_calculo": 1, "horizontes_calculados_juntos": [1]}'],
    ids=["ilegivel", "lista", "sem_chaves", "tipo_errado"],
)
def test_manifesto_corrompido_vira_cache_ausente(raiz_temporaria: Path, conteudo: str) -> None:
    """Manifesto ilegível, que não é objeto, sem chaves ou com tipos errados é tratado como cache ausente e recalculado, sem quebrar."""
    rodar.executar(raiz_temporaria, "expansiva", (6,), ("ingenuo",), False, informar=_silencioso)
    manifesto = raiz_temporaria / rodar.PASTA_CACHE / "P3_expansiva_h06_ingenuo.json"
    manifesto.write_text(conteudo, encoding="utf-8")
    hash_t = rodar.hash_configuracao(rodar.configuracao(raiz_temporaria, "P3", "expansiva", 6, "ingenuo"))
    assert rodar.ler_cache(raiz_temporaria, "P3", "expansiva", 6, "ingenuo", hash_t) is None
    r = rodar.executar(raiz_temporaria, "expansiva", (6,), ("ingenuo",), False, informar=_silencioso)
    assert r["situacao"] == {("P3", "expansiva", 6, "ingenuo"): "calculado"}
    assert rodar.ler_cache(raiz_temporaria, "P3", "expansiva", 6, "ingenuo", hash_t) is not None


def test_aviso_quando_consolidados_perdem_caches(raiz_temporaria: Path, monkeypatch) -> None:
    """Após mudança de configuração, avisa que e3_previsoes.csv perdeu combinações e que a âncora ficou sem caches (e a mantém intacta)."""
    rodar.executar(raiz_temporaria, "expansiva", (1, 12), ("ingenuo",), True, informar=_silencioso)
    ancora_antes = (raiz_temporaria / rodar.ARQ_ANCORA).read_bytes()
    monkeypatch.setattr(rodar, "VERSAO_EXECUTOR", "configuracao-alterada")
    mensagens: list[str] = []
    r = rodar.executar(raiz_temporaria, "expansiva", (12,), ("ingenuo",), False, informar=mensagens.append)
    assert r["situacao"] == {("P3", "expansiva", 12, "ingenuo"): "calculado"}
    assert any("e3_previsoes.csv perdeu 1 combinação" in a and "('expansiva', 1, 'ingenuo')" in a for a in r["avisos"])
    assert any("e3_ancora_h1_2013_2025.csv" in a and "mantido como estava" in a for a in r["avisos"])
    assert sum(m.startswith("[aviso]") for m in mensagens) == 2
    assert (raiz_temporaria / rodar.ARQ_ANCORA).read_bytes() == ancora_antes
    prev = pd.read_csv(raiz_temporaria / rodar.ARQ_PREVISOES, dtype=rodar.DTYPES_CSV)
    assert set(prev["h"]) == {12}


def test_sem_avisos_em_execucao_normal(raiz_temporaria: Path) -> None:
    """Sem mudança de configuração, reexecutar não gera avisos."""
    rodar.executar(raiz_temporaria, "expansiva", (1,), ("ingenuo",), True, informar=_silencioso)
    r = rodar.executar(raiz_temporaria, "expansiva", (1,), ("ingenuo",), True, informar=_silencioso)
    assert r["avisos"] == [] and set(r["situacao"].values()) == {"cache"}
