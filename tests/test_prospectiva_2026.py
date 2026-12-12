"""Testes do Pedido 6 (DEC-027 b): extração nova, travas de 2026-10, anti-vazamento e esquema da previsão prospectiva.

Conferem o SHA-256 de ``data/raw_extensao/``, a ausência de 2026-11 e meses seguintes, a
igualdade de 2005–2025 com ``data/raw/``, as regras da DEC-014 na origem 2026-10, a
reprodução exata do P3 pelas mesmas funções e o esquema de
``results/predictions/e3_prospectiva_2026.csv``.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
ARQ_PROSP = RAIZ / "results" / "predictions" / "e3_prospectiva_2026.csv"
ARQ_P3 = RAIZ / "results" / "predictions" / "e3_previsoes.csv"


@pytest.fixture(scope="module")
def pp():
    """Módulo ``scripts/prever_prospectiva_2026.py`` importado pelo caminho."""
    spec = importlib.util.spec_from_file_location("prever_prospectiva_2026", RAIZ / "scripts" / "prever_prospectiva_2026.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def serie(pp):
    """Série 2005-01 a 2026-10 da extração nova (SHA-256 conferido)."""
    return pp.carregar_serie_extensao(RAIZ)


@pytest.fixture(scope="module")
def prosp():
    """Previsões prospectivas gravadas."""
    return pd.read_csv(ARQ_PROSP, dtype={"origem_m_t": str, "alvo": str})


@pytest.fixture(scope="module")
def p3():
    """Previsões do P3 gravadas (somente leitura)."""
    return pd.read_csv(ARQ_P3, dtype={"origem_m_t": str, "alvo": str})


def _conteudo_bruto(pp) -> bytes:
    conteudo, _ = pp.ler_extracao_verificada(RAIZ)
    return conteudo


def _copiar_raw(destino: Path) -> None:
    """Copia ``data/raw/`` (necessário a ``carregar_ipca``) para uma raiz temporária."""
    shutil.copytree(RAIZ / "data" / "raw", destino / "data" / "raw")


# ================================================================ extração e SHA-256
def test_sha256_da_extracao_confere(pp) -> None:
    """Bruto e metadados conferem com ``SHA256SUMS.txt``, e ``sha256_bruto`` com o bruto."""
    conteudo, meta = pp.ler_extracao_verificada(RAIZ)
    pasta = RAIZ / pp.PASTA_EXTENSAO
    linhas = (RAIZ / pp.ARQ_SHA).read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 2
    for linha in linhas:
        h, nome = linha.split(maxsplit=1)
        assert pp.sha256((pasta / nome).read_bytes()) == h
    assert pp.sha256(conteudo) == meta["sha256_bruto"]
    assert meta["url_consulta"] == pp.URL_SIDRA and meta["variaveis_solicitadas"] == ["63"]
    assert meta["ultimo_mes"] == "2026-10" and "NÃO VERIFICADO" in meta["calendario_divulgacao_ibge"]
    assert sorted(p.name for p in pasta.iterdir() if p.is_file()) == sorted(
        ["SHA256SUMS.txt", meta["arquivo_bruto"], meta["arquivo_bruto"].replace("_raw_", "_metadata_")])
    # única subpasta: a extração do Pedido EXT-0 (2026-11), com manifesto próprio, conferida em
    # tests/test_ext_confronto_nov2026.py; a extração do Pedido 6 acima segue sem 2026-11
    assert sorted(p.name for p in pasta.iterdir() if not p.is_file()) == ["nov2026"]


def test_sha256_alterado_e_rejeitado(pp, tmp_path) -> None:
    """Um byte a mais no bruto faz a leitura falhar."""
    shutil.copytree(RAIZ / pp.PASTA_EXTENSAO, tmp_path / pp.PASTA_EXTENSAO)
    _, meta = pp.ler_extracao_verificada(RAIZ)
    arq = tmp_path / pp.PASTA_EXTENSAO / meta["arquivo_bruto"]
    arq.write_bytes(arq.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        pp.ler_extracao_verificada(tmp_path)


def test_extracao_termina_em_2026_10_sem_2026_11(pp, serie) -> None:
    """Último mês 2026-10; nenhum registro de 2026-11 ou posterior no bruto; 2005–2025 igual a ``data/raw/``."""
    registros = json.loads(_conteudo_bruto(pp).decode("utf-8"))[1:]
    meses = sorted(r["D3C"] for r in registros)
    assert meses[-1] == "202610" and not any(m >= "202611" for m in meses)
    assert serie.index[0] == pd.Timestamp("2005-01-01") and serie.index[-1] == pd.Timestamp("2026-10-01")
    assert len(serie) == 262 and not serie.isna().any()
    from imecd import dados
    oficial = dados.carregar_ipca(RAIZ)
    assert (serie.loc[:"2025-12-01"].to_numpy() == oficial.to_numpy()).all()


def _com_registro(conteudo: bytes, mes: str, valor: str) -> bytes:
    regs = json.loads(conteudo.decode("utf-8"))
    novo = dict(regs[-1], D3C=mes, D3N=mes, V=valor)
    return json.dumps(regs + [novo], ensure_ascii=False).encode("utf-8")


def test_travas_da_extracao(pp) -> None:
    """``serie_da_extracao`` recusa 2026-11 (com valor ou vazio), fim antes de 2026-10 e 2005–2025 alterado."""
    from imecd import dados
    oficial = dados.carregar_ipca(RAIZ)
    conteudo = _conteudo_bruto(pp)
    for valor in ("0.25", "..."):
        with pytest.raises(AssertionError, match="2026-11"):
            pp.serie_da_extracao(_com_registro(conteudo, "202611", valor), oficial)
    regs = json.loads(conteudo.decode("utf-8"))
    sem_out = json.dumps([r for r in regs if r.get("D3C") != "202610"]).encode("utf-8")
    with pytest.raises(AssertionError, match="2026-10"):
        pp.serie_da_extracao(sem_out, oficial)
    alterado = [dict(r, V="9.99") if r.get("D3C") == "200501" else r for r in regs]
    with pytest.raises(AssertionError, match="2005-01 a 2025-12"):
        pp.serie_da_extracao(json.dumps(alterado).encode("utf-8"), oficial)


def test_baixar_nao_grava_extracao_com_2026_11(pp, tmp_path) -> None:
    """Com 2026-11 presente, ``baixar_extracao`` para antes de gravar qualquer arquivo."""
    _copiar_raw(tmp_path)
    com_nov = _com_registro(_conteudo_bruto(pp), "202611", "0.25")
    with pytest.raises(AssertionError):
        pp.baixar_extracao(tmp_path, obter=lambda url: com_nov)
    assert not (tmp_path / pp.PASTA_EXTENSAO).exists()


def test_baixar_grava_confere_e_recusa_sobrescrever(pp, tmp_path) -> None:
    """Extração válida (sem rede): grava bruto, metadados e manifesto conferíveis; a segunda chamada é recusada."""
    _copiar_raw(tmp_path)
    conteudo = _conteudo_bruto(pp)
    meta = pp.baixar_extracao(tmp_path, obter=lambda url: conteudo)
    lido, meta_lida = pp.ler_extracao_verificada(tmp_path)
    assert lido == conteudo and meta_lida == meta and meta["ultimo_mes"] == "2026-10"
    with pytest.raises(FileExistsError):
        pp.baixar_extracao(tmp_path, obter=lambda url: conteudo)


# ================================================================ anti-vazamento (DEC-014)
def test_anti_vazamento_na_origem_2026_10(pp, serie) -> None:
    """Na origem 2026-10, treino e teste só usam informação até 2026-10; os alvos não estão na série."""
    from imecd.atributos import COLUNA_ALVO, COLUNA_DATA_ALVO, construir_atributos
    from imecd.protocolo import linha_teste, recortar_serie_origem, treino_ml
    for janela in pp.JANELAS:
        info = recortar_serie_origem(serie, pp.ORIGEM, janela=janela)
        assert info.index.max() == pp.ORIGEM and (len(info) == 96 if janela == "deslizante96" else len(info) == 262)
        for h in pp.HORIZONTES_P3:
            base = construir_atributos(serie, h)
            tr = treino_ml(base, pp.ORIGEM, h=h, janela=janela)
            te = linha_teste(base, pp.ORIGEM, h=h)
            assert tr[COLUNA_DATA_ALVO].max() == pp.ORIGEM and tr.index.max() + pd.DateOffset(months=h) == pp.ORIGEM
            assert te.index[0] == pp.ORIGEM and COLUNA_ALVO not in te.columns
            assert np.isnan(base.loc[pp.ORIGEM, COLUNA_ALVO]), "Alvo da origem conhecido: vazamento"
            assert pp._alvo(pp.ORIGEM, h) not in serie.index
            if janela == "deslizante96":
                assert len(tr) == 85 - h
            busca = pp.origem_busca_rf(h)
            assert busca <= pp.ORIGEM
            assert treino_ml(base, busca, h=h, janela=janela)[COLUNA_DATA_ALVO].max() <= busca


def test_montar_recusa_serie_com_mes_posterior(pp, serie, p3) -> None:
    """Uma série com 2026-11 é recusada antes de qualquer estimação."""
    estendida = pd.concat([serie, pd.Series([0.3], index=[pd.Timestamp("2026-11-01")])]).asfreq("MS")
    with pytest.raises(AssertionError, match="posterior à origem"):
        pp.montar_prospectiva(estendida, p3)


def test_calendarios_continuam_a_contagem_do_p3(pp) -> None:
    """Busca do RF a cada 12 origens da sequência de cada h; revisão do SARIMA em 2026-01 (índice 156)."""
    from imecd.econometria import sequencia_origens
    assert {h: f"{pp.origem_busca_rf(h):%Y-%m}" for h in pp.HORIZONTES_P3} == {
        1: "2025-12", 2: "2025-11", 3: "2026-10", 6: "2026-07", 12: "2026-01"}
    # nas origens do último alvo comum do P3, confere só o calendário das buscas de 2024 (a regra aponta estas
    # origens); as buscas não são reexecutadas aqui nem comparadas com os parâmetros gravados
    ultimas = {1: "2025-11", 2: "2025-10", 3: "2025-09", 6: "2025-06", 12: "2024-12"}
    assert {h: f"{pp.origem_busca_rf(h, pd.Timestamp(m + '-01')):%Y-%m}" for h, m in ultimas.items()} == {
        1: "2024-12", 2: "2024-11", 3: "2024-10", 6: "2024-07", 12: "2024-01"}
    seq = sequencia_origens("P3")
    assert len(seq) == 155 and f"{seq[-1]:%Y-%m}" == "2025-11"  # 2025-12 = índice 155; 2026-01 = 156 ≡ 0 (mod 12)


def test_mesmas_funcoes_reproduzem_o_ultimo_alvo_comum_do_p3(pp, p3) -> None:
    """As funções do Pedido 6 reproduzem as 70 previsões do último alvo comum do P3 (2025-12, em 5 origens distintas), com os mesmos parâmetros e n."""
    from imecd import dados
    y = dados.carregar_ipca(RAIZ)
    for (janela, h, modelo), g in p3.groupby(["janela", "h", "modelo"]):
        r = g.iloc[-1]
        m_t = pd.Timestamp(r.origem_m_t + "-01")
        if modelo in pp.BENCHMARKS:
            prev, n, par = pp.prever_benchmark(y, m_t, janela, modelo, h)
        elif modelo == "ar_sazonal":
            d, n, par = pp.prever_ar_sazonal(y, m_t, janela, (h,))
            prev = d[h]
        elif modelo == "sarima":
            q = json.loads(r.parametros)
            res, n, par = pp.prever_sarima(y, m_t, janela, (h,), ((tuple(q["order"]), tuple(q["seasonal_order"])),))
            prev = res.previsoes[h]
        elif modelo == "ridge":
            prev, n, par = pp.prever_ml(y, m_t, janela, "ridge", h)
        else:
            prev, n, par = pp.prever_ml(y, m_t, janela, "rf", h, params_rf=json.loads(r.parametros))
        assert abs(prev - r.previsto) < 1e-9 and n == r.n_treino and par == r.parametros, (janela, h, modelo)


# ================================================================ esquema e conteúdo do CSV
def test_esquema_de_e3_prospectiva_2026(pp, prosp) -> None:
    """Esquema da Seção 9, 70 linhas, origem 2026-10, alvos 2026-11 a 2027-10, observado e erro vazios."""
    from imecd.protocolo import COLUNAS_PREVISOES
    assert list(prosp.columns) == COLUNAS_PREVISOES
    pp.conferir_prospectiva(prosp)
    texto = ARQ_PROSP.read_text(encoding="utf-8")
    assert "\r" not in texto and texto.splitlines()[0] == ",".join(COLUNAS_PREVISOES)
    assert all(l.split(",")[6] == "" and l.split(",")[8] == "" for l in texto.splitlines()[1:])
    assert dict(zip(prosp["h"], prosp["alvo"])) == {1: "2026-11", 2: "2026-12", 3: "2027-01", 6: "2027-04", 12: "2027-10"}
    assert set(prosp["n_treino"][prosp["janela"] == "deslizante96"][prosp["modelo"].isin(["ridge", "rf"])]) == {84, 83, 82, 79, 73}


def test_parametros_com_as_mesmas_chaves_do_p3(prosp, p3) -> None:
    """Nenhum hiperparâmetro novo: as chaves de ``parametros`` são as do P3 para cada modelo."""
    chaves_p3 = {m: set(json.loads(g["parametros"].iloc[0])) for m, g in p3.groupby("modelo")}
    for m, g in prosp.groupby("modelo"):
        assert all(set(json.loads(p)) == chaves_p3[m] for p in g["parametros"]), m


def test_previsoes_gravadas_reproduziveis(pp, serie, prosp, p3) -> None:
    """Recalcula benchmarks, AR-sazonal, SARIMA, Ridge e o RF em h = 1 (expansiva) e compara com o CSV."""
    def gravado(janela, modelo, h):
        return prosp.query("janela == @janela and modelo == @modelo and h == @h").iloc[0]

    for janela in pp.JANELAS:
        for modelo in pp.BENCHMARKS:
            for h in pp.HORIZONTES_P3:
                prev, n, par = pp.prever_benchmark(serie, pp.ORIGEM, janela, modelo, h)
                assert prev == gravado(janela, modelo, h).previsto
        d, _, _ = pp.prever_ar_sazonal(serie, pp.ORIGEM, janela, pp.HORIZONTES_P3)
        s, _, _ = pp.prever_sarima_prospectivo(serie, janela, pp.ordem_sarima_p3(p3, janela))
        for h in pp.HORIZONTES_P3:
            assert abs(d[h] - gravado(janela, "ar_sazonal", h).previsto) < 1e-12
            assert abs(s[h] - gravado(janela, "sarima", h).previsto) < 1e-9
            prev, _, _ = pp.prever_ml(serie, pp.ORIGEM, janela, "ridge", h)
            assert abs(prev - gravado(janela, "ridge", h).previsto) < 1e-12
    prev, _, par = pp.prever_ml(serie, pp.ORIGEM, "expansiva", "rf", 1)
    linha = gravado("expansiva", "rf", 1)
    assert abs(prev - linha.previsto) < 1e-12 and par == linha.parametros
