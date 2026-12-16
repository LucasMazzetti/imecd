"""Exporta os dados do painel (nome do site: ``NOME_SITE``) para `docs/dados.js` e copia as figuras para `docs/figuras/`.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\exportar_painel.py

Fonte única de verdade: todo número que o painel mostra sai deste arquivo, lido de

- ``FONTES``: resultados da Etapa 3 em ``results/`` (previsões, métricas, DM, diagnósticos e
  âncora) e a base congelada em ``data/raw/`` (SHA-256 conferido);
- ``FONTES_CONTEXTO`` (somente leitura): tabelas congeladas da Semana 10 usadas só na série
  do IPCA e na seção da âncora/histórico, o texto literal da DEC-016 no plano, a lista de
  DECs do diário, os 3 comandos do README, o registro de uso de IA e as referências de
  método verificadas de ``article/literatura_comparada.md``;
- constantes de ``src/imecd`` (grades, número de árvores, janela de 96 meses, validação
  interna), para a tabela "Como cada modelo aprende";
- Fase EXT e 2026 (DEC-031, Pedido FINAL-4b): ``ext_t01`` a ``ext_t04`` de ``results/tables/``,
  reexibidos sem recálculo, um resumo da EXT-3 feito só de filtros, contagens, mínimos e máximos
  de colunas desses CSVs, os 2 alertas literais da coluna ``alertas`` e as legendas e fontes
  das figuras ``ext_f01`` a ``ext_f03`` lidas de ``scripts/ext_gerar_figuras.py``.

Não lê nada do V6 e não reestima modelos: o JavaScript apenas reexibe os números. O veredito
da DEC-016 é aplicado aqui por ``imecd.avaliacao.veredito_dec016`` e gravado como texto (os da
extensão vêm literais de ``ext_t03``). Antes de gravar, ``conferir_dados`` faz o teste do
exportador (Seção 10.3 do plano): SHA-256 da base, N = 252 na série, N = 144 por (janela, h,
modelo), observado igual ao bruto e tabelas reexibidas iguais aos CSVs, inclusive as da extensão.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from imecd import econometria as econ_const  # noqa: E402  (só constantes)
from imecd import ml as ml_const  # noqa: E402  (só constantes)
from imecd import protocolo as prot_const  # noqa: E402  (só constantes)
from imecd.avaliacao import MODELOS_P3, NIVEL_DEC016, RECORTES_P3, veredito_dec016  # noqa: E402
from imecd.dados import carregar_ipca  # noqa: E402
from imecd.figuras import ARQUIVOS_FIGURAS, CORES_MODELOS, COR_OBSERVADO, NOMES_ARTIGO, NOTA_FONTE  # noqa: E402
from imecd.inferencia import FAMILIAS_DM  # noqa: E402

PRED = Path("results") / "predictions"
TAB = Path("results") / "tables"
FIG = Path("results") / "figures"
S10 = Path("results") / "semana10"
FONTES = {
    "previsoes": PRED / "e3_previsoes.csv",
    "ancora": PRED / "e3_ancora_h1_2013_2025.csv",
    "log": PRED / "e3_log_execucao.csv",
    "t01": TAB / "e3_t01_metricas.csv",
    "t02": TAB / "e3_t02_dm.csv",
    "t01_ancora": TAB / "e3_t01_ancora_h1.csv",
    "t02_ancora": TAB / "e3_t02_ancora_h1.csv",
    "t03": TAB / "e3_t03_vies_regime.csv",
    "t04": TAB / "e3_t04_coef_ridge.csv",
    "t05": TAB / "e3_t05_importancia_rf.csv",
    "t06": TAB / "e3_t06_extrapolacao_rf.csv",
    "t07": TAB / "e3_t07_ar_vs_ml_amostra84.csv",
    "sha256sums": Path("data") / "raw" / "SHA256SUMS.txt",
    "bruto": Path("data") / "raw" / "ipca_sidra_t1737_raw_20261017.json",
    "metadados": Path("data") / "raw" / "ipca_sidra_t1737_metadata_20261017.json",
}
# Fase EXT e 2026 (DEC-031): separadas de FONTES, que continua só com a Etapa 3 e a base congelada
FONTES_EXT = {
    "ext_t01": TAB / "ext_t01_avaliacao_2026_jan_out.csv",
    "ext_t02": TAB / "ext_t02_metricas_dec026.csv",
    "ext_t03": TAB / "ext_t03_dm_holm_dec026.csv",
    "ext_t04": TAB / "ext_t04_prospectiva_nov2026.csv",
}
FONTES_CONTEXTO = {
    "s10_descritivas": S10 / "t01_estatisticas_descritivas.csv",
    "s10_media_mes": S10 / "t03_media_por_mes.csv",
    "s10_metricas": S10 / "t06_metricas_2013_2025.csv",
    "s10_dm": S10 / "t07_diebold_mariano.csv",
    "s10_dm_sens": S10 / "t10_dm_sensibilidade.csv",
    "plano": Path("docs") / "plano_conclusao_imecd.md",
    "diario": Path("docs") / "diario_decisoes.md",
    "readme": Path("README.md"),
    "registro_ia": Path("docs") / "registro_uso_ia.md",
    "literatura": Path("article") / "literatura_comparada.md",
    "roteiro": Path("article") / "seminario" / "roteiro_falado.md",
}
# Identidade do painel: o nome aparece em um único lugar (esta constante) e chega à página por dados.js.
NOME_SITE = "Observatório de Inflação e Renda"
SUBTITULO_SITE = "Previsão da inflação mensal brasileira (IPCA) fora da amostra · protocolo P3"
NAO_DISPONIVEL = "NÃO DISPONÍVEL"
DESTINO = Path("docs")
ARQ_DADOS_JS = DESTINO / "dados.js"
PASTA_FIGURAS_PAINEL = DESTINO / "figuras"
JANELAS = ("expansiva", "deslizante96")
HORIZONTES = (1, 2, 3, 6, 12)
# Seção 6.4: nome no artigo (forma completa) e descrição
NOMES_SECAO_6_4 = {
    "ingenuo": "Ingênuo",
    "media12": "Média de 12 meses",
    "sazonal": "Sazonal",
    "ar_sazonal": "AR-sazonal (ARIMA(p,0,0) com dummies)",
    "sarima": "SARIMA (MV exata)",
    "ridge": "Ridge",
    "rf": "Random Forest",
}
DESCRICOES_SECAO_6_4 = {
    "ingenuo": "último valor publicado",
    "media12": "média dos últimos 12 meses publicados",
    "sazonal": "mesmo mês do ano anterior",
    "ar_sazonal": "modelo da Semana 10; referência primária",
    "sarima": "robustez econométrica",
    "ridge": "ML linear regularizado",
    "rf": "ML não linear",
}
AVISO_EXTENSAO = (
    "Exercício exploratório, fora da pergunta de pesquisa e não avaliado. Pesos ilustrativos, sem fonte "
    "publicada verificada. Para municípios sem índice próprio, os preços vêm da área de divulgação do IBGE indicada."
)
LEGENDAS_FIGURAS = {
    "fig1": "Figura 1 — Série do IPCA e volatilidade",
    "fig2": "Figura 2 — Sazonalidade, ACF e PACF",
    "fig3": "Figura 3 — Razão RMSE/AR-sazonal por horizonte e janela",
    "fig4": "Figura 4 — Observado × previsto, h = 1 e h = 6 (janela expansiva)",
    "fig5": "Figura 5 — RMSE por subperíodo e horizonte",
    "fig6": "Figura 6 — Extrapolação do Random Forest",
}
NOMES_RECORTES = {"completo": "completo", "sem_2020_2022": "sem 2020–2022"}
# Fase EXT e 2026 (DEC-031). Textos aprovados para o painel; os números vêm sempre dos CSVs.
SEM_EVIDENCIA = "sem evidência de diferença"
PREFIXO_SIMPLES = "Em palavras simples:"
ALERTAS_SIMPLES = {
    "alerta (i)": ("(i) em h = 1, o Focus é coletado até o dia 14 do próprio mês-alvo, quando parte das coletas "
                   "de preços do mês já ocorreu; por isso essa vantagem não vale como previsão pura"),
    "alerta (ii)": ("(ii) IBC-Br e EPU vêm de uma única extração publicada em 02/11/2026, sem séries históricas "
                    "não revisadas (vintages); seus valores podem ter sido revisados depois de cada origem"),
}
# Forma curta de cada alerta, citada junto a toda menção aos resultados da EXT-3 (especificação, alertas
# obrigatórios "repetidos em toda menção aos resultados"); fiel à DEC-029, como os textos acima.
ALERTAS_RESUMO = {
    "alerta (i)": ("alerta (i): em h = 1, o Focus é coletado até o dia 14 do próprio mês-alvo, e essa vantagem "
                   "não vale como previsão pura"),
    "alerta (ii)": ("alerta (ii): IBC-Br e EPU vêm de uma única extração (02/11/2026), sem vintages, e seus "
                    "valores podem ter sido revisados depois de cada origem"),
}
# Trechos que o texto simples e o literal do CSV (ext_t03) precisam ter em comum (DEC-029): o dia 14 do
# Focus em h = 1 e a data da safra única de IBC-Br e EPU. Conferidos em ``alertas_ext``.
ALERTAS_ANCORAS = {
    "alerta (i)": ("dia 14", "dia 14"),
    "alerta (ii)": ("2026-11-02", "02/11/2026"),
}
# Protocolo principal do estudo (modo "P3" das constantes do protocolo, Etapa 3): em "Sobre o estudo", a frase "só a história
# do IPCA" vale para ele; a extensão G1/G2 é apresentada à parte.
ROTULO_PROTOCOLO_PRINCIPAL = "P3, Etapa 3"
LEGENDA_REFERENCIA_RAZAO = "abaixo de 1 = o ARX erra menos que o AR-sazonal"
# Colunas de ext_t04 que têm um único valor (o mesmo em todas as linhas) e as que variam por modelo
COLUNAS_UNICAS_T04 = ("origem", "mes_alvo", "horizonte", "ipca_observado", "commit_pre_divulgacao",
                      "data_commit_pre_divulgacao", "sha256_prospectiva", "extracao_observado",
                      "sha256_extracao_observado", "nota")
COLUNAS_MODELO_T04 = ("janela", "modelo", "ipca_previsto", "erro", "erro_absoluto")
# Referência aprovada (Pedido FINAL-4b, Passo 5) da divulgação oficial do IPCA de nov/2026, texto literal
URL_IBGE_NOV2026 = ("https://ftp.ibge.gov.br/Precos_Indices_de_Precos_ao_Consumidor/IPCA/Fasciculo_Indicadores_IBGE/"
                    "ipca-inpc_202611caderno.pdf")
REFERENCIA_IBGE_NOV2026 = (
    "IBGE. Índice Nacional de Preços ao Consumidor Amplo – IPCA: novembro 2026. Rio de Janeiro: IBGE, 11 dez. 2026. "
    f"Disponível em: {URL_IBGE_NOV2026}. Acesso em: 15 dez. 2026."
)
MESES_ABNT = ("jan.", "fev.", "mar.", "abr.", "maio", "jun.", "jul.", "ago.", "set.", "out.", "nov.", "dez.")
# Pedido FINAL-4b, Passo 6 (Opção C2): o artigo aparece só como caminho em texto até o FINAL-3 entrar no main
ARTIGO_FINAL_PDF = "article/artigo_final.pdf"
MESES_CURTOS = ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez")
MODELOS_ML_EXT = ("ridge", "lasso", "rf")
SCRIPT_FIGURAS_EXT = Path("scripts") / "ext_gerar_figuras.py"
# Nomes da Semana 10 (t06/t07/t10) → códigos da Seção 6.4
NOMES_SEMANA10 = {"Ingênuo": "ingenuo", "ARIMA": "ar_sazonal", "Ridge": "ridge", "Random Forest": "rf"}


# ================================================================================ utilitários
def sha256_arquivo(caminho: Path) -> str:
    """SHA-256 em hexadecimal do conteúdo de um arquivo."""
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def _nativo(v):
    """Converte escalares numpy em tipos nativos e ``NaN`` em ``None`` (JSON válido)."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _registros(df: pd.DataFrame) -> list[dict]:
    """Converte um DataFrame em lista de dicionários com tipos nativos (``NaN`` vira ``None``)."""
    return [{k: _nativo(v) for k, v in r.items()} for r in df.to_dict("records")]


def _aaaamm(d) -> str:
    """Data como texto ``AAAA-MM``."""
    return f"{pd.Timestamp(d):%Y-%m}"


# ============================================================================ leitura das fontes
def ler_fontes(raiz: Path = RAIZ) -> dict:
    """Lê os CSVs de ``FONTES``, ``FONTES_CONTEXTO`` e ``FONTES_EXT`` e a série congelada (``carregar_ipca``, que confere o SHA-256).

    Levanta ``FileNotFoundError`` se algum arquivo faltar. Textos (plano, diário, README,
    registro e literatura) são devolvidos como ``str``.
    """
    todas = {**FONTES, **FONTES_CONTEXTO, **FONTES_EXT}
    faltando = [rel.as_posix() for rel in todas.values() if not (raiz / rel).exists()]
    if faltando:
        raise FileNotFoundError(f"Fontes do painel ausentes: {faltando}")
    dtype = {"origem_m_t": str, "alvo": str, "parametros": str}
    fontes = {}
    for nome, rel in todas.items():
        if rel.suffix == ".csv":
            fontes[nome] = pd.read_csv(raiz / rel, dtype=dtype)
        elif rel.suffix == ".md":
            fontes[nome] = (raiz / rel).read_text(encoding="utf-8")
    fontes["serie"] = carregar_ipca(raiz)
    return fontes


# ===================================================================== extração de textos
def identidade_site(readme: str) -> dict:
    """Nome e subtítulo do painel (constantes ``NOME_SITE`` e ``SUBTITULO_SITE``) e a autoria lida do README.

    A autoria vem das linhas ``**Autor:** …`` e ``**Disciplina:** …`` do ``README.md``; se uma
    delas faltar, o campo recebe ``NAO_DISPONIVEL`` em vez de um texto inventado.
    """
    def campo(rotulo: str) -> str:
        # Só a mesma linha: [ \t] em vez de \s, para um campo vazio não capturar a linha seguinte.
        m = re.search(rf"^\*\*{rotulo}:\*\*[ \t]*([^\r\n]*?)[ \t]*\r?$", readme, re.MULTILINE)
        valor = m.group(1).strip() if m else ""
        return valor or NAO_DISPONIVEL

    return {"nome": NOME_SITE, "subtitulo": SUBTITULO_SITE, "autor": campo("Autor"), "disciplina": campo("Disciplina")}


def roteiro_seminario(roteiro: str) -> list[dict]:
    """Passos do Modo Seminário: as seções do painel citadas nos blocos de ``article/seminario/roteiro_falado.md``.

    Cada cabeçalho ``## [m:ss–m:ss] Bloco (… painel, seção "X")`` ou ``… seções "X", "Y" e "Z")``
    gera um passo por seção, na ordem do roteiro, com o tempo e o nome do bloco. Blocos só com
    slides não geram passo. A página associa o título de cada passo ao ``h2`` da seção.
    """
    passos = []
    for m in re.finditer(r"^## \[([^\]]+)\] (.+?) \((.+)\)\s*$", roteiro, re.MULTILINE):
        tempo, bloco, apoio = m.groups()
        if "painel" not in apoio:
            continue
        for titulo in re.findall(r'"([^"]+)"', apoio.split("painel", 1)[1]):
            passos.append({"tempo": tempo, "bloco": bloco.strip(), "secao": titulo})
    return passos


def texto_dec016(plano: str) -> dict:
    """Texto literal da DEC-016 (Seção 5 do plano), sem marcação Markdown, e o nível ``NIVEL_DEC016``."""
    bloco = plano.split("### DEC-016", 1)[1].split("\n### ", 1)[0]
    titulo, corpo = bloco.split("\n", 1)
    linhas = [l.strip() for l in corpo.strip().splitlines() if l.strip()]
    limpa = [re.sub(r"\*\*(.+?)\*\*", r"\1", l) for l in linhas]
    return {"titulo": "DEC-016 " + titulo.strip(), "linhas": limpa, "nivel": NIVEL_DEC016,
            "sem_evidencia": "sem evidência de diferença"}


def lista_decs(diario: str) -> list[dict]:
    """DECs do índice do diário (``| DEC-0NN | data | fase | tema |``), na ordem em que aparecem."""
    decs = []
    for m in re.finditer(r"^\| (DEC-\d{3}) \| (\d{4}-\d{2}-\d{2}) \| ([^|]+) \| ([^|]+) \|", diario, re.MULTILINE):
        decs.append({"id": m.group(1), "data": m.group(2), "fase": m.group(3).strip(), "tema": m.group(4).strip()})
    return decs


def comandos_readme(readme: str) -> list[str]:
    """Os comandos do primeiro bloco ``powershell`` da seção "Reprodução em 3 Comandos" do README."""
    secao = readme.split("## Reprodução em 3 Comandos", 1)[1]
    bloco = re.search(r"```powershell\n(.*?)```", secao, re.DOTALL).group(1)
    return [l.strip() for l in bloco.splitlines() if l.strip()]


def uso_ia(registro: str) -> list[dict]:
    """Ferramentas do registro de uso de IA, com o número de registros e os pacotes de trabalho (WP) de cada uma."""
    por_ferramenta: dict[str, list[str]] = {}
    for linha in registro.splitlines():
        partes = [p.strip() for p in linha.strip().strip("|").split("|")]
        if len(partes) >= 7 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", partes[0]):
            por_ferramenta.setdefault(partes[1], []).append(partes[2])
    return [{"ferramenta": f, "registros": len(w), "wps": w} for f, w in por_ferramenta.items()]


def referencias_metodo(literatura: str) -> list[dict]:
    """Referências de método verificadas (Seção 2.1 de ``literatura_comparada.md``); nenhum item com NÃO VERIFICADO."""
    secao = literatura.split("### 2.1", 1)[1].split("\n## ", 1)[0]
    itens = []
    for m in re.finditer(r"^- (.+?): (.+?)\.?$", secao, re.MULTILINE):
        if "NÃO VERIFICAD" not in m.group(0) and "NV" not in m.group(0).split():
            itens.append({"referencia": m.group(1).strip(), "uso": m.group(2).strip()})
    return itens


def especificacoes_modelos() -> list[dict]:
    """Tabela "Como cada modelo aprende" (DEC-013, DEC-014 e DEC-019), com os números lidos das constantes de ``src/imecd``."""
    alfas = ml_const.GRADE_ALPHA_RIDGE
    grade_rf = ml_const.GRADE_RF
    br = lambda x: f"{x:g}".replace(".", ",")  # noqa: E731  (número em pt-BR)
    lista = lambda xs: ", ".join(f'"{x}"' if isinstance(x, str) else br(x) for x in xs)  # noqa: E731
    sarimas = "; ".join(f"({o[0]},{o[1]},{o[2]})({s[0]},{s[1]},{s[2]})_{s[3]}" for o, s in econ_const.GRADE_SARIMA)
    validacao = (f"TimeSeriesSplit({prot_const.N_DOBRAS_P3} dobras, blocos de {prot_const.TAMANHO_VALIDACAO_P3} meses, "
                 f"gap = h − 1; primeiro sub-treino ≥ {prot_const.MIN_SUBTREINO_P3})")
    return [
        {"modelo": "ingenuo", "estimacao": "sem estimação", "previsao": "repete o último valor publicado",
         "selecao": "—"},
        {"modelo": "media12", "estimacao": "sem estimação", "previsao": "média dos últimos 12 meses publicados",
         "selecao": "—"},
        {"modelo": "sazonal", "estimacao": "sem estimação", "previsao": "valor do mesmo mês do ano anterior ao alvo",
         "selecao": "—"},
        {"modelo": "ar_sazonal", "estimacao": "AR(p) com intercepto por mínimos quadrados condicionais (AutoReg)",
         "previsao": "iterada até o horizonte h",
         "selecao": f"p ∈ {{1, …, {econ_const.P_MAX_AR}}}, com ou sem dummies mensais, por AIC em toda origem"},
        {"modelo": "sarima", "estimacao": "SARIMAX por máxima verossimilhança exata",
         "previsao": "iterada até o horizonte h",
         "selecao": f"grade de {len(econ_const.GRADE_SARIMA)} especificações [{sarimas}] por AIC na primeira origem e a "
                    f"cada {econ_const.PERIODO_SELECAO_SARIMA} origens; fallback AR(1)"},
        {"modelo": "ridge", "estimacao": "StandardScaler + Ridge sobre os atributos defasados",
         "previsao": "direta: um modelo por h",
         "selecao": f"α em {len(alfas)} valores de {br(alfas.min())} a {br(alfas.max())} (escala log) em toda origem; {validacao}"},
        {"modelo": "rf", "estimacao": f"Random Forest com {ml_const.N_ARVORES_RF} árvores (semente {ml_const.SEMENTE})",
         "previsao": "direta: um modelo por h",
         "selecao": f"min_samples_leaf ∈ {{{lista(grade_rf['min_samples_leaf'])}}} × max_features ∈ {{{lista(grade_rf['max_features'])}}}, "
                    f"busca com {ml_const.N_ARVORES_RF_BUSCA} árvores na primeira origem e a cada "
                    f"{ml_const.PERIODO_BUSCA_RF}; {validacao}"},
    ]


def regras_protocolo() -> dict:
    """Constantes do protocolo P3 usadas na linha do tempo (janela de 96 meses, primeira linha do ML e validação interna)
    e o rótulo do protocolo principal (``ROTULO_PROTOCOLO_PRINCIPAL``), citado em "Sobre o estudo"."""
    w = prot_const.W_DESLIZANTE
    assert ROTULO_PROTOCOLO_PRINCIPAL.split(",")[0] in prot_const.MODOS, "rótulo do protocolo principal desconhecido"
    return {
        "rotulo_principal": ROTULO_PROTOCOLO_PRINCIPAL,
        "w_deslizante": w,
        "defasagens": 12,
        "primeira_linha_ml": _aaaamm(prot_const.PRIMEIRA_LINHA_ML),
        "inicio_amostra": _aaaamm(prot_const.INICIO_AMOSTRA),
        "fim_amostra": _aaaamm(prot_const.FIM_AMOSTRA),
        "n_dobras": prot_const.N_DOBRAS_P3,
        "tamanho_validacao": prot_const.TAMANHO_VALIDACAO_P3,
        "min_subtreino": prot_const.MIN_SUBTREINO_P3,
        "familias": {f: [list(p) for p in pares] for f, pares in FAMILIAS_DM.items()},
    }


# ======================================================================= Fase EXT e 2026 (DEC-031)
def _modulo_figuras_ext(raiz: Path = RAIZ):
    """Carrega ``scripts/ext_gerar_figuras.py`` só para ler as constantes de arquivos, títulos e fontes das figuras."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ext_gerar_figuras", raiz / SCRIPT_FIGURAS_EXT)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def alertas_ext(t03: pd.DataFrame) -> list[dict]:
    """Os 2 alertas obrigatórios da EXT-3, com o texto literal da coluna ``alertas`` de ``ext_t03``.

    Cada célula pode juntar os dois alertas com ``"; "``. Devolve, na ordem (i) e (ii), o rótulo,
    o texto literal do CSV, a explicação aprovada "em palavras simples" (``ALERTAS_SIMPLES``) e a forma
    curta citada junto aos resultados (``ALERTAS_RESUMO``). Levanta ``AssertionError`` se não houver
    exatamente os dois alertas esperados ou se o dia 14 e a data da safra não baterem com o literal.
    """
    textos = []
    for celula in t03["alertas"].dropna().astype(str):
        for parte in re.split(r";\s*(?=alerta \()", celula):
            parte = parte.strip()
            if parte.startswith("alerta (") and parte not in textos:
                textos.append(parte)
    por_rotulo = {t.split(":", 1)[0]: t for t in textos}
    assert len(textos) == len(por_rotulo) == 2 and set(por_rotulo) == set(ALERTAS_SIMPLES), sorted(por_rotulo)
    assert set(ALERTAS_RESUMO) == set(ALERTAS_SIMPLES)
    for rotulo, (no_literal, no_simples) in ALERTAS_ANCORAS.items():
        assert no_literal in por_rotulo[rotulo], rotulo
        assert no_simples in ALERTAS_SIMPLES[rotulo] and no_simples in ALERTAS_RESUMO[rotulo], rotulo
    return [{"rotulo": rotulo, "literal": por_rotulo[rotulo], "simples": simples, "resumo": ALERTAS_RESUMO[rotulo]}
            for rotulo, simples in ALERTAS_SIMPLES.items()]


def _faixa(df: pd.DataFrame, coluna: str = "razao_rmse") -> dict:
    """Número de linhas e mínimo e máximo de ``coluna`` (``None`` se ``df`` estiver vazio)."""
    if df.empty:
        return {"n": 0, "min": None, "max": None}
    return {"n": int(len(df)), "min": _nativo(df[coluna].min()), "max": _nativo(df[coluna].max())}


def resumo_ext(t02: pd.DataFrame, t03: pd.DataFrame) -> dict:
    """Resumo da EXT-3 para o painel, feito só de filtros, contagens, mínimos e máximos de ``ext_t02``/``ext_t03``.

    Contém: total de pares e de vereditos (``veredito`` diferente de "sem evidência de diferença");
    pares e vereditos por família; faixa da razão RMSE dos vereditos por (família, h); os vereditos
    ARX × AR-sazonal (G0) em cada h; os pares ML (Ridge, LASSO, RF) × ARX com o mesmo conjunto,
    separando os vereditos com a razão RMSE abaixo e acima de 1 (DEC-016: o veredito é a favor de
    A se a razão A/B for menor que 1); os vereditos Focus × AR-sazonal (G0); os vereditos com o
    Focus no denominador em h = 12, com o RMSE de A e de B lidos de ``ext_t02``; e a contagem de
    ``mae_rmse_divergem``. Nenhuma métrica é recalculada.
    """
    vered = t03[t03["veredito"] != SEM_EVIDENCIA]
    por_familia = [{"familia": f, "n_pares": int(len(g)), "n_vereditos": int((g["veredito"] != SEM_EVIDENCIA).sum())}
                   for f, g in t03.groupby("familia", sort=False)]
    por_h = [{"familia": f, "h": int(h), **_faixa(g)} for (f, h), g in vered.groupby(["familia", "h"], sort=True)]
    arx_ar = vered[(vered["familia"] == "extensao") & (vered["modelo_A"] == "arx") & (vered["modelo_B"] == "ar_sazonal")]
    ml_arx = t03[t03["modelo_A"].isin(MODELOS_ML_EXT) & (t03["modelo_B"] == "arx")
                 & (t03["conjunto_A"] == t03["conjunto_B"])]
    ml_vered = ml_arx[ml_arx["veredito"] != SEM_EVIDENCIA]
    focus_ar = vered[(vered["modelo_A"] == "focus") & (vered["modelo_B"] == "ar_sazonal")]
    h12 = vered[(vered["h"] == 12) & (vered["modelo_B"] == "focus")]

    def rmse(janela, h, conjunto, modelo) -> float:
        linha = t02[(t02["janela"] == janela) & (t02["h"] == h) & (t02["conjunto"] == conjunto) & (t02["modelo"] == modelo)]
        assert len(linha) == 1, (janela, h, conjunto, modelo)
        return _nativo(linha["RMSE"].iloc[0])

    div = t03[t03["mae_rmse_divergem"].astype(bool)]
    return {
        "n_pares": int(len(t03)),
        "n_vereditos": int(len(vered)),
        "por_familia": por_familia,
        "vereditos_por_familia_h": por_h,
        "arx_x_ar_sazonal": [{"h": int(h), **_faixa(g)} for h, g in arx_ar.groupby("h", sort=True)],
        "ml_x_arx_mesmo_conjunto": {
            "n_pares": int(len(ml_arx)),
            "n_vereditos": int(len(ml_vered)),
            "n_vereditos_razao_abaixo_de_1": int((ml_vered["razao_rmse"] < 1).sum()),
            "n_vereditos_razao_acima_de_1": int((ml_vered["razao_rmse"] > 1).sum()),
            "h_com_veredito": sorted(int(h) for h in ml_vered["h"].unique()),
            "faixa_vereditos": _faixa(ml_vered),
        },
        "focus_x_ar_sazonal": [{"janela": r["janela"], "h": int(r["h"]), "razao_rmse": _nativo(r["razao_rmse"]),
                                "p_holm": _nativo(r["p_holm"])} for _, r in focus_ar.iterrows()],
        "focus_h12": [{"janela": r["janela"], "h": int(r["h"]), "modelo_A": r["modelo_A"], "conjunto_A": r["conjunto_A"],
                       "rmse_A": rmse(r["janela"], 12, r["conjunto_A"], r["modelo_A"]),
                       "rmse_B": rmse(r["janela"], 12, r["conjunto_B"], r["modelo_B"]),
                       "razao_rmse": _nativo(r["razao_rmse"]), "razao_mae": _nativo(r["razao_mae"]),
                       "p_holm": _nativo(r["p_holm"]), "veredito": r["veredito"]} for _, r in h12.iterrows()],
        "mae_rmse_divergem": {"n": int(len(div)), "n_com_veredito": int((div["veredito"] != SEM_EVIDENCIA).sum())},
    }


def prospectiva_nov2026(t04: pd.DataFrame) -> dict:
    """Confronto de nov/2026 (``ext_t04``): os campos de valor único e as previsões na ordem fixa do P3.

    Os campos de ``COLUNAS_UNICAS_T04`` (observado, commit e data anteriores à divulgação, SHA-256 e
    nota) precisam ter um único valor; as linhas ficam na ordem do CSV, que deve ser ``JANELAS`` ×
    ``MODELOS_P3`` (nunca ordenada pelo erro). Levanta ``AssertionError`` se algo divergir.
    """
    for c in COLUNAS_UNICAS_T04:
        assert t04[c].nunique(dropna=False) == 1, f"ext_t04: {c} com mais de um valor"
    ordem = [(j, m) for j in JANELAS for m in MODELOS_P3]
    assert list(zip(t04["janela"], t04["modelo"])) == ordem, "ext_t04 fora da ordem fixa (janela × modelo do P3)"
    assert np.allclose(t04["erro"], t04["ipca_observado"] - t04["ipca_previsto"]), "ext_t04: erro ≠ observado − previsto"
    assert np.allclose(t04["erro_absoluto"], t04["erro"].abs()), "ext_t04: erro_absoluto ≠ |erro|"
    return {**{c: _nativo(t04[c].iloc[0]) for c in COLUNAS_UNICAS_T04},
            "previsoes": _registros(t04[list(COLUNAS_MODELO_T04)])}


def ano_2026(prospectiva: dict, diario: str) -> dict:
    """Datas e referência da seção "2026" do painel, lidas dos documentos (nada digitado no HTML/JS).

    ``data_divulgacao``: a data citada na nota de ``ext_t04`` ("divulgação de AAAA-MM-DD");
    ``data_desenho``: a data do desenho na linha da DEC-027 do diário ("desenho de DD/MM/AAAA");
    ``commit_curto``: os 7 primeiros caracteres do commit anterior à divulgação; ``referencia_ibge``
    e ``url_ibge``: a referência aprovada da divulgação oficial. Levanta ``AssertionError`` se a
    referência não trouxer a mesma data da nota, se o commit não for anterior à divulgação ou se o
    desenho não for anterior ao commit.
    """
    datas = re.findall(r"divulgação de (\d{4}-\d{2}-\d{2})", prospectiva["nota"])
    assert len(set(datas)) == 1, "nota de ext_t04 sem uma única data de divulgação"
    divulgacao = datas[0]
    ano, mes, dia = (int(x) for x in divulgacao.split("-"))
    assert f"{dia} {MESES_ABNT[mes - 1]} {ano}" in REFERENCIA_IBGE_NOV2026, "referência do IBGE com data diferente da nota"
    assert f"Disponível em: {URL_IBGE_NOV2026}." in REFERENCIA_IBGE_NOV2026
    assert URL_IBGE_NOV2026.startswith("https://ftp.ibge.gov.br/")
    linha = [l for l in diario.splitlines() if l.startswith("| DEC-027 |")]
    assert len(linha) == 1, "DEC-027 ausente ou repetida no diário"
    desenhos = re.findall(r"desenho de (\d{2})/(\d{2})/(\d{4})", linha[0])
    assert len(set(desenhos)) == 1, "DEC-027 sem uma única data de desenho"
    d, m, a = desenhos[0]
    desenho = f"{a}-{m}-{d}"
    data_commit = str(prospectiva["data_commit_pre_divulgacao"])[:10]
    assert desenho < data_commit < divulgacao, "ordem desenho < commit < divulgação não confere"
    return {"referencia_ibge": REFERENCIA_IBGE_NOV2026, "url_ibge": URL_IBGE_NOV2026, "data_divulgacao": divulgacao,
            "data_desenho": desenho, "commit_curto": str(prospectiva["commit_pre_divulgacao"])[:7]}


def repositorio_readme(readme: str) -> str:
    """URL do repositório público lida da linha ``**Repositório público:** https://github.com/…`` do README.

    Levanta ``AssertionError`` se a linha não existir (o painel não inventa um endereço).
    """
    m = re.search(r"^[-*\s]*\*\*Repositório público:\*\*[ \t]*(https://github\.com/[\w.-]+/[\w-]+)\.?[ \t]*\r?$",
                  readme, re.MULTILINE)
    assert m, "README sem a linha **Repositório público:**"
    return m.group(1)


def periodo_dec027(diario: str) -> dict:
    """Meses da avaliação descritiva de 2026 citados na DEC-027 ("já publicados (jan–out/2026)") em ``AAAA-MM``.

    Levanta ``AssertionError`` se a DEC-027 não trouxer um único período nesse formato.
    """
    linha = [l for l in diario.splitlines() if l.startswith("| DEC-027 |")]
    assert len(linha) == 1, "DEC-027 ausente ou repetida no diário"
    achados = re.findall(r"já publicados \(([a-z]{3})–([a-z]{3})/(\d{4})\)", linha[0])
    assert len(set(achados)) == 1, "DEC-027 sem um único período de meses já publicados"
    ini, fim, ano = achados[0]
    return {"inicio": f"{ano}-{MESES_CURTOS.index(ini) + 1:02d}", "fim": f"{ano}-{MESES_CURTOS.index(fim) + 1:02d}"}


def sintese_conclusoes(dados: dict, diario: str, readme: str) -> dict:
    """Fatos das "Principais conclusões" e da frase da extensão em "Resposta", tirados do que já está em ``dados``.

    Nada é recalculado: reúne contagens e faixas de ``veredito_dec016``, ``metricas``, ``ext_resumo``,
    ``ext_pares``, ``ext_prospectiva``, ``ext_ano2026`` e ``ext_avaliacao_2026``, mais o período da DEC-027,
    a URL do repositório (README) e o caminho do artigo (``ARTIGO_FINAL_PDF``). Os ``assert`` garantem que as
    frases do painel continuam verdadeiras: se um dado mudar e a frase deixar de valer, a exportação para.
    """
    sem = dados["dec016"]["sem_evidencia"]
    # (2) família primária: Ridge e Random Forest × AR-sazonal, todos sem evidência de diferença
    v = dados["veredito_dec016"]
    modelos_ml = list(dict.fromkeys(r["modelo"] for r in v))
    razoes = [r["RMSE_rel_ar"] for r in v]
    completo = [r["RMSE_rel_ar"] for r in dados["metricas"] if r["recorte"] == "completo" and r["modelo"] in modelos_ml]
    assert sorted(razoes) == sorted(completo), "razões da DEC-016 diferentes das métricas do recorte completo"
    assert len(v) == len(modelos_ml) * len(dados["horizontes"]) * len(dados["janelas"])
    n_sem = sum(r["veredito"] == sem for r in v)
    assert n_sem == len(v), "família primária com veredito: a frase de 'sem evidência de diferença' não vale"
    # (3) extensão: vereditos ARX × AR-sazonal todos favoráveis ao ARX; ML × ARX sem veredito favorável ao ML
    r_ext = dados["ext_resumo"]
    arx = r_ext["arx_x_ar_sazonal"]
    assert arx and all(g["max"] < 1 for g in arx), "ARX × AR-sazonal com veredito e razão ≥ 1"
    h_arx = [g["h"] for g in arx]
    # todos os pares ARX × AR-sazonal (G1 e G2 contra G0): quantos têm veredito favorável nesses horizontes e
    # em que horizontes há razão < 1 sem veredito (a restrição a h_arx vale para os vereditos, não para o RMSE)
    pares_arx = [p for p in dados["ext_pares"] if p["modelo_A"] == "arx" and p["modelo_B"] == "ar_sazonal"]
    assert pares_arx and all(p["conjunto_B"] == "G0" for p in pares_arx)
    fav = [p for p in pares_arx if p["veredito"] != sem]
    assert sorted({p["h"] for p in fav}) == sorted(h_arx) and all(p["razao_rmse"] < 1 for p in fav)
    assert len(fav) == sum(g["n"] for g in arx), "contagem de vereditos ARX diferente de ext_resumo"
    abaixo_sem = sorted({p["h"] for p in pares_arx if p["veredito"] == sem and p["razao_rmse"] < 1})
    ml = r_ext["ml_x_arx_mesmo_conjunto"]
    assert ml["n_vereditos_razao_abaixo_de_1"] == 0, "há veredito favorável a Ridge, LASSO ou Random Forest contra o ARX"
    # (4) Focus em h = 12: os pares com veredito têm todos RMSE menor do Focus
    h_max = max(dados["horizontes"])
    focus = [p for p in dados["ext_pares"] if p["h"] == h_max and p["modelo_B"] == "focus"]
    com_veredito = [p for p in focus if p["veredito"] != sem]
    assert com_veredito and all(p["razao_rmse"] > 1 for p in com_veredito), "Focus em h máximo sem RMSE menor"
    assert len(com_veredito) == len(r_ext["focus_h12"])
    # (5) nov/2026 e (6) período descritivo de 2026
    pro, a26 = dados["ext_prospectiva"], dados["ext_ano2026"]
    periodo = periodo_dec027(diario)
    n_alvos = {r["n_alvos"] for r in dados["ext_avaliacao_2026"]}
    meses = int(periodo["fim"][5:]) - int(periodo["inicio"][5:]) + 1
    assert n_alvos == {meses}, "número de alvos de ext_t01 diferente do período da DEC-027"
    return {
        "primaria": {"modelos": modelos_ml, "n_pares": len(v), "n_sem_evidencia": n_sem,
                     "razao_rmse_min": min(razoes), "razao_rmse_max": max(razoes)},
        "extensao": {"h_arx_veredito_favoravel": h_arx,
                     "n_pares_arx_favoraveis": len(fav),
                     "n_pares_arx_nesses_h": sum(p["h"] in h_arx for p in pares_arx),
                     "h_arx_razao_abaixo_de_1_sem_veredito": abaixo_sem,
                     "h_arx_sem_veredito": [h for h in dados["horizontes"] if h not in h_arx],
                     "ml_x_arx": {"n_pares": ml["n_pares"], "n_vereditos": ml["n_vereditos"],
                                  "n_favoraveis_ml": ml["n_vereditos_razao_abaixo_de_1"]}},
        "focus_hmax": {"h": h_max, "n_pares": len(focus), "n_vereditos": len(com_veredito),
                       "pares": [{"janela": p["janela"], "modelo": p["modelo_A"], "conjunto": p["conjunto_A"]}
                                 for p in com_veredito]},
        "nov2026": {"mes_alvo": pro["mes_alvo"], "commit_curto": a26["commit_curto"],
                    "data_divulgacao": a26["data_divulgacao"], "ipca_observado": pro["ipca_observado"]},
        "periodo_2026": {**periodo, "n_alvos": meses},
        "repositorio": repositorio_readme(readme),
        "artigo": ARTIGO_FINAL_PDF,
    }


def figuras_ext(raiz: Path = RAIZ) -> list[dict]:
    """As 3 figuras da Fase EXT para o painel: arquivo em ``figuras/``, legenda (título da figura) e fonte própria.

    Arquivos, títulos e fontes vêm das constantes de ``scripts/ext_gerar_figuras.py`` (``ARQUIVOS_EXT``,
    ``TITULO_F01`` a ``TITULO_F03``, ``FONTE_EXT`` e ``FONTE_F03``), para não atribuir tudo ao IBGE/SIDRA.
    """
    mod = _modulo_figuras_ext(raiz)
    legendas = {"ext_f01": mod.TITULO_F01, "ext_f02": mod.TITULO_F02, "ext_f03": mod.TITULO_F03}
    fontes = {"ext_f01": mod.FONTE_EXT, "ext_f02": mod.FONTE_EXT, "ext_f03": mod.FONTE_F03}
    return [{"chave": k, "arquivo": f"figuras/{v}", "legenda": legendas[k], "fonte": fontes[k]}
            for k, v in mod.ARQUIVOS_EXT.items()]


def cores_ext(raiz: Path = RAIZ) -> dict:
    """Cores das séries da extensão, as mesmas das figuras ``ext_f01`` e ``ext_f02`` (``CORES_F01`` e ``CORES_F02`` do gerador).

    ``razao``: ARX (G1) e ARX (G2) no gráfico da razão RMSE; ``focus``: Focus puro, ARX (G2) e Ridge (G2)
    no gráfico do RMSE por horizonte. Assim o painel não cria cores novas.
    """
    mod = _modulo_figuras_ext(raiz)
    return {"razao": dict(mod.CORES_F01), "focus": dict(mod.CORES_F02)}


# ================================================================================= montagem
def _compactar_diagnostico(df: pd.DataFrame, colunas_valor: list[str], extras: list[str]) -> dict:
    """Agrupa ``e3_t04``/``e3_t05`` por janela → h → origem, com os valores na ordem dos atributos."""
    atributos = list(dict.fromkeys(df["atributo"]))
    saida: dict = {}
    for (janela, h, origem), g in df.groupby(["janela", "h", "origem_m_t"], sort=False):
        g = g.set_index("atributo").loc[atributos]
        reg = {c: [_nativo(v) for v in g[c]] for c in colunas_valor}
        reg.update({e: _nativo(g[e].iloc[0]) for e in extras})
        saida.setdefault(janela, {}).setdefault(str(int(h)), {})[str(origem)] = reg
    return {"atributos": atributos, "dados": saida}


def montar_dados(fontes: dict, raiz: Path = RAIZ) -> dict:
    """Monta o dicionário exportado para ``docs/dados.js`` a partir das fontes já lidas, sem recalcular métricas.

    Previsões em formato colunar por janela, h e modelo (``previsto``, ``n_treino`` e
    ``parametros`` na ordem dos alvos comuns); métricas, DM, âncora e diagnósticos iguais aos
    CSVs; vereditos da DEC-016 como texto; textos de contexto lidos dos documentos do projeto.
    """
    prev, serie = fontes["previsoes"], fontes["serie"]
    alvos = sorted(prev["alvo"].unique())
    referencia = prev[(prev["janela"] == "expansiva") & (prev["h"] == 1) & (prev["modelo"] == "ar_sazonal")]
    observado = referencia.set_index("alvo").loc[alvos, "observado"].tolist()
    previsoes = {}
    for janela in JANELAS:
        previsoes[janela] = {}
        for h in HORIZONTES:
            bloco = prev[(prev["janela"] == janela) & (prev["h"] == h)]
            por_modelo = {}
            for m in MODELOS_P3:
                g = bloco[bloco["modelo"] == m].set_index("alvo").loc[alvos]
                por_modelo[m] = {
                    "previsto": [float(x) for x in g["previsto"]],
                    "n_treino": [int(x) for x in g["n_treino"]],
                    "parametros": [str(x) for x in g["parametros"]],
                }
            previsoes[janela][str(h)] = {
                "origens": bloco[bloco["modelo"] == "ar_sazonal"].set_index("alvo").loc[alvos, "origem_m_t"].tolist(),
                "modelos": por_modelo,
            }
    sums = {}
    for linha in (raiz / FONTES["sha256sums"]).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            valor, nome = linha.split()
            sums[nome] = valor
    anc = fontes["ancora"]
    desc = fontes["s10_descritivas"].set_index(fontes["s10_descritivas"].columns[0])
    col_total = desc.columns[0]
    media_mes = fontes["s10_media_mes"].rename(columns={fontes["s10_media_mes"].columns[0]: "mes"})
    dados = {
        "versao": f"{NOME_SITE} (protocolo P3)",
        "identidade": identidade_site(fontes["readme"]),
        "seminario": roteiro_seminario(fontes["roteiro"]),
        "modelos": list(MODELOS_P3),
        "nomes": NOMES_SECAO_6_4,
        "nomes_curtos": dict(NOMES_ARTIGO),
        "descricoes": DESCRICOES_SECAO_6_4,
        "cores": dict(CORES_MODELOS),
        "cor_observado": COR_OBSERVADO,
        "janelas": list(JANELAS),
        "horizontes": list(HORIZONTES),
        "recortes": list(RECORTES_P3),
        "nomes_recortes": {r: NOMES_RECORTES.get(r, r.replace("-", "–")) for r in RECORTES_P3},
        "periodos": {
            "serie": [_aaaamm(serie.index.min()), _aaaamm(serie.index.max())],
            "alvos": [alvos[0], alvos[-1]],
            "ancora": [str(anc["alvo"].min()), str(anc["alvo"].max())],
        },
        "serie": {"datas": [_aaaamm(d) for d in serie.index], "valores": [float(v) for v in serie.values]},
        "alvos": alvos,
        "observado": [float(x) for x in observado],
        "previsoes": previsoes,
        "metricas": _registros(fontes["t01"]),
        "dm": _registros(fontes["t02"]),
        "veredito_dec016": _registros(veredito_dec016(fontes["t01"], fontes["t02"])),
        "dec016": texto_dec016(fontes["plano"]),
        "ancora_n": int(anc[anc["modelo"] == "ar_sazonal"].shape[0]),
        "ancora_metricas": _registros(fontes["t01_ancora"]),
        "ancora_dm": _registros(fontes["t02_ancora"]),
        "vies_regime": _registros(fontes["t03"]),
        "coef_ridge": _compactar_diagnostico(fontes["t04"], ["coeficiente_padronizado"], ["alpha", "n_treino", "intercepto"]),
        "importancia_rf": _compactar_diagnostico(
            fontes["t05"], ["importancia_media", "importancia_dp"],
            ["n_treino", "max_features", "min_samples_leaf", "n_estimators", "n_repeats"]),
        "extrapolacao_rf": _registros(fontes["t06"]),
        "ar_amostra_ml": _registros(fontes["t07"]),
        "log_sarima": _registros(fontes["log"][fontes["log"]["modelo"] == "sarima"][
            ["protocolo", "janela", "h", "n_fallbacks", "n_nao_convergidas", "n_avisos_convergencia"]]),
        "semana10": {
            "rotulo": "Semana 10 (Etapa 2, congelada) — histórico, não é o resultado principal",
            "descritivas": {"coluna": col_total, "linhas": [{"estatistica": i, "valor": _nativo(v)}
                                                           for i, v in desc[col_total].items()]},
            "media_por_mes": _registros(media_mes),
            "metricas": [{**{k: _nativo(v) for k, v in r.items()}, "codigo": NOMES_SEMANA10.get(r["modelo"])}
                         for r in fontes["s10_metricas"].rename(columns={fontes["s10_metricas"].columns[0]: "modelo"})
                         .to_dict("records")],
            "dm": _registros(fontes["s10_dm"]),
            "dm_sensibilidade": _registros(fontes["s10_dm_sens"]),
        },
        "especificacoes": especificacoes_modelos(),
        "protocolo": regras_protocolo(),
        "decs": lista_decs(fontes["diario"]),
        "comandos_readme": comandos_readme(fontes["readme"]),
        "uso_ia": uso_ia(fontes["registro_ia"]),
        "referencias_metodo": referencias_metodo(fontes["literatura"]),
        "sha256": sums,
        "fontes": {nome: rel.as_posix() for nome, rel in FONTES.items()},
        "fontes_contexto": {nome: rel.as_posix() for nome, rel in FONTES_CONTEXTO.items()},
        "fontes_ext": {nome: rel.as_posix() for nome, rel in FONTES_EXT.items()},
        "figuras": [{"chave": k, "arquivo": f"figuras/{v}", "legenda": LEGENDAS_FIGURAS[k], "fonte": NOTA_FONTE}
                    for k, v in ARQUIVOS_FIGURAS.items()],
        "aviso_extensao": AVISO_EXTENSAO,
        # Fase EXT e 2026 (DEC-031): reexibição dos CSVs, resumo por filtros/contagens e textos aprovados
        "ext_avaliacao_2026": _registros(fontes["ext_t01"]),
        "ext_metricas": _registros(fontes["ext_t02"]),
        "ext_pares": _registros(fontes["ext_t03"]),
        "ext_resumo": resumo_ext(fontes["ext_t02"], fontes["ext_t03"]),
        "ext_prospectiva": prospectiva_nov2026(fontes["ext_t04"]),
        "ext_ano2026": ano_2026(prospectiva_nov2026(fontes["ext_t04"]), fontes["diario"]),
        "ext_textos": {"alertas": alertas_ext(fontes["ext_t03"]), "prefixo_simples": PREFIXO_SIMPLES,
                       "referencia_razao": LEGENDA_REFERENCIA_RAZAO},
        "figuras_ext": figuras_ext(raiz),
        "ext_cores": cores_ext(raiz),
    }
    # Passo 6 do FINAL-4b: mesma fonte para "Principais conclusões" e para a frase da extensão em "Resposta"
    dados["conclusoes"] = sintese_conclusoes(dados, fontes["diario"], fontes["readme"])
    return dados


# =============================================================================== conferência
def conferir_dados(dados: dict, fontes: dict, raiz: Path = RAIZ) -> None:
    """Teste do exportador (Seção 10.3): SHA-256, N = 252, N = 144 por combinação, observado = bruto e tabelas = CSVs.

    Levanta ``AssertionError`` na primeira divergência.
    """
    for nome in ("bruto", "metadados"):
        arq = raiz / FONTES[nome]
        assert sha256_arquivo(arq) == dados["sha256"][arq.name], f"SHA-256 divergente: {arq.name}"
    assert len(dados["serie"]["valores"]) == 252 and dados["serie"]["datas"][0] == dados["periodos"]["serie"][0]
    assert len(dados["alvos"]) == 144 and [dados["alvos"][0], dados["alvos"][-1]] == dados["periodos"]["alvos"]
    serie = fontes["serie"]
    bruto = dict(zip(dados["serie"]["datas"], dados["serie"]["valores"]))
    assert all(bruto[a] == o for a, o in zip(dados["alvos"], dados["observado"])), "observado diferente do bruto"
    prev = fontes["previsoes"]
    for janela in JANELAS:
        for h in HORIZONTES:
            for m in MODELOS_P3:
                p = dados["previsoes"][janela][str(h)]["modelos"][m]
                g = prev[(prev["janela"] == janela) & (prev["h"] == h) & (prev["modelo"] == m)].sort_values("alvo")
                assert len(p["previsto"]) == len(p["n_treino"]) == len(p["parametros"]) == len(g) == 144, (janela, h, m)
                assert np.array_equal(g["previsto"].to_numpy(), np.array(p["previsto"]))
                assert list(g["parametros"]) == p["parametros"]
                assert np.array_equal(g["observado"].to_numpy(), serie.loc[pd.to_datetime(g["alvo"])].to_numpy())
    for chave, df in (("metricas", fontes["t01"]), ("dm", fontes["t02"]), ("vies_regime", fontes["t03"]),
                      ("extrapolacao_rf", fontes["t06"]), ("ar_amostra_ml", fontes["t07"]),
                      ("ancora_metricas", fontes["t01_ancora"]), ("ancora_dm", fontes["t02_ancora"])):
        reexibido = pd.DataFrame(dados[chave])[list(df.columns)]
        pd.testing.assert_frame_equal(reexibido.reset_index(drop=True), df.reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    for chave, df, cols in (("coef_ridge", fontes["t04"], ["coeficiente_padronizado"]),
                            ("importancia_rf", fontes["t05"], ["importancia_media", "importancia_dp"])):
        comp = dados[chave]
        for _, r in df.iterrows():
            reg = comp["dados"][r["janela"]][str(int(r["h"]))][str(r["origem_m_t"])]
            i = comp["atributos"].index(r["atributo"])
            assert all(reg[c][i] == r[c] for c in cols), (chave, r["janela"], r["h"], r["origem_m_t"], r["atributo"])
    assert set(dados["nomes"]) == set(MODELOS_P3)
    assert dados["dec016"]["sem_evidencia"] in dados["dec016"]["linhas"][-1] or any(
        dados["dec016"]["sem_evidencia"] in l for l in dados["dec016"]["linhas"])
    assert all("NÃO VERIFICAD" not in json.dumps(r, ensure_ascii=False) for r in dados["referencias_metodo"])
    assert dados["identidade"]["nome"] == NOME_SITE and dados["seminario"], "identidade ou roteiro do seminário ausente"
    # Fase EXT e 2026 (DEC-031): tabelas iguais aos CSVs, ordem fixa dos modelos e resumo coerente
    for chave, df in (("ext_avaliacao_2026", fontes["ext_t01"]), ("ext_metricas", fontes["ext_t02"]),
                      ("ext_pares", fontes["ext_t03"])):
        reexibido = pd.DataFrame(dados[chave])[list(df.columns)]
        pd.testing.assert_frame_equal(reexibido.reset_index(drop=True), df.reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    for (janela, h), g in fontes["ext_t01"].groupby(["janela", "h"], sort=False):
        assert list(g["modelo"]) == list(MODELOS_P3), f"ext_t01 fora da ordem fixa em ({janela}, h = {h})"
    pro = dados["ext_prospectiva"]
    t04 = fontes["ext_t04"]
    assert all(pro[c] == _nativo(t04[c].iloc[0]) for c in COLUNAS_UNICAS_T04)
    pd.testing.assert_frame_equal(pd.DataFrame(pro["previsoes"]), t04[list(COLUNAS_MODELO_T04)].reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    assert dados["ext_ano2026"] == ano_2026(pro, fontes["diario"])
    assert dados["ext_ano2026"]["referencia_ibge"] == REFERENCIA_IBGE_NOV2026
    assert dados["conclusoes"] == sintese_conclusoes(dados, fontes["diario"], fontes["readme"])
    res = dados["ext_resumo"]
    assert res["n_pares"] == len(fontes["ext_t03"]) == sum(f["n_pares"] for f in res["por_familia"])
    assert res["n_vereditos"] == sum(f["n_vereditos"] for f in res["por_familia"]) == sum(
        g["n"] for g in res["vereditos_por_familia_h"])
    alertas_t02 = {p.strip() for c in fontes["ext_t02"]["alertas"].dropna().astype(str)
                   for p in re.split(r";\s*(?=alerta \()", c) if p.strip().startswith("alerta (")}
    assert alertas_t02 == {a["literal"] for a in dados["ext_textos"]["alertas"]}, "alertas de ext_t02 e ext_t03 diferentes"
    assert len(dados["figuras_ext"]) == 3 and all(f["fonte"] != NOTA_FONTE for f in dados["figuras_ext"])
    assert any(d["id"] == "DEC-031" for d in dados["decs"]) and not any(d["id"] == "DEC-020" for d in dados["decs"])


# ================================================================================== gravação
def escrever_dados_js(dados: dict, destino: Path) -> Path:
    """Grava ``window.DADOS_CADERNO = {...};`` em ``destino`` (UTF-8, JSON compacto e determinístico)."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    corpo = json.dumps(dados, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    destino.write_text(
        "// Gerado por scripts/exportar_painel.py a partir de results/ e data/raw/. Não editar à mão.\n"
        f"window.DADOS_CADERNO = {corpo};\n",
        encoding="utf-8", newline="\n",
    )
    return destino


def copiar_figuras(raiz: Path = RAIZ, destino: Path | None = None) -> list[Path]:
    """Copia as 6 figuras da Etapa 3 e as 3 da Fase EXT de ``results/figures/`` para ``docs/figuras/``.

    O GitHub Pages só serve ``docs/``. As da Fase EXT (``ext_f01`` a ``ext_f03``) entram pela DEC-031.
    """
    destino = raiz / PASTA_FIGURAS_PAINEL if destino is None else Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    nomes = [*ARQUIVOS_FIGURAS.values(), *_modulo_figuras_ext(raiz).ARQUIVOS_EXT.values()]
    return [Path(shutil.copyfile(raiz / FIG / nome, destino / nome)) for nome in nomes]


def exportar(raiz: Path = RAIZ, destino: Path | None = None, informar=print) -> dict:
    """Lê as fontes, monta e confere os dados, grava ``dados.js`` e copia as figuras; devolve os dados."""
    destino = raiz / DESTINO if destino is None else Path(destino)
    fontes = ler_fontes(raiz)
    dados = montar_dados(fontes, raiz)
    conferir_dados(dados, fontes, raiz)
    arq = escrever_dados_js(dados, destino / ARQ_DADOS_JS.name)
    copiadas = copiar_figuras(raiz, destino / PASTA_FIGURAS_PAINEL.name)
    informar(f"[gravado] {ARQ_DADOS_JS.as_posix()} ({arq.stat().st_size / 1024:.0f} KB, {len(dados)} chaves) e "
             f"{len(copiadas)} figuras em {PASTA_FIGURAS_PAINEL.as_posix()}/")
    return dados


if __name__ == "__main__":
    exportar()
