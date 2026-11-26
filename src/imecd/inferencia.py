"""Inferência estatística preditiva: teste de Diebold-Mariano com correção HLN e ajuste de Holm.

Reproduz as seções 13.3 e 13.4 do notebook da Semana 10, com o fallback de Bartlett
da DEC-015 e as regras da DEC-018:

- ``divisor="T"`` (padrão, protocolo P3): autocovariâncias com divisor T (estimador
  original de Diebold-Mariano / Newey-West); a variância de Bartlett fica ≥ 0 por
  construção;
- ``divisor="T-k"``: média sobre os T − k produtos, como a função congelada da
  Semana 10 (em h = 1 os dois divisores coincidem, logo t07 e t10 não mudam);
- diferença de perda identicamente nula → estatística e p-valor ``NaN``
  (comparação não aplicável);
- ``ajustar_holm`` preserva ``NaN`` e corrige só os p-valores válidos da família.

Variantes da Etapa 3 (DEC-015), todas com a correção HLN para h e, no P3, divisor T:

- principal: perda quadrática, autocovariâncias até h − 1 sem ponderação, com fallback
  de Bartlett (h − 1 defasagens) se a variância for ≤ 0;
- ``bartlett`` com h − 1 defasagens e Newey-West com ``defasagens_newey_west(T)``
  (= 4 para T = 144) defasagens, perda quadrática;
- perda absoluta (critério do MAE), mesma variância da principal.

``comparar_dm`` reúne as quatro variantes de um par e ``FAMILIAS_DM`` fixa as famílias
primária e secundária da DEC-015 (modelo A = candidato, modelo B = referência).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

DIVISORES = ("T", "T-k")
PERDAS = ("quadratica", "absoluta")
PONDERACOES = ("nenhuma", "bartlett")

# DEC-015 — famílias de comparação por (janela, h): (modelo A, modelo B), A = candidato
FAMILIAS_DM = {
    "primaria": (("ridge", "ar_sazonal"), ("rf", "ar_sazonal")),
    "secundaria": (
        ("media12", "ingenuo"),
        ("sazonal", "ingenuo"),
        ("ar_sazonal", "ingenuo"),
        ("sarima", "ingenuo"),
        ("ridge", "ingenuo"),
        ("rf", "ingenuo"),
        ("ridge", "sarima"),
        ("rf", "sarima"),
        ("ar_sazonal", "sarima"),
    ),
}

SITUACAO_OK = "ok"
SITUACAO_FALLBACK = "fallback_bartlett"
SITUACAO_DIFERENCA_NULA = "diferenca_nula"
SITUACAO_VARIANCIA_NULA = "variancia_nula"


class ResultadoDM(NamedTuple):
    """Resultado do teste DM-HLN.

    ``estatistica`` e ``p_valor`` são ``NaN`` quando a comparação não se aplica
    (``situacao`` = ``"diferenca_nula"`` ou ``"variancia_nula"``).
    ``variancia_fallback`` indica uso dos pesos de Bartlett (DEC-015).
    Diferencial constante não nulo é detectado antes da centralização, com
    ``variancia_fallback = False``.
    """

    estatistica: float
    p_valor: float
    variancia_fallback: bool
    situacao: str


def validar_pareamento(a, b, nome_a: str = "a", nome_b: str = "b") -> tuple[np.ndarray, np.ndarray]:
    """Valida dois vetores pareados e os devolve como arrays ``float``.

    Exige o mesmo tamanho, pelo menos uma observação e valores estritamente finitos
    (rejeita ``NaN`` e ``inf``). Se ambos forem ``pd.Series``, exige índices únicos e
    idênticos na mesma ordem (``a.index.equals(b.index)``): nunca alinha
    silenciosamente descartando datas sem par (Seção 6.3, regra 6). Se nenhum for
    ``pd.Series``, o pareamento é posicional. Entrada mista (exatamente um
    ``pd.Series``) levanta ``TypeError``, pois o índice seria descartado em silêncio;
    as demais violações levantam ``ValueError``.
    """
    serie_a, serie_b = isinstance(a, pd.Series), isinstance(b, pd.Series)
    if serie_a != serie_b:
        raise TypeError(
            f"Entrada mista: {nome_a} e {nome_b} devem ser ambos pd.Series (pareados por "
            "índice) ou ambos arrays (pareados por posição)."
        )
    if serie_a and serie_b:
        if not a.index.is_unique or not b.index.is_unique:
            raise ValueError(f"Índices duplicados em {nome_a} ou {nome_b}.")
        if not a.index.equals(b.index):
            raise ValueError(
                f"Índices de {nome_a} e {nome_b} diferem (calendários desalinhados)."
            )
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.ndim != 1 or xb.ndim != 1:
        raise ValueError("Os vetores pareados devem ser unidimensionais.")
    if len(xa) != len(xb):
        raise ValueError(f"Tamanhos diferentes: {nome_a} = {len(xa)}, {nome_b} = {len(xb)}.")
    if len(xa) == 0:
        raise ValueError("Vetores pareados vazios.")
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError(f"Valores não finitos (NaN ou inf) em {nome_a} ou {nome_b}.")
    return xa, xb


def _autocovariancia(u: np.ndarray, k: int, divisor: str) -> float:
    """Autocovariância de ordem k de u (já centrado), com divisor T ou T − k."""
    if k == 0:
        return float((u ** 2).mean())
    soma = float((u[k:] * u[:-k]).sum())
    return soma / len(u) if divisor == "T" else soma / (len(u) - k)


def _variancia_sem_ponderacao(u: np.ndarray, defasagens: int, divisor: str) -> float:
    """γ0 + 2 Σ_{k=1}^{L} γk (DM/HLN original, sem pesos)."""
    return _autocovariancia(u, 0, divisor) + 2 * sum(
        _autocovariancia(u, k, divisor) for k in range(1, defasagens + 1)
    )


def variancia_bartlett(u: np.ndarray, defasagens: int, divisor: str = "T") -> float:
    """Variância de longo prazo com pesos de Bartlett, 1 − k/(L + 1), para k = 1…L.

    Com ``divisor="T"`` usa a forma equivalente Σ_t S_t² / (T (L + 1)), em que S_t é a
    soma móvel de L + 1 termos de u (preenchido com zeros): é uma soma de quadrados,
    portanto ≥ 0 também em aritmética de ponto flutuante (DEC-018). Com
    ``divisor="T-k"`` reproduz a fórmula direta da Semana 10, que pode ser ≤ 0.
    """
    u = np.asarray(u, dtype=float)
    if divisor == "T":
        somas = np.convolve(u, np.ones(defasagens + 1))
        return float((somas ** 2).sum() / (len(u) * (defasagens + 1)))
    var = _autocovariancia(u, 0, divisor)
    for k in range(1, defasagens + 1):
        var += 2 * (1 - k / (defasagens + 1)) * _autocovariancia(u, k, divisor)
    return var


def diferencial_constante(d: np.ndarray, tolerancia_relativa: float = 1e-15) -> bool:
    """Indica se o diferencial de perda d é constante (exatamente ou dentro do ruído de máquina).

    Verdadeiro se ``np.all(d == d[0])`` ou se a amplitude ``np.ptp(d)`` não passa de
    ``tolerancia_relativa · max(1, max|d|)``. Usado antes de centralizar d no DM
    (DEC-018).
    """
    d = np.asarray(d, dtype=float)
    if np.all(d == d[0]):
        return True
    return bool(np.ptp(d) <= tolerancia_relativa * max(1.0, float(np.max(np.abs(d)))))


def diferencial_perda(e_a, e_b, perda: str = "quadratica") -> np.ndarray:
    """Diferencial de perda d_t = L(e_a) − L(e_b): quadrática (e²) ou absoluta (|e|), após ``validar_pareamento``."""
    if perda not in PERDAS:
        raise ValueError(f"Perda desconhecida: {perda!r}; use uma de {PERDAS}.")
    xa, xb = validar_pareamento(e_a, e_b, "e_a", "e_b")
    if perda == "quadratica":
        return xa ** 2 - xb ** 2
    return np.abs(xa) - np.abs(xb)


def defasagens_newey_west(T: int) -> int:
    """Número de defasagens de Newey-West da DEC-015: floor(4 · (T/100)^(2/9)); vale 4 para T = 144 e T = 156."""
    if T < 1:
        raise ValueError("T deve ser >= 1.")
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def dm_hln_detalhado(
    e_a,
    e_b,
    h: int = 1,
    divisor: str = "T",
    perda: str = "quadratica",
    ponderacao: str = "nenhuma",
    defasagens: int | None = None,
) -> ResultadoDM:
    """Teste DM com correção HLN, com diagnóstico da variância.

    d_t = L(e_a) − L(e_b) (``perda`` quadrática, padrão, ou absoluta); estatística < 0
    indica menor perda do modelo A. Com ``ponderacao="nenhuma"`` (padrão, DM principal)
    a variância soma as autocovariâncias até h − 1 sem ponderação (DM/HLN original; para
    h = 1 não há autocovariâncias); se ela for ≤ 0, usa pesos de Bartlett com h − 1
    defasagens (DEC-015). Com ``ponderacao="bartlett"`` usa diretamente os pesos de
    Bartlett com ``defasagens`` (padrão h − 1) defasagens, sem fallback. Em todos os
    casos aplica-se a correção HLN para h e o p-valor é bilateral, pela t de Student com
    T − 1 graus de liberdade. Com ``divisor="T-k"`` e h = 1 reproduz as colunas HAC e de
    perda absoluta de ``t10`` da Semana 10.

    Regras da DEC-018: ``divisor="T"`` (padrão do P3) ou ``"T-k"`` (Semana 10). Ordem
    das checagens, antes de qualquer centralização ``d − d̄``:

    1. d identicamente zero → ``NaN`` com ``situacao="diferenca_nula"``;
    2. d constante não nulo (``diferencial_constante``) → ``NaN`` com
       ``situacao="variancia_nula"`` e ``variancia_fallback=False``, evitando que o
       ruído de ponto flutuante de ``d − d̄`` gere variância espúria e ``p = 0``;
    3. se, após o fallback de Bartlett, a variância continuar ≤ 0 (só possível com
       ``"T-k"``) ou não for finita → ``NaN`` com ``situacao="variancia_nula"``.

    Os erros passam por ``validar_pareamento``.
    """
    if h < 1:
        raise ValueError("O horizonte h deve ser >= 1.")
    if divisor not in DIVISORES:
        raise ValueError(f"Divisor desconhecido: {divisor!r}; use um de {DIVISORES}.")
    if ponderacao not in PONDERACOES:
        raise ValueError(f"Ponderação desconhecida: {ponderacao!r}; use uma de {PONDERACOES}.")
    L = h - 1 if defasagens is None else int(defasagens)
    if L < 0:
        raise ValueError("O número de defasagens deve ser >= 0.")
    d = diferencial_perda(e_a, e_b, perda)
    T = len(d)
    if T <= h:
        raise ValueError(f"Amostra com T = {T} insuficiente para h = {h}.")
    if np.all(d == 0.0):
        return ResultadoDM(np.nan, np.nan, False, SITUACAO_DIFERENCA_NULA)
    if diferencial_constante(d):
        return ResultadoDM(np.nan, np.nan, False, SITUACAO_VARIANCIA_NULA)

    dbar = d.mean()
    u = d - dbar
    fallback = False
    if ponderacao == "bartlett":
        var = variancia_bartlett(u, L, divisor)
        if divisor == "T":
            assert var >= 0, "Variância de Bartlett com divisor T negativa"
    else:
        var = _variancia_sem_ponderacao(u, L, divisor)
        if var <= 0:
            var = variancia_bartlett(u, L, divisor)
            fallback = True
            if divisor == "T":
                assert var >= 0, "Variância de Bartlett com divisor T negativa"
    if not np.isfinite(var) or var <= 0:
        return ResultadoDM(np.nan, np.nan, fallback, SITUACAO_VARIANCIA_NULA)

    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    estat = corr * dbar / np.sqrt(var / T)
    p_valor = 2 * stats.t.sf(abs(estat), df=T - 1)
    assert np.isfinite(estat) and 0.0 <= p_valor <= 1.0
    situacao = SITUACAO_FALLBACK if fallback else SITUACAO_OK
    return ResultadoDM(float(estat), float(p_valor), fallback, situacao)


def dm_hln(e_a, e_b, h: int = 1, divisor: str = "T") -> tuple[float, float]:
    """Teste DM-HLN: devolve ``(estatística, p-valor bilateral)``, ``NaN`` se não aplicável.

    Envolve ``dm_hln_detalhado``; ver ali a definição, a regra de fallback (DEC-015) e
    o tratamento de pares degenerados (DEC-018).
    """
    r = dm_hln_detalhado(e_a, e_b, h, divisor)
    return r.estatistica, r.p_valor


class ComparacaoDM(NamedTuple):
    """As quatro variantes do DM de um par (DEC-015), com a diferença média de perda quadrática."""

    delta_perda: float
    dm_hln: float
    p_principal: float
    p_bartlett_hm1: float
    p_nw4: float
    p_perda_absoluta: float
    variancia_fallback: bool
    variancia_fallback_absoluta: bool
    situacao: str


def comparar_dm(e_a, e_b, h: int, divisor: str = "T") -> ComparacaoDM:
    """Calcula as variantes do DM-HLN de A contra B (DEC-015 e DEC-018) para um par pareado.

    - ``delta_perda`` = média de e_A² − e_B² (Semana 10, ``t07``: "Δ perda média (A−B)";
      negativo = A com menor perda quadrática);
    - ``dm_hln`` e ``p_principal``: perda quadrática, sem ponderação até h − 1, com
      fallback de Bartlett (``variancia_fallback``);
    - ``p_bartlett_hm1``: Bartlett com h − 1 defasagens;
    - ``p_nw4``: Bartlett/Newey-West com ``defasagens_newey_west(T)`` defasagens;
    - ``p_perda_absoluta``: perda |e|, mesma variância da principal (fallback em
      ``variancia_fallback_absoluta``).

    Pares degenerados (DEC-018) dão ``NaN`` nas estatísticas e p-valores;
    ``situacao`` é a do teste principal.
    """
    xa, xb = validar_pareamento(e_a, e_b, "e_a", "e_b")
    principal = dm_hln_detalhado(xa, xb, h, divisor)
    bartlett = dm_hln_detalhado(xa, xb, h, divisor, ponderacao="bartlett", defasagens=h - 1)
    nw = dm_hln_detalhado(xa, xb, h, divisor, ponderacao="bartlett", defasagens=defasagens_newey_west(len(xa)))
    absoluta = dm_hln_detalhado(xa, xb, h, divisor, perda="absoluta")
    return ComparacaoDM(
        float((xa ** 2 - xb ** 2).mean()),
        principal.estatistica,
        principal.p_valor,
        bartlett.p_valor,
        nw.p_valor,
        absoluta.p_valor,
        principal.variancia_fallback,
        absoluta.variancia_fallback,
        principal.situacao,
    )


def ajustar_holm(p_valores: pd.Series) -> pd.Series:
    """Ajusta p-valores pelo método de Holm (passo a passo descendente), como na seção 13.4 da Semana 10.

    ``NaN`` (comparações não aplicáveis, DEC-018) é preservado na posição original e
    não conta no tamanho da família: a correção usa só os m p-valores válidos. Os
    válidos são ordenados, o i-ésimo menor é multiplicado por (m − i), impõe-se
    monotonicidade pelo máximo acumulado e trunca-se em 1. Levanta ``ValueError`` se
    algum p-valor não ``NaN`` estiver fora de [0, 1] ou for infinito.
    """
    p = pd.Series(p_valores, dtype=float)
    valores = p.to_numpy(dtype=float)
    validos = ~np.isnan(valores)
    v = valores[validos]
    if not (np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()):
        raise ValueError("p-valores válidos devem ser finitos e estar em [0, 1].")
    posicoes = np.flatnonzero(validos)[np.argsort(v, kind="mergesort")]
    m = len(posicoes)
    ajustado = np.full(len(valores), np.nan)
    acum = 0.0
    for i, pos in enumerate(posicoes):
        acum = max(acum, (m - i) * valores[pos])
        ajustado[pos] = min(1.0, acum)
    return pd.Series(ajustado, index=p.index, name=p.name)
