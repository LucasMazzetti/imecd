"""Gera os materiais do seminário (WP-16): slides em HTML/PDF, PDF de reserva do painel e conferências do roteiro e dos ensaios.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\gerar_seminario.py

Saídas em ``article/seminario/build/`` (pasta ignorada pelo git):

- ``slides.html`` e ``slides.pdf``: 9 slides 16:9 na ordem da Seção 11.1 e 1 slide de reserva,
  com os números lidos dos CSVs de ``results/`` (nenhum número digitado à mão) e as figuras
  de ``results/figures/``;
- ``painel_reserva.pdf``: capturas das seções-chave do Caderno do IPCA v3 (``docs/index.html``),
  o "plano B" do seminário (Seção 10.3). Os atalhos (``ABAS_RESERVA``) são conferidos contra os
  ids das seções do painel; atalho inexistente interrompe a geração com erro.

Também imprime a duração estimada de cada bloco de ``article/seminario/roteiro_falado.md``
(premissa ajustável de ``PALAVRAS_POR_MINUTO``) e a situação do critério de aceite do WP-16,
conferido em ``article/seminario/ensaios.md``: dois ensaios completos abaixo de 10 minutos.
Precisa do Microsoft Edge para os PDFs; sem ele, grava só o HTML.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
for pasta in (RAIZ / "src", RAIZ / "scripts"):
    if str(pasta) not in sys.path:
        sys.path.insert(0, str(pasta))

import pandas as pd  # noqa: E402

from imecd.avaliacao import veredito_dec016  # noqa: E402
from paginar_artigo import imprimir_pdf, localizar_edge  # noqa: E402

PASTA = Path("article") / "seminario"
PASTA_BUILD = PASTA / "build"
ARQ_ROTEIRO = PASTA / "roteiro_falado.md"
ARQ_ENSAIOS = PASTA / "ensaios.md"
PALAVRAS_POR_MINUTO = 130  # premissa para a estimativa; o que vale é o ensaio cronometrado
LIMITE_SEGUNDOS = 600
ENSAIOS_EXIGIDOS = 2
ABAS_RESERVA = ("resposta", "previsoes", "placar", "significancia", "diagnosticos", "reprodutibilidade")
FONTE = "Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737)."


def _v(x: float, casas: int = 3) -> str:
    """Número com vírgula decimal e sinal de menos tipográfico."""
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


def numeros_seminario(raiz: Path = RAIZ) -> dict:
    """Números citados nos slides, lidos dos CSVs de ``results/`` (DEC-016 via ``veredito_dec016``)."""
    t = raiz / "results" / "tables"
    t01, t02 = pd.read_csv(t / "e3_t01_metricas.csv"), pd.read_csv(t / "e3_t02_dm.csv")
    t06 = pd.read_csv(t / "e3_t06_extrapolacao_rf.csv")
    prev = pd.read_csv(raiz / "results" / "predictions" / "e3_previsoes.csv", dtype={"alvo": str})
    vered = veredito_dec016(t01, t02)
    comp = t01[t01["recorte"] == "completo"]
    ml = comp[comp["modelo"].isin(["ridge", "rf"])]
    prim = t02[t02["familia"] == "primaria"]
    sec = t02[(t02["familia"] == "secundaria") & (t02["modelo_B"] == "ingenuo") & (t02["p_holm"] < 0.05) & (t02["delta_perda"] < 0)]
    jul = prev[(prev["alvo"] == "2022-07") & (prev["janela"] == "expansiva") & (prev["h"] == 1)].set_index("modelo")
    rf = t06[t06["modelo"] == "rf"]
    h1 = comp[(comp["janela"] == "expansiva") & (comp["h"] == 1)].set_index("modelo")
    razoes = {j: {m: [float(comp[(comp["janela"] == j) & (comp["modelo"] == m) & (comp["h"] == h)]["RMSE_rel_ar"].iloc[0])
                      for h in (1, 2, 3, 6, 12)] for m in ("sarima", "ridge", "rf")} for j in ("expansiva", "deslizante96")}
    return {
        "n_pares": len(vered),
        "n_sem_evidencia": int((vered["veredito"] == "sem evidência de diferença").sum()),
        "rmse_rel_ml": (float(ml["RMSE_rel_ar"].min()), float(ml["RMSE_rel_ar"].max())),
        "p_holm_prim": (float(prim["p_holm"].min()), float(prim["p_holm"].max())),
        "n_sec_melhor_ingenuo": len(sec),
        "h_max_sec": int(sec["h"].max()),
        "jul22_observado": float(jul.loc["ar_sazonal", "observado"]),
        "jul22_erro": {m: float(jul.loc[m, "erro"]) for m in ("ar_sazonal", "ridge", "rf")},
        "rf_ar_h1": {m: (float(h1.loc[m, "MAE"]), float(h1.loc[m, "RMSE"])) for m in ("ar_sazonal", "rf")},
        "fora_n": (int(rf[rf["fora_intervalo_treino"]]["N"].min()), int(rf[rf["fora_intervalo_treino"]]["N"].max())),
        "fora_rel": (float(rf[rf["fora_intervalo_treino"]]["RMSE_rel_ar"].min()), float(rf[rf["fora_intervalo_treino"]]["RMSE_rel_ar"].max())),
        "dentro_rel": (float(rf[~rf["fora_intervalo_treino"]]["RMSE_rel_ar"].min()), float(rf[~rf["fora_intervalo_treino"]]["RMSE_rel_ar"].max())),
        "razoes": razoes,
    }


def _slide(titulo: str, corpo: str, rodape: str = FONTE) -> str:
    """Um slide 16:9 com título, corpo em HTML e nota de fonte."""
    return (f'<section class="slide"><h2>{html.escape(titulo)}</h2><div class="corpo">{corpo}</div>'
            f'<p class="fonte">{html.escape(rodape)}</p></section>')


def montar_slides_html(n: dict, prefixo_figuras: str = "../../../results/figures/") -> str:
    """HTML dos slides (Seção 11.1) com os números de ``numeros_seminario``; figuras referenciadas por caminho relativo."""
    fig = lambda arq, alt: f'<img src="{prefixo_figuras}{arq}" alt="{html.escape(alt)}">'  # noqa: E731
    lin = lambda itens: "<ul>" + "".join(f"<li>{i}</li>" for i in itens) + "</ul>"  # noqa: E731
    r0, r1 = n["rmse_rel_ml"]
    p0, p1 = n["p_holm_prim"]
    nomes = {"sarima": "SARIMA", "ridge": "Ridge", "rf": "Random Forest"}
    tabela = "<table><tr><th>Janela</th><th>Modelo</th>" + "".join(f"<th>h = {h}</th>" for h in (1, 2, 3, 6, 12)) + "</tr>"
    for j, por_m in n["razoes"].items():
        for m, vals in por_m.items():
            tabela += f"<tr><td>{j}</td><td>{nomes[m]}</td>" + "".join(f"<td>{_v(x)}</td>" for x in vals) + "</tr>"
    tabela += "</table>"
    e = n["jul22_erro"]
    mae_ar, rmse_ar = n["rf_ar_h1"]["ar_sazonal"]
    mae_rf, rmse_rf = n["rf_ar_h1"]["rf"]
    slides = [
        _slide("Machine learning prevê melhor a inflação brasileira?",
               "<p class='pergunta'>Modelos de machine learning conseguem prever a inflação mensal brasileira com maior "
               "precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?</p>"
               "<p>Lucas Sanábio Mazzetti Ferreira · Faculdade de Economia/UFJF · prof. Dr. Paulo César Coimbra Lisbôa</p>",
               "Seminário da Etapa 3 · protocolo P3 pré-registrado"),
        _slide("O contraponto: quanta informação o modelo recebe?",
               lin(["Literatura brasileira com ganhos do ML: ambiente rico em dados "
                    "(Araujo e Gaglianone, 2023: 50 métodos, 501 séries, sem modelo universalmente melhor)",
                    "Este trabalho: <strong>todos os modelos recebem só a história do IPCA</strong>",
                    "Pergunta operacional: quanto a flexibilidade do ML acrescenta sem informação adicional?"]),
               "Fonte: Seção 9.4 do plano; demais detalhes da literatura em verificação (WP-12)."),
        _slide("Dados e protocolo P3",
               lin(["IPCA mensal (IBGE/SIDRA, Tabela 1737), 2005-01 a 2025-12, extração congelada com SHA-256",
                    "Origem m(t) = último IPCA publicado; alvo m(t) + h, h ∈ {1, 2, 3, 6, 12}",
                    "Mesmos 144 alvos (2014-01 a 2025-12) para todos os horizontes",
                    "Regra anti-vazamento: m(s) + h ≤ m(t); validação interna com gap = h − 1",
                    "7 modelos: Ingênuo, Média de 12 meses, Sazonal, AR-sazonal, SARIMA (MV exata), Ridge, Random Forest",
                    "Janelas expansiva e deslizante (96 meses)"]) + "<p class='demo'>Painel: seção “Como uma previsão é feita”</p>"),
        _slide("Razão RMSE / AR-sazonal por horizonte", fig("fig3_rmse_relativo_horizonte.png", "Figura 3")),
        _slide("DEC-016: critério fixado antes dos resultados",
               "<p>ML supera o AR-sazonal em h <strong>somente se</strong> razão RMSE &lt; 1 <strong>e</strong> "
               "p-valor DM (HLN) ajustado por Holm &lt; 0,05.</p>"
               f"<p class='destaque'>{n['n_sem_evidencia']} de {n['n_pares']} pares: sem evidência de diferença</p>"
               + lin([f"Razões RMSE de Ridge e Random Forest: {_v(r0)} a {_v(r1)}",
                      f"p de Holm (família primária): {_v(p0)} a {_v(p1)}",
                      f"Contra o Ingênuo: {n['n_sec_melhor_ingenuo']} comparações com perda significativamente menor "
                      f"(todas em h ≤ {n['h_max_sec']})"])
               + tabela,
               "Fonte: results/tables/e3_t01_metricas.csv e e3_t02_dm.csv (razões RMSE ao AR-sazonal, recorte completo)."),
        _slide("Subperíodos e o caso de julho de 2022",
               fig("fig5_heatmap_rmse_subperiodos.png", "Figura 5")
               + f"<p>Jul/2022: observado {_v(n['jul22_observado'], 2)}%. Erros em h = 1 (p.p.): AR-sazonal "
               f"{_v(e['ar_sazonal'], 2)}, Ridge {_v(e['ridge'], 2)}, Random Forest {_v(e['rf'], 2)}.</p>"),
        _slide("Interpretação: conjunto de informação",
               lin(["Só com a história do IPCA, a flexibilidade do ML não produziu ganho detectável sobre o AR-sazonal",
                    "Não testa o caso multivariado: delimita a condição, não prova a causa dos ganhos da literatura",
                    "Janela deslizante: RMSE maior para os modelos estimados, mesma conclusão"])),
        _slide("MAE × RMSE e extrapolação do Random Forest",
               fig("fig6_extrapolacao_rf.png", "Figura 6")
               + f"<p>h = 1: MAE RF {_v(mae_rf, 4)} × AR {_v(mae_ar, 4)}; RMSE RF {_v(rmse_rf, 4)} × AR {_v(rmse_ar, 4)}. "
               f"Fora do intervalo de treino ({n['fora_n'][0]} a {n['fora_n'][1]} de 144 meses): RF/AR de "
               f"{_v(n['fora_rel'][0])} a {_v(n['fora_rel'][1])}; dentro: {_v(n['dentro_rel'][0])} a {_v(n['dentro_rel'][1])}. "
               "Descritivo, sem teste formal.</p>"),
        _slide("Limitações, reprodutibilidade e trabalho futuro",
               lin(["Pseudo-fora-da-amostra: série atual, sem vintages",
                    "144 alvos por horizonte; Holm por família, horizonte e janela",
                    "Reprodutível: dados congelados, testes e verificador independente (link do repositório: NÃO VERIFICADO)",
                    "Futuro: Focus, variáveis macroeconômicas disponíveis na data, inflação por faixa de renda"])),
        _slide("Reserva: observado × previsto (h = 1 e h = 6)", fig("fig4_observado_previsto_h1_h6.png", "Figura 4")),
    ]
    css = """
@page { size: 33.867cm 19.05cm; margin: 0; }
body { margin: 0; font-family: "Segoe UI", Arial, sans-serif; color: #2b2b2b; }
.slide { width: 33.867cm; height: 19.05cm; box-sizing: border-box; padding: 1.1cm 1.6cm 0.9cm; position: relative;
  page-break-after: always; break-after: page; overflow: hidden; border-bottom: 1px solid #ddd; }
h2 { font-size: 30pt; margin: 0 0 0.5cm; color: #2a78d6; }
.corpo { font-size: 19pt; line-height: 1.35; }
.corpo img { display: block; max-height: 12.2cm; max-width: 100%; margin: 0 auto; }
.corpo li { margin-bottom: 0.25cm; }
.pergunta { font-size: 26pt; font-style: italic; border-left: 6px solid #2a78d6; padding-left: 0.6cm; margin-top: 2cm; }
.destaque { font-size: 24pt; font-weight: 700; color: #55554f; }
.demo { color: #55554f; font-style: italic; }
table { border-collapse: collapse; font-size: 12pt; margin-top: 0.3cm; }
th, td { border: 1px solid #ccc; padding: 2px 8px; text-align: right; }
.fonte { position: absolute; bottom: 0.4cm; left: 1.6cm; font-size: 11pt; color: #55554f; margin: 0; }
"""
    return (f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Seminário IMECD — Etapa 3</title>'
            f"<style>{css}</style></head><body>\n" + "\n".join(slides) + "\n</body></html>\n")


def estimar_duracao(texto_roteiro: str, palavras_por_minuto: int = PALAVRAS_POR_MINUTO) -> list[dict]:
    """Duração estimada de cada bloco ``## [m:ss–m:ss] …`` do roteiro: orçamento, palavras e minutos estimados."""
    blocos = []
    partes = re.split(r"^## \[(\d+):(\d{2})–(\d+):(\d{2})\] (.+)$", texto_roteiro, flags=re.MULTILINE)
    for i in range(1, len(partes), 6):
        m0, s0, m1, s1, titulo, corpo = partes[i:i + 6]
        palavras = len(re.findall(r"\w+", corpo))
        blocos.append({
            "bloco": titulo.strip(),
            "orcamento_min": (int(m1) * 60 + int(s1) - int(m0) * 60 - int(s0)) / 60,
            "palavras": palavras,
            "estimado_min": palavras / palavras_por_minuto,
        })
    return blocos


def ler_ensaios(texto: str) -> list[dict[str, str]]:
    """Linhas da tabela de ``ensaios.md`` entre os marcadores ``ENSAIOS`` (Nº, Data, Duração, Completo, Observações)."""
    m = re.search(r"<!-- ENSAIOS -->\n(.*?)<!-- /ENSAIOS -->", texto, re.DOTALL)
    if not m:
        raise ValueError("Marcadores <!-- ENSAIOS --> ausentes.")
    linhas = [l.strip() for l in m.group(1).splitlines() if l.strip().startswith("|")][2:]
    colunas = ["Nº", "Data", "Duração", "Completo", "Observações"]
    registros = []
    for l in linhas:
        valores = [c.strip() for c in l.strip("|").split("|")]
        if len(valores) != len(colunas):
            raise ValueError(f"Linha de ensaio com {len(valores)} colunas: {l}")
        registros.append(dict(zip(colunas, valores)))
    return registros


def segundos(duracao: str) -> int:
    """Converte ``m:ss`` em segundos; levanta ``ValueError`` fora do formato."""
    m = re.fullmatch(r"(\d+):([0-5]\d)", duracao.strip())
    if not m:
        raise ValueError(f"Duração fora do formato m:ss: {duracao!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def conferir_ensaios(registros: list[dict[str, str]]) -> tuple[bool, str]:
    """Critério do WP-16: pelo menos dois ensaios completos com duração abaixo de 10 minutos; devolve (atende, mensagem)."""
    validos = [r for r in registros if r["Completo"].lower() == "sim" and segundos(r["Duração"]) < LIMITE_SEGUNDOS]
    atende = len(validos) >= ENSAIOS_EXIGIDOS
    return atende, (f"{len(validos)} ensaio(s) completo(s) abaixo de 10:00 de {len(registros)} registrado(s); "
                    f"exigidos {ENSAIOS_EXIGIDOS} → critério {'ATENDIDO' if atende else 'NÃO atendido'}")


def secoes_do_painel(raiz: Path = RAIZ) -> dict[str, str]:
    """Seções do painel lidas de ``docs/index.html``: ``{id da seção: título do h2}``, na ordem da página."""
    texto = (raiz / "docs" / "index.html").read_text(encoding="utf-8")
    secoes = {}
    for m in re.finditer(r'<section id="([^"]+)" class="secao"', texto):
        titulo = re.search(rf'<h2 id="t-{re.escape(m.group(1))}">(.*?)</h2>', texto)
        secoes[m.group(1)] = html.unescape(titulo.group(1)) if titulo else ""
    return secoes


def validar_abas(abas, raiz: Path = RAIZ) -> None:
    """Falha (``ValueError``) se algum atalho pedido não for o id de uma seção de ``docs/index.html``.

    O painel abre a seção "Resposta" quando o atalho não existe; sem esta conferência, o PDF de
    reserva sairia com páginas repetidas sem nenhum aviso.
    """
    secoes = secoes_do_painel(raiz)
    faltando = [a for a in abas if a not in secoes]
    if faltando:
        raise ValueError(f"Atalho(s) inexistente(s) no painel: {', '.join(faltando)}. "
                         f"Seções disponíveis em docs/index.html: {', '.join(secoes)}.")


def secao_exibida(dom: str) -> list[str]:
    """Ids das seções marcadas como ativas (classe ``ativa``) no DOM renderizado do painel."""
    return re.findall(r'<section id="([^"]+)" class="secao[^"]*\bativa\b', dom)


def capturar_painel(raiz: Path, destino_pdf: Path, navegador: Path, abas=ABAS_RESERVA) -> Path:
    """Captura as seções do painel (``docs/index.html#id``) com o navegador sem interface e junta as imagens num PDF.

    Antes de capturar, confere que cada atalho existe (``validar_abas``) e, no DOM renderizado,
    que a seção exibida é exatamente a pedida; se não for, interrompe com ``RuntimeError``.
    """
    from PIL import Image

    validar_abas(abas, raiz)
    pasta = destino_pdf.parent
    pasta.mkdir(parents=True, exist_ok=True)
    url = (raiz / "docs" / "index.html").resolve().as_uri()
    base = [str(navegador), "--headless=new", "--disable-gpu", "--allow-file-access-from-files", "--virtual-time-budget=5000"]
    imagens = []
    for aba in abas:
        dom = subprocess.run(base + ["--dump-dom", f"{url}#{aba}"], check=True, capture_output=True, timeout=180,
                             encoding="utf-8", errors="replace").stdout
        ativas = secao_exibida(dom)
        if ativas != [aba]:
            raise RuntimeError(f"O painel exibiu {ativas or 'nenhuma seção'} em vez de '{aba}' ao abrir {url}#{aba}.")
        png = pasta / f"painel_{aba}.png"
        png.unlink(missing_ok=True)
        subprocess.run(base + ["--window-size=1280,1600", f"--screenshot={png}", f"{url}#{aba}"],
                       check=True, capture_output=True, timeout=180)
        if not png.exists():
            raise RuntimeError(f"Captura da aba {aba} não foi gerada.")
        imagens.append(Image.open(png).convert("RGB"))
    imagens[0].save(destino_pdf, save_all=True, append_images=imagens[1:], resolution=150)
    return destino_pdf


def main(raiz: Path = RAIZ, informar=print) -> int:
    """Gera slides (HTML/PDF) e o PDF de reserva do painel e informa a duração estimada e a situação dos ensaios; devolve 0."""
    build = raiz / PASTA_BUILD
    build.mkdir(parents=True, exist_ok=True)
    arq_html = build / "slides.html"
    arq_html.write_text(montar_slides_html(numeros_seminario(raiz)), encoding="utf-8", newline="\n")
    informar(f"[gravado] {arq_html.relative_to(raiz).as_posix()}")
    navegador = localizar_edge()
    if navegador is None:
        informar("[aviso] Microsoft Edge não encontrado: PDFs não gerados.")
    else:
        imprimir_pdf(arq_html, build / "slides.pdf", navegador)
        capturar_painel(raiz, build / "painel_reserva.pdf", navegador)
        informar(f"[gravado] {(build / 'slides.pdf').relative_to(raiz).as_posix()} e "
                 f"{(build / 'painel_reserva.pdf').relative_to(raiz).as_posix()} ({len(ABAS_RESERVA)} abas)")
    blocos = estimar_duracao((raiz / ARQ_ROTEIRO).read_text(encoding="utf-8"))
    for b in blocos:
        informar(f"[info] {b['bloco']}: {b['palavras']} palavras ≈ {b['estimado_min']:.1f} min (orçamento {b['orcamento_min']:.1f} min)")
    total = sum(b["estimado_min"] for b in blocos)
    informar(f"[info] roteiro: ≈ {total:.1f} min a {PALAVRAS_POR_MINUTO} palavras/min (estimativa, não substitui o ensaio)")
    _, msg = conferir_ensaios(ler_ensaios((raiz / ARQ_ENSAIOS).read_text(encoding="utf-8")))
    informar(f"[info] ensaios: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
