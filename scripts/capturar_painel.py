"""Capturas do painel (``docs/index.html``) no Edge sem interface, comparação das seções antigas e checagem do console.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\capturar_painel.py
    .\\.venv\\Scripts\\python.exe scripts\\capturar_painel.py --comparar b1a002c --verificar

Método (o mesmo registrado em ``docs/registro_uso_ia.md`` para o painel v3): uma captura por seção do
menu em 1920 px de largura (janela do Edge com 1920 × 1600) e outra em 390 px (390 × 3600). A janela do
Edge sem interface não fica mais estreita que 492 px, então a versão de 390 px é feita com a página
dentro de um ``iframe`` de 390 px e recortada. Os nomes seguem a ordem do menu:
``NN_<secao>_<largura>.png`` (``01_resposta_1920.png`` …). As capturas antigas são apagadas antes, para
não sobrar arquivo de uma numeração anterior.

``--comparar REF``: extrai ``docs/`` do commit ``REF`` (``git archive``, sem mexer na árvore de trabalho),
captura as seções que já existiam em ``REF`` nas duas versões, em altura maior (para pegar a seção
inteira), e conta os pixels diferentes. No desktop a barra lateral fica fora da conta, porque o menu
muda de propósito quando entra uma seção nova.

``--verificar``: abre uma cópia instrumentada da página (numa pasta temporária; ``docs/`` não muda) em
1366 × 768 (tela de notebook), passa por todas as seções do menu e registra ``console.error``, erros de
página (``pageerror``), promessas rejeitadas, falhas de carregamento e elementos cortados na horizontal.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"
PASTA_CAPTURAS = DOCS / "capturas"
# largura → altura da janela, como nas 20 capturas do painel v3
TAMANHOS = {1920: 1600, 390: 3600}
# alturas maiores só para a comparação (a seção inteira, não só o topo)
TAMANHOS_COMPARACAO = {1920: 9000, 390: 16000}
LARGURA_MIN_JANELA = 492          # menor janela do Edge sem interface
LARGURA_JANELA_IFRAME = 500
LARGURA_LATERAL_PX = 272          # --largura-lateral: 17rem com font-size de 16px (docs/caderno.css)
NOTEBOOK = (1366, 768)
RE_CAPTURA = re.compile(r"^\d{2}_[\w-]+_(1920|390)\.png$")
ID_RESULTADO = "verificacao-painel"


def localizar_edge() -> Path | None:
    """Caminho do Microsoft Edge, pela mesma função de ``scripts/paginar_artigo.py``; ``None`` se ausente."""
    spec = importlib.util.spec_from_file_location("paginar_artigo_captura", RAIZ / "scripts" / "paginar_artigo.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.localizar_edge()


def secoes_do_menu(html: str) -> list[str]:
    """Ids das seções na ordem do menu lateral (``<nav>`` de ``index.html``)."""
    nav = html.split("<nav>", 1)[1].split("</nav>", 1)[0]
    return re.findall(r'href="#([\w-]+)"', nav)


def nome_captura(indice: int, secao: str, largura: int) -> str:
    """Nome do arquivo de uma captura: ``nome_captura(1, "resposta", 1920)`` → ``"01_resposta_1920.png"``."""
    return f"{indice:02d}_{secao}_{largura}.png"


def pagina_iframe(url: str, largura: int, altura: int) -> str:
    """HTML de uma página só com um ``iframe`` de ``largura`` × ``altura`` px apontando para ``url``."""
    return ("<!doctype html><html><head><meta charset=\"utf-8\"></head>"
            "<body style=\"margin:0;background:#fff\">"
            f"<iframe src=\"{url}\" width=\"{largura}\" height=\"{altura}\" style=\"border:0;display:block\"></iframe>"
            "</body></html>")


def _rodar_edge(edge: Path, argumentos: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    """Roda o Edge sem interface com os argumentos comuns (arquivos locais liberados, tempo virtual de 10 s)."""
    return subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                           "--hide-scrollbars", "--virtual-time-budget=10000", *argumentos],
                          capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")


def capturar(edge: Path, index_html: Path, secao: str, largura: int, altura: int, arq: Path) -> Path:
    """Grava em ``arq`` a captura de ``index_html#secao`` com ``largura`` × ``altura`` px.

    Larguras menores que a janela mínima do Edge são feitas num ``iframe`` (página auxiliar ao lado de
    ``arq``, apagada depois) e recortadas para a largura pedida.
    """
    arq = Path(arq)
    arq.parent.mkdir(parents=True, exist_ok=True)
    url = index_html.resolve().as_uri() + "#" + secao
    if largura >= LARGURA_MIN_JANELA:
        _rodar_edge(edge, [f"--window-size={largura},{altura}", f"--screenshot={arq}", url])
    else:
        auxiliar = arq.with_suffix(".iframe.html")
        auxiliar.write_text(pagina_iframe(url, largura, altura), encoding="utf-8")
        try:
            _rodar_edge(edge, [f"--window-size={LARGURA_JANELA_IFRAME},{altura}", f"--screenshot={arq}",
                               auxiliar.resolve().as_uri()])
        finally:
            auxiliar.unlink(missing_ok=True)
        with Image.open(arq) as img:
            recorte = img.crop((0, 0, largura, altura)).copy()
        recorte.save(arq)
    if not arq.exists():
        raise RuntimeError(f"O Edge não gravou a captura {arq.name}.")
    return arq


def capturar_todas(edge: Path, docs: Path = DOCS, destino: Path = PASTA_CAPTURAS,
                   tamanhos: dict[int, int] = TAMANHOS) -> list[Path]:
    """Apaga as capturas antigas de ``destino`` e grava 2 por seção do menu (uma por largura de ``tamanhos``)."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    for antigo in destino.glob("*.png"):
        if RE_CAPTURA.match(antigo.name):
            antigo.unlink()
    index_html = Path(docs) / "index.html"
    secoes = secoes_do_menu(index_html.read_text(encoding="utf-8"))
    gravadas = []
    for i, secao in enumerate(secoes, start=1):
        for largura, altura in tamanhos.items():
            gravadas.append(capturar(edge, index_html, secao, largura, altura, destino / nome_captura(i, secao, largura)))
    return gravadas


def diferenca_imagens(a: Image.Image, b: Image.Image, x0: int = 0) -> dict:
    """Compara duas imagens a partir da coluna ``x0``: mesmo tamanho, pixels diferentes e linhas afetadas."""
    if a.size != b.size:
        return {"mesmo_tamanho": False, "pixels_diferentes": None, "primeira_linha": None, "ultima_linha": None}
    xa = np.asarray(a.convert("RGB"))[:, x0:, :]
    xb = np.asarray(b.convert("RGB"))[:, x0:, :]
    dif = np.any(xa != xb, axis=2)
    linhas = np.flatnonzero(dif.any(axis=1))
    return {"mesmo_tamanho": True, "pixels_diferentes": int(dif.sum()),
            "primeira_linha": int(linhas[0]) if linhas.size else None,
            "ultima_linha": int(linhas[-1]) if linhas.size else None}


def extrair_docs(ref: str, destino: Path, raiz: Path = RAIZ) -> Path:
    """Extrai a pasta ``docs/`` do commit ``ref`` em ``destino`` (``git archive``; a árvore de trabalho não muda)."""
    saida = subprocess.run(["git", "archive", "--format=tar", ref, "docs"], cwd=raiz, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(saida.stdout)) as tar:
        tar.extractall(destino, filter="data")
    return Path(destino) / "docs"


def comparar_secoes(edge: Path, ref: str, pasta_tmp: Path, docs: Path = DOCS,
                    tamanhos: dict[int, int] = TAMANHOS_COMPARACAO) -> list[dict]:
    """Compara, seção a seção, a aparência atual com a do commit ``ref`` (só as seções que já existiam em ``ref``).

    No desktop as colunas da barra lateral (``LARGURA_LATERAL_PX``) ficam fora da conta; no celular a
    lateral fica escondida, então a imagem inteira entra.
    """
    pasta_tmp = Path(pasta_tmp)
    docs_ref = extrair_docs(ref, pasta_tmp / "ref")
    antigas = secoes_do_menu((docs_ref / "index.html").read_text(encoding="utf-8"))
    atuais = secoes_do_menu((Path(docs) / "index.html").read_text(encoding="utf-8"))
    linhas = []
    for secao in antigas:
        if secao not in atuais:
            linhas.append({"secao": secao, "largura": None, "situacao": "removida"})
            continue
        for largura, altura in tamanhos.items():
            arq_ref = capturar(edge, docs_ref / "index.html", secao, largura, altura, pasta_tmp / f"ref_{secao}_{largura}.png")
            arq_atual = capturar(edge, Path(docs) / "index.html", secao, largura, altura,
                                 pasta_tmp / f"atual_{secao}_{largura}.png")
            with Image.open(arq_ref) as a, Image.open(arq_atual) as b:
                d = diferenca_imagens(a, b, LARGURA_LATERAL_PX if largura >= LARGURA_MIN_JANELA else 0)
            linhas.append({"secao": secao, "largura": largura, **d,
                           "situacao": "igual" if d["pixels_diferentes"] == 0 else "diferente"})
    return linhas


# Script injetado só na cópia temporária da página: registra erros e mede cortes horizontais em cada seção.
SCRIPT_VERIFICACAO = """<script>
(function () {
  var erros = [];
  var original = console.error;
  console.error = function () {
    erros.push({ tipo: "console.error", mensagem: Array.prototype.map.call(arguments, String).join(" ") });
    return original.apply(console, arguments);
  };
  window.addEventListener("error", function (e) {
    var alvo = e.target && e.target !== window ? (e.target.src || e.target.href || e.target.tagName) : "";
    erros.push({ tipo: alvo ? "recurso" : "pageerror", mensagem: e.message || String(alvo) });
  }, true);
  window.addEventListener("unhandledrejection", function (e) { erros.push({ tipo: "unhandledrejection", mensagem: String(e.reason) }); });
  function rolavel(no, secao) {
    for (var p = no.parentElement; p && p !== secao.parentElement; p = p.parentElement) {
      var ox = getComputedStyle(p).overflowX;
      if (ox === "auto" || ox === "scroll" || ox === "hidden") return true;
    }
    return false;
  }
  function medir(id) {
    var s = document.getElementById(id), largura = document.documentElement.clientWidth, cortados = [];
    s.querySelectorAll("*").forEach(function (no) {
      var r = no.getBoundingClientRect();
      if (r.width > 0 && r.height > 0 && (r.right > largura + 1 || r.left < -1) && !rolavel(no, s)) {
        cortados.push(no.tagName.toLowerCase() + (no.id ? "#" + no.id : "") + " [" + Math.round(r.left) + ", " + Math.round(r.right) + "]");
      }
    });
    return { secao: id, ativa: s.classList.contains("ativa"), altura: s.offsetHeight, largura_janela: largura,
             largura_documento: document.documentElement.scrollWidth, cortados: cortados.slice(0, 10), n_cortados: cortados.length };
  }
  window.addEventListener("load", function () {
    var ids = Array.prototype.map.call(document.querySelectorAll("#lateral nav a"), function (a) { return a.getAttribute("href").slice(1); });
    var secoes = [], i = 0;
    function proxima() {
      if (i >= ids.length) {
        var pre = document.createElement("pre");
        pre.id = "%(id)s";
        pre.textContent = JSON.stringify({ erros: erros, secoes: secoes, largura: window.innerWidth, altura: window.innerHeight });
        document.body.appendChild(pre);
        return;
      }
      location.hash = ids[i];
      setTimeout(function () { secoes.push(medir(ids[i])); i += 1; proxima(); }, 300);
    }
    proxima();
  });
})();
</script>
""" % {"id": ID_RESULTADO}


def pagina_instrumentada(html: str) -> str:
    """``index.html`` com ``SCRIPT_VERIFICACAO`` logo depois do ``<meta charset>``, antes de qualquer outro script."""
    marca = re.search(r"<meta charset=[^>]*>", html)
    assert marca and marca.end() <= html.index("<script"), "index.html sem <meta charset> antes dos scripts"
    return html[:marca.end()] + "\n" + SCRIPT_VERIFICACAO + html[marca.end():]


def ler_resultado(dom: str) -> dict:
    """Resultado JSON gravado pelo script de verificação no ``<pre id="verificacao-painel">`` do DOM."""
    import html as html_mod

    m = re.search(rf'<pre id="{ID_RESULTADO}">(.*?)</pre>', dom, re.DOTALL)
    if not m:
        raise RuntimeError("A verificação não terminou: o DOM não tem o resultado.")
    return json.loads(html_mod.unescape(m.group(1)))


def verificar_console_e_layout(edge: Path, pasta_tmp: Path, docs: Path = DOCS, tamanho: tuple[int, int] = NOTEBOOK) -> dict:
    """Abre a cópia instrumentada do painel em ``tamanho`` (padrão 1366 × 768) e passa por todas as seções do menu.

    Devolve os erros registrados e, por seção, se ela ficou ativa e quantos elementos passaram da borda
    direita (ou esquerda) da janela fora de um contêiner com rolagem própria.
    """
    copia = Path(pasta_tmp) / "docs_verificacao"
    shutil.copytree(docs, copia, ignore=shutil.ignore_patterns("capturas"), dirs_exist_ok=True)
    (copia / "index.html").write_text(pagina_instrumentada((Path(docs) / "index.html").read_text(encoding="utf-8")),
                                      encoding="utf-8")
    r = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--hide-scrollbars", "--virtual-time-budget=30000", f"--window-size={tamanho[0]},{tamanho[1]}",
                        "--dump-dom", (copia / "index.html").resolve().as_uri()],
                       capture_output=True, timeout=240, encoding="utf-8", errors="replace")
    return ler_resultado(r.stdout)


def main(argv: list[str] | None = None) -> int:
    """Linha de comando: grava as capturas e, se pedido, compara com um commit e verifica console e layout."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--comparar", metavar="REF", help="commit de referência para comparar as seções antigas")
    ap.add_argument("--verificar", action="store_true", help="console e tela de notebook (1366 × 768)")
    ap.add_argument("--sem-capturas", action="store_true", help="não regrava docs/capturas/")
    args = ap.parse_args(argv)
    edge = localizar_edge()
    if edge is None:
        print("Microsoft Edge não encontrado.")
        return 2
    falhas = 0
    if not args.sem_capturas:
        gravadas = capturar_todas(edge)
        print(f"[capturas] {len(gravadas)} arquivos em {PASTA_CAPTURAS.relative_to(RAIZ).as_posix()}/")
        for arq in gravadas:
            with Image.open(arq) as img:
                print(f"  {arq.name}  {img.size[0]}x{img.size[1]}")
    with tempfile.TemporaryDirectory(prefix="capturar_painel_") as tmp:
        if args.comparar:
            print(f"[comparação] seções de {args.comparar} × árvore atual (desktop sem a barra lateral)")
            for linha in comparar_secoes(edge, args.comparar, Path(tmp)):
                print("  " + json.dumps(linha, ensure_ascii=False))
        if args.verificar:
            res = verificar_console_e_layout(edge, Path(tmp))
            print(f"[verificação] janela {res['largura']}x{res['altura']}; erros no console: {len(res['erros'])}")
            for e in res["erros"]:
                print("  " + json.dumps(e, ensure_ascii=False))
            for s in res["secoes"]:
                ok = s["ativa"] and s["n_cortados"] == 0 and s["largura_documento"] <= s["largura_janela"]
                falhas += 0 if ok else 1
                print(f"  {'ok ' if ok else 'ERRO'} {s['secao']}: ativa={s['ativa']} altura={s['altura']} "
                      f"documento={s['largura_documento']}/{s['largura_janela']} px cortados={s['n_cortados']} {s['cortados']}")
            falhas += len(res["erros"])
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
