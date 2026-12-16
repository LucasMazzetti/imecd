// Painel de resultados (nome do site em dados.js, constante NOME_SITE do exportador) — interface (DOM e gráficos SVG). Usa só window.DADOS_CADERNO e window.CadernoLogica.
// Nada é estimado aqui: tabelas, gráficos e frases reexibem os números exportados de results/.
(function () {
  "use strict";
  const D = window.DADOS_CADERNO;
  const L = window.CadernoLogica;
  const $ = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SEM = D.dec016.sem_evidencia;
  const NIVEL = D.dec016.nivel;
  const ML = ["ridge", "rf"];
  const NOMES_JANELA = { expansiva: "expansiva", deslizante96: "deslizante (" + D.protocolo.w_deslizante + " meses)" };
  // Tracejado por modelo: a informação não depende só da cor
  const TRACO = { ingenuo: "2 4", media12: "7 4", sazonal: "1 4", ar_sazonal: "", sarima: "9 3 2 3", ridge: "5 3", rf: "12 4" };

  // =========================================================================== utilitários de DOM
  function el(tag, attrs, filhos) {
    const e = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => {
      if (k === "texto") e.textContent = v; else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v);
    });
    (filhos || []).forEach((f) => e.appendChild(typeof f === "string" ? document.createTextNode(f) : f));
    return e;
  }
  function svg(tag, attrs, pai) {
    const e = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => e.setAttribute(k, v));
    if (pai) pai.appendChild(e);
    return e;
  }
  function texto(pai, x, y, conteudo, attrs) {
    const t = svg("text", Object.assign({ x: x, y: y }, attrs || {}), pai);
    t.textContent = conteudo;
    return t;
  }
  function opcoes(sel, valores, rotulo, padrao) {
    sel.innerHTML = "";
    valores.forEach((v) => sel.appendChild(el("option", { value: v, texto: rotulo ? rotulo(v) : String(v) })));
    if (padrao !== undefined) sel.value = String(padrao);
  }
  /** Põe o texto em "no" com um <wbr> entre as partes de L.partesQuebraveis: URLs e caminhos longos quebram a
   linha em vez de alargar a página (o que, rolando para o lado, cortava o conteúdo e o rodapé à esquerda). */
  function textoQuebravel(no, texto) {
    no.textContent = "";
    L.partesQuebraveis(texto).forEach((parte, i) => {
      if (i) no.appendChild(el("wbr"));
      no.appendChild(document.createTextNode(parte));
    });
    return no;
  }
  function colocar(id, filho) { const a = $(id); a.innerHTML = ""; if (filho) a.appendChild(filho); }
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

  /** Tabela HTML. colunas: [{titulo, campo (texto ou função), fmt?, texto?}]; linhas: objetos. */
  function tabela(colunas, linhas, opts) {
    opts = opts || {};
    const t = el("table");
    if (opts.legenda) t.appendChild(el("caption", { texto: opts.legenda }));
    const cab = t.createTHead().insertRow();
    colunas.forEach((c) => cab.appendChild(el("th", { scope: "col", class: c.texto ? "texto" : "", texto: c.titulo })));
    const corpo = t.createTBody();
    linhas.forEach((l) => {
      const tr = corpo.insertRow();
      if (opts.destaque && opts.destaque(l)) tr.className = "destaque";
      colunas.forEach((c) => {
        const v = typeof c.campo === "function" ? c.campo(l) : l[c.campo];
        const td = tr.insertCell();
        td.textContent = c.fmt ? c.fmt(v) : (v === null || v === undefined ? "—" : String(v));
        if (c.texto) td.className = "texto";
        if (c.classe && c.classe(l)) td.classList.add(c.classe(l));
      });
    });
    return t;
  }
  function leitura(id, titulo, itens, rodape) {
    const caixa = $(id); caixa.innerHTML = "";
    caixa.appendChild(el("h4", { texto: titulo }));
    const ul = el("ul");
    itens.forEach((i) => ul.appendChild(el("li", { html: i })));
    caixa.appendChild(ul);
    if (rodape) caixa.appendChild(el("p", { class: "nota", texto: rodape }));
  }
  const f3 = (v) => L.fmt(v, 3), f4 = (v) => L.fmt(v, 4), fp = (v) => L.fmt(v, 3, true), fp4 = (v) => L.fmt(v, 4, true);
  const fc = (v) => (Math.abs(v) >= 100 ? L.fmtInt(Math.round(v)) : L.fmt(v, 3));  // número compacto (ex.: α)
  const NOMES_FAMILIA = { primaria: "primária", secundaria: "secundária" };
  const nomeJ = (j) => NOMES_JANELA[j];
  const nomeC = (m) => L.nomeModelo(D, m, true);

  // ============================================================================ motor de gráficos
  function amostraTraco(cor, traco, largura) {
    const s = svg("svg", { viewBox: "0 0 30 10", "aria-hidden": "true" });
    svg("line", { x1: 0, x2: 30, y1: 5, y2: 5, stroke: cor, "stroke-width": largura || 2.5, "stroke-dasharray": traco || "" }, s);
    return s;
  }
  function legenda(series) {
    const leg = el("div", { class: "legenda" });
    series.forEach((s) => {
      const item = el("span");
      if (s.tipo === "barra") {
        const q = svg("svg", { viewBox: "0 0 14 14", "aria-hidden": "true", style: "width:14px;height:14px" });
        svg("rect", { x: 1, y: 1, width: 12, height: 12, fill: s.vazado ? "url(#hachura-" + s.cor.slice(1) + ")" : s.cor, stroke: s.cor }, q);
        if (s.vazado) definirHachura(q, s.cor);
        item.appendChild(q);
      } else item.appendChild(amostraTraco(s.cor, s.traco, s.largura));
      item.appendChild(document.createTextNode(s.nome));
      leg.appendChild(item);
    });
    return leg;
  }
  function definirHachura(svgRaiz, cor) {
    const defs = svg("defs", {}, svgRaiz);
    const p = svg("pattern", { id: "hachura-" + cor.slice(1), width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
    svg("rect", { width: 6, height: 6, fill: "#fffdf8" }, p);
    svg("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: cor, "stroke-width": 3 }, p);
  }
  function escala(min, max, folga) {
    const f = (max - min) * (folga === undefined ? 0.06 : folga) || 0.1;
    return [min - f, max + f];
  }
  function marcas(min, max, n) {
    const passo = (max - min) / n;
    const pot = Math.pow(10, Math.floor(Math.log10(passo)));
    const passoBom = [1, 2, 2.5, 5, 10].map((k) => k * pot).find((k) => k >= passo) || passo;
    const r = [];
    for (let v = Math.ceil(min / passoBom) * passoBom; v <= max + 1e-12; v += passoBom) r.push(+v.toFixed(10));
    return r;
  }
  function casasPara(valores) {
    const amp = Math.max(...valores) - Math.min(...valores);
    return amp >= 5 ? 0 : amp >= 0.5 ? 1 : 2;
  }

  /**
   Gráfico de linhas com um único eixo y.
   cfg: {rotulosX, series:[{nome, cor, valores, traco}], rotuloY, alt, referencia, dica(i) → html,
         altura, marcasX(i) → bool, pontos}
   */
  function graficoLinhas(id, cfg) {
    const caixa = $(id); caixa.innerHTML = "";
    const W = 960, H = cfg.altura || 360, m = { e: 62, d: 18, t: 16, b: 42 };
    const n = cfg.rotulosX.length;
    const todos = cfg.series.flatMap((s) => s.valores).filter((v) => v !== null && v !== undefined);
    if (cfg.referencia !== undefined) todos.push(cfg.referencia);
    const [ymin, ymax] = escala(Math.min(...todos), Math.max(...todos));
    const x = cfg.pontos ? (i) => m.e + (i + 0.5) * (W - m.e - m.d) / n
      : (i) => m.e + (n === 1 ? (W - m.e - m.d) / 2 : i * (W - m.e - m.d) / (n - 1));
    const y = (v) => m.t + (ymax - v) * (H - m.t - m.b) / (ymax - ymin);
    const raiz = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.alt });
    svg("title", {}, raiz).textContent = cfg.alt;
    const ticks = marcas(ymin, ymax, 6), casas = casasPara(ticks);
    ticks.forEach((v) => {
      svg("line", { x1: m.e, x2: W - m.d, y1: y(v), y2: y(v), stroke: "#e8e2d4", "stroke-width": 1 }, raiz);
      texto(raiz, m.e - 8, y(v) + 4, L.fmt(v, casas), { "text-anchor": "end" });
    });
    if (cfg.referencia !== undefined) {
      svg("line", { x1: m.e, x2: W - m.d, y1: y(cfg.referencia), y2: y(cfg.referencia), stroke: "#7a7a75", "stroke-width": 1.5 }, raiz);
    }
    const marcaX = cfg.marcasX || ((i) => n <= 13 || i % Math.ceil(n / 12) === 0);
    cfg.rotulosX.forEach((r, i) => { if (marcaX(i)) texto(raiz, x(i), H - m.b + 18, r, { "text-anchor": "middle" }); });
    if (cfg.rotuloY) texto(raiz, 14, H / 2, cfg.rotuloY, { transform: `rotate(-90 14 ${H / 2})`, "text-anchor": "middle" });
    cfg.series.forEach((s) => {
      const d = s.valores.map((v, i) => (v === null ? "" : `${i && s.valores[i - 1] !== null ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`)).join(" ");
      svg("path", { d: d, fill: "none", stroke: s.cor, "stroke-width": s.largura || 2, "stroke-dasharray": s.traco || "",
        "stroke-linejoin": "round" }, raiz);
      if (cfg.pontos) s.valores.forEach((v, i) => { if (v !== null) svg("circle", { cx: x(i), cy: y(v), r: 3.5, fill: s.cor }, raiz); });
    });
    // área de hover larga (uma faixa por mês) e dica com valores exatos
    const guia = svg("line", { y1: m.t, y2: H - m.b, stroke: "#55554f", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" }, raiz);
    const dica = el("div", { class: "dica", role: "status" });
    if (cfg.dica) {
      const largura = cfg.pontos || n === 1 ? (W - m.e - m.d) / n : (W - m.e - m.d) / (n - 1);
      cfg.rotulosX.forEach((_, i) => {
        const r = svg("rect", { x: x(i) - largura / 2, y: m.t, width: largura, height: H - m.t - m.b, fill: "transparent" }, raiz);
        r.addEventListener("mouseenter", () => {
          guia.setAttribute("x1", x(i)); guia.setAttribute("x2", x(i)); guia.setAttribute("visibility", "visible");
          dica.innerHTML = cfg.dica(i); dica.style.display = "block";
        });
        r.addEventListener("mousemove", (ev) => {
          const caixaR = caixa.getBoundingClientRect();
          const px = ev.clientX - caixaR.left, py = ev.clientY - caixaR.top;
          dica.style.left = Math.min(px + 14, caixaR.width - dica.offsetWidth - 6) + "px";
          dica.style.top = Math.max(py - dica.offsetHeight - 10, 4) + "px";
        });
        r.addEventListener("mouseleave", () => { guia.setAttribute("visibility", "hidden"); dica.style.display = "none"; });
      });
    }
    caixa.appendChild(raiz);
    caixa.appendChild(dica);
    if (cfg.series.length >= 2 || cfg.nomeReferencia) {
      const itens = cfg.series.slice();
      if (cfg.nomeReferencia) itens.push({ nome: cfg.nomeReferencia, cor: "#7a7a75", largura: 1.5 });
      caixa.appendChild(legenda(itens));
    }
  }

  /**
   Barras verticais agrupadas. cfg: {grupos:[rótulo], series:[{nome, cor, valores, vazado, erro?}], rotuloY, alt,
   referencia, rotulosValor (bool), dica(g, s) → html}
   */
  function graficoBarras(id, cfg) {
    const caixa = $(id); caixa.innerHTML = "";
    const W = 960, H = cfg.altura || 340, m = { e: 62, d: 18, t: 18, b: 46 };
    const vals = cfg.series.flatMap((s) => s.valores.map((v, i) => [v - ((s.erro && s.erro[i]) || 0), v + ((s.erro && s.erro[i]) || 0)])).flat();
    if (cfg.referencia !== undefined) vals.push(cfg.referencia);
    vals.push(0);
    const [ymin, ymax] = escala(Math.min(...vals), Math.max(...vals), 0.08);
    const y = (v) => m.t + (ymax - v) * (H - m.t - m.b) / (ymax - ymin);
    const raiz = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.alt });
    svg("title", {}, raiz).textContent = cfg.alt;
    cfg.series.filter((s) => s.vazado).forEach((s) => definirHachura(raiz, s.cor));
    const ticks = marcas(ymin, ymax, 6), casas = casasPara(ticks);
    ticks.forEach((v) => {
      svg("line", { x1: m.e, x2: W - m.d, y1: y(v), y2: y(v), stroke: "#e8e2d4" }, raiz);
      texto(raiz, m.e - 8, y(v) + 4, L.fmt(v, casas), { "text-anchor": "end" });
    });
    svg("line", { x1: m.e, x2: W - m.d, y1: y(0), y2: y(0), stroke: "#7a7a75", "stroke-width": 1.2 }, raiz);
    const ng = cfg.grupos.length, ns = cfg.series.length;
    const largG = (W - m.e - m.d) / ng, largB = Math.min(48, (largG * 0.8) / ns);
    const dica = el("div", { class: "dica", role: "status" });
    cfg.grupos.forEach((g, gi) => {
      const x0 = m.e + gi * largG + (largG - largB * ns) / 2;
      texto(raiz, m.e + gi * largG + largG / 2, H - m.b + 18, g, { "text-anchor": "middle" });
      if (cfg.subrotulos) texto(raiz, m.e + gi * largG + largG / 2, H - m.b + 34, cfg.subrotulos[gi], { "text-anchor": "middle" });
      cfg.series.forEach((s, si) => {
        const v = s.valores[gi];
        if (v === null || v === undefined) return;
        const xb = x0 + si * largB;
        const r = svg("rect", { x: xb + 1, y: Math.min(y(v), y(0)), width: largB - 2, height: Math.abs(y(v) - y(0)),
          fill: s.vazado ? "url(#hachura-" + s.cor.slice(1) + ")" : s.cor, stroke: s.cor, "stroke-width": 1.2 }, raiz);
        if (s.erro && s.erro[gi]) {
          const xc = xb + largB / 2;
          svg("line", { x1: xc, x2: xc, y1: y(v - s.erro[gi]), y2: y(v + s.erro[gi]), stroke: "#2b2b2b", "stroke-width": 1.2 }, raiz);
        }
        if (cfg.dica) {
          r.addEventListener("mouseenter", () => { dica.innerHTML = cfg.dica(gi, si); dica.style.display = "block"; });
          r.addEventListener("mousemove", (ev) => {
            const c = caixa.getBoundingClientRect();
            dica.style.left = Math.min(ev.clientX - c.left + 14, c.width - dica.offsetWidth - 6) + "px";
            dica.style.top = Math.max(ev.clientY - c.top - dica.offsetHeight - 10, 4) + "px";
          });
          r.addEventListener("mouseleave", () => { dica.style.display = "none"; });
        }
      });
    });
    if (cfg.rotuloY) texto(raiz, 14, H / 2, cfg.rotuloY, { transform: `rotate(-90 14 ${H / 2})`, "text-anchor": "middle" });
    caixa.appendChild(raiz);
    caixa.appendChild(dica);
    if (ns >= 2) caixa.appendChild(legenda(cfg.series.map((s) => ({ nome: s.nome, cor: s.cor, tipo: "barra", vazado: s.vazado }))));
  }

  /** Barras horizontais (importância), com desvio-padrão como bigode. */
  function graficoBarrasH(id, cfg) {
    const caixa = $(id); caixa.innerHTML = "";
    const n = cfg.rotulos.length, W = 960, alturaLinha = 22, m = { e: 120, d: 30, t: 10, b: 34 };
    const H = m.t + m.b + n * alturaLinha;
    const extremos = cfg.valores.map((v, i) => v + (cfg.erro ? cfg.erro[i] : 0)).concat(cfg.valores.map((v, i) => v - (cfg.erro ? cfg.erro[i] : 0)), [0]);
    const [xmin, xmax] = escala(Math.min(...extremos), Math.max(...extremos), 0.04);
    const x = (v) => m.e + (v - xmin) * (W - m.e - m.d) / (xmax - xmin);
    const raiz = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": cfg.alt });
    svg("title", {}, raiz).textContent = cfg.alt;
    const ticks = marcas(xmin, xmax, 6);
    const casas = Math.max(0, -Math.floor(Math.log10((ticks[1] - ticks[0]) || 1)));
    ticks.forEach((v) => {
      svg("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: "#e8e2d4" }, raiz);
      texto(raiz, x(v), H - m.b + 16, L.fmt(v, casas), { "text-anchor": "middle" });
    });
    svg("line", { x1: x(0), x2: x(0), y1: m.t, y2: H - m.b, stroke: "#7a7a75" }, raiz);
    cfg.rotulos.forEach((r, i) => {
      const yc = m.t + i * alturaLinha + alturaLinha / 2, v = cfg.valores[i];
      texto(raiz, m.e - 8, yc + 4, r, { "text-anchor": "end" });
      const b = svg("rect", { x: Math.min(x(0), x(v)), y: yc - 7, width: Math.abs(x(v) - x(0)), height: 14, fill: cfg.cor }, raiz);
      svg("title", {}, b).textContent = `${r}: ${L.fmt(v, 5)}` + (cfg.erro ? ` (desvio-padrão ${L.fmt(cfg.erro[i], 5)})` : "");
      if (cfg.erro) svg("line", { x1: x(v - cfg.erro[i]), x2: x(v + cfg.erro[i]), y1: yc, y2: yc, stroke: "#2b2b2b", "stroke-width": 1.2 }, raiz);
    });
    if (cfg.rotuloX) texto(raiz, m.e + (W - m.e - m.d) / 2, H - 4, cfg.rotuloX, { "text-anchor": "middle" });
    caixa.appendChild(raiz);
  }

  // ================================================================================ 1. Resposta
  function regraDec016(id) {
    const caixa = $(id); caixa.innerHTML = "";
    caixa.appendChild(el("p", { class: "sobre", texto: D.dec016.titulo }));
    D.dec016.linhas.forEach((l) => caixa.appendChild(el("p", { texto: l })));
  }

  function resposta() {
    const v = L.contarVereditos(D);
    const ml = D.metricas.filter((r) => r.recorte === "completo" && ML.includes(r.modelo));
    const [rmin, rmax] = L.faixa(ml.map((r) => r.RMSE_rel_ar));
    const nH = D.horizontes.length, nJ = D.janelas.length;
    $("frase-resposta").innerHTML = v.sem === v.total
      ? `Com o critério fixado antes dos resultados (DEC-016), os <strong>${v.total} pares</strong> que comparam Ridge e Random Forest com o AR-sazonal (${nH} horizontes × ${nJ} janelas) têm o veredito <strong>“${esc(SEM)}”</strong>. Com só a história do IPCA, a razão RMSE desses modelos ao AR-sazonal ficou entre <strong>${f3(rmin)}</strong> e <strong>${f3(rmax)}</strong> no recorte completo.`
      : `Pela DEC-016, ${v.sem} dos ${v.total} pares têm o veredito “${esc(SEM)}”; os demais vereditos estão na seção 6.`;
    $("frase-resposta-extensao").innerHTML = fraseExtensao();
    const cartoes = [
      ["Alvos fora da amostra", L.fmtInt(D.alvos.length), `${L.fmtMes(D.periodos.alvos[0])} a ${L.fmtMes(D.periodos.alvos[1])}`],
      ["Horizontes", String(nH), "h = " + D.horizontes.join(", ") + " meses"],
      ["Modelos", String(D.modelos.length), D.modelos.map(nomeC).join(" · ")],
      ["Janelas", String(nJ), D.janelas.map(nomeJ).join(" · ")],
    ];
    const grade = $("cartoes-resposta"); grade.innerHTML = "";
    cartoes.forEach(([r, n, d]) => grade.appendChild(el("div", { class: "c3 cartao" }, [
      el("p", { class: "rotulo", texto: r }), el("p", { class: "numero", texto: n }), el("p", { class: "nota", texto: d })])));
    regraDec016("regra-dec016");
    opcoes($("mapa-janela"), D.janelas, nomeJ);
    opcoes($("mapa-recorte"), D.recortes, (r) => L.nomeRecorte(D, r));
    const desenhar = () => mapaCalor($("mapa-janela").value, $("mapa-recorte").value);
    $("mapa-janela").onchange = desenhar; $("mapa-recorte").onchange = desenhar;
    desenhar();
  }

  function mapaCalor(janela, recorte) {
    const linhas = D.metricas.filter((r) => r.janela === janela && r.recorte === recorte);
    const [rmin, rmax] = L.faixa(linhas.map((r) => r.RMSE_rel_ar));
    const desvio = Math.max(Math.abs(rmin - 1), Math.abs(rmax - 1)) || 1;
    const grade = el("div", { class: "mapa", style: `grid-template-columns: minmax(9rem, 1.4fr) repeat(${D.horizontes.length}, 1fr)` });
    grade.appendChild(el("div", { class: "cab", texto: "Modelo \\ h" }));
    D.horizontes.forEach((h) => grade.appendChild(el("div", { class: "cab", texto: "h = " + h })));
    D.modelos.forEach((m) => {
      grade.appendChild(el("div", { class: "lin", texto: nomeC(m) }));
      D.horizontes.forEach((h) => {
        const r = linhas.find((x) => x.h === h && x.modelo === m);
        const c = L.corDivergente(r.RMSE_rel_ar, desvio);
        const celula = el("div", { texto: f3(r.RMSE_rel_ar), style: `background:${c.fundo};color:${c.texto}`,
          title: `${nomeC(m)}, h = ${h}: RMSE ${f4(r.RMSE)} (razão ${f3(r.RMSE_rel_ar)})` });
        grade.appendChild(celula);
      });
    });
    const caixa = $("mapa-calor"); caixa.innerHTML = "";
    caixa.setAttribute("aria-label", `Mapa de calor da razão RMSE ao AR-sazonal, janela ${nomeJ(janela)}, recorte ${L.nomeRecorte(D, recorte)}`);
    caixa.appendChild(grade);
    const baixo = L.corDivergente(1 - desvio, desvio).fundo, alto = L.corDivergente(1 + desvio, desvio).fundo, meio = L.corDivergente(1, desvio).fundo;
    const esc_ = $("mapa-escala"); esc_.innerHTML = "";
    esc_.appendChild(el("span", { texto: "escala centrada em 1, simétrica até ±" + f3(desvio) + ":" }));
    esc_.appendChild(el("span", { class: "barra", style: `background:linear-gradient(90deg, ${baixo}, ${meio}, ${alto})` }));
    esc_.appendChild(el("span", { texto: `cinza = 1 · menor razão neste recorte ${f3(rmin)}, maior ${f3(rmax)}` }));
    const mlLinhas = linhas.filter((r) => ML.includes(r.modelo));
    const abaixo = mlLinhas.filter((r) => r.RMSE_rel_ar < 1).length;
    const [a, b] = L.faixa(mlLinhas.map((r) => r.RMSE_rel_ar));
    leitura("leitura-mapa", "O que este gráfico mostra", [
      "Cada célula é o RMSE do modelo dividido pelo RMSE do AR-sazonal, no mesmo horizonte, janela e recorte.",
      "Abaixo de 1 (azul-petróleo): RMSE menor que o do AR-sazonal; acima de 1 (terracota): maior. O número está sempre escrito na célula.",
      `Ridge e Random Forest neste recorte: razões de <strong>${f3(a)}</strong> a <strong>${f3(b)}</strong>; ${abaixo} de ${mlLinhas.length} células abaixo de 1.`,
    ], "Diferenças pontuais não são, por si, evidência de superioridade: a significância está na seção 6.");
  }

  // ================================================================================ 2. Série
  function serie() {
    const desc = Object.fromEntries(D.semana10.descritivas.linhas.map((l) => [l.estatistica, l.valor]));
    const vals = D.serie.valores, datas = D.serie.datas;
    const iMin = vals.indexOf(Math.min(...vals)), iMax = vals.indexOf(Math.max(...vals));
    $("frase-serie").innerHTML = `De ${L.fmtMes(datas[0])} a ${L.fmtMes(datas[datas.length - 1])} (${vals.length} meses), a inflação mensal oscilou entre <strong>${L.fmt(vals[iMin], 2)}%</strong> (${L.fmtMes(datas[iMin])}) e <strong>${L.fmt(vals[iMax], 2)}%</strong> (${L.fmtMes(datas[iMax])}), com média de <strong>${L.fmt(desc["média"], 2)}%</strong> ao mês.`;
    const anos = datas.map((d) => d.slice(0, 4));
    graficoLinhas("grafico-serie", {
      rotulosX: anos, series: [{ nome: "IPCA mensal (%)", cor: D.cor_observado, valores: vals, largura: 1.6 }],
      referencia: 0, rotuloY: "variação mensal (%)", alt: "Série mensal do IPCA, " + datas[0] + " a " + datas[datas.length - 1],
      marcasX: (i) => datas[i].endsWith("-01") && Number(anos[i]) % 2 === 1,
      dica: (i) => `<b>${L.fmtMes(datas[i])}</b>IPCA: ${L.fmt(vals[i], 2)}%`,
    });
    leitura("leitura-serie", "Números-chave (Semana 10, congelado)", [
      `Média: <strong>${L.fmt(desc["média"], 4)}</strong> p.p.; mediana: ${L.fmt(desc["mediana"], 4)}.`,
      `Desvio-padrão: <strong>${L.fmt(desc["desvio-padrão"], 4)}</strong>.`,
      `Meses com variação negativa: ${L.fmt(desc["% meses < 0"], 1)}% da amostra.`,
      `Avaliação fora da amostra do P3: alvos de ${L.fmtMes(D.periodos.alvos[0])} a ${L.fmtMes(D.periodos.alvos[1])}.`,
    ], `Fonte das estatísticas: ${D.fontes_contexto.s10_descritivas} (coluna ${D.semana10.descritivas.coluna}).`);
    const mm = D.semana10.media_por_mes;
    graficoBarras("grafico-sazonal", {
      grupos: mm.map((r) => r.mes), series: [{ nome: "média do mês", cor: "#2a78d6", valores: mm.map((r) => r.mean), erro: mm.map((r) => r.ic95) }],
      rotuloY: "variação média (%)", alt: "Média do IPCA por mês do ano, com intervalo de 95%",
      dica: (g) => `<b>${mm[g].mes}</b>média ${L.fmt(mm[g].mean, 4)}% · IC 95% ± ${L.fmt(mm[g].ic95, 4)} · ${mm[g].count} anos`,
    });
    colocar("tabela-descritivas", tabela([{ titulo: "Estatística", campo: "estatistica", texto: true },
      { titulo: D.semana10.descritivas.coluna, campo: "valor", fmt: f4 }], D.semana10.descritivas.linhas,
      { legenda: "Estatísticas descritivas (Semana 10, congelado)" }));
    figuras("figuras-serie", ["fig1", "fig2"]);
  }

  function figuras(id, chaves, comDownload) {
    const alvo = $(id); alvo.innerHTML = "";
    // Etapa 3 (D.figuras) e Fase EXT (D.figuras_ext), cada figura com a sua própria fonte (campo "fonte" de dados.js)
    D.figuras.concat(D.figuras_ext).filter((f) => !chaves || chaves.includes(f.chave)).forEach((f) => {
      const fig = el("figure", {}, [el("img", { src: f.arquivo, alt: f.legenda, loading: "lazy" })]);
      const cap = el("figcaption", { texto: f.legenda + ". " + f.fonte + " " });
      if (comDownload) cap.appendChild(el("a", { href: f.arquivo, download: "", texto: "Baixar PNG" }));
      fig.appendChild(cap);
      alvo.appendChild(fig);
    });
  }

  // ================================================================================ 3. Como uma previsão é feita
  function protocolo() {
    const nOrig = D.alvos.length;
    $("frase-protocolo").innerHTML = `Cada uma das <strong>${nOrig}</strong> previsões por horizonte é feita numa origem m(t) usando só o IPCA publicado até m(t). Um rótulo de treino com mês-base m(s) só entra se <strong>m(s) + h ≤ m(t)</strong>: nenhum dado do futuro chega ao modelo.`;
    opcoes($("lt-h"), D.horizontes, (h) => "h = " + h);
    opcoes($("lt-janela"), D.janelas, nomeJ);
    const faixaO = $("lt-origem");
    faixaO.max = String(nOrig - 1);
    const atualizar = () => {
      const j = $("lt-janela").value, h = Number($("lt-h").value);
      const origens = D.previsoes[j][String(h)].origens;
      const i = Number(faixaO.value);
      const o = origens[i];
      $("lt-origem-texto").textContent = "m(t) = " + L.fmtMes(o);
      faixaO.setAttribute("aria-valuetext", L.fmtMes(o));
      linhaDoTempo(j, h, o);
      parametrosOrigem(j, h, i);
    };
    $("lt-h").onchange = atualizar; $("lt-janela").onchange = atualizar; faixaO.oninput = atualizar;
    $("lt-anterior").onclick = () => { faixaO.value = String(Math.max(0, Number(faixaO.value) - 1)); atualizar(); };
    $("lt-proxima").onclick = () => { faixaO.value = String(Math.min(nOrig - 1, Number(faixaO.value) + 1)); atualizar(); };
    atualizar();
    colocar("tabela-especificacoes", tabela([
      { titulo: "Modelo (Seção 6.4)", campo: (r) => D.nomes[r.modelo], texto: true },
      { titulo: "O que é", campo: (r) => D.descricoes[r.modelo], texto: true },
      { titulo: "Estimação", campo: "estimacao", texto: true },
      { titulo: "Previsão", campo: "previsao", texto: true },
      { titulo: "Escolha de especificação / hiperparâmetros", campo: "selecao", texto: true },
    ], D.especificacoes));
    const p = D.protocolo;
    $("nota-validacao").textContent = `Validação interna do ML (DEC-014): ${p.n_dobras} dobras temporais com blocos de ${p.tamanho_validacao} meses e um intervalo de h − 1 meses descartados entre sub-treino e validação; primeiro sub-treino com pelo menos ${p.min_subtreino} linhas. Janela deslizante: ${p.w_deslizante} meses de dados por origem (DEC-019). Fonte das regras: constantes de src/imecd (protocolo.py, ml.py e econometria.py).`;
  }

  function linhaDoTempo(janela, h, origem) {
    const t = L.janelaTreino(D, janela, h, origem);
    const ini = D.periodos.serie[0], fim = D.periodos.serie[1];
    const W = 960, H = 300, m = { e: 210, d: 20, t: 26, b: 40 };
    const i0 = L.indiceMes(ini), i1 = L.indiceMes(fim);
    const x = (mes) => m.e + (L.indiceMes(mes) - i0) * (W - m.e - m.d) / (i1 - i0 + 1);
    const larg = (a, b) => x(L.somarMeses(b, 1)) - x(a);
    const raiz = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Linha do tempo: origem ${origem}, alvo ${t.alvo}, h = ${h}, janela ${nomeJ(janela)}` });
    svg("title", {}, raiz).textContent = "O que se conhece em cada origem m(t)";
    // futuro desconhecido
    svg("rect", { x: x(L.somarMeses(origem, 1)), y: m.t - 8, width: larg(L.somarMeses(origem, 1), fim), height: H - m.t - m.b + 8,
      fill: "#efe9dc" }, raiz);
    texto(raiz, x(L.somarMeses(origem, 1)) + 6, m.t + 4, "depois de m(t): desconhecido", { "font-size": "12" });
    const faixas = [
      ["IPCA publicado até m(t)", ini, origem, D.cor_observado, ""],
      [`Econometria: ${t.n_econ} meses`, t.econ[0], t.econ[1], D.cores.ar_sazonal, ""],
      [`ML: meses-base m(s) (${t.n_ml} linhas)`, t.ml_base[0], t.ml_base[1], D.cores.ridge, ""],
      ["ML: rótulos em m(s) + h", t.ml_rotulos[0], t.ml_rotulos[1], D.cores.rf, "6 3"],
    ];
    faixas.forEach(([rot, a, b, cor, traco], k) => {
      const yy = m.t + 28 + k * 48;
      texto(raiz, m.e - 10, yy + 5, rot, { "text-anchor": "end", "font-size": "13", fill: "#2b2b2b" });
      svg("rect", { x: x(a), y: yy - 9, width: larg(a, b), height: 18, fill: cor, opacity: traco ? 0.55 : 0.85, stroke: cor,
        "stroke-dasharray": traco, rx: 2 }, raiz);
      texto(raiz, x(a), yy + 24, L.fmtMes(a), { "font-size": "11" });
      texto(raiz, x(L.somarMeses(b, 1)), yy + 24, L.fmtMes(b), { "font-size": "11", "text-anchor": "end" });
    });
    // origem e alvo
    svg("line", { x1: x(L.somarMeses(origem, 1)), x2: x(L.somarMeses(origem, 1)), y1: m.t - 8, y2: H - m.b, stroke: "#b5532f", "stroke-width": 2 }, raiz);
    texto(raiz, x(L.somarMeses(origem, 1)) - 4, H - m.b + 16, "m(t) = " + L.fmtMes(origem), { "text-anchor": "end", fill: "#b5532f", "font-weight": "600" });
    const xa = x(t.alvo) + larg(t.alvo, t.alvo) / 2;
    svg("circle", { cx: xa, cy: H - m.b - 6, r: 6, fill: "#fffdf8", stroke: "#b5532f", "stroke-width": 2.5 }, raiz);
    texto(raiz, xa + 8, H - m.b + 16, "alvo " + L.fmtMes(t.alvo), { fill: "#b5532f", "font-weight": "600" });
    // eixo de anos
    for (let a = Number(ini.slice(0, 4)); a <= Number(fim.slice(0, 4)); a += 4) {
      const mes = a + "-01";
      texto(raiz, x(mes), H - 4, String(a), { "text-anchor": "middle", "font-size": "11" });
    }
    colocar("linha-do-tempo", raiz);
    leitura("leitura-origem", "Nesta origem", [
      `Origem <strong>m(t) = ${L.fmtMes(origem)}</strong>; alvo <strong>${L.fmtMes(t.alvo)}</strong> (h = ${h}; ${t.meses_ate_alvo} ${t.meses_ate_alvo === 1 ? "mês" : "meses"} à frente).`,
      `ML (Ridge e Random Forest): <strong>${t.n_ml}</strong> linhas de treino, meses-base de ${L.fmtMes(t.ml_base[0])} a ${L.fmtMes(t.ml_base[1])}; o rótulo mais recente é ${L.fmtMes(t.ml_rotulos[1])} = m(t).`,
      `Econometria (AR-sazonal e SARIMA): <strong>${t.n_econ}</strong> meses, de ${L.fmtMes(t.econ[0])} a ${L.fmtMes(t.econ[1])}.`,
      `Validação interna: ${t.gap_validacao} ${t.gap_validacao === 1 ? "mês descartado" : "meses descartados"} (h − 1) entre o sub-treino e cada bloco de validação.`,
      `Regra m(s) + h ≤ m(t): <strong>${t.regra_respeitada ? "respeitada" : "VIOLADA"}</strong>.`,
    ]);
  }

  function legivelParametros(json) {
    let p;
    try { p = JSON.parse(json); } catch (e) { return json; }
    const partes = Object.entries(p).map(([k, v]) => {
      if (typeof v === "number") return `${k} = ${L.fmt(v, Number.isInteger(v) ? 0 : 3)}`;
      if (typeof v === "boolean") return `${k} = ${v ? "sim" : "não"}`;
      if (Array.isArray(v)) return `${k} = (${v.join(",")})`;
      return `${k} = ${v}`;
    });
    return partes.length ? partes.join("; ") : "sem parâmetros";
  }

  function parametrosOrigem(janela, h, i) {
    const bloco = D.previsoes[janela][String(h)];
    colocar("tabela-parametros-origem", tabela([
      { titulo: "Modelo", campo: (m) => D.nomes[m], texto: true },
      { titulo: "Tamanho do treino", campo: (m) => bloco.modelos[m].n_treino[i] },
      { titulo: "Escolhas nesta origem (gravadas em e3_previsoes.csv)", campo: (m) => legivelParametros(bloco.modelos[m].parametros[i]), texto: true },
    ], D.modelos));
  }

  // ================================================================================ 4. Previsões
  function previsoes() {
    opcoes($("prev-h"), D.horizontes, (h) => "h = " + h);
    opcoes($("prev-janela"), D.janelas, nomeJ);
    const grupo = $("prev-modelos");
    [...grupo.querySelectorAll("label")].forEach((l) => l.remove());
    const padrao = ["ar_sazonal", "ridge", "rf"];
    D.modelos.forEach((m) => {
      const cb = el("input", { type: "checkbox", value: m });
      cb.checked = padrao.includes(m);
      const lab = el("label", {}, [cb, el("span", { class: "marcador", style: `background:${D.cores[m]}` }), nomeC(m)]);
      grupo.appendChild(lab);
    });
    const desenhar = () => {
      const h = Number($("prev-h").value), j = $("prev-janela").value;
      let sel = [...grupo.querySelectorAll("input:checked")].map((c) => c.value);
      if (!sel.length) sel = ["ar_sazonal"];
      const dados = Object.fromEntries(sel.map((m) => [m, L.seriePrevisao(D, j, h, m)]));
      const alvos = D.alvos;
      const marcaX = (i) => alvos[i].endsWith("-01");
      const rotX = alvos.map((a) => a.slice(0, 4));
      const dica = (i) => `<b>${L.fmtMes(alvos[i])}</b>observado ${L.fmt(D.observado[i], 2)}%` +
        sel.map((m) => `<br><span style="color:${D.cores[m]}">■</span> ${esc(nomeC(m))}: previsto ${L.fmt(dados[m][i].previsto, 3)} · erro ${L.fmt(dados[m][i].erro, 3)}`).join("");
      graficoLinhas("grafico-previsoes", {
        rotulosX: rotX, marcasX: marcaX, rotuloY: "% ao mês", dica: dica, referencia: 0,
        alt: `Observado e previsto, h = ${h}, janela ${nomeJ(j)}`,
        series: [{ nome: "Observado", cor: D.cor_observado, valores: D.observado, largura: 2.2 }]
          .concat(sel.map((m) => ({ nome: nomeC(m), cor: D.cores[m], valores: dados[m].map((l) => l.previsto), traco: TRACO[m] }))),
      });
      graficoLinhas("grafico-erros", {
        rotulosX: rotX, marcasX: marcaX, rotuloY: "erro (obs. − prev.)", dica: dica, referencia: 0, altura: 240,
        alt: `Erro de previsão ao longo do tempo, h = ${h}, janela ${nomeJ(j)}`,
        series: sel.map((m) => ({ nome: nomeC(m), cor: D.cores[m], valores: dados[m].map((l) => l.erro), traco: TRACO[m] })),
      });
      let pior = { v: 0 };
      sel.forEach((m) => dados[m].forEach((l, i) => { if (Math.abs(l.erro) > Math.abs(pior.v)) pior = { v: l.erro, m: m, i: i }; }));
      $("frase-previsoes").innerHTML = `Previsões de <strong>${alvos.length}</strong> meses-alvo com h = ${h} na janela ${nomeJ(j)}. Entre os modelos marcados, o maior erro absoluto foi em <strong>${L.fmtMes(alvos[pior.i])}</strong> (${esc(nomeC(pior.m))}: ${L.fmt(pior.v, 3)} p.p.).`;
      leitura("leitura-previsoes", "Números-chave (recorte completo)", sel.map((m) =>
        `<span style="color:${D.cores[m]}">■</span> ${esc(nomeC(m))}: RMSE <strong>${f4(L.metrica(D, j, h, "completo", m, "RMSE"))}</strong>, MAE ${f4(L.metrica(D, j, h, "completo", m, "MAE"))}, viés ${f4(L.metrica(D, j, h, "completo", m, "vies"))}`),
        "Erro = observado − previsto: positivo quando o modelo previu abaixo do que aconteceu.");
      const linhas = alvos.map((a, i) => Object.assign({ alvo: a, origem: D.previsoes[j][String(h)].origens[i], observado: D.observado[i] },
        ...sel.map((m) => ({ ["p_" + m]: dados[m][i].previsto, ["e_" + m]: dados[m][i].erro }))));
      colocar("tabela-previsoes", tabela([{ titulo: "Origem m(t)", campo: "origem" }, { titulo: "Alvo", campo: "alvo" },
        { titulo: "Observado", campo: "observado", fmt: (v) => L.fmt(v, 2) }].concat(sel.flatMap((m) => [
        { titulo: nomeC(m) + " — previsto", campo: "p_" + m, fmt: f4 }, { titulo: nomeC(m) + " — erro", campo: "e_" + m, fmt: f4 }])), linhas));
    };
    ["prev-h", "prev-janela"].forEach((id) => { $(id).onchange = desenhar; });
    grupo.onchange = desenhar;
    desenhar();
  }

  // ================================================================================ 5. Placar
  function placar() {
    opcoes($("placar-h"), D.horizontes, (h) => "h = " + h);
    opcoes($("placar-janela"), D.janelas, nomeJ);
    opcoes($("placar-recorte"), D.recortes, (r) => L.nomeRecorte(D, r));
    const desenhar = () => {
      const h = Number($("placar-h").value), j = $("placar-janela").value, rec = $("placar-recorte").value;
      const linhas = L.linhasPlacar(D, j, h, rec);
      const diverge = (l) => (l.RMSE_rel_ar - 1) * (l.MAE_rel_ar - 1) < 0;
      colocar("tabela-placar", tabela([
        { titulo: "Modelo (Seção 6.4)", campo: "nome", texto: true }, { titulo: "N", campo: "N" },
        { titulo: "MAE (p.p.)", campo: "MAE", fmt: f4 }, { titulo: "RMSE (p.p.)", campo: "RMSE", fmt: f4 },
        { titulo: "RMSE / AR-sazonal", campo: "RMSE_rel_ar", fmt: f3 }, { titulo: "MAE / AR-sazonal", campo: "MAE_rel_ar", fmt: f3 },
        { titulo: "Viés (obs. − prev.)", campo: "vies", fmt: f4 },
        { titulo: "MAE e RMSE", campo: (l) => (l.codigo === "ar_sazonal" ? "referência" : diverge(l) ? "divergem: relatar os dois" : "mesma direção"), texto: true },
      ], linhas, { legenda: `Janela ${nomeJ(j)}, h = ${h}, recorte ${L.nomeRecorte(D, rec)}`, destaque: (l) => ML.includes(l.codigo) }));
      const ml = linhas.filter((l) => ML.includes(l.codigo));
      $("frase-placar").innerHTML = `Neste recorte, a razão RMSE ao AR-sazonal é <strong>${f3(ml[0].RMSE_rel_ar)}</strong> na Ridge e <strong>${f3(ml[1].RMSE_rel_ar)}</strong> no Random Forest` +
        (ml.some(diverge) ? "; em pelo menos um deles MAE e RMSE apontam em direções opostas, e as duas métricas são relatadas sem eleger vencedor." : ".") +
        " Diferenças pontuais não bastam: a seção 6 diz se são significativas.";
      graficoLinhas("grafico-rmse-h", {
        rotulosX: D.horizontes.map((x) => "h = " + x), pontos: true, rotuloY: "RMSE (p.p.)",
        alt: `RMSE por horizonte, janela ${nomeJ(j)}, recorte ${L.nomeRecorte(D, rec)}`,
        series: D.modelos.map((m) => ({ nome: nomeC(m), cor: D.cores[m], traco: TRACO[m],
          valores: D.horizontes.map((x) => L.metrica(D, j, x, rec, m, "RMSE")) })),
        dica: (i) => `<b>h = ${D.horizontes[i]}</b>` + D.modelos.map((m) => `<span style="color:${D.cores[m]}">■</span> ${esc(nomeC(m))}: ${f4(L.metrica(D, j, D.horizontes[i], rec, m, "RMSE"))}`).join("<br>"),
      });
      const porH = D.horizontes.map((x) => L.faixa(ML.map((m) => L.metrica(D, j, x, rec, m, "RMSE_rel_ar"))));
      leitura("leitura-placar", "O que este gráfico mostra", [
        "RMSE de cada modelo por horizonte, na janela e no recorte escolhidos (um único eixo, em p.p.).",
        "Razão RMSE de Ridge e Random Forest ao AR-sazonal por h: " + D.horizontes.map((x, k) => `h = ${x}: ${f3(porH[k][0])}–${f3(porH[k][1])}`).join("; ") + ".",
      ], "Fonte: results/tables/e3_t01_metricas.csv.");
    };
    ["placar-h", "placar-janela", "placar-recorte"].forEach((id) => { $(id).onchange = desenhar; });
    desenhar();
  }

  // ================================================================================ 6. Significância
  function significancia() {
    regraDec016("regra-dec016-b");
    const v = L.contarVereditos(D);
    const prim = D.dm.filter((r) => r.familia === "primaria");
    const [pmin, pmax] = L.faixa(prim.map((r) => r.p_holm));
    $("frase-significancia").innerHTML = `Nos <strong>${v.total}</strong> pares da família primária, o p-valor do DM principal ajustado por Holm ficou entre <strong>${f3(pmin)}</strong> e <strong>${f3(pmax)}</strong>` +
      (v.sem === v.total ? `: em todos, o veredito literal da DEC-016 é “${esc(SEM)}”.` : `; ${v.sem} pares têm o veredito “${esc(SEM)}”.`);
    const ver = (r) => D.veredito_dec016.find((x) => x.janela === r.janela && x.h === r.h && x.modelo === r.modelo_A);
    colocar("tabela-primaria", tabela([
      { titulo: "Janela", campo: (r) => nomeJ(r.janela), texto: true }, { titulo: "h", campo: "h" },
      { titulo: "Modelo", campo: (r) => nomeC(r.modelo_A), texto: true },
      { titulo: "RMSE / AR-sazonal", campo: (r) => ver(r).RMSE_rel_ar, fmt: f3 }, { titulo: "MAE / AR-sazonal", campo: (r) => ver(r).MAE_rel_ar, fmt: f3 },
      { titulo: "Δ perda (e²ML − e²AR)", campo: "delta_perda", fmt: f4 }, { titulo: "DM-HLN", campo: "dm_hln", fmt: f3 },
      { titulo: "p principal", campo: "p_principal", fmt: fp }, { titulo: "p de Holm", campo: "p_holm", fmt: fp },
      { titulo: "Veredito (DEC-016)", campo: (r) => L.vereditoDec016(D, r.janela, r.h, r.modelo_A), texto: true,
        classe: (r) => (L.vereditoDec016(D, r.janela, r.h, r.modelo_A) === SEM ? "sem-evidencia" : "") },
      { titulo: "MAE e RMSE", campo: (r) => (ver(r).mae_rmse_divergem ? "divergem: relatar os dois" : "mesma direção"), texto: true },
    ], prim, { legenda: "Família primária, recorte completo (Holm dentro de cada janela e horizonte)" }));
    opcoes($("sec-janela"), D.janelas, nomeJ);
    opcoes($("sec-h"), D.horizontes, (h) => "h = " + h);
    const sec = () => {
      const j = $("sec-janela").value, h = Number($("sec-h").value);
      colocar("tabela-secundaria", tabela([
        { titulo: "Modelo A", campo: "nome_A", texto: true }, { titulo: "Modelo B", campo: "nome_B", texto: true },
        { titulo: "Δ perda (e²A − e²B)", campo: "delta_perda", fmt: f4 }, { titulo: "p principal", campo: "p_principal", fmt: fp },
        { titulo: "p de Holm", campo: "p_holm", fmt: fp },
        { titulo: "Leitura", texto: true, campo: (r) => (r.p_holm === null ? "não aplicável (previsões idênticas; DEC-018)"
          : r.p_holm < NIVEL ? (r.delta_perda < 0 ? `perda de ${r.nome_A} menor que a de ${r.nome_B} (p de Holm < ${L.fmt(NIVEL, 2)})`
            : `perda de ${r.nome_A} maior que a de ${r.nome_B} (p de Holm < ${L.fmt(NIVEL, 2)})`) : SEM) },
      ], L.linhasDM(D, j, h, "secundaria"), { legenda: `Família secundária: janela ${nomeJ(j)}, h = ${h}` }));
    };
    $("sec-janela").onchange = sec; $("sec-h").onchange = sec; sec();
    colocar("tabela-sensibilidades", tabela([
      { titulo: "Janela", campo: (r) => nomeJ(r.janela), texto: true }, { titulo: "h", campo: "h" },
      { titulo: "Modelo", campo: (r) => nomeC(r.modelo_A), texto: true },
      { titulo: "p principal", campo: "p_principal", fmt: fp }, { titulo: "p Bartlett (h − 1)", campo: "p_bartlett_hm1", fmt: fp },
      { titulo: "p Newey-West", campo: "p_nw4", fmt: fp }, { titulo: "p perda absoluta", campo: "p_perda_absoluta", fmt: fp },
      { titulo: "Fallback de variância", campo: (r) => (r.variancia_fallback ? "sim" : "não") },
    ], prim, { destaque: (r) => r.p_perda_absoluta !== null && r.p_perda_absoluta < NIVEL }));
    const casos = L.casosPerdaAbsoluta(D);
    const nota = $("nota-sensibilidade"); nota.innerHTML = "";
    nota.appendChild(el("p", { texto: "As sensibilidades mudam o estimador da variância (Bartlett com h − 1 defasagens, Newey-West) ou a perda (absoluta, ligada ao MAE) e não entram no critério de decisão. O veredito segue a DEC-016 completa, que exige as duas condições ao mesmo tempo e trata a divergência entre MAE e RMSE:" }));
    const regraSens = el("div", { class: "regra", id: "regra-dec016-sensibilidade", "aria-label": "Texto literal da DEC-016" });
    nota.appendChild(regraSens);
    regraDec016("regra-dec016-sensibilidade");
    casos.forEach((r) => nota.appendChild(el("p", { html:
      `<strong>Caso destacado:</strong> janela ${nomeJ(r.janela)}, h = ${r.h}, ${esc(nomeC(r.modelo_A))} × AR-sazonal: p da perda absoluta = <strong>${fp(r.p_perda_absoluta)}</strong> (abaixo de ${L.fmt(NIVEL, 2)}), enquanto o DM principal com Holm dá ${fp(r.p_holm)}. O veredito continua “${esc(r.veredito)}”: a perda absoluta é só sensibilidade, e o valor extremo vem do estimador de variância sem ponderação usado nesse teste, não de uma mudança no critério.` })));
  }

  // ================================================================================ 7. Diagnósticos
  function diagnosticos() {
    $("frase-diagnosticos").textContent = "Estes diagnósticos descrevem padrões dos erros e dos modelos ajustados. Nenhum deles estabelece causa nem muda o veredito da DEC-016.";
    opcoes($("diag-janela"), D.janelas, nomeJ);
    opcoes($("diag-h"), D.horizontes, (h) => "h = " + h);
    const atributos = D.coef_ridge.atributos;
    opcoes($("coef-atributo"), atributos, null, atributos[0]);
    const desenhar = () => {
      const j = $("diag-janela").value, h = Number($("diag-h").value);
      vies(j, h); extrapolacao(j); coeficientes(j, h);
      const origens = Object.keys(D.importancia_rf.dados[j][String(h)]);
      const atual = $("imp-origem").value;
      opcoes($("imp-origem"), origens, L.fmtMes, origens.includes(atual) ? atual : origens[0]);
      importancia(j, h, $("imp-origem").value);
    };
    $("diag-janela").onchange = desenhar; $("diag-h").onchange = desenhar;
    $("coef-atributo").onchange = () => coeficientes($("diag-janela").value, Number($("diag-h").value));
    $("imp-origem").onchange = () => importancia($("diag-janela").value, Number($("diag-h").value), $("imp-origem").value);
    desenhar();
    const t07 = D.ar_amostra_ml;
    colocar("tabela-t07", tabela([
      { titulo: "Recorte", campo: (r) => L.nomeRecorte(D, r.recorte), texto: true },
      { titulo: "Modelo", campo: (r) => (r.modelo in D.nomes ? nomeC(r.modelo) : "AR-sazonal desde " + L.fmtMes(D.protocolo.primeira_linha_ml)), texto: true },
      { titulo: "N", campo: "N" }, { titulo: "MAE", campo: "MAE", fmt: f4 }, { titulo: "RMSE", campo: "RMSE", fmt: f4 },
      { titulo: "RMSE / AR desde o início do ML", campo: "RMSE_rel_ar_ml", fmt: f3 }, { titulo: "p de Holm", campo: "p_holm", fmt: fp },
    ], t07.filter((r) => r.recorte === "completo"), { legenda: `Janela ${nomeJ(t07[0].janela)}, h = ${t07[0].h} (e3_t07, sensibilidade opcional)` }));
    colocar("tabela-log-sarima", tabela([
      { titulo: "Protocolo", campo: "protocolo" }, { titulo: "Janela", campo: (r) => nomeJ(r.janela), texto: true }, { titulo: "h", campo: "h" },
      { titulo: "Fallbacks", campo: "n_fallbacks" }, { titulo: "Ajustes sem convergência", campo: "n_nao_convergidas" },
      { titulo: "Avisos de convergência", campo: "n_avisos_convergencia" },
    ], D.log_sarima));
  }

  function vies(j, h) {
    const recs = D.recortes.filter((r) => r !== "completo" && r !== "sem_2020_2022");
    const mods = ["ar_sazonal", "sarima", "ridge", "rf"];
    const val = (rec, m) => D.vies_regime.find((r) => r.janela === j && r.h === h && r.recorte === rec && r.modelo === m).vies;
    graficoLinhas("grafico-vies", {
      rotulosX: recs.map((r) => L.nomeRecorte(D, r)), pontos: true, referencia: 0, rotuloY: "viés (p.p.)",
      alt: `Viés por regime, janela ${nomeJ(j)}, h = ${h}`,
      series: mods.map((m) => ({ nome: nomeC(m), cor: D.cores[m], traco: TRACO[m], valores: recs.map((r) => val(r, m)) })),
      dica: (i) => `<b>${L.nomeRecorte(D, recs[i])}</b>` + mods.map((m) => `<span style="color:${D.cores[m]}">■</span> ${esc(nomeC(m))}: ${f4(val(recs[i], m))}`).join("<br>"),
    });
    const sinais = recs.map((r) => { const s = mods.map((m) => Math.sign(val(r, m))); return s.every((x) => x === s[0]) ? (s[0] > 0 ? "positivo" : "negativo") : "misto"; });
    let maior = { v: 0 };
    recs.forEach((r) => mods.forEach((m) => { const x = val(r, m); if (Math.abs(x) > Math.abs(maior.v)) maior = { v: x, r: r, m: m }; }));
    leitura("leitura-vies", "Leitura", [
      "Viés = média de observado − previsto: positivo quando os modelos subestimaram a inflação no período.",
      "Sinal comum aos " + mods.length + " modelos por triênio: " + recs.map((r, k) => `${L.nomeRecorte(D, r)}: ${sinais[k]}`).join("; ") + ".",
      `Viés de maior magnitude: ${f4(maior.v)} p.p. (${esc(nomeC(maior.m))}, ${L.nomeRecorte(D, maior.r)}).`,
    ], "Fonte: results/tables/e3_t03_vies_regime.csv. Descreve o erro médio por regime; não identifica a causa.");
  }

  function extrapolacao(j) {
    const t = D.extrapolacao_rf.filter((r) => r.janela === j);
    const v = (h, m, fora, campo) => { const r = t.find((x) => x.h === h && x.modelo === m && x.fora_intervalo_treino === fora); return r ? r[campo] : null; };
    graficoBarras("grafico-extrap", {
      grupos: D.horizontes.map((h) => "h = " + h), subrotulos: D.horizontes.map((h) => `fora: ${v(h, "rf", true, "N")} meses`),
      rotuloY: "RMSE (p.p.)", alt: `RMSE dentro e fora do intervalo do treino, janela ${nomeJ(j)}`,
      series: [
        { nome: "AR-sazonal, dentro", cor: D.cores.ar_sazonal, valores: D.horizontes.map((h) => v(h, "ar_sazonal", false, "RMSE")) },
        { nome: "Random Forest, dentro", cor: D.cores.rf, valores: D.horizontes.map((h) => v(h, "rf", false, "RMSE")) },
        { nome: "AR-sazonal, fora (hachurado)", cor: D.cores.ar_sazonal, vazado: true, valores: D.horizontes.map((h) => v(h, "ar_sazonal", true, "RMSE")) },
        { nome: "Random Forest, fora (hachurado)", cor: D.cores.rf, vazado: true, valores: D.horizontes.map((h) => v(h, "rf", true, "RMSE")) },
      ],
      dica: (g, s) => { const h = D.horizontes[g], fora = s >= 2, m = s % 2 ? "rf" : "ar_sazonal";
        return `<b>h = ${h}, ${fora ? "fora" : "dentro"} do intervalo</b>${esc(nomeC(m))}: RMSE ${f4(v(h, m, fora, "RMSE"))} · N = ${v(h, m, fora, "N")}`; },
    });
    const [fa, fb] = L.faixa(D.horizontes.map((h) => v(h, "rf", true, "RMSE_rel_ar")));
    const [da, db] = L.faixa(D.horizontes.map((h) => v(h, "rf", false, "RMSE_rel_ar")));
    const [na, nb] = L.faixa(D.horizontes.map((h) => v(h, "rf", true, "N")));
    leitura("leitura-extrap", "Leitura", [
      `"Fora" = mês em que o observado saiu do intervalo [mín., máx.] dos rótulos de treino do ML naquela origem: ${na} a ${nb} de ${D.alvos.length} meses por horizonte.`,
      `RMSE do Random Forest ÷ RMSE do AR-sazonal: <strong>${f3(fa)}</strong> a <strong>${f3(fb)}</strong> fora do intervalo; ${f3(da)} a ${f3(db)} dentro.`,
      "Compatível com a dificuldade de árvores em prever fora do intervalo visto no treino, mas é descritivo: poucos meses e nenhum teste formal.",
    ], "Fonte: results/tables/e3_t06_extrapolacao_rf.csv.");
  }

  function coeficientes(j, h) {
    const blocos = D.coef_ridge.dados[j][String(h)];
    const origens = Object.keys(blocos);
    const atr = $("coef-atributo").value, k = D.coef_ridge.atributos.indexOf(atr);
    const vals = origens.map((o) => blocos[o].coeficiente_padronizado[k]);
    graficoLinhas("grafico-coef", {
      rotulosX: origens.map((o) => o.slice(0, 4)), pontos: true, referencia: 0, rotuloY: "coeficiente padronizado",
      alt: `Coeficiente padronizado da Ridge para ${atr}, janela ${nomeJ(j)}, h = ${h}`,
      series: [{ nome: "Ridge — " + atr, cor: D.cores.ridge, valores: vals }],
      dica: (i) => `<b>origem ${L.fmtMes(origens[i])}</b>${esc(atr)}: ${f4(vals[i])}<br>α = ${fc(blocos[origens[i]].alpha)} · treino ${blocos[origens[i]].n_treino} linhas`,
    });
    const [amin, amax] = L.faixa(origens.map((o) => blocos[o].alpha));
    const pos = vals.filter((x) => x > 0).length;
    leitura("leitura-coef", "Leitura", [
      `${esc(atr)}: coeficiente positivo em <strong>${pos}</strong> de ${vals.length} origens de janeiro.`,
      `α escolhido pela validação interna nessas origens: de ${fc(amin)} a ${fc(amax)}.`,
      "Coeficientes padronizados descrevem o ajuste no treino de cada origem; não são efeitos causais.",
    ], "Fonte: results/tables/e3_t04_coef_ridge.csv.");
  }

  function importancia(j, h, origem) {
    const reg = D.importancia_rf.dados[j][String(h)][origem];
    const ordem = D.importancia_rf.atributos.map((a, i) => i).sort((a, b) => reg.importancia_media[b] - reg.importancia_media[a]);
    graficoBarrasH("grafico-importancia", {
      rotulos: ordem.map((i) => D.importancia_rf.atributos[i]), valores: ordem.map((i) => reg.importancia_media[i]),
      erro: ordem.map((i) => reg.importancia_dp[i]), cor: D.cores.rf, rotuloX: "aumento do EQM no treino ao embaralhar o atributo (p.p.²)",
      alt: `Importância por permutação do Random Forest, janela ${nomeJ(j)}, h = ${h}, origem ${origem}`,
    });
    leitura("leitura-importancia", "Leitura", [
      "Mais importantes nesta origem: " + ordem.slice(0, 3).map((i) => `<strong>${esc(D.importancia_rf.atributos[i])}</strong> (${L.fmt(reg.importancia_media[i], 4)})`).join(", ") + ".",
      `Calculada só no treino da origem (${reg.n_treino} linhas; ${reg.n_estimators} árvores; ${reg.n_repeats} permutações por atributo), nunca no mês de teste.`,
      "É importância dentro do treino, não poder preditivo fora da amostra.",
    ], "Fonte: results/tables/e3_t05_importancia_rf.csv.");
  }

  // ================================================================================ 8. Âncora
  function ancora() {
    const c = L.compararAncora(D);
    const hA = D.ancora_metricas[0].h;
    const iguais = c.linhas.every((l) => f4(l.mae_p3) === f4(l.mae_s10) && f4(l.rmse_p3) === f4(l.rmse_s10));
    $("frase-ancora").innerHTML = `A âncora repete h = ${hA} com alvos de ${L.fmtMes(D.periodos.ancora[0])} a ${L.fmtMes(D.periodos.ancora[1])} (N = ${D.ancora_n}), o desenho da Semana 10. ` +
      (iguais ? `Nos ${c.linhas.length} modelos comuns, MAE e RMSE da âncora <strong>coincidem</strong> com os da Semana 10 nas casas decimais publicadas.`
        : `Nos ${c.linhas.length} modelos comuns, a maior diferença absoluta de MAE ou RMSE é ${L.fmt(c.maior_diferenca, 5)} p.p.`) +
      ` ${esc(D.semana10.rotulo)}.`;
    const linhas = D.modelos.map((m) => {
      const p3 = D.ancora_metricas.find((x) => x.modelo === m);
      const s10 = c.linhas.find((l) => l.codigo === m);
      return { m: m, mae: p3.MAE, rmse: p3.RMSE, mae10: s10 ? s10.mae_s10 : null, rmse10: s10 ? s10.rmse_s10 : null,
        igual: s10 ? (f4(p3.MAE) === f4(s10.mae_s10) && f4(p3.RMSE) === f4(s10.rmse_s10) ? "sim" : "não") : "modelo novo no P3" };
    });
    colocar("tabela-ancora-metricas", tabela([
      { titulo: "Modelo", campo: (l) => D.nomes[l.m], texto: true },
      { titulo: "MAE — âncora P3", campo: "mae", fmt: f4 }, { titulo: "MAE — Semana 10", campo: "mae10", fmt: f4 },
      { titulo: "RMSE — âncora P3", campo: "rmse", fmt: f4 }, { titulo: "RMSE — Semana 10", campo: "rmse10", fmt: f4 },
      { titulo: "Iguais nas casas publicadas?", campo: "igual", texto: true },
    ], linhas, { legenda: "Fontes: results/tables/e3_t01_ancora_h1.csv e " + D.fontes_contexto.s10_metricas }));
    const codigo = (nome) => ({ "Ingênuo": "ingenuo", "ARIMA": "ar_sazonal", "Ridge": "ridge", "Random Forest": "rf" }[nome]);
    const dmLinhas = D.ancora_dm.map((r) => {
      const s = D.semana10.dm.find((x) => codigo(x["modelo A"]) === r.modelo_A && codigo(x["modelo B"]) === r.modelo_B);
      return Object.assign({}, r, { p10: s ? s["p-valor (bilateral)"] : null });
    });
    colocar("tabela-ancora-dm", tabela([
      { titulo: "Família", campo: (r) => NOMES_FAMILIA[r.familia], texto: true },
      { titulo: "Modelo A", campo: (r) => nomeC(r.modelo_A), texto: true }, { titulo: "Modelo B", campo: (r) => nomeC(r.modelo_B), texto: true },
      { titulo: "p principal — âncora P3", campo: "p_principal", fmt: fp4 }, { titulo: "p — Semana 10", campo: "p10", fmt: fp4 },
      { titulo: "p de Holm — âncora P3", campo: "p_holm", fmt: fp4 },
      { titulo: "p Bartlett — âncora", campo: "p_bartlett_hm1", fmt: fp4 }, { titulo: "p Newey-West — âncora", campo: "p_nw4", fmt: fp4 },
    ], dmLinhas, { legenda: "Fontes: results/tables/e3_t02_ancora_h1.csv e " + D.fontes_contexto.s10_dm }));
    leitura("leitura-ancora", "Por que a âncora existe e o que muda em relação à Semana 10", [
      "A âncora usa os mesmos alvos e a mesma validação interna da Semana 10, para mostrar que o código novo reproduz a Etapa 2; o resultado principal do P3 usa alvos comuns a todos os horizontes.",
      "Entram modelos que não existiam na Semana 10 (Média de 12 meses, Sazonal e SARIMA) e, por isso, as famílias de comparação e o ajuste de Holm têm mais pares.",
      "As sensibilidades do DM no P3 usam o divisor T nas autocovariâncias (DEC-018); a Semana 10 usou T − k. O DM principal em h = " + hA + " não depende disso; as colunas de sensibilidade podem diferir.",
    ]);
  }

  // ================================================================================ 9. Extensão: Focus e variáveis exógenas (DEC-031)
  // Cores das figuras ext_f01/ext_f02 (D.ext_cores, exportadas do gerador das figuras) e tracejados que separam as séries
  const TRACO_EXT = { G1: "", G2: "5 3", focus: "1 4", arx: "", ridge: "5 3" };
  function variaveisEconomicas() {
    const R = D.ext_resumo, T = D.ext_textos, C = D.ext_cores;
    const fonteT02 = D.fontes_ext.ext_t02, fonteT03 = D.fontes_ext.ext_t03;
    // Alertas obrigatórios antes de qualquer número: texto literal de ext_t03 e, abaixo, a explicação aprovada.
    const caixa = $("alertas-ext"); caixa.innerHTML = "";
    caixa.appendChild(el("p", { class: "sobre", texto: "Alertas obrigatórios" }));
    T.alertas.forEach((a) => caixa.appendChild(el("p", { texto: a.literal })));
    caixa.appendChild(el("p", { html: "<strong>" + esc(T.prefixo_simples) + "</strong>" }));
    T.alertas.forEach((a) => caixa.appendChild(el("p", { texto: a.simples })));

    const conjuntos = [...new Set(D.ext_metricas.map((r) => r.conjunto))].filter((c) => c !== "Focus");
    $("frase-ext").innerHTML = `O protocolo P3 usava só a história do IPCA. A extensão, registrada antes de qualquer código de modelagem (DEC-026, DEC-029 e DEC-030), compara ${conjuntos.length} conjuntos de informação: <strong>G0</strong> (só IPCA), <strong>G1</strong> (os ${D.coef_ridge.atributos.length} atributos do P3 mais a mediana Focus do mês-alvo) e <strong>G2</strong> (G1 mais variáveis exógenas em transformação estacionária: Selic, câmbio, IBC-Br e EPU). Em G1 e G2, os modelos são o ARX-sazonal, a Ridge, o LASSO e o Random Forest. O veredito segue a DEC-016, e toda razão é A/B, com o modelo A no numerador e o modelo B no denominador. ${alertasExt()}`;
    const fam = (f) => R.por_familia.find((x) => x.familia === f);
    const grade = $("cartoes-ext"); grade.innerHTML = "";
    [["Pares comparados", L.fmtInt(R.n_pares), R.por_familia.map((f) => f.familia).join(" e ")],
      ["Com veredito (DEC-016)", L.fmtInt(R.n_vereditos), `nos demais: ${SEM}`],
      ["Família extensao", `${fam("extensao").n_vereditos} de ${fam("extensao").n_pares}`, "pares com veredito"],
      ["Família extensao_secundaria", `${fam("extensao_secundaria").n_vereditos} de ${fam("extensao_secundaria").n_pares}`, "pares com veredito"],
    ].forEach(([r, n, d]) => grade.appendChild(el("div", { class: "c3 cartao" }, [
      el("p", { class: "rotulo", texto: r }), el("p", { class: "numero", texto: n }), el("p", { class: "nota", texto: d })])));

    // Gráfico 1: razão RMSE ARX (G1, G2) / AR-sazonal (G0) por h, com a linha de referência em 1
    const CONJ = ["G1", "G2"];
    opcoes($("ext-razao-janela"), D.janelas, nomeJ);
    const desenharRazao = () => {
      const j = $("ext-razao-janela").value;
      const par = (h, c) => L.parExt(D, j, h, "arx", c, "ar_sazonal", "G0");
      graficoLinhas("grafico-ext-razao", {
        rotulosX: D.horizontes.map((h) => "h = " + h), pontos: true, rotuloY: "Razão RMSE ARX / AR-sazonal (G0)",
        referencia: 1, nomeReferencia: T.referencia_razao,
        alt: `Razão RMSE ARX / AR-sazonal (G0) por horizonte, G1 e G2, janela ${nomeJ(j)}`,
        series: CONJ.map((c) => ({ nome: L.nomeExt(D, "arx", c) + " / AR-sazonal (G0)", cor: C.razao[c], traco: TRACO_EXT[c],
          valores: D.horizontes.map((h) => par(h, c).razao_rmse) })),
        dica: (i) => `<b>h = ${D.horizontes[i]}</b>` + CONJ.map((c) => { const p = par(D.horizontes[i], c);
          return `<br><span style="color:${C.razao[c]}">■</span> ${esc(L.nomeExt(D, "arx", c))}: razão RMSE ${f3(p.razao_rmse)} · p de Holm ${fp(p.p_holm)} · ${esc(p.veredito)}`; }).join(""),
      });
    };
    $("ext-razao-janela").onchange = desenharRazao; desenharRazao();
    const arx = R.arx_x_ar_sazonal, semH = L.horizontesFora(D, arx), ml = R.ml_x_arx_mesmo_conjunto;
    const todosMenoresArx = arx.every((g) => g.max < 1);
    const mlTodosArx = ml.n_vereditos_razao_acima_de_1 === ml.n_vereditos;
    leitura("leitura-ext-razao", "O que este gráfico mostra", [
      `Pela DEC-016, <strong>${R.n_vereditos}</strong> dos <strong>${R.n_pares}</strong> pares da extensão tiveram veredito; nos demais, ${esc(SEM)}.`,
      "ARX (G1 e G2) / AR-sazonal (G0) com veredito: " + arx.map((g) => `h = ${g.h}, ${g.n} pares, razão RMSE de <strong>${f3(g.min)}</strong> a <strong>${f3(g.max)}</strong>`).join("; ") +
        (todosMenoresArx ? " (RMSE menor do ARX)" : "") + `. Em h = ${L.juntarLista(semH.map(String))}: ${esc(SEM)}.`,
      `ML × ARX com a mesma informação (Ridge, LASSO ou Random Forest / ARX, mesmo conjunto): ${ml.n_vereditos} dos ${ml.n_pares} pares tiveram veredito` +
        (mlTodosArx && ml.n_vereditos ? `, todos com RMSE menor do ARX (razão A/B de ${f3(ml.faixa_vereditos.min)} a ${f3(ml.faixa_vereditos.max)}, h = ${L.juntarLista(ml.h_com_veredito.map(String))})` : "") +
        `; <strong>${ml.n_vereditos_razao_abaixo_de_1}</strong> com veredito favorável a Ridge, LASSO ou Random Forest.`,
      alertasExt(),
    ], `${T.referencia_razao}. Fonte: ${fonteT03}.`);

    // Gráfico 2: RMSE do Focus puro, do ARX (G2) e da Ridge (G2) por h (nos pares com o Focus, ele é o denominador)
    const SERIES_F = [["focus", "Focus"], ["arx", "G2"], ["ridge", "G2"]];
    const nomeS = (m, c) => (m === "focus" ? "Focus puro (referência)" : L.nomeExt(D, m, c));
    opcoes($("ext-focus-janela"), D.janelas, nomeJ);
    const desenharFocus = () => {
      const j = $("ext-focus-janela").value;
      const val = (m, c, h) => L.metricaExt(D, j, h, c, m, "RMSE");
      const contraFocus = (m, c, h) => { if (m === "focus") return "";
        const p = L.parExt(D, j, h, m, c, "focus", "Focus");
        return ` · razão A/B ${f3(p.razao_rmse)} · ${esc(p.veredito)}`; };
      graficoLinhas("grafico-ext-focus", {
        rotulosX: D.horizontes.map((h) => "h = " + h), pontos: true, rotuloY: "RMSE (p.p.)",
        alt: `RMSE do Focus puro, do ARX (G2) e da Ridge (G2) por horizonte, janela ${nomeJ(j)}`,
        series: SERIES_F.map(([m, c]) => ({ nome: nomeS(m, c), cor: C.focus[m], traco: TRACO_EXT[m], valores: D.horizontes.map((h) => val(m, c, h)) })),
        dica: (i) => `<b>h = ${D.horizontes[i]}</b>` + SERIES_F.map(([m, c]) =>
          `<br><span style="color:${C.focus[m]}">■</span> ${esc(nomeS(m, c))}: RMSE ${f3(val(m, c, D.horizontes[i]))}${contraFocus(m, c, D.horizontes[i])}`).join(""),
      });
    };
    $("ext-focus-janela").onchange = desenharFocus; desenharFocus();
    const h12 = R.focus_h12, focusMenor = h12.every((p) => p.razao_rmse > 1);
    const fx = R.focus_x_ar_sazonal;
    leitura("leitura-ext-focus", "O que este gráfico mostra", [
      "RMSE (p.p.) de cada série por horizonte. Nos pares com o Focus, ele fica no denominador: razão A/B = modelo / Focus.",
      `Com veredito pela DEC-016 em h = ${L.juntarLista([...new Set(h12.map((p) => String(p.h)))])} (${h12.length} pares)` + (focusMenor ? ", o Focus teve RMSE menor: " : ": ") +
        h12.map((p) => `${esc(L.nomeExt(D, p.modelo_A, p.conjunto_A))}, janela ${esc(nomeJ(p.janela))}: <strong>${f3(p.rmse_A)}</strong> × <strong>${f3(p.rmse_B)}</strong> p.p. (razão A/B ${L.fmt(p.razao_rmse, 2)})`).join("; ") + ".",
      `Focus / AR-sazonal (G0) com veredito: ` + fx.map((p) => `h = ${p.h}, janela ${esc(nomeJ(p.janela))}, razão RMSE ${f3(p.razao_rmse)}`).join("; ") +
        ". Veja o alerta (i): nesse horizonte, a vantagem do Focus não vale como previsão pura.",
      alertasExt(),
    ], `Fonte: ${fonteT02} e ${fonteT03}.`);

    // Tabelas: os pares com veredito (colunas da Tabela A1 do artigo) e todos os pares, com filtro
    const metr = (r, lado, campo) => L.metricaExt(D, r.janela, r.h, r["conjunto_" + lado], r["modelo_" + lado], campo);
    const linhaPar = (r) => Object.assign({}, r, {
      par: `${L.nomeExt(D, r.modelo_A, r.conjunto_A)} / ${L.nomeExt(D, r.modelo_B, r.conjunto_B)}`,
      rmse: `${f3(metr(r, "A", "RMSE"))} × ${f3(metr(r, "B", "RMSE"))}`,
      mae: `${f3(metr(r, "A", "MAE"))} × ${f3(metr(r, "B", "MAE"))}`,
    });
    const colVeredito = { titulo: "Veredito (DEC-016)", campo: "veredito", texto: true, classe: (r) => (r.veredito === SEM ? "sem-evidencia" : "") };
    colocar("tabela-ext-vereditos", tabela([
      { titulo: "Família", campo: "familia", texto: true }, { titulo: "Janela", campo: (r) => nomeJ(r.janela), texto: true },
      { titulo: "h", campo: "h" }, { titulo: "Par A / B (A no numerador, B no denominador)", campo: "par", texto: true },
      { titulo: "RMSE A × B (p.p.)", campo: "rmse", texto: true }, { titulo: "MAE A × B (p.p.)", campo: "mae", texto: true },
      { titulo: "Razão RMSE A/B", campo: "razao_rmse", fmt: f3 }, { titulo: "Razão MAE A/B", campo: "razao_mae", fmt: f3 },
      { titulo: "p de Holm", campo: "p_holm", fmt: fp }, colVeredito,
    ], L.vereditosExt(D).map(linhaPar), { legenda: `Pares da extensão com veredito pela DEC-016: ${R.n_vereditos} de ${R.n_pares}. ${textoAlertasExt()} Fonte: ${fonteT02} e ${fonteT03}` }));
    const div = R.mae_rmse_divergem;
    $("nota-ext-divergencia").textContent = `RMSE × MAE: em ${div.n} pares da extensão, a razão RMSE e a razão MAE apontam em direções opostas; ` +
      (div.n_com_veredito === 0 ? `todos ficaram com o veredito “${SEM}”.` : `${div.n_com_veredito} deles têm veredito pela DEC-016.`) +
      " As duas razões estão na tabela completa abaixo.";
    opcoes($("ext-pares-janela"), D.janelas, nomeJ);
    opcoes($("ext-pares-h"), D.horizontes, (h) => "h = " + h);
    const todos = () => {
      const j = $("ext-pares-janela").value, h = Number($("ext-pares-h").value);
      colocar("tabela-ext-pares", tabela([
        { titulo: "Família", campo: "familia", texto: true }, { titulo: "Célula de Holm", campo: "celula_holm", texto: true },
        { titulo: "Par A / B", campo: "par", texto: true },
        { titulo: "Razão RMSE A/B", campo: "razao_rmse", fmt: f3 }, { titulo: "Razão MAE A/B", campo: "razao_mae", fmt: f3 },
        { titulo: "p de Holm", campo: "p_holm", fmt: fp }, colVeredito,
        { titulo: "RMSE e MAE", campo: (r) => (r.mae_rmse_divergem ? "divergem: relatar os dois" : "mesma direção"), texto: true },
      ], L.paresExt(D, j, h).map(linhaPar), { legenda: `Pares da extensão: janela ${nomeJ(j)}, h = ${h}. ${textoAlertasExt()} Fonte: ${fonteT03}` }));
    };
    $("ext-pares-janela").onchange = todos; $("ext-pares-h").onchange = todos; todos();
  }

  // ================================================================================ 10. 2026: avaliação e previsão de nov/2026 (DEC-027, DEC-031)
  // Descritivo: sem DM, sem Holm, sem veredito e sem ordenação. Modelos sempre na ordem fixa de D.modelos;
  // todas as barras com a mesma cor (D.cor_observado), a segunda janela só hachurada; nenhum destaque de mínimo.
  function ano2026() {
    const P = D.ext_prospectiva, A = D.ext_ano2026;
    const fonteT04 = D.fontes_ext.ext_t04, fonteT01 = D.fontes_ext.ext_t01;
    const quando = L.fmtDataHora(P.data_commit_pre_divulgacao);
    // Bloco 1: confronto prospectivo (D.ext_prospectiva)
    $("frase-nov2026").innerHTML = `A previsão de <strong>${L.fmtMes(P.mes_alvo)}</strong> (origem ${L.fmtMes(P.origem)}, h = ${P.horizonte}) dos ${D.modelos.length} modelos foi registrada no commit <code>${esc(A.commit_curto)}</code> em ${quando.data} às ${quando.hora} (${quando.fuso}), antes da divulgação oficial do IBGE em ${L.fmtData(A.data_divulgacao)}, com os hashes SHA-256 da tabela abaixo. O IPCA observado foi <strong>${L.fmt(P.ipca_observado, 2)}%</strong>.`;
    colocar("tabela-hashes-nov2026", tabela([{ titulo: "Registro", campo: "item", texto: true },
      { titulo: "Arquivo ou campo", campo: "arq", texto: true }, { titulo: "SHA-256", campo: "hash", texto: true }], [
      { item: "Previsões de " + L.fmtMes(P.mes_alvo), arq: "sha256_prospectiva", hash: P.sha256_prospectiva },
      { item: "Extração do IPCA observado", arq: P.extracao_observado, hash: P.sha256_extracao_observado },
    ], { legenda: `Commit ${P.commit_pre_divulgacao}. Fonte: ${fonteT04}` }));
    const nota = $("nota-nov2026"); nota.innerHTML = "";
    nota.appendChild(el("p", { texto: P.nota }));
    nota.appendChild(textoQuebravel(el("p"), "Fonte oficial: " + A.referencia_ibge));

    const porJanela = D.janelas.map((j) => L.prospectivaJanela(D, j));
    graficoBarras("grafico-nov2026", {
      grupos: D.modelos.map(nomeC), rotuloY: "observado − previsto (p.p.)",
      alt: `Erro (observado − previsto) da previsão de ${L.fmtMes(P.mes_alvo)} para os ${D.modelos.length} modelos, nas ${D.janelas.length} janelas, na ordem fixa dos modelos`,
      series: D.janelas.map((j, i) => ({ nome: "janela " + nomeJ(j), cor: D.cor_observado, vazado: i > 0, valores: porJanela[i].map((p) => p.erro) })),
      dica: (g, s) => { const p = porJanela[s][g];
        return `<b>${esc(nomeC(p.modelo))}</b> janela ${esc(nomeJ(p.janela))} · previsto ${f3(p.ipca_previsto)}% · observado ${L.fmt(P.ipca_observado, 2)}% · erro ${f3(p.erro)} p.p.`; },
    });
    const colunasNov = [{ titulo: "Modelo", campo: (r) => nomeC(r.modelo), texto: true }];
    D.janelas.forEach((j, i) => colunasNov.push(
      { titulo: `Previsto (%), janela ${nomeJ(j)}`, campo: (r) => porJanela[i][r.indice].ipca_previsto, fmt: f3 },
      { titulo: `Erro (p.p.), janela ${nomeJ(j)}`, campo: (r) => porJanela[i][r.indice].erro, fmt: f3 }));
    colocar("tabela-nov2026", tabela(colunasNov, D.modelos.map((m, indice) => ({ modelo: m, indice: indice })),
      { legenda: `IPCA de ${L.fmtMes(P.mes_alvo)}: observado ${L.fmt(P.ipca_observado, 2)}%. Erro = observado − previsto. Modelos na ordem fixa do painel, sem ordenação pelo erro. Fonte: ${fonteT04}` }));

    // Bloco 2: avaliação descritiva dos alvos já publicados (D.ext_avaliacao_2026)
    const nAlvos = [...new Set(D.ext_avaliacao_2026.map((r) => r.n_alvos))];
    if (nAlvos.length !== 1) throw new Error("ext_avaliacao_2026 com número de alvos diferente entre as linhas");
    $("frase-aval2026").innerHTML = `Avaliação descritiva de <strong>${nAlvos[0]}</strong> alvos fora do recorte ${L.ano(D.periodos.serie[0])}–${L.ano(D.periodos.serie[1])}, com os ${D.modelos.length} modelos, as ${D.janelas.length} janelas e os mesmos horizontes: sem teste de Diebold-Mariano, sem correção de Holm e sem veredito. Ela não mede o viés da avaliação pseudo-fora-da-amostra, porque esses meses já tinham sido publicados antes do desenho de ${L.fmtData(A.data_desenho)} (DEC-027).`;
    opcoes($("aval2026-janela"), D.janelas, nomeJ);
    opcoes($("aval2026-h"), [...new Set(D.ext_avaliacao_2026.map((r) => r.h))], (h) => "h = " + h);
    const desenharAval = () => {
      const j = $("aval2026-janela").value, h = Number($("aval2026-h").value);
      colocar("tabela-aval2026", tabela([
        { titulo: "Modelo", campo: (r) => nomeC(r.modelo), texto: true }, { titulo: "Alvos", campo: "n_alvos" },
        { titulo: "RMSE (p.p.)", campo: "RMSE", fmt: f3 }, { titulo: "MAE (p.p.)", campo: "MAE", fmt: f3 },
        { titulo: "Razão RMSE / Ingênuo", campo: "razao_RMSE_ingenuo", fmt: f3 },
      ], L.avaliacao2026(D, j, h), { legenda: `Avaliação descritiva: janela ${nomeJ(j)}, h = ${h}. Modelos na ordem fixa do painel; sem DM, sem Holm e sem veredito. Fonte: ${fonteT01}` }));
    };
    $("aval2026-janela").onchange = desenharAval; $("aval2026-h").onchange = desenharAval; desenharAval();
  }

  // ================================================================================ 11. Principais conclusões (FINAL-4b, Passo 6)
  // Tudo vem de D.conclusoes (exportado por sintese_conclusoes, a mesma fonte da frase da extensão em "Resposta")
  // e dos blocos já exportados; nenhum número escrito aqui.
  const hsLista = (lista) => L.juntarLista(lista.map(String));
  // Os dois alertas obrigatórios da EXT-3 (forma curta de D.ext_textos.alertas), citados em toda menção aos resultados.
  // textoAlertasExt: texto puro (para legendas de tabela, gravadas como texto); alertasExt: o mesmo, escapado para HTML.
  function textoAlertasExt() {
    return "Valem os dois alertas obrigatórios da extensão: " + L.juntarLista(D.ext_textos.alertas.map((a) => a.resumo)) + ".";
  }
  function alertasExt() { return esc(textoAlertasExt()); }
  const nomesFocus = (F) => L.juntarLista([...new Set(F.pares.map((p) => L.nomeExt(D, p.modelo, p.conjunto)))]);
  function fraseExtensao() {
    const E = D.conclusoes.extensao, F = D.conclusoes.focus_hmax;
    return `Na extensão com o Focus e variáveis exógenas (DEC-026), os vereditos favoráveis ao ARX contra o AR-sazonal pela DEC-016 (razão RMSE &lt; 1 e p de Holm &lt; ${L.fmt(D.dec016.nivel, 2)}) ficaram só em h = ${hsLista(E.h_arx_veredito_favoravel)}; nos demais pares, inclusive os com razão RMSE abaixo de 1 em h = ${hsLista(E.h_arx_razao_abaixo_de_1_sem_veredito)}, o veredito foi “${esc(SEM)}”. Em h = ${F.h}, o Focus teve RMSE menor que ${esc(nomesFocus(F))} nos ${F.n_vereditos} pares com veredito. ${alertasExt()} Síntese em <a href="#conclusoes">Principais conclusões</a>.`;
  }

  function conclusoes() {
    const C = D.conclusoes, Pm = C.primaria, E = C.extensao, F = C.focus_hmax, N = C.nov2026, P26 = C.periodo_2026;
    const ml = E.ml_x_arx, H = D.horizontes;
    const nomeFocusPar = (p) => `${esc(L.nomeExt(D, p.modelo, p.conjunto))}, janela ${esc(nomeJ(p.janela))}`;
    const cartoes = [
      ["Disputa justa, sem vazamento", [
        `<strong>${D.modelos.length}</strong> modelos, <strong>${H.length}</strong> horizontes (h = ${H[0]} a ${H[H.length - 1]} meses) e <strong>${D.janelas.length}</strong> janelas (${D.janelas.map((j) => esc(nomeJ(j))).join(" e ")}), nos mesmos ${L.fmtInt(D.alvos.length)} meses-alvo (${L.fmtMes(D.periodos.alvos[0])} a ${L.fmtMes(D.periodos.alvos[1])}).`,
        "Cada previsão usa só a informação disponível na origem m(t): um rótulo de treino com mês-base m(s) só entra se m(s) + h ≤ m(t).",
        `Detalhes em <a href="#previsao-feita">Como uma previsão é feita</a>.`]],
      ["Machine learning × séries temporais", [
        `Com a mesma informação univariada (só a história do IPCA), ${esc(L.juntarLista(Pm.modelos.map(nomeC)))} ficaram <strong>${esc(SEM)}</strong> em relação ao AR-sazonal nos <strong>${Pm.n_pares}</strong> pares da família primária (DEC-016).`,
        `Razão RMSE / AR-sazonal entre <strong>${f3(Pm.razao_rmse_min)}</strong> e <strong>${f3(Pm.razao_rmse_max)}</strong> no recorte completo.`,
        `Vereditos em <a href="#significancia">As diferenças são significativas?</a>.`]],
      ["Informação econômica no curto prazo", [
        `Com o Focus e variáveis exógenas (G1 e G2), os vereditos favoráveis ao ARX contra o AR-sazonal (G0) pela DEC-016 ficaram só em h = ${hsLista(E.h_arx_veredito_favoravel)} (${E.n_pares_arx_favoraveis} dos ${E.n_pares_arx_nesses_h} pares desses horizontes).`,
        `Nos demais pares, inclusive os com razão RMSE abaixo de 1 em h = ${hsLista(E.h_arx_razao_abaixo_de_1_sem_veredito)}: ${esc(SEM)}; em h = ${hsLista(E.h_arx_sem_veredito)}, nenhum par teve veredito.`,
        alertasExt(),
        `Com a mesma informação, Ridge, LASSO e Random Forest não tiveram veredito favorável contra o ARX: ${ml.n_vereditos} dos ${ml.n_pares} pares tiveram veredito, todos com RMSE menor do ARX.`,
        `Detalhes em <a href="#variaveis-economicas">Extensão: Focus e variáveis exógenas</a>.`]],
      [`Focus em h = ${F.h}`, [
        `As expectativas do Focus tiveram RMSE menor que ${esc(nomesFocus(F))} nos <strong>${F.n_vereditos}</strong> pares com veredito pela DEC-016 em h = ${F.h}: ${F.pares.map(nomeFocusPar).join("; ")}.`,
        `Nos outros ${F.n_pares - F.n_vereditos} pares com o Focus em h = ${F.h}: ${esc(SEM)}.`,
        alertasExt()]],
      [`${L.fmtMes(N.mes_alvo)} registrado antes do dado`, [
        `A previsão de ${L.fmtMes(N.mes_alvo)} foi gravada no commit <code>${esc(N.commit_curto)}</code>, antes da divulgação do IBGE de ${L.fmtData(N.data_divulgacao)}; o IPCA observado foi <strong>${L.fmt(N.ipca_observado, 2)}%</strong>.`,
        "Confronto descritivo de um único mês: sem teste estatístico e sem ordenação dos modelos.",
        `Detalhes em <a href="#ano-2026">${esc($("t-ano-2026").textContent)}</a>.`]],
      ["Limitações e trabalho futuro", [
        "IBC-Br e EPU numa safra única revisada, sem vintages (alerta (ii)).",
        `Avaliação de ${L.fmtPeriodo(P26.inicio, P26.fim)} curta e descritiva (${P26.n_alvos} alvos), sem teste e sem veredito.`,
        "Intervalo de confiança de ΔMSE (precisão do resultado nulo): robustez futura.",
        `Impacto por faixa de renda e por região: extensão futura (<a href="#extensao">Extensão futura: território e renda</a>).`]],
    ];
    const grade = $("cartoes-conclusoes"); grade.innerHTML = "";
    cartoes.forEach(([titulo, itens], i) => {
      const id = "conclusao-" + (i + 1);
      grade.appendChild(el("div", { class: "c6 cartao leitura", id: id }));
      leitura(id, titulo, itens);
    });
    $("links-conclusoes").innerHTML = `Repositório: <a href="${esc(C.repositorio)}" rel="noopener">${esc(C.repositorio)}</a> · Artigo final: <code>${esc(C.artigo)}</code> (caminho no repositório; o arquivo ainda não foi publicado no main).`;
  }

  // ================================================================================ 12 e 13
  function extensao() { $("aviso-extensao").textContent = D.aviso_extensao; }

  function reprodutibilidade() {
    const nFontes = Object.keys(D.fontes).length + Object.keys(D.fontes_contexto).length + Object.keys(D.fontes_ext).length;
    $("frase-reprodutibilidade").innerHTML = `Todos os números deste caderno vêm de <strong>${nFontes}</strong> arquivos do repositório, lidos por <code>scripts/exportar_painel.py</code>, que confere os hashes da base e compara cada tabela com o CSV de origem antes de gravar <code>dados.js</code>.`;
    $("comandos-readme").textContent = D.comandos_readme.join("\n");
    colocar("tabela-sha", tabela([{ titulo: "Arquivo", campo: "arq", texto: true }, { titulo: "SHA-256", campo: "hash", texto: true }],
      Object.entries(D.sha256).map(([arq, hash]) => ({ arq: arq, hash: hash }))));
    colocar("tabela-decs", tabela([{ titulo: "DEC", campo: "id" }, { titulo: "Data", campo: "data" }, { titulo: "Tema", campo: "tema", texto: true }], D.decs));
    figuras("figuras-download", null, true);
    const ul = el("ul");
    D.referencias_metodo.forEach((r) => ul.appendChild(el("li", { html: `<strong>${esc(r.referencia)}</strong>: ${esc(r.uso)}.` })));
    colocar("lista-referencias", ul);
    textoQuebravel($("referencia-ibge"), D.ext_ano2026.referencia_ibge);
    $("lista-referencias").appendChild(el("p", { class: "nota", texto: "Estudos da literatura comparada ainda com células NÃO VERIFICADAS ficam fora do painel até a conferência na fonte (WP-12)." }));
    colocar("tabela-ia", tabela([{ titulo: "Ferramenta", campo: "ferramenta", texto: true }, { titulo: "Registros", campo: "registros" },
      { titulo: "Pacotes de trabalho", campo: (r) => r.wps.join("; "), texto: true }], D.uso_ia,
      { legenda: "Lido de docs/registro_uso_ia.md" }));
    colocar("tabela-fontes", tabela([{ titulo: "Uso", campo: "uso", texto: true }, { titulo: "Arquivo", campo: "arq", texto: true }],
      Object.entries(D.fontes).map(([k, v]) => ({ uso: "Etapa 3 / base: " + k, arq: v }))
        .concat(Object.entries(D.fontes_ext).map(([k, v]) => ({ uso: "Fase EXT e 2026: " + k, arq: v })))
        .concat(Object.entries(D.fontes_contexto).map(([k, v]) => ({ uso: "Contexto: " + k, arq: v })))));
  }

  // ================================================================================ identidade e "Sobre o estudo"
  function identidade() {
    const I = D.identidade;
    document.title = `${I.nome} — ${I.subtitulo}`;
    document.querySelectorAll("[data-nome-site]").forEach((n) => { n.textContent = I.nome; });
    $("subtitulo-site").textContent = I.subtitulo;
    $("rodape-autoria").textContent = `${I.autor} · ${I.disciplina}`;
  }

  function sobre() {
    const I = D.identidade, P = D.periodos;
    $("frase-sobre").textContent = `${I.nome} reúne, numa página que funciona sem internet, os resultados de um estudo que compara ` +
      "modelos estatísticos tradicionais e de machine learning na previsão da inflação mensal brasileira (IPCA), avaliados fora da amostra. " +
      "A seção de território e renda é uma extensão exploratória, não avaliada.";
    leitura("sobre-desenho", "Desenho do estudo", [
      `Dados: IPCA mensal do IBGE/SIDRA, de ${L.fmtMes(P.serie[0])} a ${L.fmtMes(P.serie[1])} (${D.serie.valores.length} meses), numa extração congelada com SHA-256 conferido.`,
      `Previsões para h = ${D.horizontes.join(", ")} meses, todas nos mesmos ${D.alvos.length} meses-alvo (${L.fmtMes(P.alvos[0])} a ${L.fmtMes(P.alvos[1])}).`,
      `${D.modelos.length} modelos: ${D.modelos.map((m) => esc(nomeC(m))).join(", ")}. A referência primária é o ${esc(nomeC("ar_sazonal"))}.`,
      `Janelas: ${D.janelas.map((j) => esc(nomeJ(j))).join(" e ")}.`,
      "Comparações com o teste de Diebold-Mariano (correção HLN) e ajuste de Holm por família, janela e horizonte.",
    ], `Regras pré-registradas: ${D.decs[0].id} a ${D.decs[D.decs.length - 1].id} (docs/diario_decisoes.md).`);
    leitura("sobre-limites", "O que o estudo não afirma", [
      "A avaliação é pseudo-fora-da-amostra: os algoritmos usam só o passado, mas o período de avaliação já tinha sido explorado numa versão anterior do projeto.",
      `No protocolo principal (${esc(D.protocolo.rotulo_principal)}), todos os modelos recebem só a história do IPCA; esse protocolo não testa ambientes ricos em dados. A extensão com o Focus e variáveis exógenas (${esc(L.juntarLista([...new Set(D.ext_metricas.filter((r) => r.modelo === "arx").map((r) => r.conjunto))]))}) é apresentada à parte, com os seus alertas.`,
      "Não há vintages: a série é a da extração congelada, já revisada.",
      "Diferenças pontuais nas tabelas não decidem nada sozinhas; o veredito segue o critério abaixo.",
      "Os diagnósticos descrevem padrões dos erros e dos modelos, não causas.",
    ]);
    regraDec016("regra-dec016-sobre");
    leitura("sobre-uso", "Como usar o painel", [
      "Menu lateral: uma seção por pergunta; o endereço com <code>#seção</code> abre direto a seção.",
      "Tecla <strong>P</strong>: Modo apresentação (letras maiores, sem menu).",
      `Tecla <strong>S</strong>: Modo seminário. Liga o Modo apresentação e percorre as ${D.seminario.length} telas do painel citadas no roteiro do seminário. A barra de baixo tem os botões Anterior, Próxima e Sair (também no celular); no teclado, → avança, ← volta, S ou P encerra. Os botões Voltar e Avançar do navegador mantêm a barra sincronizada.`,
      "Sem internet: basta abrir <code>docs/index.html</code>; a página não carrega nada de fora.",
      "Todos os números vêm de <code>dados.js</code>, gerado por <code>scripts/exportar_painel.py</code>.",
    ], `Roteiro do seminário: ${D.fontes_contexto.roteiro}.`);
    leitura("sobre-autoria", "Autoria", [
      `Autor: ${esc(I.autor)}.`,
      `Disciplina: ${esc(I.disciplina)}.`,
      "Uso de IA generativa declarado na seção Reprodutibilidade e em <code>docs/registro_uso_ia.md</code>; escolhas e conclusões são do autor.",
    ], "Autoria lida do README.md.");
  }

  // ================================================================================ navegação e modos
  function navegacao() {
    const links = [...document.querySelectorAll("#lateral nav a")];
    const ativar = () => {
      const alvo = (location.hash || "#resposta").slice(1);
      const existe = document.getElementById(alvo) && document.getElementById(alvo).classList.contains("secao");
      const id = existe ? alvo : "resposta";
      document.querySelectorAll(".secao").forEach((s) => s.classList.toggle("ativa", s.id === id));
      links.forEach((a) => { if (a.getAttribute("href") === "#" + id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
      document.body.classList.remove("menu-aberto");
      $("abrir-menu").setAttribute("aria-expanded", "false");
    };
    ativar();
    $("abrir-menu").onclick = () => {
      const aberto = document.body.classList.toggle("menu-aberto");
      $("abrir-menu").setAttribute("aria-expanded", String(aberto));
    };
    // Modo apresentação (P) e Modo seminário (S): o seminário é a apresentação seguindo o roteiro falado.
    const tituloSecao = (s) => (s.querySelector("h2") || {}).textContent;
    const passos = D.seminario.map((p) => {
      const secao = [...document.querySelectorAll(".secao")].find((s) => (tituloSecao(s) || "").trim() === p.secao);
      if (!secao) console.warn("Seção do roteiro sem correspondência no painel:", p.secao);
      return secao ? { ...p, id: secao.id } : null;
    }).filter(Boolean);
    let estado = { apresentacao: false, seminario: false }, passo = 0, fora = false;
    const n = passos.length;
    // Quem navega pela barra do seminário (Tab + Enter, ou setas com o foco nela) continua com o foco no botão;
    // nos demais casos, vai ao conteúdo. O navegador pode tirar o foco ao ir a um #fragmento, por isso o botão é
    // guardado em focoPendente antes de trocar o endereço.
    let focoPendente = null;
    // No Voltar/Avançar do navegador o foco já pode ter caído no body antes do popstate: lembra o último botão
    // da barra que teve o foco (esquecido quando a pessoa foca ou clica fora da barra).
    let ultimoFocoBarra = null;
    document.addEventListener("focusin", (ev) => { ultimoFocoBarra = $("barra-seminario").contains(ev.target) ? ev.target : null; });
    document.addEventListener("pointerdown", (ev) => { if (!$("barra-seminario").contains(ev.target)) ultimoFocoBarra = null; });
    const focoCaiu = () => !document.activeElement || document.activeElement === document.body;
    // Mudança de endereço: Voltar/Avançar (popstate; entre ocorrências seguidas da mesma seção o #id não muda e
    // só há popstate), menu ou endereço digitado (hashchange) e os passos do seminário (pushState, chamada direta).
    // Pode rodar duas vezes para a mesma mudança (popstate + hashchange): o resultado é o mesmo.
    const aoMudarEndereco = () => {
      const alvo = focoPendente || ($("barra-seminario").contains(document.activeElement) ? document.activeElement : null) ||
        (focoCaiu() ? ultimoFocoBarra : null);
      focoPendente = null;
      const secaoAntes = document.querySelector(".secao.ativa");
      ativar();
      if (estado.seminario && n) {
        // O passo acompanha a seção exibida; o índice gravado na entrada do histórico é restaurado exatamente.
        const exibida = document.querySelector(".secao.ativa");
        const guardado = history.state ? history.state.passoSeminario : undefined;
        ({ passo, fora } = L.restaurarPasso(passos, exibida ? exibida.id : "", passo, guardado));
        aplicar(false);
      }
      // O botão focado pode ter ficado desativado (ex.: Anterior ao voltar até a tela 1): o foco passa ao vizinho
      // habilitado da barra, sem cair no conteúdo.
      let destino = estado.seminario ? alvo : null;
      if (destino && destino.disabled) {
        const vizinho = L.focoBarraSeminario(destino.id, $("seminario-anterior").disabled, $("seminario-proxima").disabled);
        destino = vizinho ? $(vizinho) : null;
      }
      if (destino && !destino.disabled) { destino.focus({ preventScroll: true }); window.scrollTo(0, 0); return; }
      // Foco num controle fora da barra (ex.: #lt-origem) e a seção exibida não mudou (Voltar/Avançar entre passos
      // seguidos da mesma seção, A → A): o controle continua visível e ativo, então o foco e a rolagem ficam onde estão.
      const el = document.activeElement, secaoDepois = document.querySelector(".secao.ativa");
      const externoNaMesmaSecao = el && !focoCaiu() && el !== $("conteudo") && !$("barra-seminario").contains(el) &&
        secaoDepois && secaoDepois === secaoAntes && secaoDepois.contains(el) && !el.disabled && el.getClientRects().length > 0;
      if (externoNaMesmaSecao) return;
      $("conteudo").focus({ preventScroll: true });
      window.scrollTo(0, 0);
    };
    window.addEventListener("popstate", aoMudarEndereco);
    window.addEventListener("hashchange", aoMudarEndereco);
    // navegar: "nova" cria uma entrada no histórico com o índice do passo (mesmo se o #id não muda, como em A → A);
    // "marcar" só grava o índice na entrada atual; false só redesenha a barra.
    const aplicar = (navegar) => {
      document.body.classList.toggle("apresentacao", estado.apresentacao);
      document.body.classList.toggle("seminario", estado.seminario);
      $("botao-apresentacao").setAttribute("aria-pressed", String(estado.apresentacao));
      $("botao-seminario").setAttribute("aria-pressed", String(estado.seminario));
      const ativo = estado.seminario && n > 0;
      const focado = document.activeElement ? document.activeElement.id : "";
      $("texto-seminario").textContent = ativo ? L.textoPassoSeminario(passos[passo], passo, n, fora) : "";
      $("seminario-anterior").disabled = !ativo || (!fora && passo === 0);
      $("seminario-proxima").disabled = !ativo || (!fora && passo === n - 1);
      // Um botão desativado perde o foco: passa-o ao vizinho para o teclado não "cair" no início da página.
      const destino = ativo && L.focoBarraSeminario(focado, $("seminario-anterior").disabled, $("seminario-proxima").disabled);
      if (destino) $(destino).focus({ preventScroll: true });
      if (navegar && ativo) {
        const destinoHash = "#" + passos[passo].id;
        // "marcar" só reaproveita a entrada atual se ela ainda não tem índice ou já tem o mesmo: reentrar com S na
        // tela 1 sobre uma entrada da tela 3 com o mesmo #id (A → B → A) cria uma entrada nova e preserva a anterior.
        const indiceAtual = history.state ? history.state.passoSeminario : undefined;
        if (navegar === "marcar" && location.hash === destinoHash && (indiceAtual === undefined || indiceAtual === passo)) {
          history.replaceState({ ...(history.state || {}), passoSeminario: passo }, "", destinoHash);
        } else {
          if ($("barra-seminario").contains(document.activeElement)) focoPendente = document.activeElement;
          history.pushState({ passoSeminario: passo }, "", destinoHash);
          aoMudarEndereco();
        }
      }
    };
    // Ao encerrar um modo pelo teclado (P, S) ou por Sair, a barra some e o foco iria ao body: ele vai ao
    // conteúdo. Pelos botões P e S do menu (manterFoco), o foco fica no próprio botão.
    const modo = (tecla, manterFoco) => {
      const antes = { ...estado };
      estado = L.alternarModos(estado, tecla);
      if (estado.seminario && !antes.seminario) { passo = 0; fora = false; }
      aplicar(estado.seminario && !antes.seminario ? "marcar" : false);
      const encerrou = (antes.apresentacao && !estado.apresentacao) || (antes.seminario && !estado.seminario);
      if (encerrou && !manterFoco) $("conteudo").focus({ preventScroll: true });
    };
    const mover = (delta) => {
      const novo = L.passoSeminario(n, passo, delta, fora);
      if (novo === passo && !fora) return;          // já no início ou no fim: não cria entrada repetida no histórico
      passo = novo; fora = false; aplicar("nova");
    };
    $("botao-apresentacao").onclick = () => modo("p", true);
    $("botao-seminario").onclick = () => modo("s", true);
    $("seminario-anterior").onclick = () => mover(-1);
    $("seminario-proxima").onclick = () => mover(1);
    $("seminario-sair").onclick = () => { if (estado.seminario) modo("s"); };
    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target.tagName || "").toLowerCase();
      const livre = !["input", "select", "textarea"].includes(tag) && !ev.ctrlKey && !ev.metaKey && !ev.altKey;
      const tecla = (ev.key || "").toLowerCase();
      // Segurar P ou S gera eventos com ev.repeat: só o primeiro alterna o modo.
      if (livre && (tecla === "p" || tecla === "s")) { if (!ev.repeat) modo(tecla); }
      else if (livre && estado.seminario && (ev.key === "ArrowRight" || ev.key === "PageDown")) { ev.preventDefault(); mover(1); }
      else if (livre && estado.seminario && (ev.key === "ArrowLeft" || ev.key === "PageUp")) { ev.preventDefault(); mover(-1); }
      if (ev.key === "Escape") document.body.classList.remove("menu-aberto");
    });
  }

  identidade();
  navegacao();
  resposta(); serie(); protocolo(); previsoes(); placar(); significancia(); diagnosticos(); ancora(); variaveisEconomicas(); ano2026(); conclusoes(); extensao();
  reprodutibilidade(); sobre();
})();
