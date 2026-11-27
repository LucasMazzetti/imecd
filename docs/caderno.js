// Caderno do IPCA v2 — interface (DOM). Usa só window.DADOS_CADERNO e window.CadernoLogica.
// Nada é estimado aqui: tabelas e gráficos reexibem os números exportados de results/.
(function () {
  "use strict";
  const D = window.DADOS_CADERNO;
  const L = window.CadernoLogica;
  const $ = (id) => document.getElementById(id);
  const NOMES_JANELA = { expansiva: "expansiva", deslizante96: "deslizante (96 meses)" };
  const NS = "http://www.w3.org/2000/svg";

  // ------------------------------------------------------------------ utilitários de DOM
  function opcoes(sel, valores, rotulo) {
    sel.innerHTML = "";
    valores.forEach((v) => {
      const o = document.createElement("option");
      o.value = v; o.textContent = rotulo ? rotulo(v) : v;
      sel.appendChild(o);
    });
  }

  function tabela(colunas, linhas) {
    // colunas: [{titulo, campo, fmt?, texto?}]
    const t = document.createElement("table");
    const cab = t.createTHead().insertRow();
    colunas.forEach((c) => { const th = document.createElement("th"); th.textContent = c.titulo; cab.appendChild(th); });
    const corpo = t.createTBody();
    linhas.forEach((l) => {
      const tr = corpo.insertRow();
      colunas.forEach((c) => {
        const td = tr.insertCell();
        const v = typeof c.campo === "function" ? c.campo(l) : l[c.campo];
        td.textContent = c.fmt ? c.fmt(v) : (v === null || v === undefined ? "—" : String(v));
        if (c.texto) td.className = "texto";
        if (c.classe) { const k = c.classe(l); if (k) td.classList.add(k); }
      });
    });
    return t;
  }

  function colocar(id, elemento) { const alvo = $(id); alvo.innerHTML = ""; alvo.appendChild(elemento); }

  function svg(tag, attrs, pai) {
    const e = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
    if (pai) pai.appendChild(e);
    return e;
  }

  // Gráfico de linhas simples, sem eixo duplo; tooltips (<title>) com valores exatos.
  function graficoLinhas(id, rotulosX, series, opts) {
    const W = 900, H = opts.altura || 320, m = { e: 56, d: 16, t: 14, b: 38 };
    const todos = series.flatMap((s) => s.valores).concat(opts.referencia !== undefined ? [opts.referencia] : []);
    let ymin = Math.min(...todos), ymax = Math.max(...todos);
    const folga = (ymax - ymin) * 0.08 || 0.05; ymin -= folga; ymax += folga;
    const x = (i) => m.e + (rotulosX.length === 1 ? 0 : i * (W - m.e - m.d) / (rotulosX.length - 1));
    const y = (v) => m.t + (ymax - v) * (H - m.t - m.b) / (ymax - ymin);
    const raiz = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.titulo || "gráfico" });
    for (let k = 0; k <= 4; k++) {
      const v = ymin + k * (ymax - ymin) / 4;
      svg("line", { x1: m.e, x2: W - m.d, y1: y(v), y2: y(v), stroke: "#e6e6e3" }, raiz);
      const t = svg("text", { x: m.e - 6, y: y(v) + 4, "text-anchor": "end" }, raiz); t.textContent = L.fmt(v, 2);
    }
    if (opts.referencia !== undefined) {
      svg("line", { x1: m.e, x2: W - m.d, y1: y(opts.referencia), y2: y(opts.referencia), stroke: "#7a7a75", "stroke-width": 1.4 }, raiz);
    }
    const passo = Math.max(1, Math.ceil(rotulosX.length / 12));
    rotulosX.forEach((r, i) => {
      if (i % passo !== 0 && i !== rotulosX.length - 1) return;
      const t = svg("text", { x: x(i), y: H - m.b + 16, "text-anchor": "middle" }, raiz); t.textContent = r;
    });
    if (opts.rotuloY) {
      const t = svg("text", { x: 12, y: H / 2, transform: `rotate(-90 12 ${H / 2})`, "text-anchor": "middle" }, raiz);
      t.textContent = opts.rotuloY;
    }
    series.forEach((s) => {
      const d = s.valores.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
      svg("path", { d: d, fill: "none", stroke: s.cor, "stroke-width": s.espessura || 1.6,
        "stroke-dasharray": s.tracejado ? "5 3" : "none" }, raiz);
      if (s.pontos) {
        s.valores.forEach((v, i) => {
          const c = svg("circle", { cx: x(i), cy: y(v), r: 3.2, fill: s.cor }, raiz);
          const tt = svg("title", {}, c); tt.textContent = `${s.nome} — ${rotulosX[i]}: ${L.fmt(v, 4)}`;
        });
      }
    });
    const caixa = document.createElement("div");
    caixa.appendChild(raiz);
    const leg = document.createElement("div"); leg.className = "legenda";
    series.forEach((s) => { const sp = document.createElement("span"); sp.style.setProperty("--cor", s.cor); sp.textContent = s.nome; leg.appendChild(sp); });
    if (opts.referencia !== undefined && opts.nomeReferencia) {
      const sp = document.createElement("span"); sp.style.setProperty("--cor", "#7a7a75"); sp.textContent = opts.nomeReferencia; leg.appendChild(sp);
    }
    caixa.appendChild(leg);
    colocar(id, caixa);
  }

  function figuras(id, chaves) {
    const alvo = $(id); alvo.innerHTML = "";
    D.figuras.filter((f) => chaves.includes(f.chave)).forEach((f) => {
      const fig = document.createElement("figure");
      const img = document.createElement("img"); img.src = f.arquivo; img.alt = f.legenda; img.loading = "lazy";
      const cap = document.createElement("figcaption"); cap.textContent = f.legenda + ". Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).";
      fig.appendChild(img); fig.appendChild(cap); alvo.appendChild(fig);
    });
  }

  const NOTA_DEC016 = "DEC-016 (fixada antes dos resultados): diz-se que um modelo de ML supera o AR-sazonal no horizonte h " +
    "somente se a razão RMSE < 1 e o p-valor DM principal ajustado por Holm (família primária) < 0,05. Caso contrário: " +
    "\"sem evidência de diferença\". Se MAE e RMSE divergirem, relatam-se as duas métricas sem eleger vencedor. " +
    "Diferenças pontuais nas tabelas não são, por si, evidência de superioridade.";

  // ------------------------------------------------------------------------------ abas
  function sintese() {
    const v = D.veredito_dec016;
    const sem = v.filter((r) => r.veredito === "sem evidência de diferença").length;
    const ml = D.metricas.filter((r) => r.recorte === "completo" && (r.modelo === "ridge" || r.modelo === "rf"));
    const rmin = Math.min(...ml.map((r) => r.RMSE_rel_ar)), rmax = Math.max(...ml.map((r) => r.RMSE_rel_ar));
    const sec = D.dm.filter((r) => r.familia === "secundaria" && r.modelo_B === "ingenuo" && r.p_holm !== null && r.p_holm < 0.05 && r.delta_perda < 0);
    const frases = [
      sem === v.length
        ? `Pela DEC-016, nos ${v.length} pares que comparam Ridge e Random Forest com o AR-sazonal (5 horizontes × 2 janelas), não há evidência de diferença: o ML não supera o AR-sazonal, nem o contrário.`
        : `Pela DEC-016, ${sem} de ${v.length} pares ficaram sem evidência de diferença; ver o Placar para os demais vereditos.`,
      `No recorte completo (alvos 2014–2025, N = 144), a razão RMSE de Ridge e Random Forest ao AR-sazonal ficou entre ${L.fmt(rmin, 3)} e ${L.fmt(rmax, 3)}.`,
      `Com só a história do IPCA, ${sec.length} comparações secundárias mostram perda significativamente menor que a do Ingênuo (p de Holm < 0,05), todas em h ≤ ${Math.max(...sec.map((r) => r.h))}.`,
    ];
    const alvo = $("sintese-frases"); alvo.innerHTML = "";
    frases.forEach((f) => { const p = document.createElement("p"); p.textContent = f; alvo.appendChild(p); });
    $("nota-dec016-sintese").textContent = NOTA_DEC016;
    opcoes($("sintese-janela"), D.janelas, (j) => NOMES_JANELA[j]);
    const desenhar = () => {
      const j = $("sintese-janela").value;
      const series = D.modelos.filter((m) => m !== "ar_sazonal").map((m) => ({
        nome: L.nomeModelo(D, m, true), cor: D.cores[m], pontos: true,
        valores: D.horizontes.map((h) => D.metricas.find((r) => r.janela === j && r.h === h && r.recorte === "completo" && r.modelo === m).RMSE_rel_ar),
      }));
      graficoLinhas("grafico-sintese", D.horizontes.map((h) => "h = " + h), series,
        { referencia: 1, nomeReferencia: "AR-sazonal (= 1,00)", rotuloY: "RMSE / RMSE do AR-sazonal", titulo: "Razão RMSE por horizonte" });
    };
    $("sintese-janela").onchange = desenhar; desenhar();
  }

  function serie() {
    graficoLinhas("grafico-serie", D.serie.datas, [{ nome: "IPCA mensal (%)", cor: D.cor_observado, valores: D.serie.valores, espessura: 1.2 }],
      { referencia: 0, rotuloY: "variação mensal (%)", titulo: "IPCA mensal" });
    figuras("figuras-serie", ["fig1", "fig2"]);
  }

  function metodo() {
    opcoes($("metodo-janela"), D.janelas, (j) => NOMES_JANELA[j]);
    opcoes($("metodo-h"), D.horizontes);
    const atualizarOrigens = () => {
      opcoes($("metodo-origem"), D.previsoes[$("metodo-janela").value][$("metodo-h").value].origens);
      mostrar();
    };
    const mostrar = () => {
      const r = L.simularOrigem(D, $("metodo-janela").value, $("metodo-h").value, $("metodo-origem").value);
      const linhas = [
        { item: "Origem m(t) (último mês publicado)", valor: r.ultimo_mes_conhecido },
        { item: "Alvo m(t) + h", valor: r.alvo },
        { item: "Último mês-base do treino do ML, m(s) = m(t) − h", valor: r.ultimo_ms_ml },
        { item: "Rótulo mais recente do treino, m(s) + h", valor: r.rotulo_mais_recente_ml },
        { item: "Regra m(s) + h ≤ m(t)", valor: r.regra_respeitada ? "respeitada" : "VIOLADA" },
      ].concat(D.modelos.map((m) => ({ item: "Tamanho do treino — " + L.nomeModelo(D, m, false), valor: r.n_treino[m] })));
      colocar("metodo-resultado", tabela([{ titulo: "Item", campo: "item", texto: true }, { titulo: "Valor", campo: "valor" }], linhas));
    };
    $("metodo-janela").onchange = atualizarOrigens; $("metodo-h").onchange = atualizarOrigens; $("metodo-origem").onchange = mostrar;
    atualizarOrigens();
    colocar("metodo-modelos", tabela(
      [{ titulo: "Código", campo: "codigo", texto: true }, { titulo: "Nome no artigo", campo: "nome", texto: true }, { titulo: "Descrição", campo: "desc", texto: true }],
      D.modelos.map((m) => ({ codigo: m, nome: D.nomes[m], desc: D.descricoes[m] }))));
  }

  function previsoes() {
    opcoes($("prev-janela"), D.janelas, (j) => NOMES_JANELA[j]);
    opcoes($("prev-h"), D.horizontes);
    opcoes($("prev-modelo"), D.modelos, (m) => L.nomeModelo(D, m, false));
    opcoes($("prev-ano"), [""].concat([...new Set(D.alvos.map((a) => a.slice(0, 4)))]), (a) => a || "todos (2014–2025)");
    const desenhar = () => {
      const j = $("prev-janela").value, h = $("prev-h").value, m = $("prev-modelo").value, ano = $("prev-ano").value;
      const linhas = L.seriePrevisao(D, j, h, m, ano);
      graficoLinhas("grafico-previsoes", linhas.map((l) => l.alvo), [
        { nome: "Observado", cor: D.cor_observado, valores: linhas.map((l) => l.observado), pontos: !!ano },
        { nome: L.nomeModelo(D, m, true), cor: D.cores[m], valores: linhas.map((l) => l.previsto), tracejado: true, pontos: !!ano },
      ], { referencia: 0, rotuloY: "% ao mês", titulo: "Observado × previsto" });
      colocar("tabela-previsoes", tabela([
        { titulo: "Origem m(t)", campo: "origem" }, { titulo: "Alvo", campo: "alvo" },
        { titulo: "Observado", campo: "observado", fmt: (v) => L.fmt(v, 2) }, { titulo: "Previsto", campo: "previsto", fmt: (v) => L.fmt(v, 4) },
        { titulo: "Erro (obs. − prev.)", campo: "erro", fmt: (v) => L.fmt(v, 4) }, { titulo: "n_treino", campo: "n_treino" },
      ], linhas));
    };
    ["prev-janela", "prev-h", "prev-modelo", "prev-ano"].forEach((id) => { $(id).onchange = desenhar; });
    desenhar();
  }

  function placar() {
    $("nota-dec016-placar").textContent = NOTA_DEC016;
    opcoes($("placar-janela"), D.janelas, (j) => NOMES_JANELA[j]);
    opcoes($("placar-h"), D.horizontes);
    opcoes($("placar-recorte"), D.recortes);
    const desenhar = () => {
      const j = $("placar-janela").value, h = $("placar-h").value, rec = $("placar-recorte").value;
      colocar("tabela-placar", tabela([
        { titulo: "Modelo (Seção 6.4)", campo: "nome", texto: true }, { titulo: "N", campo: "N" },
        { titulo: "MAE (p.p.)", campo: "MAE", fmt: (v) => L.fmt(v, 4) }, { titulo: "RMSE (p.p.)", campo: "RMSE", fmt: (v) => L.fmt(v, 4) },
        { titulo: "Viés (obs. − prev.)", campo: "vies", fmt: (v) => L.fmt(v, 4) },
        { titulo: "RMSE / AR-sazonal", campo: "RMSE_rel_ar", fmt: (v) => L.fmt(v, 3) }, { titulo: "MAE / AR-sazonal", campo: "MAE_rel_ar", fmt: (v) => L.fmt(v, 3) },
      ], L.linhasPlacar(D, j, h, rec)));
      colocar("tabela-veredito", tabela([
        { titulo: "Modelo", campo: (r) => L.nomeModelo(D, r.modelo, false), texto: true },
        { titulo: "RMSE / AR-sazonal", campo: "RMSE_rel_ar", fmt: (v) => L.fmt(v, 3) }, { titulo: "MAE / AR-sazonal", campo: "MAE_rel_ar", fmt: (v) => L.fmt(v, 3) },
        { titulo: "p de Holm", campo: "p_holm", fmt: (v) => L.fmt(v, 3, true) },
        { titulo: "Veredito DEC-016", campo: (r) => L.vereditoDec016(D, j, h, r.modelo), texto: true,
          classe: (r) => (L.vereditoDec016(D, j, h, r.modelo) === "sem evidência de diferença" ? "sem-evidencia" : "") },
      ], D.veredito_dec016.filter((r) => r.janela === j && r.h === Number(h))));
      colocar("tabela-dm", tabela([
        { titulo: "Modelo A", campo: "nome_A", texto: true }, { titulo: "Modelo B", campo: "nome_B", texto: true },
        { titulo: "Δ perda (e²_A − e²_B)", campo: "delta_perda", fmt: (v) => L.fmt(v, 4) }, { titulo: "DM-HLN", campo: "dm_hln", fmt: (v) => L.fmt(v, 3) },
        { titulo: "p principal", campo: "p_principal", fmt: (v) => L.fmt(v, 3, true) }, { titulo: "p de Holm", campo: "p_holm", fmt: (v) => L.fmt(v, 3, true) },
        { titulo: "p Bartlett (h − 1)", campo: "p_bartlett_hm1", fmt: (v) => L.fmt(v, 3, true) }, { titulo: "p Newey-West (4)", campo: "p_nw4", fmt: (v) => L.fmt(v, 3, true) },
        { titulo: "p perda absoluta", campo: "p_perda_absoluta", fmt: (v) => L.fmt(v, 3, true) },
        { titulo: "fallback", campo: (r) => (r.variancia_fallback ? "sim" : "não") },
      ], L.linhasDM(D, j, h, $("placar-familia").value)));
    };
    ["placar-janela", "placar-h", "placar-recorte", "placar-familia"].forEach((id) => { $(id).onchange = desenhar; });
    desenhar();
  }

  function robustez() {
    const comp = (j, h, m) => D.metricas.find((r) => r.janela === j && r.h === h && r.recorte === "completo" && r.modelo === m);
    colocar("tabela-janelas", tabela(
      [{ titulo: "Modelo", campo: "nome", texto: true }].concat(D.horizontes.flatMap((h) => [
        { titulo: `h = ${h} exp.`, campo: (l) => comp("expansiva", h, l.m).RMSE, fmt: (v) => L.fmt(v, 4) },
        { titulo: `h = ${h} desl.`, campo: (l) => comp("deslizante96", h, l.m).RMSE, fmt: (v) => L.fmt(v, 4) },
      ])), D.modelos.map((m) => ({ m: m, nome: L.nomeModelo(D, m, true) }))));

    opcoes($("vies-janela"), D.janelas, (j) => NOMES_JANELA[j]); opcoes($("vies-h"), D.horizontes);
    const vies = () => {
      const j = $("vies-janela").value, h = Number($("vies-h").value);
      const linhas = D.recortes.map((rec) => {
        const l = { recorte: rec };
        D.modelos.forEach((m) => { l[m] = D.vies_regime.find((r) => r.janela === j && r.h === h && r.recorte === rec && r.modelo === m).vies; });
        return l;
      });
      colocar("tabela-vies", tabela([{ titulo: "Recorte", campo: "recorte", texto: true }].concat(
        D.modelos.map((m) => ({ titulo: L.nomeModelo(D, m, true), campo: m, fmt: (v) => L.fmt(v, 3) }))), linhas));
    };
    $("vies-janela").onchange = vies; $("vies-h").onchange = vies; vies();

    opcoes($("diag-janela"), D.janelas, (j) => NOMES_JANELA[j]); opcoes($("diag-h"), D.horizontes);
    const colunar = (c, i) => Object.fromEntries(Object.keys(c).map((k) => [k, c[k][i]]));
    const linhasDe = (c, j, h, o) => c.janela.map((_, i) => i).filter((i) => c.janela[i] === j && c.h[i] === h && (!o || c.origem_m_t[i] === o)).map((i) => colunar(c, i));
    const atualizarOrigens = () => {
      const j = $("diag-janela").value, h = Number($("diag-h").value);
      opcoes($("diag-origem"), [...new Set(linhasDe(D.coef_ridge, j, h).map((r) => r.origem_m_t))]);
      diag();
    };
    const diag = () => {
      const j = $("diag-janela").value, h = Number($("diag-h").value), o = $("diag-origem").value;
      const coef = linhasDe(D.coef_ridge, j, h, o);
      const imp = linhasDe(D.importancia_rf, j, h, o).sort((a, b) => b.importancia_media - a.importancia_media);
      colocar("tabela-coef", tabela([{ titulo: `Ridge (α = ${coef.length ? L.fmt(coef[0].alpha, 3) : "—"}): atributo`, campo: "atributo", texto: true },
        { titulo: "coef. padronizado", campo: "coeficiente_padronizado", fmt: (v) => L.fmt(v, 4) }], coef));
      colocar("tabela-imp", tabela([{ titulo: "Random Forest (treino): atributo", campo: "atributo", texto: true },
        { titulo: "aumento do EQM (média)", campo: "importancia_media", fmt: (v) => L.fmt(v, 5) },
        { titulo: "desvio-padrão", campo: "importancia_dp", fmt: (v) => L.fmt(v, 5) }], imp));
    };
    $("diag-janela").onchange = atualizarOrigens; $("diag-h").onchange = atualizarOrigens; $("diag-origem").onchange = diag;
    atualizarOrigens();

    colocar("tabela-extrap", tabela([
      { titulo: "Janela", campo: "janela", texto: true }, { titulo: "h", campo: "h" },
      { titulo: "Modelo", campo: (r) => L.nomeModelo(D, r.modelo, true), texto: true },
      { titulo: "Fora do intervalo?", campo: (r) => (r.fora_intervalo_treino ? "fora" : "dentro") },
      { titulo: "N", campo: "N" }, { titulo: "RMSE", campo: "RMSE", fmt: (v) => L.fmt(v, 4) },
      { titulo: "RMSE / AR-sazonal", campo: "RMSE_rel_ar", fmt: (v) => L.fmt(v, 3) }, { titulo: "Viés", campo: "vies", fmt: (v) => L.fmt(v, 3) },
    ], D.extrapolacao_rf.filter((r) => r.modelo === "rf" || r.modelo === "ar_sazonal")));

    colocar("tabela-t07", tabela([
      { titulo: "Recorte", campo: "recorte", texto: true },
      { titulo: "Modelo", campo: (r) => (r.modelo in D.nomes ? L.nomeModelo(D, r.modelo, true) : "AR-sazonal desde 2005-12"), texto: true },
      { titulo: "RMSE", campo: "RMSE", fmt: (v) => L.fmt(v, 4) }, { titulo: "p de Holm", campo: "p_holm", fmt: (v) => L.fmt(v, 3, true) },
    ], D.ar_amostra_ml.filter((r) => r.recorte === "completo")));
    colocar("tabela-ancora", tabela([
      { titulo: "Âncora h = 1 (2013–2025): modelo", campo: (r) => L.nomeModelo(D, r.modelo, true), texto: true },
      { titulo: "N", campo: "N" }, { titulo: "MAE", campo: "MAE", fmt: (v) => L.fmt(v, 4) }, { titulo: "RMSE", campo: "RMSE", fmt: (v) => L.fmt(v, 4) },
    ], D.ancora_metricas));
    figuras("figuras-robustez", ["fig3", "fig4", "fig5", "fig6"]);
  }

  function fontes() {
    const linhas = Object.entries(D.fontes).map(([nome, caminho]) => ({ nome: nome, caminho: caminho }));
    const caixa = document.createElement("div");
    caixa.appendChild(tabela([{ titulo: "Fonte", campo: "nome", texto: true }, { titulo: "Arquivo no repositório", campo: "caminho", texto: true }], linhas));
    caixa.appendChild(tabela([{ titulo: "Arquivo congelado", campo: "arq", texto: true }, { titulo: "SHA-256", campo: "hash", texto: true }],
      Object.entries(D.sha256).map(([arq, hash]) => ({ arq: arq, hash: hash }))));
    colocar("fontes-conteudo", caixa);
  }

  function extensao() { $("aviso-extensao").textContent = D.aviso_extensao; }

  // Abas; o endereço com #nome-da-aba (ex.: index.html#placar) abre a aba diretamente.
  function abas() {
    const ativar = (nome) => {
      const existe = document.querySelector(`#abas button[data-aba="${nome}"]`);
      if (!existe) return;
      document.querySelectorAll("#abas button").forEach((x) => x.classList.toggle("ativa", x.dataset.aba === nome));
      document.querySelectorAll(".aba").forEach((s) => s.classList.toggle("ativa", s.id === "aba-" + nome));
    };
    document.querySelectorAll("#abas button").forEach((b) => {
      b.onclick = () => { ativar(b.dataset.aba); history.replaceState(null, "", "#" + b.dataset.aba); };
    });
    if (location.hash) ativar(location.hash.slice(1));
  }

  abas(); sintese(); serie(); metodo(); previsoes(); placar(); robustez(); fontes(); extensao();
})();
