// Painel de resultados (nome do site: NOME_SITE em scripts/exportar_painel.py) — lógica pura (sem DOM), testada via Node (tests/test_frontend_p3.py e tests/test_painel_v3.py).
// Regras: só reexibe e organiza os números de window.DADOS_CADERNO (gerado de results/ por
// scripts/exportar_painel.py); não recalcula modelos, métricas nem testes; o veredito da DEC-016
// vem pronto dos dados e nunca é inferido aqui.
(function (raiz) {
  "use strict";

  const MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"];

  /** Formata um número com vírgula decimal e sinal de menos tipográfico (pt-BR); notação científica opcional para p < 0,001. */
  function fmt(x, casas, cientifico) {
    if (x === null || x === undefined || Number.isNaN(x)) return "—";
    if (casas === undefined) casas = 4;
    if (cientifico && x !== 0 && Math.abs(x) < 0.001) {
      return x.toExponential(2).replace(".", ",").replace(/-/g, "−");
    }
    return x.toFixed(casas).replace(".", ",").replace(/-/g, "−");
  }

  /** Inteiro com separador de milhar pt-BR. */
  function fmtInt(n) {
    return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  }

  /** "2022-07" → "jul/2022". */
  function fmtMes(aaaamm) {
    const [a, m] = aaaamm.split("-").map(Number);
    return MESES[m - 1] + "/" + a;
  }

  /** Nome do modelo pela Seção 6.4 (forma completa ou curta). */
  function nomeModelo(dados, codigo, curto) {
    const tabela = curto ? dados.nomes_curtos : dados.nomes;
    if (!(codigo in tabela)) throw new Error("Modelo fora da Seção 6.4: " + codigo);
    return tabela[codigo];
  }

  /** Nome de exibição de um recorte (ex.: "sem_2020_2022" → "sem 2020–2022"). */
  function nomeRecorte(dados, recorte) {
    return (dados.nomes_recortes && dados.nomes_recortes[recorte]) || recorte;
  }

  /** Linhas do placar (MAE, RMSE, viés e razões) de um (janela, h, recorte), na ordem da Seção 6.4. */
  function linhasPlacar(dados, janela, h, recorte) {
    const linhas = dados.metricas.filter(
      (r) => r.janela === janela && r.h === Number(h) && r.recorte === recorte
    );
    return dados.modelos.map((m) => {
      const r = linhas.find((x) => x.modelo === m);
      return {
        codigo: m, nome: nomeModelo(dados, m, false), N: r.N, MAE: r.MAE, RMSE: r.RMSE,
        vies: r.vies, RMSE_rel_ar: r.RMSE_rel_ar, MAE_rel_ar: r.MAE_rel_ar,
      };
    });
  }

  /** Métrica de um (janela, h, recorte, modelo). */
  function metrica(dados, janela, h, recorte, modelo, campo) {
    const r = dados.metricas.find((x) => x.janela === janela && x.h === Number(h) && x.recorte === recorte && x.modelo === modelo);
    if (!r) throw new Error("Métrica ausente: " + [janela, h, recorte, modelo].join("/"));
    return r[campo];
  }

  /** Veredito literal da DEC-016 (texto exportado) para ridge ou rf × AR-sazonal; nunca calculado no navegador. */
  function vereditoDec016(dados, janela, h, modelo) {
    const v = dados.veredito_dec016.find(
      (r) => r.janela === janela && r.h === Number(h) && r.modelo === modelo
    );
    if (!v) throw new Error("Sem veredito exportado para " + janela + "/" + h + "/" + modelo);
    return v.veredito;
  }

  /** Contagem dos vereditos exportados: total, quantos são "sem evidência de diferença" e a contagem por texto. */
  function contarVereditos(dados) {
    const porTexto = {};
    dados.veredito_dec016.forEach((r) => { porTexto[r.veredito] = (porTexto[r.veredito] || 0) + 1; });
    return { total: dados.veredito_dec016.length, sem: porTexto[dados.dec016.sem_evidencia] || 0, porTexto: porTexto };
  }

  /** [mínimo, máximo] de uma lista de números (ignora nulos). */
  function faixa(valores) {
    const v = valores.filter((x) => x !== null && x !== undefined && !Number.isNaN(x));
    return [Math.min(...v), Math.max(...v)];
  }

  /** Comparações DM de uma família em (janela, h), com nomes da Seção 6.4. */
  function linhasDM(dados, janela, h, familia) {
    return dados.dm
      .filter((r) => r.janela === janela && r.h === Number(h) && r.familia === familia)
      .map((r) => Object.assign({}, r, {
        nome_A: nomeModelo(dados, r.modelo_A, true),
        nome_B: nomeModelo(dados, r.modelo_B, true),
      }));
  }

  /** Casos da família primária em que a perda absoluta fica abaixo do nível, mas o veredito da DEC-016 não muda. */
  function casosPerdaAbsoluta(dados) {
    const nivel = dados.dec016.nivel;
    return dados.dm
      .filter((r) => r.familia === "primaria" && r.p_perda_absoluta !== null && r.p_perda_absoluta < nivel)
      .map((r) => Object.assign({}, r, { veredito: vereditoDec016(dados, r.janela, r.h, r.modelo_A) }));
  }

  /** Série observado × previsto de um modelo em (janela, h), opcionalmente restrita a um ano do alvo. */
  function seriePrevisao(dados, janela, h, modelo, ano) {
    const bloco = dados.previsoes[janela][String(h)];
    const p = bloco.modelos[modelo];
    const linhas = dados.alvos.map((alvo, i) => ({
      alvo: alvo, origem: bloco.origens[i], observado: dados.observado[i],
      previsto: p.previsto[i], erro: dados.observado[i] - p.previsto[i], n_treino: p.n_treino[i],
    }));
    return ano ? linhas.filter((l) => l.alvo.startsWith(String(ano))) : linhas;
  }

  /** Índice contínuo de um mês "AAAA-MM" (ano × 12 + mês − 1). */
  function indiceMes(aaaamm) {
    const [a, m] = aaaamm.split("-").map(Number);
    return a * 12 + (m - 1);
  }

  /** Soma (ou subtrai) meses a uma data "AAAA-MM". */
  function somarMeses(aaaamm, k) {
    const total = indiceMes(aaaamm) + k;
    return String(Math.floor(total / 12)) + "-" + String((total % 12) + 1).padStart(2, "0");
  }

  /** Simulador m(t): para uma origem, alvo, último m(s) do treino do ML (m(t) − h) e tamanhos de treino exportados. */
  function simularOrigem(dados, janela, h, origem) {
    const bloco = dados.previsoes[janela][String(h)];
    const i = bloco.origens.indexOf(origem);
    if (i < 0) throw new Error("Origem fora da sequência P3: " + origem);
    const ultimoMs = somarMeses(origem, -Number(h));
    const treino = {};
    dados.modelos.forEach((m) => { treino[m] = bloco.modelos[m].n_treino[i]; });
    return {
      origem: origem, alvo: dados.alvos[i], ultimo_mes_conhecido: origem,
      ultimo_ms_ml: ultimoMs, rotulo_mais_recente_ml: somarMeses(ultimoMs, Number(h)),
      regra_respeitada: somarMeses(ultimoMs, Number(h)) <= origem, n_treino: treino, indice: i,
    };
  }

  /** Intervalos da linha do tempo de uma origem: meses-base e rótulos do ML, amostra da econometria e lacuna até o alvo.

   Tudo é derivado do tamanho de treino gravado (n_treino) e da regra m(s) + h ≤ m(t): o ML usa
   meses-base de (m(t) − h − n + 1) a (m(t) − h), cujos rótulos vão até m(t); a econometria usa
   os n meses publicados até m(t).
   */
  function janelaTreino(dados, janela, h, origem) {
    const s = simularOrigem(dados, janela, h, origem);
    const nMl = s.n_treino.ridge, nEcon = s.n_treino.ar_sazonal;
    const fimBase = s.ultimo_ms_ml;
    return {
      origem: origem, alvo: s.alvo, h: Number(h), gap_validacao: Number(h) - 1,
      ml_base: [somarMeses(fimBase, -(nMl - 1)), fimBase], ml_rotulos: [somarMeses(fimBase, -(nMl - 1) + Number(h)), origem],
      econ: [somarMeses(origem, -(nEcon - 1)), origem], n_ml: nMl, n_econ: nEcon,
      meses_ate_alvo: indiceMes(s.alvo) - indiceMes(origem), regra_respeitada: s.regra_respeitada,
    };
  }

  /** Cor de fundo e de texto de uma razão numa escala divergente centrada em 1 (cinza no 1; azul-petróleo abaixo, terracota acima). */
  function corDivergente(valor, desvioMax) {
    const neutro = [230, 226, 216], abaixo = [38, 110, 120], acima = [181, 83, 47];
    const t = Math.max(-1, Math.min(1, (valor - 1) / (desvioMax || 1)));
    const alvo = t < 0 ? abaixo : acima;
    const a = Math.abs(t);
    const rgb = neutro.map((c, k) => Math.round(c + (alvo[k] - c) * a));
    const luz = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255;
    return { fundo: "rgb(" + rgb.join(",") + ")", texto: luz < 0.55 ? "#ffffff" : "#2b2b2b" };
  }

  /** Âncora do P3 × Semana 10 nos modelos comuns: MAE e RMSE dos dois lados e a maior diferença absoluta. */
  function compararAncora(dados) {
    const linhas = dados.semana10.metricas.filter((r) => r.codigo).map((r) => {
      const p3 = dados.ancora_metricas.find((x) => x.modelo === r.codigo);
      return { codigo: r.codigo, mae_p3: p3.MAE, mae_s10: r["MAE (p.p.)"], rmse_p3: p3.RMSE, rmse_s10: r["RMSE (p.p.)"] };
    });
    const difs = linhas.flatMap((l) => [Math.abs(l.mae_p3 - l.mae_s10), Math.abs(l.rmse_p3 - l.rmse_s10)]);
    return { linhas: linhas, maior_diferenca: Math.max(...difs) };
  }

  /**
   * Modos de exibição após uma tecla ("p" ou "s"). O Modo Seminário é o Modo Apresentação com um roteiro:
   * S liga os dois juntos e, ao sair, desliga os dois; P alterna a apresentação e, se ela for desligada
   * durante o seminário, o seminário também termina. Devolve um novo objeto {apresentacao, seminario}.
   */
  function alternarModos(estado, tecla) {
    const e = { apresentacao: !!estado.apresentacao, seminario: !!estado.seminario };
    if (tecla === "s") {
      e.seminario = !e.seminario;
      e.apresentacao = e.seminario;
    } else if (tecla === "p") {
      e.apresentacao = !e.apresentacao;
      if (!e.apresentacao) e.seminario = false;
    }
    return e;
  }

  /**
   * Índice do passo do seminário depois de avançar (delta = +1) ou voltar (−1), preso ao intervalo [0, n − 1]; −1 sem passos.
   * Com ``fora`` verdadeiro (a seção exibida não é a do passo i, por exemplo após o Voltar do navegador ou o menu),
   * Anterior e Próxima primeiro devolvem ao passo i, sem pular etapa.
   */
  function passoSeminario(n, i, delta, fora) {
    if (!n) return -1;
    return Math.max(0, Math.min(n - 1, fora ? i : i + delta));
  }

  /**
   * Sincroniza o passo com a seção exibida (endereço #id): devolve {passo, fora}. Se a seção é um passo do roteiro,
   * o passo passa a ser ela; se não é, o passo anterior é mantido e ``fora`` fica verdadeiro.
   * Se a mesma seção aparece em mais de um passo, vale o passo atual (quando é um deles); senão, a ocorrência
   * mais próxima do passo atual (a adjacente, no Voltar/Avançar), e no empate a anterior.
   */
  function sincronizarPasso(passos, idSecao, passoAtual) {
    let escolhido = -1;
    passos.forEach((p, i) => {
      if (p.id !== idSecao) return;
      if (escolhido < 0 || Math.abs(i - passoAtual) < Math.abs(escolhido - passoAtual)) escolhido = i;
    });
    return escolhido >= 0 ? { passo: escolhido, fora: false } : { passo: passoAtual, fora: true };
  }

  /**
   * Passo ao voltar/avançar no histórico. ``guardado`` é o índice gravado na entrada do histórico (history.state)
   * quando o seminário navegou até ela: se ainda aponta para a seção exibida, é restaurado exatamente (resolve
   * seções repetidas, como A → B → A e A → A → B). Sem índice válido (entrada criada pelo menu ou pelo endereço),
   * vale ``sincronizarPasso``.
   */
  function restaurarPasso(passos, idSecao, passoAtual, guardado) {
    if (Number.isInteger(guardado) && guardado >= 0 && guardado < passos.length && passos[guardado].id === idSecao) {
      return { passo: guardado, fora: false };
    }
    return sincronizarPasso(passos, idSecao, passoAtual);
  }

  /**
   * Para onde levar o foco de teclado na barra do seminário quando o botão focado fica desativado
   * (Próxima na última tela, Anterior na primeira): para o outro botão de navegação, ou para Sair. ``null`` = manter.
   */
  function focoBarraSeminario(focado, anteriorDesativado, proximaDesativado) {
    if (focado === "seminario-proxima" && proximaDesativado) return anteriorDesativado ? "seminario-sair" : "seminario-anterior";
    if (focado === "seminario-anterior" && anteriorDesativado) return proximaDesativado ? "seminario-sair" : "seminario-proxima";
    return null;
  }

  /** Texto da barra do Modo Seminário: posição no roteiro, tempo e bloco do roteiro falado e a seção exibida. */
  function textoPassoSeminario(passo, i, n, fora) {
    if (fora) {
      return "Seminário · seção fora do roteiro · Anterior ou Próxima voltam à tela " + (i + 1) + " de " + n + " (" + passo.secao + ")";
    }
    return "Seminário · tela " + (i + 1) + " de " + n + " · [" + passo.tempo + "] " + passo.bloco + " — " + passo.secao +
      " · → avança, ← volta, S encerra";
  }

  // ============================================ Fase EXT (DEC-031): só localiza e organiza linhas de ext_t02 e ext_t03
  /** Nomes da extensão: ARX, LASSO e Focus aqui; os modelos do P3 pela Seção 6.4 (forma curta). */
  const NOMES_EXT = { arx: "ARX", lasso: "LASSO", focus: "Focus" };

  /** Rótulo de um modelo da extensão com o conjunto, como no artigo: "ARX (G2)"; o Focus puro fica só "Focus". */
  function nomeExt(dados, modelo, conjunto) {
    const nome = NOMES_EXT[modelo] || nomeModelo(dados, modelo, true);
    return modelo === "focus" ? nome : nome + " (" + conjunto + ")";
  }

  /** Métrica de ext_t02 (``ext_metricas``) de um (janela, h, conjunto, modelo); erro se a linha não existir. */
  function metricaExt(dados, janela, h, conjunto, modelo, campo) {
    const r = dados.ext_metricas.find((x) => x.janela === janela && x.h === Number(h) && x.conjunto === conjunto && x.modelo === modelo);
    if (!r) throw new Error("Métrica da extensão ausente: " + [janela, h, conjunto, modelo].join("/"));
    return r[campo];
  }

  /** Par de ext_t03 (``ext_pares``) A × B em (janela, h); erro se não houver exatamente um. */
  function parExt(dados, janela, h, modeloA, conjuntoA, modeloB, conjuntoB) {
    const r = dados.ext_pares.filter((x) => x.janela === janela && x.h === Number(h) && x.modelo_A === modeloA &&
      x.conjunto_A === conjuntoA && x.modelo_B === modeloB && x.conjunto_B === conjuntoB);
    if (r.length !== 1) throw new Error("Par da extensão ausente ou repetido: " + [janela, h, modeloA, conjuntoA, modeloB, conjuntoB].join("/"));
    return r[0];
  }

  /** Pares com veredito pela DEC-016 (texto literal diferente de "sem evidência de diferença"), na ordem do CSV. */
  function vereditosExt(dados) {
    return dados.ext_pares.filter((r) => r.veredito !== dados.dec016.sem_evidencia);
  }

  /** Pares da extensão de um (janela, h), na ordem do CSV. */
  function paresExt(dados, janela, h) {
    return dados.ext_pares.filter((r) => r.janela === janela && r.h === Number(h));
  }

  /** Horizontes do painel que não aparecem em ``grupos`` (lista de objetos com ``h``), na ordem de ``dados.horizontes``. */
  function horizontesFora(dados, grupos) {
    const com = new Set(grupos.map((g) => g.h));
    return dados.horizontes.filter((h) => !com.has(h));
  }

  /** Junta itens em português: ["a"] → "a"; ["a", "b", "c"] → "a, b e c". */
  function juntarLista(itens) {
    if (itens.length <= 1) return itens.join("");
    return itens.slice(0, -1).join(", ") + " e " + itens[itens.length - 1];
  }

  // ---------------------------------------------------------------- 2026: avaliação descritiva e nov/2026
  /** Ano de uma data "AAAA-MM" ou "AAAA-MM-DD": "2005-01" → "2005". */
  function ano(data) {
    return String(data).split("-")[0];
  }

  /** "2026-12-11" → "11/12/2026". */
  function fmtData(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso));
    if (!m) throw new Error("Data fora do formato AAAA-MM-DD: " + iso);
    return m[3] + "/" + m[2] + "/" + m[1];
  }

  /** "2026-12-09T01:19:12-03:00" → {data: "09/12/2026", hora: "01:19", fuso: "-03:00"}. */
  function fmtDataHora(iso) {
    const m = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):\d{2}([+-]\d{2}:\d{2}|Z)$/.exec(String(iso));
    if (!m) throw new Error("Data e hora fora do formato ISO 8601: " + iso);
    return { data: fmtData(m[1]), hora: m[2], fuso: m[3] };
  }

  /**
   Linhas na ordem fixa de dados.modelos (nunca ordenadas pelo valor): uma linha por modelo, achada
   pelo campo "modelo". Erro se faltar, repetir ou sobrar algum modelo.
   */
  function porModelo(dados, linhas) {
    const saida = dados.modelos.map((m) => {
      const achadas = linhas.filter((l) => l.modelo === m);
      if (achadas.length !== 1) throw new Error("Modelo ausente ou repetido: " + m);
      return achadas[0];
    });
    if (linhas.length !== saida.length) throw new Error("Linhas com modelo fora da lista do painel");
    return saida;
  }

  /**
   Partes de um texto entre as quais o navegador pode quebrar a linha: só dentro de "palavras" longas (como uma
   URL ou um caminho de arquivo), depois de "/", "_", "." ou "-". Juntar as partes devolve o texto original,
   letra por letra; caderno.js põe um <wbr> (que não tem texto) entre elas, para a palavra não passar da borda.
   */
  function partesQuebraveis(texto) {
    const LONGA = 24;
    const partes = [];
    let atual = "";
    String(texto).split(/(\s+)/).forEach((tok) => {
      if (tok.length <= LONGA || /\s/.test(tok)) { atual += tok; return; }
      tok.split(/(?<=[\/_.\-])/).forEach((pedaco, i) => {
        if (i === 0) { atual += pedaco; return; }
        partes.push(atual);
        atual = pedaco;
      });
    });
    partes.push(atual);
    return partes;
  }

  /** Período de meses: ("2026-01", "2026-10") → "jan–out/2026"; anos diferentes → "nov/2025–fev/2026". */
  function fmtPeriodo(inicio, fim) {
    const [ai, mi] = inicio.split("-").map(Number), [af, mf] = fim.split("-").map(Number);
    if (ai === af) return MESES[mi - 1] + "–" + MESES[mf - 1] + "/" + af;
    return fmtMes(inicio) + "–" + fmtMes(fim);
  }

  /** Previsões de nov/2026 (ext_prospectiva) de uma janela, na ordem fixa dos modelos. */
  function prospectivaJanela(dados, janela) {
    return porModelo(dados, dados.ext_prospectiva.previsoes.filter((p) => p.janela === janela));
  }

  /** Linhas de ext_avaliacao_2026 de uma janela e de um horizonte h, na ordem fixa dos modelos. */
  function avaliacao2026(dados, janela, h) {
    return porModelo(dados, dados.ext_avaliacao_2026.filter((r) => r.janela === janela && r.h === h));
  }

  const api = {
    MESES, fmt, fmtInt, fmtMes, nomeModelo, nomeRecorte, linhasPlacar, metrica, vereditoDec016, contarVereditos, faixa,
    linhasDM, casosPerdaAbsoluta, seriePrevisao, indiceMes, somarMeses, simularOrigem, janelaTreino, corDivergente,
    compararAncora, alternarModos, passoSeminario, sincronizarPasso, restaurarPasso, focoBarraSeminario, textoPassoSeminario,
    NOMES_EXT, nomeExt, metricaExt, parExt, vereditosExt, paresExt, horizontesFora, juntarLista,
    ano, fmtData, fmtDataHora, porModelo, prospectivaJanela, avaliacao2026, fmtPeriodo, partesQuebraveis,
  };
  raiz.CadernoLogica = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
