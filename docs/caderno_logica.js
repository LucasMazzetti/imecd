// Caderno do IPCA v2 — lógica pura (sem DOM), testada por tests/test_frontend_p3.py via Node.
// Regras: só reexibe os números de window.DADOS_CADERNO (gerado de results/ por
// scripts/exportar_painel.py); não recalcula modelos, métricas nem testes; o veredito da
// DEC-016 vem pronto dos dados e nunca é inferido aqui.
(function (raiz) {
  "use strict";

  /** Formata um número com vírgula decimal e sinal de menos tipográfico (pt-BR); p-valores < 0,001 em notação científica se ``cientifico``. */
  function fmt(x, casas, cientifico) {
    if (x === null || x === undefined || Number.isNaN(x)) return "—";
    if (casas === undefined) casas = 4;
    if (cientifico && x !== 0 && Math.abs(x) < 0.001) {
      return x.toExponential(2).replace(".", ",").replace(/-/g, "−");
    }
    return x.toFixed(casas).replace(".", ",").replace(/-/g, "−");
  }

  /** Nome do modelo pela Seção 6.4 (forma completa ou curta). */
  function nomeModelo(dados, codigo, curto) {
    const tabela = curto ? dados.nomes_curtos : dados.nomes;
    if (!(codigo in tabela)) throw new Error("Modelo fora da Seção 6.4: " + codigo);
    return tabela[codigo];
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

  /** Veredito literal da DEC-016 (texto exportado) para ridge ou rf × AR-sazonal; nunca calculado no navegador. */
  function vereditoDec016(dados, janela, h, modelo) {
    const v = dados.veredito_dec016.find(
      (r) => r.janela === janela && r.h === Number(h) && r.modelo === modelo
    );
    if (!v) throw new Error("Sem veredito exportado para " + janela + "/" + h + "/" + modelo);
    return v.veredito;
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

  /** Soma (ou subtrai) meses a uma data "AAAA-MM". */
  function somarMeses(aaaamm, k) {
    const [a, m] = aaaamm.split("-").map(Number);
    const total = a * 12 + (m - 1) + k;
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
      regra_respeitada: somarMeses(ultimoMs, Number(h)) <= origem, n_treino: treino,
    };
  }

  const api = { fmt, nomeModelo, linhasPlacar, vereditoDec016, linhasDM, seriePrevisao, somarMeses, simularOrigem };
  raiz.CadernoLogica = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
