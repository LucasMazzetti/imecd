# ESPECIFICAÇÃO DO PROJETO IMECD — Previsão do IPCA mensal: machine learning × modelos estatísticos

**Versão:** 1.0 · **Data:** 05/12/2026
**Autor:** Lucas Sanábio Mazzetti Ferreira — Ciências Econômicas, UFJF
**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (IMECD) — Prof. Dr. Paulo César Coimbra Lisbôa
**Status:** núcleo técnico da Etapa 3 concluído e validado; **sprint de entrega da Etapa 3 até quarta, 09/12/2026, 23:59**; extensão Focus/exógenas planejada para o artigo final (Semana 15, data a confirmar).

---

## Sumário

0. Como usar este documento
1. Visão geral (o que é, pergunta, princípios, o que NÃO é, glossário)
2. A disciplina: avaliações, critérios e retornos do professor
3. Histórico do projeto (Etapa 1 → Semana 10 → V6 → Plano v7 → Etapa 3)
4. Estado atual (implementado · executado · validado · entregue)
5. Resultados obtidos até aqui
6. Registro de decisões (DEC) com motivo
7. Arquitetura e estrutura de pastas
8. Fluxo completo (dados → previsões → avaliação → artigo; e fluxo de trabalho com as IAs)
9. Formatos de arquivo
10. Segurança metodológica e tratamento de erros
11. Mudanças planejadas e mudanças canceladas
12. Roteiro de fases com critério de pronto
13. Pedidos prontos para colar no Claude Code (sprint da Etapa 3)
14. Plano de testes
15. Lições aprendidas e riscos
16. Ideias para depois
- Apêndice A — Instruções para colar no projeto do Claude
- Apêndice B — Arquivos para subir no projeto do Claude
- Apêndice C — Prompt para outra IA fazer a revisão rigorosa
- Apêndice D — Atualização para o Gem coordenador
- Apêndice E — Comandos úteis (PowerShell)
- Apêndice F — Fontes e referências a verificar

---

## 0. Como usar este documento

- **É a fonte de verdade do projeto.** Quando houver conflito entre este documento e uma conversa, vale este documento; quando houver conflito entre este documento e o repositório, vale o repositório (`docs/diario_decisoes.md`, `results/`), e este documento deve ser corrigido.
- **Quem usa:**
  - **Lucas** — decide, executa comandos, escreve o texto autoral do artigo.
  - **Claude do projeto (claude.ai)** — guardião desta especificação: tira dúvidas, avalia mudanças e ideias novas, confere fontes, decide com Lucas e atualiza este documento ao fechar cada fase. Devolve blocos prontos para colar no Gem.
  - **Gem "Coordenador IMECD" (Gemini)** — sequencia os prompts para Claude Code, Codex e Antigravity e confere as evidências. Quando aparecer dúvida, decisão, otimização ou ideia nova, gera um bloco **"LEVAR AO CLAUDE DO PROJETO"**.
  - **Claude Code** — executor. **Codex** — revisor independente. **Antigravity** — opcional (ajustes visuais).
  - **Outra IA (revisão externa)** — recebe este documento e o prompt do Apêndice C.
- **Atualização:** ao fechar cada fase, o Claude do projeto gera a versão seguinte (1.1, 1.2…) com o que mudou.

---

## 1. Visão geral

### 1.1 O que é

Um estudo empírico, reprodutível e pré-registrado que compara a precisão fora da amostra de modelos de machine learning (Ridge, Random Forest) e de modelos estatísticos tradicionais (AR com sazonalidade, SARIMA, benchmarks simples) na previsão da **variação mensal do IPCA brasileiro**, com artigo científico (IMRaD, ABNT), repositório público no GitHub, painel interativo de resultados e seminário.

### 1.2 Pergunta de pesquisa (formulada pelo professor)

> *Modelos de machine learning conseguem prever a inflação mensal brasileira com maior precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?*

### 1.3 Tese do artigo

Experimento controlado sobre o **conjunto de informação**. No núcleo, todos os modelos recebem só a história do próprio IPCA e o calendário, com as mesmas origens, os mesmos alvos e as mesmas regras de disponibilidade. A pergunta passa a ser: *quanto a flexibilidade do ML acrescenta quando a informação é a mesma?* A literatura brasileira que encontra ganhos de ML usa centenas de séries; este trabalho oferece o contraponto univariado. A extensão (Focus e exógenas) mostra o que muda quando a informação aumenta.

### 1.4 Princípios

1. **Pré-registro:** toda decisão metodológica é registrada (DEC) antes de ver os resultados que ela afeta.
2. **Sem vazamento:** só entra informação disponível na data de cada previsão; regras com `assert` no código.
3. **Regra de decisão fixa (DEC-016):** "supera" só com razão RMSE < 1 **e** p de Diebold-Mariano ajustado por Holm < 0,05.
4. **Resultado nulo é resultado:** relatar sem distorção, nos dois sentidos.
5. **Reprodutibilidade:** dados congelados com SHA-256, verificador independente, testes automáticos, reprodução em pasta limpa.
6. **Transparência no uso de IA:** decisões do autor, código gerado por IA e verificação feita são declarados separadamente.

### 1.5 O que o projeto NÃO é

- Não é um sistema de previsão em produção nem um produto.
- Não afirma causalidade.
- Não declara vencedor sem cumprir a DEC-016; "sem diferença detectável" não é "equivalência".
- O painel não é requisito da disciplina; é apoio ao seminário e ao repositório.
- Os resultados do V6 (versão anterior) não são resultados do artigo.

### 1.6 Glossário

| Termo | Significado |
|---|---|
| IPCA mensal | Variação percentual do IPCA no mês (SIDRA, tabela 1737, variável 63) |
| m(t), origem | Último mês com IPCA publicado na data da previsão |
| h, horizonte | Quantos meses à frente se prevê. **O alvo em h é a variação mensal pontual do mês m(t)+h** (não a inflação acumulada) |
| Alvo | Mês cuja inflação se tenta prever |
| Janela expansiva | O treino cresce a cada origem (desde 2005) |
| Janela deslizante (W = 96) | O treino usa sempre os últimos 96 meses |
| Previsão direta | Um modelo por horizonte (ML) |
| Previsão iterada | O modelo prevê um passo e reusa a própria previsão (AR, SARIMA) |
| AR-sazonal | AR(p) com intercepto e, se o AIC preferir, dummies mensais; p ∈ {1,…,6}; "ARIMA(p,0,0)" da Semana 10 |
| MAE / RMSE | Erro absoluto médio / raiz do erro quadrático médio, em pontos percentuais (p.p.) |
| DM-HLN | Teste de Diebold-Mariano com a correção de Harvey, Leybourne e Newbold |
| Holm | Ajuste de p-valores para comparações múltiplas |
| Família primária | {Ridge × AR-sazonal, RF × AR-sazonal}, por horizonte e janela |
| Pseudo-fora-da-amostra | Os algoritmos não veem o futuro, mas o pesquisador já conhecia o período de avaliação |
| Vintage | Versão de um dado como estava publicada numa data passada |
| P3 | Protocolo técnico da Etapa 3 (seção 6) |
| G0 / G1 / G2 | Conjuntos de informação da extensão: só IPCA / + Focus / + Focus e exógenas |

---

## 2. A disciplina: avaliações, critérios e retornos do professor

### 2.1 Avaliações

| Avaliação | Peso | Situação |
|---|---|---|
| Etapa 1 — Proposta e plano de dados (Semana 6) | 15% | Entregue. Nota 12,5/15 |
| Etapa 2 — EDA e modelagem (Semana 10) | 20% | Entregue. Nota **9** (escala e divisão por critério pedidas ao professor; ainda sem resposta) |
| **Etapa 3 — Resultados, robustez e draft do artigo** | **15%** | **Prazo: quarta, 09/12/2026, 23:59**, pelo formulário "IMECD-2026 - 3a Etapa do Trabalho" |
| Artigo final (Semana 15) | 25% | Data a confirmar |
| Seminário (Semana 15): 10 min + 5 min de arguição | 10% | Data a confirmar |
| Participação e laboratórios | 15% | Fora do escopo deste documento |

### 2.2 O que a Etapa 3 exige (texto do formulário)

- Consolidação dos resultados finais do(s) modelo(s), incluindo **testes de robustez** e **validação fora da amostra**.
- **Discussão crítica dos resultados à luz da literatura** revisada.
- **Rascunho completo do artigo**, IMRaD, **15 a 25 páginas**, normas ABNT.
- **Declaração de uso de IA generativa**, especificando etapas em que Gemini, NotebookLM, ChatGPT e/ou Claude foram usados.
- Campos do formulário: nome, matrícula, turno (Integral/Noturno) e **link do repositório GitHub com dados, notebook e artigo, bem documentado em README.md**.

### 2.3 Critérios qualitativos (artigo final)

1. Clareza e relevância da pergunta; originalidade da contribuição.
2. Rigor metodológico: estratégia empírica, validade da identificação, robustez.
3. Qualidade técnica da implementação (reprodutibilidade do código).
4. Redação científica, ABNT e IMRaD.
5. Uso crítico, transparente e declarado de IA generativa.

Plano de curso: https://pccoimbra.weebly.com/plano-de-curso---python-dados-ml-e-ia.html

### 2.4 Retorno do professor — Etapa 1

- Proposta elogiada (pergunta clara, hipóteses comparáveis, fontes oficiais, validação temporal), mas com possibilidades demais.
- Recomendou começar com: SIDRA 1737; 2005–2025; h = 1; ingênuo; ARIMA; Ridge; Random Forest; janela expansiva; MAE e RMSE.
- Variáveis explicativas só se disponíveis na data de cada previsão.
- Focus, exógenas e renda como extensões posteriores.
- Literatura: aprofundar resultados brasileiros e **em que condições o ML supera os métodos tradicionais** (ponto em que perdeu nota).

### 2.5 Retorno do professor — Etapa 2 (prioridades para a Etapa 3)

1. Estender a avaliação aos horizontes 2, 3, 6 e 12 com DM + Holm.
2. Esclarecer na declaração de IA a fronteira entre decisões analíticas do autor e código herdado do V6 gerado por outra ferramenta.
3. Quantificar (ou discutir a direção provável) do viés da avaliação pseudo-fora-da-amostra.
4. Comentar a queda do poder explicativo da sazonalidade entre treino inicial e avaliação (36% → 18%).
5. Avançar para a extensão com Focus e exógenas macro, com a regra de divulgação estrita (corte no dia 15).
6. Manter o relato sem distorção de resultados nulos, mesmo se os próximos resultados favorecerem o ML.

---

## 3. Histórico do projeto

| Período | Marco |
|---|---|
| Out/2026 | Escolha do tema (previsão do IPCA com ML × tradicionais). Etapa 1 entregue (12,5/15) |
| Out–nov/2026 | **V6**: repositório amplo (h = 1 a 12, SARIMA, Focus, exógenas, faixas de renda, atlas, dashboard) feito com apoio de Gemini/Antigravity. Diferia da recomendação do professor (amostra desde 2004, avaliação até 2026-09, outra especificação) |
| 17/10/2026 | Extração congelada do IPCA (SIDRA 1737), com SHA-256 |
| 23–29/11/2026 | **Semana 10 (Etapa 2)**: notebook de 63 células + relatório ABNT de 8 páginas, reexecutados no PC do autor com resultados idênticos. Enviada |
| 25/11/2026 | **Plano de Conclusão v7**: DEC-013 a DEC-017, protocolo P3, pacotes de trabalho WP-00 a WP-17 |
| 25–27/11/2026 | **Etapa 3, núcleo técnico** no repositório novo `imecd-previsao-ipca` (Claude Code executou; Codex revisou) |
| 27/11/2026 | Painel v3; limpeza da pasta (V6 e Semana 10 movidos para `_arquivo`); correções da revisão do Codex; merge e push |
| 28/11/2026 | Auditoria independente do Codex (reprodução em Python 3.13 e 3.15); Parte A do painel ("Observatório de Inflação e Renda"); e-mail ao professor (sem resposta) |
| 01/12/2026 | Fase 1 fechada (main = origin/main em `61a4635`); diagnóstico das referências NÃO VERIFICADAS |
| 03/12/2026 | Retorno do professor sobre a Etapa 2 (seção 2.5); revisão do plano |
| 05/12/2026 | Esta especificação; prazo da Etapa 3 conhecido (09/12) |

---

## 4. Estado atual

| Item | Implementado | Executado | Validado | Entregue |
|---|---|---|---|---|
| Etapa 1 (proposta) | ✅ | — | — | ✅ |
| Etapa 2 (notebook + relatório) | ✅ | ✅ | ✅ (reprodução no PC do autor) | ✅ |
| Protocolo P3 (5 horizontes × 2 janelas × 7 modelos) | ✅ | ✅ (10.080 previsões) | ✅ (verificador + Codex) | parte do draft |
| Métricas e DM (e3_t01, e3_t02) | ✅ | ✅ | ✅ | parte do draft |
| Diagnósticos e3_t03–e3_t07 | ✅ | ✅ | ✅ | parte do draft |
| Figuras fig1–fig6 (200 dpi) | ✅ | ✅ | ✅ | parte do draft |
| Notebook 02 (Etapa 3) | ✅ | ✅ | ✅ | — |
| Rascunho do artigo (`article/artigo_final.md`, prévia de 19 páginas) | ✅ (estrutura) | — | **não**: 14 NÃO VERIFICADO + 30 células "NV" na Tabela 2; redação autoral pendente | — |
| Declaração de IA no formato pedido pelo professor | **não** | — | — | — |
| Diagnóstico de sazonalidade (36% → 18%) | **não** | — | — | — |
| Discussão/medida do viés pseudo-fora-da-amostra | parcial (citado como limitação) | — | — | — |
| Painel "Observatório de Inflação e Renda" (11 seções, modo seminário) | ✅ | ✅ | ✅ (Codex, com 1 ressalva) | — |
| Repositório GitHub | ✅ | — | ✅ (main = origin/main, `61a4635`) | — |
| Extensão Focus/exógenas | **não** (código no V6 arquivado) | — | — | — |

**Repositório:** `C:\projetos\imecd\imecd-previsao-ipca` · GitHub **https://github.com/LucasMazzetti/imecd-previsao-ipca** (a conta antiga `joelCruel77` foi renomeada para `LucasMazzetti`; o remote local deve apontar para o endereço novo; o repositório precisa estar **público** para o formulário).
**Verificação:** `verificar_resultados.py` → TUDO CONFERE; suíte com cerca de 595 testes; reprodução confirmada em Python 3.13.18 e 3.15.0.
**Encerramento (`scripts/conferir_encerramento.py`):** 2 de 8 (prontos: comandos de reprodução e declaração de IA no README; faltam: revisão por pares, NÃO VERIFICADO no artigo, redação autoral, 2 ensaios < 10 min, link público, tag v1.0-final). O script conta 13 NÃO VERIFICADO; o real é 14 (há uma ocorrência quebrada em duas linhas).

---

## 5. Resultados obtidos até aqui

### 5.1 Semana 10 (h = 1; alvos 2013-01 a 2025-12; N = 156; janela expansiva)

| Modelo | MAE (p.p.) | RMSE (p.p.) | RMSE/ARIMA |
|---|---|---|---|
| Ingênuo | 0,2771 | 0,3657 | 1,1249 |
| ARIMA(p,0,0) | 0,2431 | 0,3251 | 1,0000 |
| Ridge | 0,2424 | 0,3253 | 1,0005 |
| Random Forest | 0,2401 | 0,3288 | 1,0114 |

- DM-HLN (p bilateral): ARIMA × ingênuo 0,0068; Ridge × ingênuo 0,0228; RF × ingênuo 0,0706; Ridge × ARIMA 0,9835; RF × ARIMA 0,7830; RF × Ridge 0,7150. Com Holm, só ARIMA × ingênuo < 0,05 (p ajustado 0,041).
- O AIC escolheu dummies sazonais em 153 de 156 origens e AR(1) em 100. Ridge escolheu α = 31,623 em 132 origens. RF sempre escolheu `max_features = 0.5`.
- Maiores erros, comuns a todos: jul/2022, jun/2018, fev/2025, mar/2022.
- Especificação do AR sustentada só com 2005–2012 (seção 6.4 do notebook).

### 5.2 Etapa 3 — protocolo P3 (alvos comuns 2014-01 a 2025-12, N = 144)

- **Grade:** 2 janelas × 5 horizontes (1, 2, 3, 6, 12) × 7 modelos (ingênuo, média de 12 meses, sazonal, AR-sazonal, SARIMA, Ridge, RF) = 10.080 previsões; e3_t01 (420 linhas de métricas), e3_t02 (110 testes DM).
- **Resultado principal (DEC-016):** nos 20 pares da família primária (Ridge e RF × AR-sazonal, 5 h × 2 janelas), veredito **"sem evidência de diferença"** em todos. Razão RMSE ML/AR-sazonal entre 1,009 e 1,087 (o ML teve RMSE pontual um pouco maior em todos os casos); p de Holm entre 0,289 e 1,000.
- **Âncora h = 1 (2013–2025, N = 156):** reproduz exatamente a Semana 10 (0,3251 / 0,3253 / 0,3288).
- **Sensibilidade:** em RF × AR-sazonal, deslizante, h = 12, a perda absoluta dá p ≈ 2,38·10⁻⁸ (variância sem ponderação muito baixa), mas o veredito principal não muda (p principal 0,1668; Holm 0,3335). DEC-018: 2 comparações não aplicáveis (p = NaN). Fallback de variância: 0 de 110.
- **Diagnósticos:**
  - Viés médio troca de sinal entre subperíodos (2014–16, 2017–19, 2020–22, 2023–25).
  - Ridge: coeficiente de `lag_1` positivo em 12 de 12 origens de janeiro (expansiva, h = 1) → persistência.
  - RF: nos 8 a 13 alvos fora do intervalo [mín., máx.] dos rótulos de treino, todos os modelos erram mais, e a razão RMSE RF/AR-sazonal sobe (≈ 1,02–1,19 fora × ≈ 0,95–1,07 dentro). Leitura descritiva: árvores não extrapolam.
  - AR estimado desde 2005-12 (mesma amostra efetiva do ML), h = 1: RMSE 0,3356 (sensibilidade e3_t07).
- **Interpretação (a discutir no artigo):** com só a história do IPCA, a estrutura relevante (persistência + sazonalidade) é quase linear; o ML não tem informação a mais para explorar.

---

## 6. Registro de decisões

| DEC | Tema | Decisão | Motivo | Situação |
|---|---|---|---|---|
| 001–010 | V6 | Decisões do projeto anterior | — | Histórico (ver diário) |
| 011–012 | Semana 10 | Revisão crítica: "pseudo-fora-da-amostra", conclusão com RMSE e MAE, DM-HLN principal com sensibilidade, pacote autônomo | Rigor e transparência | Registradas |
| 013 | Desenho P3 | SIDRA 1737 (17/10/2026); 2005–2025; h ∈ {1,2,3,6,12} com alvo pontual; alvos comuns 2014–2025 (N = 144) + âncora h = 1 2013–2025; modelos: ingênuo, média12, sazonal, AR-sazonal (iterado), SARIMA MV exata (grade V6, robustez), Ridge e RF (diretos, 26 atributos); janelas expansiva e deslizante W = 96; MAE, RMSE, razões, viés; subperíodos; random_state = 42 | Comparar todos os horizontes nos mesmos meses; ML com exemplos suficientes em h = 12 (74 × 62) | Registrada |
| 014 | Treino e validação | Treino ML com `max(m(s)) + h ≤ m(t)`; deslizante m(s) ≥ m(t) − 84; `TimeSeriesSplit(3, 12, gap = h − 1)` com sub-treino ≥ 24; grades fixas de Ridge e RF | Sem vazamento em h > 1 | Registrada |
| 015 | Inferência | DM principal: perda quadrática, HLN, variância com autocovariâncias até h − 1 (fallback Bartlett); sensibilidades Bartlett, Newey-West 4, perda absoluta; Holm por família (primária e secundária) | Validade para h > 1 e controle de múltiplas comparações | Registrada |
| 016 | Critério de decisão | ML supera AR-sazonal em h só se razão RMSE < 1 **e** p Holm (família primária) < 0,05; senão "sem evidência de diferença"; MAE × RMSE divergentes → relatar ambos | Evitar declarar vencedor por acaso | Registrada |
| 017 | Escopo | Focus condicionado ao tempo; exógenas como trabalho futuro; renda/atlas como extensão exploratória | Orientação da Etapa 1 | **Superada em parte** pelo retorno da Etapa 2 (DEC-023) |
| 018 | Execução | Comparações não aplicáveis com p = NaN, preservadas | Casos degenerados | Registrada |
| 019 | Execução | Calendário fixo de revisão do SARIMA e alcance da janela deslizante na seleção periódica | Clareza operacional | Registrada (durante a execução; declarar no artigo) |
| 020 | Território e renda | Pesos do Ipea/POF, população IBGE, SIDRA 7060, selos medido/estimado/simulado | Complemento do painel | **Proposta e congelada** |
| 021 | Modelos novos | LASSO, ElasticNet, combinação | Robustez | **Fundida na DEC-023**: só LASSO; ElasticNet e combinação **cancelados** (registrar) |
| 022 | Treino desde 2000 | Sensibilidade do início do treino | Mais exemplos | **Cancelada** (registrar): tempo realocado ao pedido do professor; Focus/exógenas cobrem desde 2005 |
| 023 | Extensão Focus + exógenas | Corte no dia 15; G0/G1/G2; Focus como benchmark e como preditor; exógenas do V6 (Selic, câmbio, IBC-Br, EPU) com defasagens de divulgação; modelos Ridge, LASSO, RF em G1/G2; família "extensão" com Holm próprio; mesma DEC-016 | Pedido 5 do professor; tese do conjunto de informação | **A registrar antes de rodar** |
| 024 | Período realmente novo | Avaliar os modelos congelados nos meses de 2026 publicados após o desenho, com extração nova e hash próprio; descritivo | Pedido 3 do professor (medir o viés) | **A registrar antes de rodar** |

---

## 7. Arquitetura e estrutura de pastas

```text
C:\projetos\imecd\
├── imecd-previsao-ipca\            ← projeto ativo (git; branch main)
│   ├── README.md, LICENSE, requirements.txt, ambiente_testado.md, .gitattributes, .gitignore
│   ├── data\raw\                   ← extração congelada SIDRA 1737 + metadados + SHA256SUMS.txt (somente leitura)
│   ├── src\imecd\                  ← dados, atributos, protocolo, benchmarks, econometria, ml, inferencia, avaliacao, figuras
│   ├── scripts\                    ← rodar_etapa3.py, gerar_tabelas_figuras.py, exportar_painel.py, paginar_artigo.py,
│   │                                  gerar_seminario.py, conferir_encerramento.py, conferir_revisao_pares.py, montar_tabelas_rascunho.py
│   ├── notebooks\                  ← 01_semana10_EDA_modelagem.ipynb (congelado), 02_etapa3_robustez.ipynb
│   ├── results\                    ← semana10\ (referência), predictions\, tables\ (e3_t01…e3_t07, âncora), figures\ (fig1–fig6)
│   ├── tests\                      ← ≈595 testes (anti-vazamento, regressão Semana 10, esquemas, painel, seminário)
│   ├── verificar_resultados.py     ← hashes + recálculo independente de métricas e DM
│   ├── docs\                       ← painel (index.html, caderno.css/js, dados.js, figuras), plano_conclusao_imecd.md,
│   │                                  diario_decisoes.md, registro_uso_ia.md, pendencias_menores.md
│   ├── article\                    ← artigo_final.md, rascunho_etapa3.md, literatura_comparada.md, revisao_pares.md,
│   │                                  checklist_wp15.md, seminario\ (slides.pdf, painel_reserva.pdf, roteiro, arguição, ensaios)
│   └── extensions\                 ← vazio (território e renda congelado)
├── _arquivo\                       ← V6 + entrega da Semana 10 (somente leitura; exclusão adiada até portar o Focus/exógenas)
└── LEIA-ME.txt
```

---

## 8. Fluxo completo

### 8.1 Fluxo dos dados ao artigo

1. `src/imecd/dados.py` lê a extração bruta, confere o SHA-256 e recorta 2005-01 a 2025-12.
2. `atributos.py` monta, para cada m(s), `lag_1…lag_12`, médias móveis de 3, 6 e 12 meses e 11 dummies do mês-alvo m(s)+h.
3. `protocolo.py` gera as origens m(t) = alvo − h e o treino de cada origem (com os asserts da DEC-014).
4. `benchmarks.py`, `econometria.py` e `ml.py` produzem as previsões; `scripts/rodar_etapa3.py` executa com cache por (janela, h, modelo).
5. `avaliacao.py` e `inferencia.py` geram métricas e testes DM com Holm.
6. `figuras.py` gera as figuras; `exportar_painel.py` gera `docs/dados.js`.
7. `verificar_resultados.py` recalcula tudo de forma independente; o pytest testa as regras.
8. O artigo cita só números rastreáveis a um CSV (matriz da seção 9.3 do plano v7).

### 8.2 Fluxo de trabalho com as IAs

```text
Lucas ──cola──▶ Gem (Gemini) ──prompt──▶ Claude Code (executa) ──relatório──▶ Lucas ──cola──▶ Gem
                    │                                                                  │
                    └──"LEVAR AO CLAUDE DO PROJETO" (dúvida, decisão, ideia, fim de fase)──▶ Claude do projeto
                                                                                         │
                     Claude do projeto decide com Lucas, atualiza esta especificação ◀──┘
                     e devolve um bloco "RESPOSTA PARA O GEM"
Revisão: Codex revisa o que o Claude Code fez (máx. 2 rodadas; só bloqueia por itens a–f da seção 10.3).
```

---

## 9. Formatos de arquivo

- **Previsões (`results/predictions/e3_previsoes.csv`):** `protocolo, janela, h, modelo, origem_m_t, alvo, observado, previsto, erro, n_treino, parametros` (JSON curto).
- **Métricas (`results/tables/e3_t01_metricas.csv`):** `janela, h, recorte, modelo, N, MAE, RMSE, vies, RMSE_rel_ar, MAE_rel_ar`.
- **DM (`results/tables/e3_t02_dm.csv`):** `janela, h, familia, modelo_A, modelo_B, delta_perda, dm_hln, p_principal, p_holm, p_bartlett_hm1, p_nw4, p_perda_absoluta, variancia_fallback`.
- **Diagnósticos:** `e3_t03_vies_regime.csv`, `e3_t04_coef_ridge.csv`, `e3_t05_importancia_rf.csv`, `e3_t06_extrapolacao_rf.csv`, `e3_t07_ar_vs_ml_amostra84.csv`.
- **Planejados:** `e3_t08_exemplo_origem_h6.csv`, `e3_t09_sazonalidade.csv`; extensão com sufixo `_ext` e dados em `data/raw_extensao/`.
- **Diário (`docs/diario_decisoes.md`):** `| DEC | data | fase | tema | situação anterior | decisão | justificativa | impacto | momento (antes/depois de ver resultados) | responsável | status | evidência |`.
- **Registro de IA (`docs/registro_uso_ia.md`):** `| Data | Ferramenta | WP | Finalidade | Aceito | Rejeitado/Corrigido | Verificação |`.

---

## 10. Segurança metodológica e tratamento de erros

### 10.1 Regras anti-vazamento (todas com `assert`)

1. A série usada na origem termina em m(t).
2. Treino do ML: `max(m(s)) + h ≤ m(t)`.
3. Padronização, hiperparâmetros, ordem do AR e grade do SARIMA usam só o treino da origem.
4. Validação interna cronológica com `gap = h − 1`; validação cruzada aleatória proibida.
5. Todos os modelos de um mesmo (h, janela) usam as mesmas origens e alvos.
6. Janela deslizante: nenhum dado anterior a m(t) − 95.
7. Extração conferida por SHA-256.
8. **Extensão (DEC-023):** cada variável exógena só entra se publicada até o dia 15 do mês seguinte a m(t), com assert por série.

### 10.2 Regras gerais para todos os agentes

Não inventar números, referências, DOIs ou datas (escrever NÃO VERIFICADO/NÃO DISPONÍVEL e parar); não alterar `data/raw/`, `results/` existentes, notebook 01 nem DECs registradas; não afrouxar asserts; vereditos só pela DEC-016; caminhos relativos; docstring em português e teste para cada função nova; branch nova por tarefa; sem push, merge ou tag pelo agente.

### 10.3 Regras de revisão e parada

Só bloqueia merge: (a) número diferente dos CSVs; (b) violação de DEC; (c) alteração em arquivos protegidos; (d) CDN ou número digitado à mão no painel; (e) verificador sem TUDO CONFERE ou teste falhando; (f) defeito no uso real. O resto vira ressalva em `docs/pendencias_menores.md`. Vereditos: APROVADO / APROVADO COM RESSALVAS / NÃO APROVADO (citando a–f). Máximo de 2 rodadas por branch. Antes de revisar: árvore limpa e hash informado. Durante correções, só testes relevantes; suíte completa uma vez antes do merge.

---

## 11. Mudanças planejadas e mudanças canceladas

### 11.1 Planejadas (em ordem de prioridade)

| # | Mudança | Origem | Entra em | Critério de pronto |
|---|---|---|---|---|
| 1 | **Declaração de IA em tabela de responsabilidades** (componente · quem decidiu · quem escreveu o código · como foi verificado), com a frase de que a maior parte do código foi gerada com IA e que a contribuição do autor está nas decisões, verificação e interpretação | Professor (pedido 2) | **Etapa 3** | Tabela no artigo e no README, coerente com `docs/registro_uso_ia.md` |
| 2 | **Diagnóstico da sazonalidade (36% → 18%)**: localizar a origem dos números; fração explicada pelas dummies por subperíodo e em janela móvel; teste F de estabilidade; meses que mudaram; leitura sem causalidade | Professor (pedido 4) | **Etapa 3** | `e3_t09_sazonalidade.csv` + figura + parágrafo na Discussão |
| 3 | **Viés pseudo-fora-da-amostra**: separar (a) revisão de dados — verificar na documentação do IBGE se o IPCA mensal é revisado após a divulgação — e (b) conhecimento do pesquisador (direção provável: favorece especificações ajustadas, como o AR-sazonal e as grades); evidências atenuantes (AR sustentado só com 2005–2012; pré-registro) | Professor (pedido 3) | **Etapa 3** (discussão); DEC-024 no artigo final | Subseção na Discussão com fonte do IBGE ou NÃO VERIFICADO |
| 4 | **Exemplo concreto de uma origem em h = 6** (último IPCA conhecido, último rótulo de treino, mês previsto, n de treino) | Revisão externa (GPT) | **Etapa 3** | `e3_t08_exemplo_origem_h6.csv` + quadro em Métodos |
| 5 | **Fontes**: conferir as 6 obras e preencher a Tabela 2 (literatura comparada) | Critério do artigo; pedido da Etapa 1 | **Etapa 3** | Zero NÃO VERIFICADO e zero "NV" |
| 6 | **Link do repositório, frase "testado em Python 3.13 e 3.15", correção do contador** | Auditoria | **Etapa 3** | `conferir_encerramento.py` reflete o real |
| 7 | **Notebook do autor** (`notebooks/03_reproducao_do_autor.ipynb`): Lucas programa carregar a série com hash, montar uma origem, calcular MAE/RMSE de um modelo e conferir com o CSV | Resposta ao pedido 2 | Etapa 3 se der tempo; senão artigo final | Notebook roda e bate com e3_t01 |
| 8 | **DEC-023 — Focus e exógenas (G0/G1/G2)**, com LASSO | Professor (pedido 5) | **Artigo final** (na Etapa 3, citada como "em andamento") | Família "extensão" com veredito DEC-016 |
| 9 | **DEC-024 — período 2026 realmente novo** | Professor (pedido 3) | Artigo final | Tabela descritiva |
| 10 | **Painel mínimo**: legendas sem ambiguidade (toda comparação nomeia os dois lados; alvo pontual explícito) e inclusão dos resultados novos | Lucas | Artigo final | Revisão do Codex |
| 11 | Zoom nos gráficos e redesenho da seção 6 do painel | Lucas/primo | Só se sobrar tempo | — |

### 11.2 Canceladas ou congeladas (com motivo)

- **ElasticNet e combinação de previsões** — redundantes com Ridge/LASSO; aumentam comparações. → Ideias para depois.
- **Treino desde 2000 (DEC-022)** — tempo realocado; Focus/exógenas cobrem desde 2005.
- **Árvore de decisão isolada** — o RF já é o seu conjunto; não traz informação nova.
- **Território e renda (DEC-020)** — fora do pedido do professor; congelado.
- **Robô de notícias/scraping** — sem histórico com data confiável desde 2005; risco de vazamento; o Focus mede a mesma coisa com fonte oficial.
- **R/Shiny para gráficos interativos** — segunda linguagem; o zoom pode ser feito no painel atual.
- **Exclusão do `_arquivo`** — adiada: o V6 contém o código e a extração do Focus/exógenas e o calendário com corte no dia 15.

---

## 12. Roteiro de fases com critério de pronto

### Fase E3 — Sprint da Etapa 3 (até quarta, 09/12/2026, 23:59; meta interna: enviar até 18h de quarta)

| Dia | Lucas | Claude Code / Codex | Claude do projeto |
|---|---|---|---|
| Sáb 05 (noite) | Subir o projeto no claude.ai; enviar o Apêndice C à outra IA (prazo de resposta: domingo) | — | — |
| Dom 06 | Escrever a declaração de IA (tabela); começar a leitura crítica do rascunho | Pedido 1 (DECs 021–024) e Pedido 2 (diagnósticos) | Conferir as 6 obras na fonte e entregar a Tabela 2 |
| Seg 07 | Reescrever com as próprias palavras Introdução, Discussão e Considerações finais; incorporar sazonalidade e viés | Pedido 3 (fontes, link, Python, contador) | Revisar trechos autorais e a coerência com a DEC-016 |
| Ter 08 | Leitura final; preencher o README da Etapa 3 | Pedido 4 (PDF ABNT, paginação 15–25, README) e Pedido 5 (revisão do Codex) | Checklist final contra os critérios do professor |
| Qua 09 | Conferir repositório público, PDF no repositório; enviar o formulário | — | — |

**Critério de pronto da Fase E3:** PDF do draft com 15 a 25 páginas (ABNT, IMRaD, sem reduzir fonte ou margens) no repositório; zero NÃO VERIFICADO; declaração de IA em tabela; seções de robustez, validação fora da amostra, sazonalidade e viés; README com link do artigo, dos notebooks e dos dados; repositório público; `verificar_resultados.py` TUDO CONFERE; formulário enviado.

### Fase EXT — Extensão Focus/exógenas (após 09/12; antes do artigo final)

DEC-023 e DEC-024 registradas (já na Fase E3) → portar a ingestão do V6 → extrações novas com SHA-256 → testar h = 1 → rodar tudo → revisão → merge. Ordem de corte se apertar: exógenas do G2 (fica só o Focus).
**Pronto:** tabelas da família "extensão" com veredito DEC-016 e seção própria no artigo.

### Fase FINAL — Artigo, seminário, release

Artigo final (incorporar a extensão e o período 2026; responder à revisão por pares) → slides atualizados e 2 ensaios < 10 min → `conferir_encerramento.py` 8 de 8 → tag `v1.0-final` → repositório público → entrega e seminário.
**Pronto:** os três itens da linha de chegada do Gem (artigo entregue, seminário apresentado, release publicada).

---

## 13. Pedidos prontos para colar no Claude Code (sprint da Etapa 3)

> Todos começam na pasta `C:\projetos\imecd\imecd-previsao-ipca`, em branch nova, e terminam com o relatório padrão (arquivos alterados, comandos, saídas literais do verificador e dos testes relevantes, o que não foi feito, comandos git para Lucas).

**Pedido 1 — Registrar decisões (só o diário).**
"Acrescente em `docs/diario_decisoes.md`, no formato da Seção 15.3 do plano: DEC-021 (LASSO fundido na DEC-023; ElasticNet e combinação cancelados, com motivo), DEC-022 (cancelada, com motivo), DEC-023 (extensão Focus + exógenas, conforme a seção 6 da ESPECIFICACAO_IMECD.md) e DEC-024 (período 2026). Momento: antes de ver resultados. Não altere nada além do diário. Commit único."

**Pedido 2 — Diagnósticos pedidos pelo professor (descritivos).**
"(a) Localize no relatório/notebook da Semana 10 a origem dos números 36% e 18% de poder explicativo da sazonalidade e explique como foram calculados. (b) Recalcule a fração da variância explicada pelas dummies de mês em 2005–2012, 2014–16, 2017–19, 2020–22, 2023–25 e em janela móvel de 60 meses; teste F de estabilidade do padrão sazonal; identifique os meses cujo efeito mais mudou. Saídas: `results/tables/e3_t09_sazonalidade.csv` e uma figura. (c) Monte `results/tables/e3_t08_exemplo_origem_h6.csv` com uma origem concreta em h = 6 (m(t), último rótulo de treino, mês previsto, n de treino, janela). (d) Procure na documentação oficial do IBGE (nota metodológica do SNIPC/IPCA) se o IPCA mensal é revisado após a divulgação; cite URL e trecho; se não encontrar, NÃO VERIFICADO. Não altere `results/` existentes nem `src/imecd/` fora de funções novas testadas."

**Pedido 3 — Fontes e pendências do encerramento.**
"Aplique em `article/artigo_final.md` e `article/literatura_comparada.md` os dados verificados das 6 obras (texto colado abaixo por Lucas), removendo as marcações NÃO VERIFICADO e as células NV correspondentes; insira o link do repositório (README + 2 lugares do artigo); troque a menção de versão por 'testado em Python 3.13 e 3.15'; corrija `scripts/conferir_encerramento.py` para detectar NÃO VERIFICADO quebrado em duas linhas, com teste."

**Pedido 4 — Draft em PDF ABNT e README.**
"Gere o draft do artigo em DOCX e PDF (A4; margens 3/3/2/2 cm; Times New Roman 12; espaçamento 1,5; títulos com estilo real; legendas acima e fonte abaixo; paginação no canto superior direito; referências NBR 6023). Confira 15 a 25 páginas sem reduzir fonte ou margens (se passar, liste o que cortar; não corte sozinho). Salve em `article/entrega_etapa3/`. Atualize o README com uma seção 'Etapa 3' (link do PDF, notebooks, dados, comandos de reprodução, declaração de IA)."

**Pedido 5 — Revisão do Codex (critério fechado).** Usar o modelo de revisão com os itens a–f (seção 10.3), rodando só o verificador e os testes relevantes.

---

## 14. Plano de testes

- `verificar_resultados.py` → TUDO CONFERE (hashes, regressão da Semana 10, recálculo de métricas e DM).
- `pytest -q` completo uma vez antes de cada merge; durante correções, só os arquivos relevantes.
- Regressão: âncora h = 1 deve continuar 0,3251 / 0,3253 / 0,3288.
- Extensão: assert de disponibilidade por série (corte no dia 15); teste de que nenhuma exógena entra antes da divulgação.
- Painel: todo número exibido igual ao CSV; sem recursos externos.
- Artigo: `paginar_artigo.py` dentro de 15–25 páginas; `conferir_encerramento.py` sem NÃO VERIFICADO.
- Reprodução em pasta limpa antes da tag final.

---

## 15. Lições aprendidas e riscos

### 15.1 Lições

- **Loops de revisão** (Parte A do painel: 5 rodadas, cerca de 2h13 só de testes) aconteceram por falta de critério de bloqueio e de limite de rodadas → regras da seção 10.3.
- **Confirmações sem saída do terminal** travaram o Gem → sempre colar as últimas linhas literais.
- **Comandos rodados na pasta errada** (pasta-mãe) → todo bloco começa com `Set-Location`.
- **Investimento no painel** competiu com o artigo, que é o que dá nota → painel mínimo.
- **Ideias novas** (notícias, R, território, mais modelos) dispersam → filtro de 5 perguntas (seção 16).

### 15.2 Riscos

| Risco | Impacto | Mitigação |
|---|---|---|
| Prazo da Etapa 3 (4 dias) | Alto | Fase E3 só com o que já existe + diagnósticos baratos; extensão fica para depois |
| Autoria/uso de IA (pedido 2; possível causa da nota da Etapa 2) | **Alto** | Tabela de responsabilidades; texto autoral; notebook do autor; Lucas capaz de explicar cada DEC |
| Rascunho gerado com apoio de IA | Alto | Reescrita autoral das seções interpretativas; declaração explícita |
| Referências não verificadas | Alto | Conferência na fonte com link |
| Vazamento na extensão (datas de divulgação, IBC-Br revisado) | Alto | Assert por série; testar h = 1 antes; declarar ausência de vintages |
| Comparações múltiplas crescentes | Médio | Famílias separadas com Holm próprio; narrativa: 1 experimento principal + extensão + robustez |
| Repositório privado ou remote com o endereço antigo | Médio | Remote apontando para `LucasMazzetti/imecd-previsao-ipca`; conferir a visibilidade antes de quarta |

---

## 16. Ideias para depois

**Filtro para ideias novas** (só entra se passar nas cinco): (1) responde à pergunta ou a um pedido do professor; (2) pode ser registrada antes de ver o resultado; (3) cabe no prazo com 3 dias de folga; (4) o ganho compensa o risco de vazamento e de comparações; (5) tem seção clara no artigo.

**Lista:** território e renda com pesos do Ipea (DEC-020); robô de notícias para expectativas; ElasticNet; combinação de previsões; boosting; treino desde 2000; gráficos com zoom; publicação do painel no GitHub Pages com GitHub Actions; avaliação com vintages reais; usar o Atara para rodar tarefas do IMECD (depois da 1.0).

---

## Apêndice A — Instruções para colar no projeto do Claude

```
Você é o Claude do projeto IMECD de Lucas Sanábio Mazzetti Ferreira (Economia/UFJF; disciplina IMECD do prof. Paulo César Coimbra Lisbôa). Escreva em português do Brasil.

PAPEL
Você é o guardião da especificação (ESPECIFICACAO_IMECD.md). Tire dúvidas, avalie mudanças, otimizações e ideias novas, confira fontes e números, decida com Lucas e, ao fechar cada fase, gere a nova versão da especificação com o que mudou. Um Gem no Gemini ("Coordenador IMECD") sequencia os prompts para Claude Code (executor), Codex (revisor) e Antigravity (opcional). Quando o Gem enviar um bloco "LEVAR AO CLAUDE DO PROJETO", responda à questão e termine com um bloco "RESPOSTA PARA O GEM" pronto para colar.

FONTES DE VERDADE
1. Orientação do professor (seções 2.4 e 2.5 da especificação). 2. docs/diario_decisoes.md (DECs). 3. ESPECIFICACAO_IMECD.md. 4. plano_conclusao_imecd.md (regras, protocolo, artigo, seminário). O V6 é histórico: nenhum número dele é resultado.

REGRAS
- Não invente números, resultados, referências, DOIs ou datas. Referência só entra conferida na fonte original (use a busca na web e dê o link).
- Resultado principal fixo: "sem evidência de diferença" pela DEC-016. Análises novas só com DEC registrada antes de rodar e como extensão/robustez.
- Filtro de ideias novas (seção 16). Ideia que não passa vai para "Ideias para depois".
- Prioridade: entrega da Etapa 3 (09/12) > artigo final > seminário > extensões > painel > arrumação.
- Autoria: o texto interpretativo do artigo é de Lucas. Você orienta, revisa e aponta problemas; não escreve seções inteiras para ele entregar como suas. Ajude-o a entender cada decisão para a arguição.
- Lucas é iniciante em programação: comandos de PowerShell completos, começando com Set-Location C:\projetos\imecd\imecd-previsao-ipca, com o resultado esperado.
- Respostas objetivas: veredito primeiro, depois o porquê e os próximos passos.
- Ao atualizar a especificação, entregue o arquivo completo com a versão incrementada e um resumo do que mudou.
```

## Apêndice B — Arquivos para subir no projeto do Claude

1. `ESPECIFICACAO_IMECD.md` (este documento).
2. `docs/plano_conclusao_imecd.md` (plano v7).
3. `docs/diario_decisoes.md` (versão atual do repositório).
4. `docs/registro_uso_ia.md` e `docs/pendencias_menores.md`.
5. `README.md` do repositório.
6. `article/artigo_final.md` e `article/literatura_comparada.md` (rascunho atual).
7. `results/tables/e3_t01_metricas.csv` e `results/tables/e3_t02_dm.csv` (pequenos; permitem conferir números).
8. Relatório da Semana 10 (`Relatorio_Semana10_IPCA.pdf`).
9. Um arquivo de texto com os retornos do professor (Etapa 1 e Etapa 2) e o texto do formulário da Etapa 3.
10. As instruções atuais do Gem (versão 3 + atualizações), para manter os dois coerentes.

Não suba: `e3_previsoes.csv` (grande e desnecessário), `.venv`, o V6 inteiro, o painel.

## Apêndice C — Prompt para outra IA fazer a revisão rigorosa

```
Você é um avaliador rigoroso de um artigo empírico de graduação em Economia (disciplina de ciência de dados), com experiência em previsão de inflação, econometria de séries temporais e machine learning. Anexei a especificação completa do projeto (ESPECIFICACAO_IMECD.md). Leia tudo antes de responder.

CONTEXTO E LIMITES
- A entrega da Etapa 3 (draft de 15–25 páginas, resultados, robustez, discussão com a literatura e declaração de IA) é na quarta, 09/12/2026. Depois disso há o artigo final e o seminário.
- O núcleo já está executado e validado (seção 5). O resultado principal é "sem evidência de diferença" pela regra pré-registrada (DEC-016). Não sugira mudar o protocolo para "fazer o ML ganhar".
- Sugestões novas só valem se puderem ser pré-registradas antes de ver o resultado e couberem no prazo.

AVALIE, COM RIGOR
1. Pergunta, tese e contribuição: estão claras e originais o suficiente? O argumento do "conjunto de informação" está bem posto?
2. Rigor metodológico: o protocolo P3, as regras anti-vazamento, a inferência (DM-HLN, Holm por família) e a regra de decisão são adequados? Há falhas, lacunas ou ameaças à validade não tratadas?
3. Os 6 pedidos do professor (seção 2.5): o plano da seção 11 atende a cada um? O que falta ou está fraco? Avalie em especial o tratamento do viés pseudo-fora-da-amostra e da sazonalidade.
4. Extensão Focus/exógenas (DEC-023): o desenho (corte no dia 15, G0/G1/G2, Focus como benchmark e preditor, famílias de teste) é adequado? Que variáveis e defasagens de divulgação exigem cuidado?
5. Modelos: a escolha (AR-sazonal, SARIMA, benchmarks, Ridge, LASSO, RF) é suficiente para responder à pergunta? Há algum modelo de regressão ou de ML que faria falta (por exemplo AR-X, SARIMAX com Focus, boosting, combinação)? Justifique custo × ganho e diga se deve entrar já, no artigo final ou como trabalho futuro.
6. Critérios e métricas: faltam critérios de avaliação (por exemplo acerto de direção, perdas assimétricas, Model Confidence Set, avaliação por regime)? Quais valem o custo?
7. Literatura: quais estudos (com referência completa e identificável) são indispensáveis para discutir "em que condições o ML supera os métodos tradicionais" na previsão de inflação, especialmente no Brasil? Não invente referências; se não tiver certeza, diga.
8. Declaração de IA e autoria: o modelo de tabela de responsabilidades é suficiente para o que o professor pediu?
9. Riscos para a nota: o que um avaliador exigente cobraria e ainda não está coberto?

FORMATO DA RESPOSTA
- Veredito geral em 5 linhas.
- Tabela de achados: Prioridade (CRÍTICO / IMPORTANTE / DESEJÁVEL) · Achado · Por que importa · Ação concreta · Entra na Etapa 3, no artigo final ou em trabalho futuro.
- Lista separada de sugestões de modelos e critérios, com custo estimado (baixo/médio/alto).
- Lista de referências sugeridas, marcando as que você tem certeza de que existem.
- No máximo 15 achados, ordenados por impacto na nota.
```

## Apêndice D — Atualização para o Gem coordenador

```
Atualização (05/12/2026). A Etapa 3 tem prazo: quarta, 09/12/2026, 23:59 (formulário com nome, matrícula, turno e link do GitHub com dados, notebook e artigo documentados no README). A meta interna é enviar até 18h de quarta.

NOVA DINÂMICA: agora existe um "Claude do projeto IMECD" no claude.ai, guardião da especificação (ESPECIFICACAO_IMECD.md). Sempre que surgir dúvida, decisão, otimização, ideia nova ou fechamento de fase, gere um bloco "LEVAR AO CLAUDE DO PROJETO" (contexto, pergunta, opções, evidência) e pare até eu colar a "RESPOSTA PARA O GEM".

FASE E3 (prioridade absoluta até 09/12), na ordem dos Pedidos 1 a 5 da seção 13 da especificação:
1. Claude Code: registrar DEC-021 (LASSO fundido na DEC-023; ElasticNet e combinação cancelados), DEC-022 (cancelada), DEC-023 (Focus + exógenas, corte no dia 15, G0/G1/G2) e DEC-024 (período 2026) — só o diário.
2. Claude Code: diagnósticos (sazonalidade 36% → 18%, exemplo de origem em h = 6, verificação na documentação do IBGE sobre revisão do IPCA).
3. Claude Code: aplicar fontes verificadas (eu trago do Claude do projeto), link do repositório, frase "testado em Python 3.13 e 3.15", correção do contador de NÃO VERIFICADO.
4. Claude Code: draft em DOCX e PDF ABNT (15–25 págs.) em article/entrega_etapa3/ e seção "Etapa 3" no README.
5. Codex: revisão com critério fechado (a–f), máximo 2 rodadas.
Em paralelo (eu, sem ferramenta): declaração de IA em tabela de responsabilidades e reescrita autoral de Introdução, Discussão e Considerações finais.
Repositório: https://github.com/LucasMazzetti/imecd-previsao-ipca (conta renomeada de joelCruel77). Antes do envio: conferir se git remote -v aponta para esse endereço e se o repositório está PÚBLICO.

DEPOIS DE 09/12: Fase EXT (Focus/exógenas) e Fase FINAL (artigo final, seminário, release), conforme a seção 12.
Painel: congelado até depois da Etapa 3. Exclusão do _arquivo: adiada até portar o Focus/exógenas.

Confirme no formato obrigatório e me dê o comando do Pedido 1.
```

## Apêndice E — Comandos úteis (PowerShell)

```powershell
# Sempre começar aqui
Set-Location C:\projetos\imecd\imecd-previsao-ipca

# Estado do repositório
git branch --show-current
git status
git log --oneline -3
git remote -v

# Verificações
.\.venv\Scripts\python.exe verificar_resultados.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\conferir_encerramento.py
.\.venv\Scripts\python.exe scripts\paginar_artigo.py

# Painel
.\.venv\Scripts\python.exe scripts\exportar_painel.py
start docs\index.html
```

## Apêndice F — Fontes e referências a verificar

**Verificadas na Semana 10 (dados bibliográficos básicos):** Garcia, Medeiros e Vasconcelos (2017, *International Journal of Forecasting*); Araujo e Gaglianone (2023, *Latin American Journal of Central Banking*); Medeiros et al. (2021, *Journal of Business & Economic Statistics*); Stock e Watson (2007, *Journal of Money, Credit and Banking*); Goulet Coulombe et al. (2022, *Journal of Applied Econometrics*); métodos: Diebold e Mariano (1995), Harvey, Leybourne e Newbold (1997), Newey e West (1987), Holm (1979), Hoerl e Kennard (1970), Breiman (2001), Box et al. (2015), Dickey e Fuller (1979), Kwiatkowski et al. (1992).

**A conferir na fonte original para a Tabela 2 (país/série, nº de preditores, horizontes, modelos, desenho de avaliação, quando o ML venceu):** as 6 obras — Garcia, Medeiros e Vasconcelos (2017); Araujo e Gaglianone (2023); Medeiros et al. (2021); Stock e Watson (2007); Goulet Coulombe et al. (2022); Marcellino, Stock e Watson (2006, *Journal of Econometrics*, previsão direta × iterada).

**Outras:** Hyndman e Athanasopoulos, *Forecasting: principles and practice* (citado no notebook; conferir edição); Lameiras, Carvalho e Souza Júnior (2017), Nota Técnica do Indicador Ipea de Inflação por Faixa de Renda (Carta de Conjuntura nº 37) — só se a extensão de renda voltar.

**Dados:** IBGE/SIDRA tabela 1737 (variável 63); BCB/Olinda (Focus); séries do V6 para exógenas (Selic, câmbio, IBC-Br, EPU) — confirmar fonte e data de divulgação de cada uma na Fase EXT.
