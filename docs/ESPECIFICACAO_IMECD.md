# ESPECIFICAÇÃO DO PROJETO IMECD — Previsão do IPCA mensal: machine learning × modelos estatísticos

**Versão:** 1.2 · **Data:** 07/12/2026 · **Repositório:** https://github.com/LucasMazzetti/imecd (público) · **Commit de referência:** `b311692` (main)
**Autor:** Lucas Sanábio Mazzetti Ferreira — Ciências Econômicas, UFJF
**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (IMECD) — Prof. Dr. Paulo César Coimbra Lisbôa
**Atualização de 12/12/2026 (FINAL-1):** Fase EXT concluída (EXT-0 a EXT-3); ver a seção "Atualização de 12/12/2026" logo abaixo.
**Status:** núcleo técnico da Etapa 3 concluído e validado; v1.2 incorpora três revisões externas conferidas em 07/12; **sprint de entrega da Etapa 3 até quarta, 09/12/2026, 23:59**; extensão Focus/exógenas planejada para o artigo final (Semana 15, data a confirmar).

---

## Atualização de 12/12/2026 — fechamento da Fase EXT (Pedido FINAL-1)

Registro documental, sem alteração de código, dados ou resultados. Cada número abaixo vem dos arquivos versionados no `main` em `82213ff` (linhas = linhas de dados do CSV, sem o cabeçalho; SHA-256 do arquivo). Nenhuma DEC anterior foi alterada.

### Artefatos da Fase EXT

| Pedido | Decisão | Artefato | Linhas | SHA-256 | Commit |
|---|---|---|---|---|---|
| EXT-1 (EXT-1a) | DEC-027 (a) | `results/predictions/ext_avaliacao_2026_jan_out.csv` | 700 | `479ebcc1…74f8` | `1d4662a` |
| EXT-1 (EXT-1a) | DEC-027 (a) | `results/tables/ext_t01_avaliacao_2026_jan_out.csv` | 70 | `2742078d…8fb9` | `1d4662a` |
| EXT-2 | DEC-029 | `data/processed/ext_exogenas_alinhadas.csv` | 252 | `73f6fc88…1904` | gravado em `8952534`; EXT-2 fechado em `7bdc6bd` (arquivo inalterado) |
| EXT-3 | DEC-026, DEC-029, DEC-030 | `results/predictions/ext_previsoes.csv` | 18.720 | `daf05671…0029` | gravado em `3af5de1`; EXT-3 fechado em `2d6a971` (arquivos inalterados) |
| EXT-3 | idem | `results/tables/ext_t02_metricas_dec026.csv` | 130 | `c6467f1e…d3e2` | idem |
| EXT-3 | idem | `results/tables/ext_t03_dm_holm_dec026.csv` | 170 | `0f8797b1…bd7d` | idem |
| EXT-0 | DEC-027 (b) | `results/tables/ext_t04_prospectiva_nov2026.csv` | 14 | `449f1de0…4c1a` | `82213ff` |

- **EXT-1 — avaliação descritiva de jan–out/2026 (DEC-027 a):** 7 modelos congelados do P3 × 2 janelas × 5 h × 10 alvos; só medidas de erro, sem teste DM, sem Holm e sem veredito. Não mede o viés pseudo-fora-da-amostra (jan–set/2026 estavam no período de avaliação do V6 e todos esses meses saíram antes do desenho de 25/11).
- **EXT-2 — exógenas da DEC-029:** os 5 brutos do V6 (extraídos em 2026-11-02) copiados sem alteração para `data/raw_exogenas/` com `SHA256SUMS.txt`; grade mensal de 252 meses (2005-01 a 2025-12, não são origens de previsão); corte no dia 14 de m(t)+1; nenhuma variável em nível; assert de disponibilidade por série.
- **EXT-3 — pré-registro da DEC-030 (`88cf42b`) e rodada única da DEC-026:** teste de fumaça com 3 origens antes da rodada, sem mudança de especificação depois; G0 reusado de `e3_previsoes.csv` sem reexecução. Pela DEC-016, a família `extensao` (80 pares, Holm por janela, h e conjunto) tem 12 pares com veredito de superioridade, todos em h = 1 e h = 2; a família `extensao_secundaria` (90 pares, Holm por janela e h) tem 5, em h = 1 e h = 12; os demais 153 pares estão como "sem evidência de diferença" (detalhe em `ext_t03_dm_holm_dec026.csv`). Os resultados entram só na seção de extensão do artigo; o veredito principal do P3 (DEC-016) não muda.
- **Alertas obrigatórios da EXT-3 (repetidos em toda menção aos resultados):**
  1. **Em h = 1, o Focus coletado até o dia 14 de m(t)+1 é quase um *nowcast*** do mês-alvo: vantagem em h = 1 de modelos com Focus, ou do próprio Focus, não vale como previsão pura.
  2. **IBC-Br e EPU estão na safra única revisada de 2026-11-02**, sem vintages (limitação declarada, DEC-026 item 7).
- **EXT-0 — confronto puramente descritivo da prospectiva congelada de nov/2026 (DEC-027 b):** 7 modelos do P3 × 2 janelas, h = 1, origem 2026-10, alvo 2026-11; observado de 0,36 (% ao mês) na extração nova `data/raw_extensao/nov2026/` (SIDRA 1737, v. 63, com SHA-256); um único mês, sem inferência, sem DM, sem Holm e sem ordenação dos modelos. Anterioridade provada pelo `git log`: `e3_prospectiva_2026.csv` foi gravado num único commit, `946c81c` (2026-12-09), sem alteração depois. **G1 e G2 ficam fora**, como limitação declarada, porque não foram congelados antes da divulgação. A data de divulgação de 2026-12-11 no calendário oficial do IBGE continua **NÃO VERIFICADO** até a conferência de fontes do FINAL-3.

### Escopo do que resta

- **IC de 95% de ΔMSE (precisão do resultado nulo): robustez futura, fora do escopo** do artigo final. Não há DEC registrada nem resultado.
- **Painel web (`docs/`): layout congelado.** Só `docs/dados.js` continua sincronizado com o diário (DECs até DEC-030) por `scripts/exportar_painel.py`; `docs/index.html`, CSS, JS e as 6 figuras de `docs/figuras/` não mudam. Os resultados da Fase EXT entram no artigo e nos slides como **figuras estáticas** (`ext_f0X`), não no painel. *Adendo de 15/12/2026 (DEC-031, Pedido FINAL-4b): revogado só no escopo da DEC-031 — ver o adendo depois da tabela da seção 11.1.*

### Sequência aprovada da Fase FINAL

**Regra geral da Fase FINAL:** uma branch por Pedido, cada uma com revisão independente do Codex e suíte completa antes do merge; se o prazo apertar, apenas `FINAL-4` pode correr em paralelo com `FINAL-3` (nenhuma outra etapa muda de ordem).

| Passo | Conteúdo |
|---|---|
| FINAL-1 | Fechamento documental da Fase EXT (`docs/ESPECIFICACAO_IMECD.md`, `docs/pendencias_menores.md` e conferência/sincronização de `docs/dados.js`) |
| FINAL-2 | Figuras estáticas da extensão, no padrão `ext_f0X`, lendo apenas os CSVs já existentes (sem criar números novos): (a) razão RMSE `ARX / AR-sazonal (G0)` por horizonte `h`, com o numerador indicado explicitamente no título; (b) `Focus` vs. `arx`/`ridge(G2)` por horizonte `h`; (c) erros do confronto descritivo de nov/2026 na ordem fixa dos modelos do P3 |
| FINAL-3 | Artigo final: o Claude Code monta a estrutura, as tabelas e as figuras; o texto é autoral do Lucas; incluir a tabela de declaração de IA; fechar com a revisão de fontes pelo Claude do projeto (incluindo a conferência da data do calendário oficial do IBGE para nov/2026) e zero `NÃO VERIFICADO` |
| FINAL-4 | Notebook do autor com o RMSE calculado à mão (único passo que pode correr em paralelo com o FINAL-3, se o prazo apertar) |
| FINAL-5 | Roteiro e slides do seminário com menos de 10 minutos, mais 2 ensaios cronometrados registrados |
| FINAL-6 | `conferir_encerramento.py` com 8 de 8 e a tag `v1.0-final` |

---

## O que mudou da versão 1.1 para a 1.2 (07/12/2026)

Motivo: duas revisões externas do dossiê (07/12) e uma terceira auditoria; cada afirmação foi conferida no repositório (commit `b311692`) e nas fontes antes de entrar aqui. Detalhes em `dossie/06_avaliacao_da_critica_e_dos_planos.md` e `dossie/07_avaliacao_da_terceira_critica.md`.

1. **Pedido 1 (DEC-024 a 027) NÃO deve ser incorporado ao `main` sem leitura.** O commit `acf19f1` (branch local `e3-decs-024-027`) não está no GitHub e não foi conferido. Como nada foi rodado e o commit nunca entrou no `main`, a recomendação é **refazer o Pedido 1** a partir do `main` com os textos desta v1.2 (seção 6), deixando `acf19f1` sem merge. Alternativa, se Lucas preferir: fazer o merge de `acf19f1` como está e registrar as correções numa DEC complementar (próximo número livre). Em nenhum dos casos se altera uma DEC já presente no `main`.
2. **DEC-026 complementada** (antes de rodar): benchmark **ARX-sazonal** (MQO) com a mesma informação de G1 e G2, para separar ganho de informação de ganho de flexibilidade; exógenas em transformação estacionária; pares e famílias de Holm definidos; cobertura do Focus por horizonte conferida antes; IBC-Br tratado como série revisada (sem vintages); vantagem de *nowcast* do Focus em h = 1 declarada.
3. **DEC-027 corrigida:** jan–out/2026 **não** são "meses publicados após o desenho" (o IPCA de out/2026 saiu em 12/11/2026 segundo calendário de fonte secundária, antes do desenho de 25/11; e jan–set/2026 estavam no período de avaliação do V6). Passam a ser **avaliação adicional fora do recorte 2005–2025, descritiva**, que **não mede** o viés pseudo-fora-da-amostra. A única previsão realmente prospectiva possível no semestre é a de **nov/2026**, divulgação prevista para **11/12/2026** (fonte secundária; conferir no calendário do IBGE): congelar e versionar a previsão **na quinta, 10/12**, depois da entrega da Etapa 3.
4. **Pedido 2 refeito:** sem subperíodos de 3 anos (n = 36: E[R² | H0] = 11/35 = 31,4%) nem janela móvel de 60 meses (18,6%). `e3_t09` só nos recortes grandes, com R², R² ajustado, decomposição com correção de graus de liberdade e medianas. Novos: `e3_t10` (distribuição dos erros e peso dos maiores erros no EQM) e o diagnóstico das dobras internas (em h = 12, a primeira dobra tem 26 a 27 observações para 26 atributos).
5. **Pedido 3:** "testado em Python 3.15.0" (o repositório não comprova 3.13). Tabela 2 restrita aos 2 estudos brasileiros conferidos + o presente estudo; as 4 obras internacionais vão em prosa e só com o que for conferido. **Nunca** escrever "não se aplica" no lugar de dado não conferido. Araujo e Gaglianone: citar o **WP 561 (2022)** para os números tirados dele.
6. **Pedido 4:** um único Markdown-fonte para o PDF (`article/entrega_etapa3/artigo_etapa3.md`), sem rótulos de "Semana 15" nem notas internas; checar antes se testes fixam a lista de arquivos de `results/tables/` ou de `article/`.
7. **Pedido 5 do professor:** entra na Etapa 3 um **Quadro de desenho da extensão** (G0/G1/G2, regra do dia 15, fonte e política de revisão de cada série, com fonte ou NÃO VERIFICADO), sem baixar dados. A tabela com uma origem real continua opcional (terça, só se os Pedidos 2 a 4 estiverem prontos; decisão do Lucas em 07/12).
8. **Inferência no texto:** declarar que o Holm primário controla o erro por célula (janela, h), com m = 2; um Holm global (m = 20) seria mais conservador e o veredito continua o mesmo. Os 20 pares compartilham os mesmos 144 alvos e não são evidências independentes.
9. **Linguagem:** fora "isola a classe de modelo", "estrutura quase linear" e "centenas de séries". Em h > 1, o ML usa previsão direta e o AR/SARIMA usa previsão iterada.
10. **Fontes conferidas em 07/12:** política de revisão do IBGE (IPCA "Não revisar"); DOI de Marcellino, Stock e Watson (2006); 167 × 3 = 501 preditores no WP 561 do BCB; plano de curso (p. 8 e 9).
11. **Formulário da Etapa 3:** Lucas abre o formulário **hoje (segunda, 07/12)** e cola o texto integral para conferência.
12. **Cronograma** reorganizado (seção 12): teste do PDF e esqueleto da Discussão já na segunda.
13. Novas ideias para depois de 09/12 (seção 16): precisão do resultado nulo (IC de ΔMSE), AR direto e previsão prospectiva.

---

## O que mudou da versão 1.0 para a 1.1

1. **Numeração das DECs corrigida.** A v1.0 planejava registrar DEC-021 a DEC-024, mas o diário já tinha DEC-021, DEC-022 e DEC-023 registradas em 01/12/2026 (commits `b33153e` e `cbaec05`), com outro conteúdo. Como DEC registrada não se altera, as decisões novas recebem números novos: **DEC-024** (cancelamento de ElasticNet e combinação; LASSO passa para a extensão), **DEC-025** (cancelamento do treino desde 2000), **DEC-026** (extensão Focus + exógenas) e **DEC-027** (período 2026). O número **020** fica **sem uso**: nunca foi registrado no diário e um teste (`tests/test_revisao_pares.py`) exige que ele continue ausente. Atualizado nas seções 6, 10.1, 11, 12, 13, 16 e nos Apêndices C e D.
2. **Repositório:** o GitHub foi renomeado para **https://github.com/LucasMazzetti/imecd** (público, conferido pela API do GitHub em 06/12/2026); main em `b311692`. Seções 4, 15.2 e Apêndice D.
3. **Histórico (seção 3):** registrados os commits de 01/12 que acrescentaram DEC-021, 022 e 023 ao diário depois de `61a4635`, e o commit `b311692` de 06/12 (especificação v1.0, `CLAUDE.md`, `AGENTS.md`).
4. **Seção 6:** a tabela agora mostra as DEC-021, 022 e 023 como estão no diário e as DEC-024 a 027 planejadas.
5. Nada mudou em resultados, protocolo P3, critério de decisão (DEC-016) ou prazos.

---

## Sumário

(Estrutura igual à v1.1; seções 4, 5.2, 6, 7, 9, 10.1, 11, 12, 13, 14, 15.2, 16 e Apêndices D e F atualizadas.)

- Atualização de 12/12/2026 — fechamento da Fase EXT (Pedido FINAL-1)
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

Experimento controlado sobre o **conjunto de informação**. No núcleo, todos os modelos recebem só a história do próprio IPCA e o calendário, com as mesmas origens, os mesmos alvos e as mesmas regras de disponibilidade. A pergunta passa a ser: *os procedimentos de ML implementados reduzem o erro quando a informação é a mesma?* (em h > 1, o ML usa previsão direta e o AR/SARIMA iterada, o que também faz parte da comparação). A literatura brasileira que encontra ganhos de ML usa conjuntos de informação bem maiores (por exemplo, 167 variáveis × 3 defasagens = 501 preditores no WP 561 do BCB); este trabalho oferece o contraponto univariado. A extensão (Focus e exógenas) mostra o que muda quando a informação aumenta.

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
- **Texto literal do formulário: NÃO VERIFICADO** (Lucas confere em 07/12).
- **Plano de curso (PDF, p. 8, conferido em 07/12):** a Etapa 3 pede resultados consolidados com robustez e validação fora da amostra, discussão crítica à luz da literatura da Etapa 1 e rascunho completo IMRaD **para revisão por pares**; 15–25 páginas, ABNT, declaração de IA e GitHub público aparecem na **entrega final**. Como o formulário (segundo este documento) já pede esses itens, eles são cumpridos agora.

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
| 28/11/2026 | Auditoria independente do Codex (reprodução em Python 3.13 e 3.15, segundo relato; o log não está no repositório); Parte A do painel ("Observatório de Inflação e Renda"); e-mail ao professor (sem resposta) |
| 01/12/2026 | Fase 1 fechada (main = origin/main em `61a4635`, commit de 29/11); diagnóstico das referências NÃO VERIFICADAS |
| 01/12/2026 (noite) | Dois commits só no diário, depois de `61a4635`: `b33153e` registra DEC-021 (LASSO, ElasticNet, combinação na família "exploratoria") e DEC-022 (treino desde 2000); `cbaec05` registra DEC-023 (pares e seleção de hiperparâmetros dessas duas). Nenhum código ou resultado mudou |
| 03/12/2026 | Retorno do professor sobre a Etapa 2 (seção 2.5); revisão do plano |
| 05/12/2026 | Especificação v1.0; prazo da Etapa 3 conhecido (09/12) |
| 06/12/2026 | Repositório renomeado para `LucasMazzetti/imecd`; commit `b311692` (especificação v1.0, `CLAUDE.md`, `AGENTS.md`); conflito de numeração das DECs identificado e resolvido nesta v1.1 |
| 09/12/2026 | Pedido 6: previsão prospectiva de nov/2026 congelada (`946c81c`, DEC-027 b e DEC-028); EXT-1a: avaliação descritiva de jan–out/2026 (`1d4662a`) |
| 10/12/2026 | EXT-2: DEC-029 e exógenas alinhadas (`8952534`, `7bdc6bd`); EXT-3: pré-registro da DEC-030 (`88cf42b`) |
| 12/12/2026 | EXT-3: rodada única da DEC-026 (`3af5de1`, correção `2d6a971`); EXT-0: confronto descritivo de nov/2026 (`82213ff`); FINAL-1: fechamento documental da Fase EXT |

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
| Diagnóstico de sazonalidade (36% → 18%) | **não** (origem confirmada: célula 6.1 do notebook 01; R² 0,3598 e 0,1799) | — | — | — |
| Discussão/medida do viés pseudo-fora-da-amostra | parcial (citado como limitação) | — | — | — |
| Painel "Observatório de Inflação e Renda" (11 seções, modo seminário) | ✅ | ✅ | ✅ (Codex, com 1 ressalva) | — |
| Repositório GitHub (público) | ✅ | — | ✅ (main = origin/main, `b311692`) | — |
| Extensão Focus/exógenas (DEC-026, 029, 030) | ✅ | ✅ (rodada única, `3af5de1`) | ✅ (Codex, 2 rodadas; `2d6a971`) | artigo final (com os 2 alertas) |
| Avaliação adicional jan–out/2026 (DEC-027 a) | ✅ | ✅ (`1d4662a`) | ✅ | artigo final (descritiva) |
| Confronto da prospectiva de nov/2026 (DEC-027 b) | ✅ | ✅ (`82213ff`) | ✅ (Codex, com 3 ressalvas) | artigo final (descritivo) |

**Repositório:** pasta local `C:\projetos\imecd\imecd-previsao-ipca` (o nome da pasta local não muda com o renome no GitHub) · GitHub **https://github.com/LucasMazzetti/imecd** (público; main em `b311692`; o remote local já aponta para esse endereço). Os endereços antigos (`joelCruel77/imecd-previsao-ipca`, `LucasMazzetti/imecd-previsao-ipca`) não devem ser usados no artigo nem no formulário.
**Verificação:** `verificar_resultados.py` → TUDO CONFERE; suíte com cerca de 595 testes; reprodução documentada no repositório em Python 3.15.0 (3.13: o repositório registra NÃO VERIFICADO; a auditoria do Codex de 28/11 citada na v1.1 não tem log no repositório).
**Pedido 1:** commit `acf19f1` na branch local `e3-decs-024-027`, não conferido e fora do GitHub; recomendação v1.2: refazer (seção 13).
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
- **Holm:** aplicado por célula (janela, h), com m = 2 (Ridge × AR e RF × AR); um Holm global com m = 20 seria mais conservador e não muda nenhum veredito. Os 20 pares compartilham os mesmos 144 alvos e não são evidências independentes.
- **Amostra interna do ML:** em h = 12, o treino tem 73 (deslizante) a 74 (expansiva, 1ª origem) exemplos e o primeiro sub-treino do `TimeSeriesSplit(3, 12, gap = 11)` tem 26 a 27 observações para 26 atributos (o assert exige ≥ 24); o AR usa a série inteira da janela.
- **Interpretação (a discutir no artigo, sem causalidade):** com a mesma história do IPCA e o mesmo calendário, os procedimentos de ML implementados não mostraram diferença detectável em relação ao AR-sazonal. Mecanismos descritivos candidatos: aumento da variação não sazonal (choques) em 2013–2025; árvores não extrapolam; previsão direta × iterada; amostra interna pequena em h longos. O resultado não identifica a forma (linear ou não) da dinâmica da inflação.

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
| 017 | Escopo | Focus condicionado ao tempo; exógenas como trabalho futuro; renda/atlas como extensão exploratória | Orientação da Etapa 1 | **Superada em parte** pelo retorno da Etapa 2 (DEC-026) |
| 018 | Execução | Comparações não aplicáveis com p = NaN, preservadas | Casos degenerados | Registrada |
| 019 | Execução | Calendário fixo de revisão do SARIMA e alcance da janela deslizante na seleção periódica | Clareza operacional | Registrada (durante a execução; declarar no artigo) |
| — | Território e renda | Pesos do Ipea/POF, população IBGE, SIDRA 7060, selos medido/estimado/simulado | Complemento do painel | **Proposta e congelada, sem DEC.** A v1.0 chamava esta proposta de "DEC-020", mas ela nunca foi registrada no diário. O número 020 fica sem uso |
| 021 | Modelos de robustez | LASSO, ElasticNet e combinação (média de AR-sazonal, Ridge e RF) numa família "exploratoria", 2 janelas, 5 horizontes | Ver se a conclusão depende de Ridge e RF | **Registrada em 01/12** (`b33153e`). Texto preservado; ElasticNet e combinação cancelados pela DEC-024 |
| 022 | Treino desde 2000 | Sensibilidade do início do treino (só janela expansiva, sufixo `_desde2000`) | Mais exemplos | **Registrada em 01/12** (`b33153e`). Texto preservado; cancelada pela DEC-025 |
| 023 | Fechamento da DEC-021 e da DEC-022 | 30 pares da família "exploratoria"; seleção de hiperparâmetros de LASSO/ElasticNet em toda origem (como o Ridge); 10 pares da sensibilidade `desde2000` | Completar o que ficou NÃO DISPONÍVEL | **Registrada em 01/12** (`cbaec05`). Texto preservado; itens (1) e (3) perdem efeito pelas DEC-024 e 025; a regra de seleção do LASSO do item (2) é reaproveitada pela DEC-026 |
| 024 | Cancelamentos dos modelos de robustez | ElasticNet e combinação **cancelados**; família "exploratoria" da DEC-021/023 não será rodada; LASSO **passa para a extensão** (DEC-026), com a regra de seleção do item (2) da DEC-023 | Redundantes com Ridge/LASSO; aumentam o número de comparações; tempo realocado aos pedidos do professor | **A registrar** (refazer Pedido 1 a partir do `main`; `acf19f1` não conferido) |
| 025 | Cancelamento do treino desde 2000 | DEC-022 e item (3) da DEC-023 não serão executados | Tempo realocado ao pedido do professor; Focus/exógenas cobrem desde 2005 | **A registrar** |
| 026 | Extensão Focus + exógenas (v1.2) | Corte no dia 15 do mês seguinte a m(t); conjuntos G0 (só IPCA), G1 (+ Focus mensal do mês-alvo), G2 (+ Focus + exógenas: Selic, câmbio, IBC-Br, EPU), **exógenas em transformação estacionária** (variação ou diferença; nunca nível bruto); Focus como benchmark e como preditor; modelos: **ARX-sazonal (MQO, especificação fixa: as defasagens e dummies do AR-sazonal + as variáveis do conjunto)**, Ridge, LASSO e RF em G1 e G2; família "extensão" com Holm próprio e **pares definidos antes de rodar**: em cada (janela, h, conjunto), {Ridge, LASSO, RF} × ARX-sazonal (mesma informação) e ARX-sazonal(G1/G2) × AR-sazonal(G0) (ganho de informação); veredito pela DEC-016. Antes de rodar: conferir a cobertura histórica do Focus mensal em cada h desde 2005 (se não houver, o h sai e isso é declarado); IBC-Br é revisado e não há vintages (declarar como limitação ou retirar do G2); em h = 1, o Focus do dia 15 é quase um *nowcast* (declarar) | Pedido 5 do professor; tese do conjunto de informação: sem ARX com a mesma informação não se separa informação de classe de modelo | **A registrar antes de rodar** |
| 027 | Avaliação adicional em 2026 (v1.2) | (a) Meses de 2026 já publicados (jan–out): **avaliação adicional fora do recorte 2005–2025**, descritiva, com extração nova (`data/raw_extensao/`, SHA-256), modelos e hiperparâmetros congelados; **não mede** o viés pseudo-fora-da-amostra (jan–set/2026 estavam no período de avaliação do V6, e todos foram publicados antes do desenho de 25/11). (b) **Previsão prospectiva:** previsões dos modelos congelados para nov/2026 (e meses seguintes), versionadas num commit com data e hash **antes** da divulgação do IBGE; descritiva | Pedido 3 do professor (discutir o viés); honestidade sobre o que foi ou não visto | **A registrar antes de rodar**; (b) na quinta, 10/12, se a divulgação de nov/2026 for mesmo em 11/12 |
| — | Planejadas para depois de 09/12 (número na ordem de registro) | (1) **Precisão do resultado nulo:** IC de 95% para ΔMSE (mesma variância HAC do DM-HLN, t com N − 1 gl); se for reportada a razão de RMSE, método delta para log(RMSE_ML/RMSE_AR) ou *block bootstrap*, definido antes; nunca chamar de "equivalência". (2) **AR direto** (uma regressão por h) para separar estratégia direta × iterada de classe de modelo (Marcellino, Stock e Watson, 2006) | Robustez do artigo final | Ideias registráveis |

**Por que não reusar os números:** uma DEC registrada é um pré-registro com data; mudar seu texto apagaria o registro do que foi decidido em 01/12. Por isso as DEC-021, 022 e 023 ficam como estão e as decisões novas usam 024 a 027. Na v1.2, as DEC-026 e 027 foram complementadas antes de qualquer registro no `main` (ver 'O que mudou'). A correspondência com a v1.0 é: "021" da v1.0 → **024**; "022" → **025**; "023" → **026**; "024" → **027**.

---

## 7. Arquitetura e estrutura de pastas

```text
C:\projetos\imecd\
├── imecd-previsao-ipca\            ← projeto ativo (git; branch main)
│   ├── README.md, LICENSE, requirements.txt, ambiente_testado.md, .gitattributes, .gitignore
│   ├── data\raw\                   ← extração congelada SIDRA 1737 + metadados + SHA256SUMS.txt (somente leitura)
│   ├── data\raw_extensao\          ← IPCA até 2026-10 (Pedido 6) e subpasta nov2026\ (até 2026-11, EXT-0), com SHA-256
│   ├── data\raw_exogenas\          ← 5 brutos do V6 + metadados + SHA256SUMS.txt (DEC-029); data\processed\ = exógenas alinhadas
│   ├── src\imecd\                  ← dados, atributos, protocolo, benchmarks, econometria, ml, inferencia, avaliacao, figuras
│   ├── scripts\                    ← rodar_etapa3.py, gerar_tabelas_figuras.py, exportar_painel.py, paginar_artigo.py,
│   │                                  gerar_seminario.py, conferir_encerramento.py, conferir_revisao_pares.py, montar_tabelas_rascunho.py
│   ├── notebooks\                  ← 01_semana10_EDA_modelagem.ipynb (congelado), 02_etapa3_robustez.ipynb, 03_reproducao_do_autor.ipynb (planejado, digitado por Lucas)
│   ├── results\                    ← semana10\ (referência), predictions\, tables\ (e3_t01…e3_t07, âncora; planejadas e3_t08–e3_t10), figures\ (fig1–fig6)
│   ├── tests\                      ← ≈595 testes (anti-vazamento, regressão Semana 10, esquemas, painel, seminário)
│   ├── verificar_resultados.py     ← hashes + recálculo independente de métricas e DM
│   ├── docs\                       ← painel (index.html, caderno.css/js, dados.js, figuras), plano_conclusao_imecd.md,
│   │                                  diario_decisoes.md, registro_uso_ia.md, pendencias_menores.md
│   ├── article\                    ← artigo_final.md, rascunho_etapa3.md, literatura_comparada.md, revisao_pares.md,
│   │                                  checklist_wp15.md, seminario\ (slides.pdf, painel_reserva.pdf, roteiro, arguição, ensaios),
│   │                                  entrega_etapa3\ (planejado: artigo_etapa3.md = fonte única do PDF; .docx; .pdf)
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
- **Planejados:** `e3_t08_exemplo_origem_h6.csv` (origem, limites do treino, último rótulo, n de treino, primeiro sub-treino por h); `e3_t09_sazonalidade.csv` (`recorte, n, R2, R2_ajustado, E_R2_H0, F_hac, p, var_total, s2_dentro, var_entre_bruta, var_entre_corrigida, amplitude_medias, amplitude_medianas`); `e3_t10_distribuicao_erros.csv` (`janela, h, modelo, q50_abs, q90_abs, max_abs, participacao_top5_eqm`); `e3_prospectiva_2026.csv` (DEC-027 b); extensão com sufixo `_ext` e dados em `data/raw_extensao/`.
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
8. **Extensão (DEC-026):** cada variável exógena só entra se publicada até o dia 15 do mês seguinte a m(t), com assert por série; exógenas em transformação estacionária; IBC-Br declarado como série revisada sem vintages.
9. **Previsão prospectiva (DEC-027 b):** o commit com as previsões tem data anterior à divulgação do IBGE do mês-alvo.

### 10.2 Regras gerais para todos os agentes

Não inventar números, referências, DOIs ou datas (escrever NÃO VERIFICADO/NÃO DISPONÍVEL e parar); não alterar `data/raw/`, `results/` existentes, notebook 01 nem DECs registradas; não afrouxar asserts; vereditos só pela DEC-016; caminhos relativos; docstring em português e teste para cada função nova; branch nova por tarefa; sem push, merge ou tag pelo agente.

### 10.3 Regras de revisão e parada

Só bloqueia merge: (a) número diferente dos CSVs; (b) violação de DEC; (c) alteração em arquivos protegidos; (d) CDN ou número digitado à mão no painel; (e) verificador sem TUDO CONFERE ou teste falhando; (f) defeito no uso real. O resto vira ressalva em `docs/pendencias_menores.md`. Vereditos: APROVADO / APROVADO COM RESSALVAS / NÃO APROVADO (citando a–f). Máximo de 2 rodadas por branch. Antes de revisar: árvore limpa e hash informado. Durante correções, só testes relevantes; suíte completa uma vez antes do merge.

---

## 11. Mudanças planejadas e mudanças canceladas

### 11.1 Planejadas (em ordem de prioridade)

| # | Mudança | Origem | Entra em | Critério de pronto |
|---|---|---|---|---|
| 0 | **Conferir o formulário da Etapa 3** (texto integral dos campos e exigências) | Revisões de 07/12 | **Hoje, 07/12** | Texto colado ao Claude do projeto e checklist ajustado |
| 1 | **Declaração de IA em tabela de responsabilidades** (componente · quem propôs · quem decidiu · quem implementou · como Lucas verificou), incluindo código herdado do V6, protocolo, inferência, literatura e redação; declarar só o que de fato foi feito | Professor (pedido 2) | **Etapa 3** | Tabela no artigo e no README, coerente com `docs/registro_uso_ia.md` |
| 2 | **Notebook do autor, versão mínima** (`notebooks/03_reproducao_do_autor.ipynb`): Lucas digita 10–15 linhas que leem `e3_previsoes.csv`, calculam um RMSE (ex.: expansiva, h = 1, Ridge) e comparam com `e3_t01` | Pedido 2 (prova de verificação) | **Etapa 3** | Notebook roda e bate com `e3_t01` |
| 3 | **Sazonalidade (36% → 18%)**: origem já confirmada (célula 6.1 do notebook 01; `t02_teste_sazonalidade.csv`); `e3_t09` nos recortes 2005–2012, 2013–2025 e 2014–2025 com R², R² ajustado, variância total, variância dentro do mês não viesada (s_w² = SQ_dentro/(n − 12)), variância entre meses bruta e corrigida (entre − 11·s_w²/n), médias e medianas mensais e suas amplitudes, e E[R² \| H0] = 11/(n − 1) como referência; leitura sem causalidade | Professor (pedido 4) | **Etapa 3** | `e3_t09` + parágrafo na Discussão |
| 4 | **Viés pseudo-fora-da-amostra**: (1) revisão de dados: o IPCA não é revisado (IBGE, *Política de revisão…*, 2015, Quadro 2, p. 9); (2) conhecimento prévio do pesquisador (V6 e Semana 10 já mostravam 2013–2025): pode deixar otimista a avaliação de escolhas inspiradas no período; direção entre ML e AR indeterminada; o que ficou fixo antes do P3 (DEC-013 a 016 em 25/11) | Professor (pedido 3) | **Etapa 3** | Subseção na Discussão com fonte |
| 5 | **Exemplo de origem em h = 6** (`e3_t08`) + **diagnóstico das dobras internas** (tamanho do treino e do primeiro sub-treino por h e janela; em h = 12, 26–27 observações para 26 atributos) | Revisões externas | **Etapa 3** | `e3_t08` + quadro em Métodos |
| 6 | **Distribuição dos erros** (`e3_t10`): quantis do erro absoluto (50%, 90%, máx.) e participação dos 5 maiores erros no EQM, por modelo, h e janela; explica MAE × RMSE | Revisões externas | **Etapa 3** | `e3_t10` + parágrafo |
| 7 | **Literatura**: Tabela 2 com os 2 estudos brasileiros conferidos (alvo, data da previsão, informação disponível, referência, métrica, horizontes, com página) + presente estudo; 4 obras internacionais em prosa, só com o conferido; Araujo e Gaglianone com números citados do WP 561 (2022) e menção à publicação de 2023; Garcia et al. (2017): h = 1 feito 5 dias antes da divulgação (a conferir no PDF) | Critério do artigo; Etapa 1 | **Etapa 3** | Zero NÃO VERIFICADO no artigo; nenhuma célula "não se aplica" usada como disfarce |
| 8 | **Quadro de desenho da extensão** (G0/G1/G2; regra do dia 15; para cada série: fonte, defasagem de divulgação, política de revisão, com fonte ou NÃO VERIFICADO) | Professor (pedido 5) | **Etapa 3** | Quadro em Métodos ou Discussão ("em andamento") |
| 9 | **Link do repositório; "testado em Python 3.15.0"; unidades (% × p.p.); sequência real das DEC-018/019; Holm m = 2 por célula; corrigir contador de NÃO VERIFICADO** | Auditoria | **Etapa 3** | `conferir_encerramento.py` reflete o real |
| 10 | Tabela Focus com uma origem real (dados novos com SHA-256) | Revisão externa | Etapa 3 **só se** Pedidos 2–4 prontos na terça | Tabela com fonte de cada valor |
| 11 | **DEC-027 (b): previsão prospectiva de nov/2026** congelada antes da divulgação | Terceira auditoria | **Quinta, 10/12** | Commit com data anterior à divulgação |
| 12 | DEC-026 (extensão com ARX) e DEC-027 (a) | Professor (pedidos 3 e 5) | Artigo final | Família "extensão" com veredito DEC-016; tabela descritiva 2026 |
| 13 | Precisão do nulo (IC de ΔMSE) e AR direto | Revisões | **12/12: IC de 95% de ΔMSE = robustez futura, fora do escopo** (sem DEC); AR direto: só a referência descritiva `ar_sazonal_direto` da DEC-030, fora dos testes | DEC registrada antes de rodar, se um dia for feito |
| 14 | Painel mínimo (legendas, resultados novos via `exportar_painel.py`; `docs/dados.js` pode ser regenerado) | Lucas | **12/12: layout congelado**; só `docs/dados.js` sincronizado com as DECs (até DEC-030); resultados da EXT só no artigo e nos slides, como figuras estáticas `ext_f0X` | Revisão do Codex |

**Adendo de 15/12/2026 — DEC-031 e Pedido FINAL-4b (revogação restrita do item 14, linha 458 da v1.2).** Por decisão do autor (DEC-031), o painel passa a apresentar a Fase EXT e a avaliação de 2026 para o seminário. O novo Pedido **FINAL-4b** entra na sequência da Fase FINAL **entre o FINAL-4 e o FINAL-5**, numa branch própria (`final-4b-painel`), com revisão do Codex e suíte completa antes do merge. A identidade visual do painel continua congelada (estilo, cores, fontes e navegação): só é permitido acrescentar seções, componentes e figuras. Todo número vem de `results/tables/` via `docs/dados.js`, gerado por `scripts/exportar_painel.py`; nenhum número é digitado à mão. A linha 458 (item 14) fica revogada só nesse escopo; o resto dela vale.

### 11.2 Canceladas ou congeladas (com motivo)

- **ElasticNet e combinação de previsões (DEC-021, canceladas pela DEC-024)** — redundantes com Ridge/LASSO; aumentam comparações.
- **Treino desde 2000 (DEC-022, cancelada pela DEC-025)** — tempo realocado; Focus/exógenas cobrem desde 2005.
- **Sazonalidade em subperíodos de 3 anos e janela móvel de 60 meses** (Pedido 2(b) da v1.1) — com 11 dummies, E[R² \| H0] seria 31,4% (n = 36) e 18,6% (n = 60): o recorte mede ruído.
- **Árvore de decisão isolada**, **território e renda** (sem DEC; 020 sem uso), **robô de notícias**, **R/Shiny** — como na v1.1.
- **Exclusão do `_arquivo`** — adiada (o V6 tem o código e a extração do Focus/exógenas).

---

## 12. Roteiro de fases com critério de pronto

### Fase E3 — Sprint da Etapa 3 (até quarta, 09/12/2026, 23:59; meta interna: 18h de quarta)

| Dia | Lucas | Claude Code / Codex | Claude do projeto |
|---|---|---|---|
| **Seg 07 (manhã)** | Abrir e colar o formulário; rodar `git show acf19f1 --stat` e decidir o Pedido 1 (refazer, recomendado); começar a declaração de IA e o notebook do autor | Pedido 0 (v1.2 no repositório) e Pedido 1 | Conferir o formulário contra o checklist |
| **Seg 07 (tarde/noite)** | Ler os 2 estudos brasileiros (páginas); esqueleto da Discussão (sazonalidade, viés, MAE × RMSE, literatura) | Pedido 2 (diagnósticos) e **teste seco do PDF** (Pedido 4a) | Conferir saídas do Pedido 2 |
| **Ter 08 (manhã)** | Reescrever Introdução, Discussão e Considerações | Pedido 3 (fontes, link, Python, unidades, contador) | Revisar coerência com a DEC-016 |
| **Ter 08 (tarde)** | Leitura final; README da Etapa 3 | Pedido 4b (PDF final); tabela Focus só se sobrar | Checklist final |
| **Ter 08 (noite)** | — | Pedido 5 (Codex, máx. 2 rodadas) | — |
| **Qua 09** | Conferir repositório em janela anônima; enviar o formulário até 18h; guardar comprovante | — | — |
| **Qui 10** | Aprovar a DEC-027 (b) | Previsão prospectiva de nov/2026 versionada antes de 11/12 | Conferir data no IBGE |

**Critério de pronto da Fase E3:** PDF de 15 a 25 páginas (ABNT, IMRaD, sem reduzir fonte ou margens) no repositório; zero NÃO VERIFICADO; declaração de IA em tabela; seções de robustez, validação fora da amostra, sazonalidade, viés e quadro da extensão; README com link do artigo, notebooks e dados; repositório público; `verificar_resultados.py` → TUDO CONFERE no commit entregue; formulário enviado com comprovante.

### Fase EXT — Extensão Focus/exógenas (após 09/12; antes do artigo final)

DEC-026 e DEC-027 registradas → conferir cobertura do Focus por h → portar a ingestão do V6 → extrações novas com SHA-256 → assert de disponibilidade por série → testar h = 1 → rodar G0/G1/G2 com ARX-sazonal, Ridge, LASSO e RF → revisão → merge. Ordem de corte se apertar: exógenas do G2 (fica só o Focus).
**Pronto:** tabelas da família "extensão" com veredito DEC-016 e seção própria no artigo.
**Status (12/12/2026): concluída** — EXT-1 (`1d4662a`), EXT-2 (`7bdc6bd`), EXT-3 (`2d6a971`) e EXT-0 (`82213ff`); detalhes na seção "Atualização de 12/12/2026".

### Fase FINAL — Artigo, seminário, release

Artigo final (extensão, avaliação adicional 2026, precisão do nulo, AR direto se registrados; resposta à revisão por pares) → slides e 2 ensaios < 10 min → `conferir_encerramento.py` 8 de 8 → tag `v1.0-final` → entrega e seminário (datas a confirmar).
**Sequência aprovada (12/12/2026):** FINAL-1 a FINAL-6, nessa ordem; o FINAL-4 pode correr em paralelo com o FINAL-3 se o prazo apertar. Uma branch por Pedido, cada uma com revisão independente do Codex e suíte completa antes do merge; só o FINAL-4 pode mudar de ordem (em paralelo com o FINAL-3). FINAL-1 = fechamento documental da Fase EXT; FINAL-2 = figuras estáticas `ext_f0X`; FINAL-3 = artigo final (texto autoral do Lucas, tabela de declaração de IA, revisão de fontes pelo Claude do projeto e zero `NÃO VERIFICADO`); FINAL-4 = notebook do autor com o RMSE à mão; FINAL-5 = roteiro, slides (< 10 min) e 2 ensaios cronometrados; FINAL-6 = `conferir_encerramento.py` 8 de 8 e tag `v1.0-final`. Detalhe na seção "Atualização de 12/12/2026". A precisão do nulo (IC de ΔMSE) ficou fora do escopo (robustez futura).

---

## 13. Pedidos prontos para colar no Claude Code (sprint da Etapa 3)

> **Adendo de 15/12/2026:** o Pedido **FINAL-4b** (painel com a Fase EXT e a avaliação de 2026, DEC-031) entra entre o FINAL-4 e o FINAL-5; escopo e restrições no adendo depois da tabela da seção 11.1.

> Todos começam com `Set-Location C:\projetos\imecd\imecd-previsao-ipca`, em branch nova a partir do `main` atualizado, e terminam com o relatório padrão do `CLAUDE.md`. Durante correções, só testes relevantes + `verificar_resultados.py`.

**Pedido 0 — Especificação v1.2 no repositório (só docs).**
"Substitua `docs/ESPECIFICACAO_IMECD.md` pelo conteúdo de `ESPECIFICACAO_IMECD_v1.2.md` (que Lucas copia para a raiz do repositório antes). Não altere nenhum outro arquivo. Rode os testes que leem `docs/` (procure com `Select-String -Path tests\*.py -Pattern ESPECIFICACAO`) e o verificador. Commit único."

**Pedido 1 — Registrar DEC-024 a DEC-027 (refeito a partir do `main`).**
"Crie a branch `e3-decs-024-027-v12` a partir do `main`. Acrescente ao final da tabela de `docs/diario_decisoes.md`, no formato das linhas existentes, quatro linhas novas com o conteúdo da seção 6 da especificação v1.2 (DEC-024, 025, 026 com o ARX-sazonal e os pares de Holm, 027 com (a) avaliação adicional e (b) previsão prospectiva). Momento: antes de ver resultados. Não altere nenhuma linha existente (`git diff` só com linhas acrescentadas). Não use DEC-020. Rode `tests/test_revisao_pares.py`, `tests/test_wp01_ambiente.py`, `tests/test_painel_v3.py` e `verificar_resultados.py`. Commit único. A branch antiga `e3-decs-024-027` (`acf19f1`) fica sem merge."
*Alternativa, se Lucas decidir manter `acf19f1`:* fazer o merge e, numa branch nova, registrar uma DEC complementar (próximo número livre) com as correções da v1.2 às DEC-026 e 027.

**Pedido 2 — Diagnósticos descritivos (novas tabelas; nada existente alterado).**
"(a) `results/tables/e3_t09_sazonalidade.csv`: para 2005–2012, 2013–2025 e 2014–2025, regressão de MQO com constante e 11 dummies (como a célula 6.1 do notebook 01): n, R², R² ajustado, E[R² | H0] = 11/(n − 1), F HAC(12) e p, variância total, s_w² = SQ_dentro/(n − 12), variância entre meses bruta (SQ_entre/n) e corrigida (SQ_entre/n − 11·s_w²/n), amplitude das médias e das medianas mensais. Os R² de 2005–2012 e 2013–2025 devem bater com `results/semana10/t02_teste_sazonalidade.csv` (0,3598 e 0,1799) — use `assert`. (b) `e3_t08_exemplo_origem_h6.csv`: origem 2013-07, alvo 2014-01, nas duas janelas: m(t), primeiro e último m(s) do treino, mês do último rótulo, n de treino (devem dar 86 e 79, como em `e3_previsoes.csv`) e, para h ∈ {1, 12}, o tamanho do primeiro sub-treino interno (`TimeSeriesSplit(3, 12, gap = h − 1)`) versus os 26 atributos. (c) `e3_t10_distribuicao_erros.csv`: por janela, h e modelo, quantis 50% e 90% e máximo do erro absoluto e participação dos 5 maiores erros quadráticos no EQM, a partir de `e3_previsoes.csv`. Cada função nova em `src/imecd/` com docstring em português e teste. Antes de gravar, verifique se algum teste ou o `verificar_resultados.py` fixa a lista de arquivos de `results/tables/`; se fixar, informe e pare. Não altere `results/` existentes."

**Pedido 3 — Fontes e pendências do texto.**
"Em `article/` (somente no arquivo-fonte definido no Pedido 4): aplicar as fontes conferidas (texto colado por Lucas), incluindo DOI 10.1016/j.jeconom.2005.07.020 de Marcellino, Stock e Watson (2006), a *Política de revisão* do IBGE (2015) e o WP 561 do BCB; Tabela 2 só com os estudos brasileiros conferidos + presente estudo; trocar 'centenas de séries', 'isola a classe de modelo' e 'quase linear' conforme Lucas indicar; unidades (% para a taxa; p.p. para erros; razões sem unidade); sequência real das DEC-018 (25/11, revisão WP-02) e DEC-019 (26/11, revisão WP-04); frase sobre Holm m = 2 por célula; 'testado em Python 3.15.0'; link https://github.com/LucasMazzetti/imecd no README e no artigo; corrigir `scripts/conferir_encerramento.py` para achar NÃO VERIFICADO quebrado entre linhas, com teste."

**Pedido 4 — PDF ABNT e README (4a na segunda: teste seco; 4b na terça: final).**
"Fonte única: `article/entrega_etapa3/artigo_etapa3.md` (copiada de `artigo_final.md`, sem rótulos de 'Semana 15' nem notas internas; figuras embutidas a partir de `results/figures/`). Gerar DOCX e PDF (A4; margens 3/3/2/2 cm; Times New Roman 12; 1,5; títulos com estilo; legenda acima e fonte abaixo; paginação no canto superior direito; NBR 6023). Conferir 15 a 25 páginas sem reduzir fonte ou margens (se passar, listar o que cortar; não cortar sozinho). Conferir uma tabela do PDF contra o CSV. README: seção 'Etapa 3' com links do PDF, notebooks, dados, comandos e declaração de IA. Verificar se testes de `article/` exigem nomes fixos."

**Pedido 5 — Revisão do Codex (critério fechado a–f, máx. 2 rodadas).**

**Pedido 6 (quinta, 10/12) — DEC-027 (b): previsão prospectiva de nov/2026.** Só depois da entrega e se a divulgação for mesmo em 11/12: extração nova em `data/raw_extensao/` com SHA-256; previsões dos 7 modelos congelados na origem out/2026 (h = 1 → nov/2026; demais h para os meses seguintes); CSV versionado em commit antes da divulgação. Descritivo.

---

## 14. Plano de testes

- `verificar_resultados.py` → TUDO CONFERE (hashes, regressão da Semana 10, recálculo de métricas e DM).
- `pytest -q` completo uma vez antes de cada merge; durante correções, só os arquivos relevantes.
- Regressão: âncora h = 1 deve continuar 0,3251 / 0,3253 / 0,3288.
- Sazonalidade: `e3_t09` reproduz os R² 0,3598 e 0,1799 da Semana 10 (assert).
- `e3_t08`: n de treino 86 (expansiva) e 79 (deslizante) na origem 2013-07, h = 6.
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
| Merge de DEC sem leitura (acf19f1) | Alto | Refazer o Pedido 1 a partir do `main` com os textos da v1.2 |
| Recortes pequenos com 11 dummies (R² alto por ruído) | Alto | Só recortes grandes; R² ajustado e E[R² \| H0] na tabela |
| Formulário com exigência desconhecida | Alto | Conferir em 07/12 |
| Confundir informação com classe de modelo na extensão | Alto | ARX-sazonal com a mesma informação (DEC-026 v1.2) |
| Instruções desatualizadas (v1.0 no repo, mensagem do Gem v1.1) | Médio | Pedido 0 e nova RESPOSTA PARA O GEM |
| Repositório privado ou link antigo no artigo/formulário | Médio | Usar só https://github.com/LucasMazzetti/imecd (público em 06/12); conferir de novo a visibilidade antes de enviar na quarta |

---

## 16. Ideias para depois

**Filtro para ideias novas** (só entra se passar nas cinco): (1) responde à pergunta ou a um pedido do professor; (2) pode ser registrada antes de ver o resultado; (3) cabe no prazo com 3 dias de folga; (4) o ganho compensa o risco de vazamento e de comparações; (5) tem seção clara no artigo.

**Registráveis para o artigo final:** (12/12/2026: o IC de 95% de ΔMSE passou a robustez futura, fora do escopo) precisão do resultado nulo (IC de ΔMSE com a variância HAC do DM-HLN; razão de RMSE só com método delta ou *block bootstrap* definido antes); AR direto (direta × iterada); previsões prospectivas para meses além de nov/2026, se a data do artigo final permitir.

**Lista:** território e renda com pesos do Ipea (sem DEC); robô de notícias para expectativas; ElasticNet; combinação de previsões; boosting; treino desde 2000; gráficos com zoom; publicação do painel no GitHub Pages com GitHub Actions; avaliação com vintages reais; usar o Atara para rodar tarefas do IMECD (depois da 1.0).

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
4. Extensão Focus/exógenas (DEC-026): o desenho (corte no dia 15, G0/G1/G2, Focus como benchmark e preditor, famílias de teste) é adequado? Que variáveis e defasagens de divulgação exigem cuidado?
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

## Apêndice D — Atualização para o Gem coordenador (RESPOSTA PARA O GEM, v1.2)

```
RESPOSTA PARA O GEM — Atualização (07/12/2026): ESPECIFICACAO_IMECD.md versão 1.2. Substitui a mensagem da v1.1.

1. PEDIDO 1: NÃO fazer merge de acf19f1 (branch e3-decs-024-027) sem leitura. Recomendação: deixar acf19f1 sem merge e REFAZER o Pedido 1 a partir do main com os textos da seção 6 da v1.2 (DEC-026 agora com ARX-sazonal, exógenas estacionárias e pares de Holm definidos; DEC-027 agora = (a) avaliação adicional jan–out/2026, descritiva, que NÃO mede o viés, e (b) previsão prospectiva de nov/2026 versionada antes da divulgação). Se Lucas preferir manter acf19f1: merge + DEC complementar com essas correções. DEC-020 continua sem uso. Nenhuma DEC do main é alterada.

2. ANTES DE TUDO, HOJE: Lucas abre o formulário "IMECD-2026 - 3a Etapa do Trabalho" e cola o texto integral para o Claude do projeto.

3. ORDEM DA FASE E3 (seção 13 da v1.2):
   Pedido 0: copiar a v1.2 para docs/ESPECIFICACAO_IMECD.md (o CLAUDE.md manda ler esse arquivo; hoje ele está na v1.0).
   Pedido 1: DEC-024 a 027 (refeito).
   Pedido 2: e3_t09 (sazonalidade só em 2005–2012, 2013–2025, 2014–2025, com R² ajustado e decomposição corrigida; SEM subperíodos de 3 anos e SEM janela de 60 meses), e3_t08 (origem h = 6 + dobras internas), e3_t10 (distribuição dos erros). Checar antes se testes fixam a lista de results/tables/.
   Pedido 4a (segunda): teste seco do PDF.
   Pedido 3 (terça): fontes conferidas, Tabela 2 só com os estudos brasileiros + presente estudo, "testado em Python 3.15.0", unidades, DEC-018/019 em sequência real, Holm m = 2 por célula, link, contador.
   Pedido 4b (terça): PDF final a partir de article/entrega_etapa3/artigo_etapa3.md (fonte única).
   Pedido 5 (terça à noite): Codex, critério a–f, máx. 2 rodadas.
   Pedido 6 (quinta, 10/12): previsão prospectiva de nov/2026 antes de 11/12 (data a conferir no IBGE).
   Opcional (terça, só se 2–4 prontos): tabela Focus com uma origem real.

4. PROIBIÇÕES NOVAS: escrever "não se aplica" no lugar de dado não conferido; escrever "Python 3.13"; dizer que 2026 "mede o viés"; "isola a classe de modelo", "quase linear", "centenas de séries".

5. EM PARALELO (Lucas): declaração de IA em tabela; notebook do autor mínimo (um RMSE recalculado à mão); leitura dos 2 estudos brasileiros com página; esqueleto da Discussão na segunda à noite.

DINÂMICA (sem mudança): dúvida, decisão, otimização, ideia nova ou fechamento de fase → bloco "LEVAR AO CLAUDE DO PROJETO" e parar até a "RESPOSTA PARA O GEM".

Confirme no formato obrigatório e me dê o comando do Pedido 0.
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

**Conferidas em 07/12/2026 (com link):** IBGE, *Política de revisão de dados divulgados das operações estatísticas do IBGE* (2015), Quadro 2, p. 9 — https://biblioteca.ibge.gov.br/visualizacao/livros/liv98008.pdf ; DOI de Marcellino, Stock e Watson (2006): 10.1016/j.jeconom.2005.07.020 — https://cadmus.eui.eu/handle/1814/42713 ; Araujo e Gaglianone, BCB Working Paper 561 (2022), Seção 3.1 (167 variáveis × 3 defasagens = 501 séries) — https://www.bcb.gov.br/pec/wps/ingl/wps561.pdf ; plano de curso (PDF, p. 8–9) — https://pccoimbra.weebly.com/uploads/1/4/3/4/14347378/1ca2e2ec58c16099a498.pdf . Calendário de divulgação do IPCA (nov/2026 em 11/12/2026; out/2026 em 12/11/2026): fonte secundária https://www.portaldefinancas.com/acervo/calendario_2026 — **conferir no calendário oficial do IBGE**.

**A conferir na fonte original para a Tabela 2 (país/série, nº de preditores, horizontes, modelos, desenho de avaliação, quando o ML venceu):** as 6 obras — Garcia, Medeiros e Vasconcelos (2017); Araujo e Gaglianone (2023); Medeiros et al. (2021); Stock e Watson (2007); Goulet Coulombe et al. (2022); Marcellino, Stock e Watson (2006, *Journal of Econometrics*, previsão direta × iterada).

**Outras:** Hyndman e Athanasopoulos, *Forecasting: principles and practice* (citado no notebook; conferir edição); Lameiras, Carvalho e Souza Júnior (2017), Nota Técnica do Indicador Ipea de Inflação por Faixa de Renda (Carta de Conjuntura nº 37) — só se a extensão de renda voltar.

**Dados:** IBGE/SIDRA tabela 1737 (variável 63); BCB/Olinda (Focus); séries do V6 para exógenas (Selic, câmbio, IBC-Br, EPU) — confirmar fonte e data de divulgação de cada uma na Fase EXT.
