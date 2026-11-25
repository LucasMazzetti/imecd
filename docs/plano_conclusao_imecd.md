# Projeto IMECD — Plano de Conclusão (v7): da Etapa 2 ao Seminário Final

**Data de referência:** 25/11/2026
**Autor do projeto:** Lucas Sanábio Mazzetti Ferreira — Faculdade de Economia/UFJF
**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (IMECD) — Prof. Dr. Paulo César Coimbra Lisbôa
**Natureza deste documento:** plano mestre operacional. Ele continua o *Plano Mestre v6* (`docs/plano_mestre_v6.md`) a partir do ponto em que o projeto está hoje e vai até o seminário final. Foi escrito para ser lido por uma IA coordenadora que gera prompts para agentes de código (Google Antigravity, Claude Code e OpenAI Codex) e por Lucas, que executa, confere e decide.

---

## 0. Como usar este documento (leitura obrigatória para a IA coordenadora)

### 0.1 Hierarquia de autoridade

Quando houver conflito, vale a fonte de nível mais alto:

1. **Orientação do professor** (seção 2.3) e **plano de curso oficial** (seção 2.2).
2. **Decisões pré-registradas deste documento** (seção 5, DEC-013 a DEC-017). Só mudam com um novo DEC registrado *antes* de olhar os resultados afetados.
3. **Protocolo técnico P3** (seção 6).
4. **Entrega da Semana 10** (`entrega_semana10/`), que é congelada e serve de referência numérica.
5. **Repositório V6** (`Projeto_imecd_/`): fonte de código reaproveitável, **não** de conclusões.

### 0.2 Como transformar este plano em prompts

- Cada **pacote de trabalho** (seção 8, WP-xx) é a unidade de um prompt. Gere **um prompt por WP**, ou por subtarefa de WP quando ele for grande.
- Todo prompt deve conter: (a) objetivo do WP; (b) arquivos de entrada com caminho; (c) passos; (d) saídas com nome e esquema exatos; (e) critérios de aceite verificáveis; (f) as regras gerais da seção 0.3; (g) a instrução de terminar com um relatório curto do que foi feito, comandos executados, testes rodados e o que *não* foi feito.
- Não junte WPs com dependência entre si num mesmo prompt. Respeite a ordem da seção 8.1.
- Depois de cada WP, Lucas roda os critérios de aceite. **Um WP só é "concluído" quando os testes passam na máquina de Lucas** (Windows, PowerShell, Python 3.15).
- O perfil do executor humano é de **iniciante em programação**. Toda instrução para Lucas deve vir passo a passo, com comandos completos de PowerShell e a descrição do resultado esperado.

### 0.3 Regras gerais para todos os agentes (incluir em todo prompt)

1. **Não inventar** números, resultados, referências, DOIs, datas ou nomes de arquivos. Se algo não puder ser verificado, escrever "NÃO VERIFICADO" e parar naquele ponto.
2. **Não alterar** os dados brutos congelados (`data/raw/*`) nem a pasta `entrega_semana10/`. Elas são somente leitura.
3. **Nenhuma informação futura** em atributos, transformações, padronização, seleção de hiperparâmetros ou escolha de modelo (regras da seção 6.3).
4. **Não escolher especificações olhando o período de avaliação.** Toda escolha nova exige um DEC registrado antes da execução.
5. **Não remover nem afrouxar `assert`s** para fazer o código passar. Se um `assert` falhar, investigar a causa e reportar.
6. **Não declarar "superioridade"** sem cumprir o critério da DEC-016. Diferença pequena não é diferença significativa.
7. Código em Python ≥ 3.11, compatível com 3.13 e 3.15. Usar caminhos relativos (`pathlib`) e nenhum caminho pessoal.
8. Toda função nova recebe docstring em português e pelo menos um teste em `tests/`.
9. Ao terminar, rodar `python -m pytest -q` e `python verificar_resultados.py` (WP-01/WP-08) e colar a saída no relatório do agente.
10. Registrar no `docs/diario_decisoes.md` qualquer decisão metodológica tomada durante o WP (formato da seção 15.3).

### 0.4 Papéis sugeridos das ferramentas

A IA coordenadora pode redistribuir os papéis, mas deve manter a separação entre **quem implementa** e **quem revisa**.

| Tarefa | Implementa | Revisa (segunda opinião) |
|---|---|---|
| Núcleo econométrico e ML (WP-02 a WP-08) | Claude Code | Codex (revisão de código e reexecução independente das métricas) |
| Testes e verificador (WP-01, WP-08) | Codex | Claude Code |
| Frontend Caderno do IPCA v2 (WP-13) | Antigravity | Claude Code (conferência dos números exibidos contra os CSVs) |
| Redação do artigo (WP-11, WP-15) | Lucas, com apoio de IA para estrutura e revisão | Revisão cruzada por uma segunda IA, checando números e referências |
| Revisão bibliográfica (WP-12) | Lucas, com busca assistida | Conferência de cada DOI na fonte original |

---

## 1. Resumo executivo

- **Pergunta (formulada pelo professor):** *Modelos de machine learning conseguem prever a inflação mensal brasileira com maior precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?*
- **Onde estamos:** Etapas 1 e 2 prontas. Na Etapa 2 (h = 1, 156 previsões, 2013–2025), o ARIMA teve o menor RMSE e o Random Forest o menor MAE, sem diferença significativa entre ARIMA, Ridge e RF.
- **O que falta:** Etapa 3 (robustez e rascunho IMRaD), artigo final de 15 a 25 páginas, repositório público e seminário.
- **Estratégia:** levar o *mesmo* experimento a h ∈ {1, 2, 3, 6, 12}, com benchmarks adicionais, SARIMA por máxima verossimilhança exata e janela deslizante, sob um protocolo pré-registrado (P3). O argumento central do artigo é o do **conjunto de informação**: com apenas a história do IPCA, quanto o ML consegue ganhar? A literatura brasileira que encontra ganhos usa centenas de séries.
- **Frontend:** o Caderno do IPCA passa a ser o painel de resultados da pesquisa (apoio ao seminário e ao repositório). O atlas de território e renda vira extensão exploratória, fora do roteiro principal.
- **Prioridade de tempo:** Etapa 3 > artigo > seminário > frontend > extensões.

---

## 2. Requisitos da disciplina e orientação do professor

### 2.1 Avaliações restantes e pesos

| Avaliação | Semana | Peso | Situação em 25/11/2026 |
|---|---|---|---|
| Etapa 1 — Proposta e plano de dados | 6 | 15% | Entregue. Nota 12,5/15 (tema 4,5/5; literatura 4,0/5; plano de dados 4,0/5) |
| Etapa 2 — EDA e modelagem | 10 | 20% | Pronta. Envio pelo formulário até **29/11/2026, 23:59** |
| Etapa 3 — Resultados, robustez e rascunho | 13 | 15% | Não iniciada |
| Artigo final | 15 | 25% | Não iniciado |
| Seminário | 15 | 10% | Não iniciado |
| Participação e laboratórios (Módulos I–V) | — | 15% | Fora do escopo deste plano |

**Datas da Semana 13 e da Semana 15: A CONFIRMAR com Lucas.** Se a Semana 10 termina em 29/11/2026, a contagem simples daria cerca de 20/12/2026 para a Semana 13 e cerca de 03/01/2027 para a Semana 15. Essa estimativa ignora recesso e calendário acadêmico e **não deve ser usada como prazo** até ser confirmada.

### 2.2 Exigências do plano de curso (texto oficial)

- **Etapa 3 (Semana 13):** resultados finais dos modelos, incluindo testes de robustez e validação fora da amostra; discussão crítica à luz da literatura da Etapa 1; "Rascunho (draft) completo do artigo científico, estrutura IMRaD, para revisão por pares".
- **Artigo final (Semana 15):** "Artigo científico completo, formato IMRaD (Introdução, Métodos, Resultados e Discussão), 15 a 25 páginas, normas ABNT". Acompanham o artigo:
  - "Declaração de uso de ferramentas de IA generativa (disclosure), especificando etapas em que Gemini, NotebookLM, ChatGPT e/ou Claude foram utilizados como apoio";
  - "Código-fonte e dados (ou instruções de acesso) organizados em repositório público (GitHub) para fins de reprodutibilidade".
- **Seminário (Semana 15):** "Apresentação oral do projeto em formato de seminário (10 minutos + 5 minutos de arguição)".
- **Critérios qualitativos:** clareza e relevância da pergunta e originalidade; rigor metodológico (estratégia empírica, validade da identificação e robustez); qualidade técnica e reprodutibilidade do código; redação científica, ABNT e IMRaD; uso crítico, transparente e declarado de IA generativa.
- **Dashboard ou aplicativo não é requisito.** O frontend só se justifica se melhorar o seminário, a reprodutibilidade ou a clareza dos resultados.
- **Não especificado no plano de curso (A CONFIRMAR):** formato de envio da Etapa 3 (só o rascunho ou também o notebook) e se a "revisão por pares" é feita por colegas.

### 2.3 Orientação do professor sobre a Etapa 1 (prioridade máxima)

- A proposta foi elogiada (pergunta clara, hipóteses comparáveis, referências pertinentes, fontes oficiais e validação temporal adequada), mas tinha **possibilidades demais para uma primeira implementação**.
- Ele recomendou: IBGE/SIDRA Tabela 1737; amostra de 2005 a 2025; horizonte inicial de 1 mês; referência ingênua (repetir a última inflação); ARIMA; Ridge e Random Forest; janela cronológica expansiva; MAE e RMSE.
- **Variáveis explicativas precisam estar disponíveis na data de cada previsão.**
- Expectativas Focus, demais variáveis macroeconômicas e inflação por faixa de renda ficam como **extensões posteriores**.
- **Literatura:** aprofundar os resultados já obtidos na previsão da inflação brasileira e discutir **em que condições o ML supera os métodos tradicionais**. Foi nesse ponto que a proposta perdeu nota (4,0/5).

---

## 3. Estado atual do projeto (snapshot de 25/11/2026)

### 3.1 Entrega da Semana 10 (congelada; referência numérica)

Pacote `entrega_semana10.zip`, pasta `entrega_semana10/`:

| Arquivo | Conteúdo |
|---|---|
| `IMECD_Semana10_EDA_Modelagem_IPCA.ipynb` | Notebook de 63 células (EDA, protocolo, 4 modelos, métricas, DM, sensibilidade) |
| `Relatorio_Semana10_IPCA.pdf` / `.docx` | Relatório ABNT de 8 páginas |
| `data/raw/ipca_sidra_t1737_raw_20261017.json` + `_metadata_` | Extração congelada da Tabela 1737 (17/10/2026), SHA-256 conferido |
| `data/processed/previsoes_arima_sarima_nivel1.csv` | Previsões do SARIMA do V6 (só para a verificação cruzada) |
| `resultados/tabelas/t00`–`t10` | Tabelas; `t05` = 156 previsões por modelo; `t10` = sensibilidade do DM |
| `resultados/figuras/` | `fig1`–`fig3` (iguais ao relatório) e `figA1`, `figA2` (complementares) |
| `requirements.txt`, `SHA256SUMS.txt`, `verificar_entrega.py`, `README_semana10.md` | Reprodutibilidade |
| `docs/diario_decisoes.md` | DEC-001 a DEC-012 |

**Desenho da Semana 10:**

- IPCA mensal (SIDRA 1737, variável 63), 2005-01 a 2025-12 (252 meses), h = 1, janela expansiva.
- 156 origens: m(t) de 2012-12 a 2025-11, alvos de 2013-01 a 2025-12. A origem é definida pela publicação do IPCA de m(t).
- Atributos: `lag_1`…`lag_12`, médias móveis de 3, 6 e 12 meses e 11 dummies do mês-alvo (26 no total).
- Modelos:
  - ingênuo;
  - "ARIMA" = AR(p) com intercepto e dummies sazonais, p ∈ {1,…,6}, escolhido por AIC em cada origem (`statsmodels` `AutoReg`, mínimos quadrados condicionais);
  - Ridge (`StandardScaler` + `Ridge`, α ∈ logspace(−3, 3, 13), `TimeSeriesSplit(5)`);
  - Random Forest (500 árvores, `min_samples_leaf` ∈ {3, 5, 10}, `max_features` ∈ {"sqrt", 0,5}, busca com 200 árvores a cada 12 origens, `random_state = 42`).
- Inferência: DM com correção HLN (sem autocovariâncias, por ser h = 1), sensibilidade HAC de 1 a 4 defasagens, perda absoluta e ajuste de Holm.

**Resultados de referência (usar em testes de regressão; não alterar):**

| Modelo | MAE (p.p.) | RMSE (p.p.) | RMSE/ARIMA |
|---|---|---|---|
| Ingênuo | 0,2771 | 0,3657 | 1,1249 |
| ARIMA(p,0,0) | 0,2431 | 0,3251 | 1,0000 |
| Ridge | 0,2424 | 0,3253 | 1,0005 |
| Random Forest | 0,2401 | 0,3288 | 1,0114 |

- DM-HLN, p bilateral: ARIMA × ingênuo 0,0068; Ridge × ingênuo 0,0228; RF × ingênuo 0,0706; Ridge × ARIMA 0,9835; RF × ARIMA 0,7830; RF × Ridge 0,7150. Holm: só ARIMA × ingênuo fica abaixo de 0,05 (p ajustado 0,041).
- RMSE por subperíodo (ingênuo, ARIMA, Ridge, RF): 2013–2016: 0,254 / 0,237 / 0,245 / 0,258; 2017–2019: 0,355 / 0,325 / 0,312 / 0,316; 2020–2022: 0,494 / 0,458 / 0,464 / 0,456; 2023–2025: 0,352 / 0,260 / 0,257 / 0,268.
- O AIC escolheu dummies sazonais em 153 de 156 origens e AR(1) em 100. A Ridge escolheu α = 31,623 em 132 origens. O RF sempre escolheu `max_features = 0.5`.
- Maiores erros, comuns a todos: jul/2022 (−0,68%), jun/2018 (1,26%), fev/2025 (1,31%), mar/2022 (1,62%).
- Verificação cruzada: SARIMA V6 0,3246 contra ARIMA(p,0,0) 0,3261 nas 155 datas comuns.
- Classificação da avaliação: **pseudo-fora-da-amostra**. O V6 já havia avaliado modelos no mesmo período (DEC-006). A especificação se sustenta só com 2005–2012 (seção 6.4 do notebook).
- **Reexecução independente:** notebook rodado na máquina de Lucas (Windows, Python 3.15.0, numpy 2.5.5, pandas 3.1.1) com resultados idênticos.

### 3.2 Repositório V6: o que existe e o que serve

**Regra:** "existe código ou resultado" é diferente de "atende à disciplina". O V6 usou amostra desde 2004, avaliação até 2026-09, outra especificação econométrica e outro desenho de validação. **Nenhum número do V6 entra no artigo como resultado.**

| Componente do V6 | Caminho | Existe? | Atende à disciplina como está? | Uso no plano |
|---|---|---|---|---|
| Ingestão SIDRA 1737 com SHA-256 | `src/ingestao_ipca.py` | Sim | Sim, a extração de 17/10/2026 é a base oficial | Usar só o bruto congelado; não reextrair |
| Calendário m(t) | `src/calendario_divulgacao.py` | Sim | Parcial: corte no dia 15, desnecessário no caso univariado | Referência conceitual; P3 usa a publicação de m(t) |
| Benchmarks (último valor, média 12m, sazonal) | `src/benchmarks.py` | Sim | Não: amostra 2004–2026 | **Portar** as definições para P3 (WP-03) |
| SARIMA por MV exata (grade de 6 especificações, AIC, revisão a cada 12 origens, fallback AR(1)) | `src/modelos_econometricos.py` (`GRADE_SARIMA`, `ORDEM_FALLBACK`, `selecionar_e_ajustar_sarima_origem`) | Sim | Não: outra amostra e outro laço | **Portar** para dentro do laço P3 (WP-04) |
| Validação interna com embargo (3 dobras, sub-treino ≥ 24) | `src/modelos_ml.py` (`gerar_dobras_temporais_com_embargo`) | Sim | Ideia correta para h > 1 | Referência; P3 usa a regra equivalente da DEC-014 |
| Ridge/RF "nível" e "centrado" | `src/modelos_ml.py` | Sim | Não; "centrado" fica fora do núcleo | Não portar o "centrado" (fora do escopo) |
| DM-HLN com HAC de Bartlett e largura h − 1 | `src/avaliacao.py` (`teste_diebold_mariano_hln`) | Sim | Útil como implementação de sensibilidade | Reaproveitar como função de sensibilidade (WP-08) |
| Focus, Selic, câmbio, IBC-Br, EPU e ablação G0–G6 | `src/ingestao_exogenas_nivel2.py`, `src/experimento_ablacao_nivel2.py` | Sim | Não: extensão adiada pelo professor | Extensão E1 (seção 8.4), condicionada |
| 6 faixas de renda e D(t) | `src/dimensao_distributiva_nivel2.py` | Sim | Não: extensão adiada | Extensão E3; ver o alerta sobre os pesos na seção 3.4 |
| Dashboard territorial antigo | `dashboard/` (`dados_dashboard.js` de 1,1 MB) | Sim | Não: centrado em mapa e renda | Substituído pelo Caderno v2 (WP-13) |
| Manuscrito IMRaD | `reports/manuscrito_imecd_v6.md` | Sim | Não: conclusões exageradas e outra amostra | Não reaproveitar texto de resultados |
| 37 testes pytest | `tests/` | Sim | Parcial | Reescrever os testes para P3; em ambiente sem SARIMAX compilado, 14 não rodam |

**Exageros conhecidos do V6 (não repetir):** o README declara H1 "Suportada" com ganho de 0,35% de RMSE em h = 1 e destaca significância num subperíodo de 45 meses com muitas comparações simultâneas.

### 3.3 Caderno do IPCA (frontend gerado pelo GPT; `Caderno_IPCA_Atlas.zip`)

Estrutura: `dashboard/index.html`, `estudo.js`, `estudo.css`, `dados.js` (332 KB), `exportar.py`, `atlas/` (`base.js`, `mapa.js`, um arquivo por UF, `insumos.zip`), `arquivos/relatorio.pdf`, `arquivos/reproducao.zip`.

Abas: Síntese, Série do IPCA, Previsões, Placar dos modelos, Método e origens, Robustez V6, Fontes e arquivos, Território e renda.

| Problema encontrado (verificado em 25/11/2026) | Consequência | Correção (WP-13) |
|---|---|---|
| `arquivos/relatorio.pdf` e `arquivos/reproducao.zip` são a **versão anterior** à revisão: sem Holm, sem "pseudo-fora-da-amostra", sem `t09`/`t10`, com README antigo | O painel distribui um relatório desatualizado | Substituir pelos arquivos finais da Semana 10 |
| `dados.js` contém só `t00`–`t08` | Faltam a sensibilidade do DM e a EDA do treino inicial | Regenerar com o exportador novo |
| Aba "Robustez V6" mistura resultados de outro protocolo (amostra 2004–2026); em h = 1, o V6 inverte ARIMA e Ridge (0,3260 contra 0,3248) | Um ranking incompatível com o experimento oficial | Remover; substituir por "Robustez (Etapa 3)" alimentada só pelos CSVs P3 |
| `exportar.py` lê `reports/tables` do V6 | Fonte de verdade dupla | Reescrever para ler só `results/` do repositório novo |
| Atlas "Território e renda" usa pesos fixos (seção 3.4) e preços da RM de Belo Horizonte para Juiz de Fora | Risco na arguição; foge do escopo pedido | Mover para extensão exploratória, com avisos (seção 10.4) |

### 3.4 Alerta sobre os pesos das faixas de renda

Os pesos dos 9 grupos para as 6 faixas estão **digitados no código** (`src/impacto_renda_regional.py`, constante `FAIXAS_RENDA`, com valores como 0,285 para alimentação na faixa 1 e 0,22 para habitação). Os metadados citam a metodologia de Carvalho e Lameiras (2017), mas o repositório **não contém a tabela-fonte** desses números.

Além disso, os mesmos pesos são aplicados a três estruturas da POF (tabelas 2938, 1419 e 7060). O indicador do Ipea usa ponderações por subitem que evoluem com os preços. **Enquanto não houver fonte publicada e verificável, esses pesos são ilustrativos** e só podem aparecer assim rotulados.

---

## 4. Avaliação das críticas externas (GPT e Gemini)

| # | Crítica | Origem | Verificação | Decisão |
|---|---|---|---|---|
| 1 | Para h > 1, o treino precisa exigir m(s) + h ≤ m(t) | Gemini | Correto. O notebook da Semana 10 já usa a constante `HORIZONTE` nesse filtro, mas é preciso parametrizar por h e testar | **Aceita** (DEC-014, assert por h) |
| 2 | `TimeSeriesSplit` sem `gap` vaza alvos sobrepostos na validação interna quando h > 1 | Gemini | Correto | **Aceita, com ajuste.** A solução proposta (`n_splits=5`, `gap=h−1`) deixa só 3 exemplos no primeiro sub-treino em h = 12. Adotado `TimeSeriesSplit(n_splits=3, test_size=12, gap=h−1)` com assert de sub-treino ≥ 24 (DEC-014) |
| 3 | DM com variância simples é inválido para h > 1 | Gemini | Correto quanto ao princípio. A função `dm_hln(e_a, e_b, h)` da Semana 10 já soma h − 1 autocovariâncias quando recebe h; basta passar h. O V6 tem a versão com Bartlett | **Aceita** (DEC-015) |
| 4 | Datas comuns entre horizontes; amostras desiguais | Gemini | Correto. Contas reais (seção 6.6): com alvos desde 2013-01, o ML em h = 12 começa com **62** exemplos (o Gemini estimou 72–73) e a validação interna fica inviável | **Aceita.** Alvos comuns 2014-01 a 2025-12 (N = 144), com âncora h = 1 em 2013–2025 (DEC-013) |
| 5 | Diferença entre previsão direta (ML) e iterada (ARIMA) | Gemini | Correto, e já previsto no protocolo do V6 | **Aceita**: documentar em Métodos |
| 6 | SARIMA por MV exata dentro do mesmo laço | Gemini | Correto. O próprio relatório da Semana 10 promete o SARIMA como robustez na Semana 13 | **Aceita** (DEC-013) |
| 7 | Janela deslizante com W fixo a priori (96 meses) | Gemini | Coerente: 96 = observações do ARIMA na primeira origem da Semana 10 | **Aceita** (DEC-013) |
| 8 | Chamar `AutoReg` de "ARIMA" é impreciso | Gemini | Parcialmente: a Semana 10 já declara ARIMA(p,0,0) = AR(p). No artigo, nomear com precisão | **Aceita** (nomenclatura, seção 6.4) |
| 9 | Tempo de execução e cache por horizonte | Gemini | Correto: a Semana 10 leva cerca de 3–4 min só para h = 1 | **Aceita** (WP-06) |
| 10 | Atlas fora do seminário e do artigo | Gemini, contra o GPT | O professor adiou renda e território; os pesos são ilustrativos | **Aceita** (DEC-017). O atlas fica como extensão exploratória, com rótulos claros |
| 11 | Substituir a aba "Robustez V6" | Gemini e GPT | Correto | **Aceita** (WP-13) |
| 12 | Regra binária para o Focus | Gemini | Necessária: o Quadro 1 da Semana 10 menciona o Focus depois da robustez | **Aceita** (DEC-017) |
| 13 | Ambiente 3.13 e 3.15 | Gemini | Confirmado: o pacote fixado falhou em 3.15 (pandas 3.0.5 sem roda pronta) e o 3.15 com pandas 3.1.1 reproduziu os resultados | **Aceita** (WP-01) |
| 14 | Matriz de rastreabilidade do artigo | Gemini | Útil | **Aceita** (seção 9.3) |
| 15 | Tabela comparativa da literatura | Gemini | Responde diretamente à crítica do professor | **Aceita** (WP-12) |
| 16 | Explicar MAE × RMSE do RF pela incapacidade das árvores de extrapolar | Gemini | Hipótese plausível, **não verificada** | **Aceita como hipótese a testar** (WP-09), nunca como fato |
| 17 | Decomposição de viés por regime e estabilidade dos preditores | Gemini | Baratas e úteis | **Aceita** (WP-09) |
| 18 | Repositório novo e enxuto; V6 preservado à parte | Gemini | Correto | **Aceita** (seção 7) |
| 19 | Seminário: usar o atlas por 1 minuto com o choque em alimentação | GPT | Conflita com o escopo do professor e usa pesos não verificados | **Rejeitada** para o roteiro principal. Fica só como resposta de reserva na arguição |
| 20 | Comparar ARIMA na mesma amostra efetiva do ML (84 obs.) | Gemini | O ML não tem menos *informação*, só menos *exemplos* (lags exigem 12 meses). Teste barato | **Aceita como sensibilidade opcional** (WP-09) |
| 21 | Plano B em PDF para o seminário | Gemini | Correto | **Aceita** (WP-16) |
| 22 | Documento em Word | GPT | Este plano é em Markdown porque alimenta agentes, como o `plano_mestre_v6.md`. O artigo final é que segue ABNT em Word/PDF | **Ajustada**: Markdown, com cópia em Word para leitura |

---

## 5. Decisões pré-registradas (registrar no diário antes de rodar a Etapa 3)

Estas decisões foram tomadas **sem** observar resultados de h > 1 com o protocolo P3. Mudá-las depois de ver resultados invalida a classificação "pré-registrado". Qualquer mudança exige um novo DEC com justificativa.

### DEC-013 — Desenho do experimento da Etapa 3 (protocolo P3)

| Elemento | Decisão |
|---|---|
| Alvo | Variação mensal do IPCA em p.p. (SIDRA 1737, v. 63), extração congelada de 17/10/2026 |
| Amostra de dados | 2005-01 a 2025-12 (252 meses) |
| Horizontes | h ∈ {1, 2, 3, 6, 12}. O alvo é a variação mensal **pontual** de m(t) + h, coerente com a pergunta sobre inflação mensal, e não a acumulada |
| Alvos comuns (análise principal) | **2014-01 a 2025-12, N = 144 em todos os horizontes.** Cada horizonte enfrenta os mesmos meses e choques |
| Origens | m(t) = alvo − h. Primeira origem: 2013-12 (h = 1), 2013-11 (h = 2), 2013-10 (h = 3), 2013-07 (h = 6), 2013-01 (h = 12) |
| Âncora com a Semana 10 | Relatar também h = 1 com alvos 2013-01 a 2025-12 (N = 156), para ligar a Etapa 3 à Etapa 2 |
| Modelo econométrico de referência (primário) | **AR-sazonal**: AR(p) com intercepto e, se o AIC preferir, dummies mensais; p ∈ {1,…,6}; AIC em cada origem numa amostra efetiva comum (`hold_back = 6`); mínimos quadrados condicionais (`AutoReg`); previsão **iterada** h passos. Igual à Semana 10 |
| Modelo econométrico de robustez | **SARIMA por MV exata** (`SARIMAX`): grade do V6 com 6 especificações, d = D = 0, s = 12, AIC na primeira origem e revisto a cada 12 origens, fallback AR(1), reestimação em todas as origens, previsão iterada |
| Benchmarks | Ingênuo: ŷ = y(m(t)). Média de 12 meses: ŷ = média de y(m(t) − 11) a y(m(t)). Sazonal: ŷ = y(m(t) + h − 12), válido para h ≤ 12 |
| ML | Ridge e Random Forest, previsão **direta** (um modelo por h), com os mesmos 26 atributos da Semana 10 e as dummies do mês-alvo m(s) + h |
| Janela principal | Expansiva (dados desde 2005-01) |
| Janela de robustez | Deslizante com **W = 96 meses** de dados (8 anos) |
| Métricas | MAE e RMSE em p.p.; razões RMSE/AR-sazonal e MAE/AR-sazonal; viés médio |
| Subperíodos | 2014–2016, 2017–2019, 2020–2022 e 2023–2025 (36 meses cada) e "sem 2020–2022" (108 meses) |
| Sementes | `random_state = 42` em tudo |

### DEC-014 — Regras de treino e de validação interna

- **Treino do ML na origem t, horizonte h:** linhas m(s) com 2005-12 ≤ m(s) ≤ m(t) − h. Assert: `max(m(s)) + h ≤ m(t)`.
- **Janela deslizante (ML):** além disso, m(s) ≥ m(t) − 84, para que lag_12 de cada linha fique dentro dos 96 meses. São 85 − h linhas.
- **Validação interna (Ridge e RF):** `TimeSeriesSplit(n_splits=3, test_size=12, gap=h−1)`. O `gap = h − 1` garante que nenhum rótulo do sub-treino seja posterior ao início do bloco de validação. Assert: primeiro sub-treino ≥ 24 linhas. Se falhar, **parar e reportar**; não reduzir o limite.
- **Ridge:** `make_pipeline(StandardScaler(), Ridge())`, α ∈ logspace(−3, 3, 13), seleção em toda origem.
- **Random Forest:** grade `min_samples_leaf` ∈ {3, 5, 10}, `max_features` ∈ {"sqrt", 0,5}; busca com 200 árvores na primeira origem e a cada 12 origens; modelo final com 500 árvores em toda origem.
- **Consequência conhecida:** em h = 1, a regra de validação da Etapa 3 difere da Semana 10 (que usou `TimeSeriesSplit(5)` sem `test_size`). Os números de h = 1 da Etapa 3 podem diferir ligeiramente dos da Semana 10. Isso é esperado e deve ser relatado, não "corrigido".

### DEC-015 — Inferência

- **DM principal:** perda quadrática, correção HLN com h, variância com as autocovariâncias até h − 1 sem ponderação (DM/HLN original). É a função `dm_hln(e_a, e_b, h)` da Semana 10. Se a variância estimada for ≤ 0, usar pesos de Bartlett com h − 1 defasagens e registrar o caso.
- **Sensibilidade:** Bartlett com h − 1 defasagens (função do V6); Newey-West com floor(4·(T/100)^(2/9)) = 4 defasagens para T = 144; perda absoluta (critério do MAE).
- **Família primária, para cada h:** {Ridge × AR-sazonal, RF × AR-sazonal}. Ajuste de Holm dentro da família, por horizonte.
- **Família secundária, para cada h:** cada modelo × ingênuo; Ridge × SARIMA; RF × SARIMA; AR-sazonal × SARIMA. Holm dentro da família, por horizonte.
- Não fazer seleção do "melhor" horizonte ou janela depois de ver p-valores.

### DEC-016 — Critério de decisão (fixado antes dos resultados)

Diz-se que **um modelo de ML supera o AR-sazonal no horizonte h** somente se:

1. razão RMSE < 1 **e**
2. p-valor DM principal ajustado por Holm (família primária) < 0,05.

Caso contrário, a redação é "sem evidência de diferença". Se o MAE e o RMSE apontarem em direções diferentes, relatar as duas métricas sem eleger um vencedor. A mesma regra vale para "o AR-sazonal supera o ML".

### DEC-017 — Escopo, extensões e frontend

- **Focus (regra binária):** só entra se (a) todos os WPs do núcleo até WP-11 estiverem concluídos e (b) faltarem pelo menos 10 dias para a Semana 15. Se entrar, vai numa subseção separada "Extensão", comparando o Focus com o AR-sazonal no mesmo mês-alvo e com a expectativa coletada até a data da origem. Sem isso, o Focus aparece só como trabalho futuro.
- **Selic, câmbio, IBC-Br, EPU:** fora do artigo; trabalho futuro.
- **Faixas de renda e atlas:** extensão exploratória no repositório (`extensions/`) e numa aba final do Caderno, rotulada como "não avaliado". Fora do roteiro de 10 minutos e fora dos resultados do artigo.
- **Frontend:** o Caderno do IPCA v2 é apoio ao seminário e ao repositório, alimentado só pelos CSVs do projeto novo (WP-13).

---

## 6. Protocolo técnico P3 (especificação para implementação)

### 6.1 Notação

- y(m): variação mensal do IPCA no mês de referência m, em %.
- m(t): último mês publicado na origem t. A previsão de m(t) + h é feita logo após a publicação de m(t).
- Linha de treino do ML para o horizonte h: atributos calculados em m(s) e rótulo y(m(s) + h).
- e = observado − previsto.

### 6.2 Atributos (idênticos à Semana 10; não alterar)

Para cada m(s): `lag_k = y(m(s) − k + 1)` para k = 1…12; `mm_w` = média de y nos w meses encerrados em m(s), w ∈ {3, 6, 12}; `mes_alvo_02`…`mes_alvo_12` = dummies do mês de m(s) + h (janeiro é a referência). **As dummies dependem de h.**

### 6.3 Regras anti-vazamento (todas com `assert`)

1. A série usada na origem é `y[:m(t)]`, com assert `info.index.max() == m(t)`.
2. Treino do ML: assert `max(m(s)) + h ≤ m(t)`.
3. Linha de teste do ML: m(s) = m(t), sem ausentes.
4. Padronização, α, hiperparâmetros do RF, ordem do AR e grade do SARIMA usam apenas o treino da origem.
5. Validação interna cronológica com `gap = h − 1`. Validação cruzada aleatória é proibida.
6. Todos os modelos de um mesmo h e de uma mesma janela usam as mesmas origens e os mesmos alvos. Assert de igualdade dos índices antes de calcular métricas.
7. Janela deslizante: assert de que nenhum dado anterior a m(t) − 95 foi usado.
8. A extração bruta é lida com conferência de SHA-256 contra os metadados.

### 6.4 Nomenclatura obrigatória (artigo, código e painel)

| Nome no código | Nome no artigo | Descrição |
|---|---|---|
| `ingenuo` | Ingênuo | último valor publicado |
| `media12` | Média de 12 meses | média dos últimos 12 meses publicados |
| `sazonal` | Sazonal | mesmo mês do ano anterior |
| `ar_sazonal` | AR-sazonal (ARIMA(p,0,0) com dummies) | modelo da Semana 10; referência primária |
| `sarima` | SARIMA (MV exata) | robustez econométrica |
| `ridge` | Ridge | ML linear regularizado |
| `rf` | Random Forest | ML não linear |

### 6.5 Esquemas de saída

**Previsões (formato longo), `results/predictions/e3_previsoes.csv`:**

`protocolo` (sempre "P3"), `janela` ("expansiva" ou "deslizante96"), `h`, `modelo`, `origem_m_t` (AAAA-MM), `alvo` (AAAA-MM), `observado`, `previsto`, `erro`, `n_treino`, `parametros` (JSON curto: p e sazonal do AR; ordens do SARIMA; α; folha e max_features do RF).

**Métricas, `results/tables/e3_t01_metricas.csv`:** `janela`, `h`, `recorte`, `modelo`, `N`, `MAE`, `RMSE`, `vies`, `RMSE_rel_ar`, `MAE_rel_ar`.

**DM, `results/tables/e3_t02_dm.csv`:** `janela`, `h`, `familia`, `modelo_A`, `modelo_B`, `delta_perda`, `dm_hln`, `p_principal`, `p_holm`, `p_bartlett_hm1`, `p_nw4`, `p_perda_absoluta`, `variancia_fallback` (bool).

**Diagnósticos (WP-09):** `e3_t03_vies_regime.csv`, `e3_t04_coef_ridge.csv`, `e3_t05_importancia_rf.csv`, `e3_t06_extrapolacao_rf.csv`, `e3_t07_ar_vs_ml_amostra84.csv` (opcional).

### 6.6 Tamanhos de treino na primeira origem (calculados; usar como teste)

| h | Alvos desde 2014-01: ML expansiva | AR expansiva (obs.) | ML deslizante (85 − h) | 1º sub-treino na validação interna (expansiva) |
|---|---|---|---|---|
| 1 | 96 | 108 | 84 | 60 |
| 2 | 94 | 107 | 83 | 57 |
| 3 | 92 | 106 | 82 | 54 |
| 6 | 86 | 103 | 79 | 45 |
| 12 | 74 | 97 | 73 | 27 |

Para comparação, com alvos desde 2013-01 o ML teria 62 exemplos em h = 12 e um primeiro sub-treino de 15 (inviável). É o motivo da DEC-013.

**Sub-treino na janela deslizante:** 85 − h − 36 − (h − 1). Em h = 12, dá 73 − 36 − 11 = 26 ≥ 24.

### 6.7 Tempo de execução esperado

- h = 1, janela expansiva: cerca de 3–4 min por janela, quase todo no RF.
- Total do P3 (5 horizontes × 2 janelas × 144 origens): estimativa de 30 a 45 min.
- Rodar com cache por (janela, h, modelo) em CSV; se o arquivo existe e o hash da configuração coincide, não recalcular.

---

## 7. Arquitetura do repositório público (novo)

Nome sugerido: `imecd-previsao-ipca`. O V6 fica preservado num repositório separado (ou num branch `v6-arquivo`) e é **referenciado**, não copiado na raiz.

```text
imecd-previsao-ipca/
├── README.md                     # objetivo, resultado em 3 linhas, 3 comandos para reproduzir, declaração de IA
├── LICENSE                       # sugerido: MIT (código); dados do IBGE com citação da fonte
├── requirements.txt              # faixas de versão (>=), testadas em 3.13 e 3.15
├── ambiente_testado.md           # versões exatas de cada execução de referência
├── data/raw/                     # ipca_sidra_t1737_raw_20261017.json + metadata + SHA256SUMS.txt
├── src/imecd/
│   ├── dados.py                  # leitura com SHA-256, recorte 2005–2025
│   ├── atributos.py              # construir_atributos(serie, h)
│   ├── protocolo.py              # origens, treino_ml(m_t, h, janela), linha_teste, asserts
│   ├── benchmarks.py             # ingenuo, media12, sazonal
│   ├── econometria.py            # ar_sazonal (AutoReg) e sarima (SARIMAX, grade V6)
│   ├── ml.py                     # ridge e rf com TimeSeriesSplit(3, 12, gap=h-1)
│   ├── inferencia.py             # dm_hln, dm_bartlett, holm
│   ├── avaliacao.py              # métricas, recortes, diagnósticos
│   └── figuras.py                # todas as figuras do artigo
├── scripts/
│   ├── rodar_etapa3.py           # executa P3 com cache
│   ├── gerar_tabelas_figuras.py  # results/ a partir das previsões
│   └── exportar_painel.py        # gera docs/dados.js para o Caderno
├── notebooks/
│   ├── 01_semana10_EDA_modelagem.ipynb   # cópia da entrega da Semana 10 (inalterada)
│   └── 02_etapa3_robustez.ipynb          # narrativa da Etapa 3, lendo results/
├── results/predictions/ e results/tables/ e results/figures/
├── tests/                        # pytest: anti-vazamento, regressão da Semana 10, esquemas
├── verificar_resultados.py       # hashes + recálculo independente de métricas e DM
├── docs/                         # Caderno do IPCA v2 (GitHub Pages) + diario_decisoes.md + este plano
├── article/                      # artigo (DOCX/PDF) e figuras finais
└── extensions/                   # atlas e faixas de renda (exploratório), README apontando para o V6
```

**Comandos de reprodução do README (PowerShell):**

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt
python verificar_resultados.py
python scripts\rodar_etapa3.py; python scripts\gerar_tabelas_figuras.py
```

---

## 8. Pacotes de trabalho

### 8.1 Ordem e dependências

```text
WP-00 → WP-01 → WP-02 → (WP-03, WP-04, WP-05) → WP-06 → WP-07 → WP-08 → WP-09 → WP-10
                                                                    ↘ WP-12 (em paralelo desde WP-01)
WP-10 + WP-12 → WP-11 (rascunho, Etapa 3) → WP-14 (revisão) → WP-15 (artigo final)
WP-08 → WP-13 (painel)          WP-15 → WP-16 (seminário) → WP-17 (release)
Extensões E1–E3: só depois de WP-11 e sob a DEC-017
```

### 8.2 Formato de cada WP

Cada WP tem: **Objetivo** · **Depende de** · **Ferramenta sugerida** · **Entradas** · **Passos** · **Saídas** · **Critérios de aceite** · **Riscos**.

---

#### WP-00 — Fechar a Etapa 2 (Lucas)

- **Objetivo:** enviar a Etapa 2 até 29/11/2026, 23:59.
- **Entradas:** notebook e `Relatorio_Semana10_IPCA.pdf` finais (versão com a correção da defasagem 4).
- **Passos:**
  1. Preencher o formulário: nome, matrícula, turno.
  2. Na técnica principal, marcar "Modelos de Séries Temporais (ARIMA / Prophet)".
  3. Anexar o notebook e o PDF.
  4. Colar a declaração curta de IA.
- **Critério de aceite:** e-mail de confirmação do Google Forms.
- **Risco:** anexar o `.docx` no lugar do PDF.

#### WP-01 — Repositório novo e ambiente reprodutível

- **Depende de:** WP-00. **Ferramenta:** Codex (implementa), Claude Code (revisa).
- **Entradas:** `entrega_semana10.zip`; `requirements.txt` da Semana 10.
- **Passos:**
  1. Criar o repositório público no GitHub com a estrutura da seção 7. Lucas cria a conta e o repositório; o agente fornece os comandos `git` passo a passo.
  2. Copiar a extração bruta e os metadados para `data/raw/` e gerar `SHA256SUMS.txt`.
  3. Copiar o notebook da Semana 10 para `notebooks/01_...` **sem alterar**.
  4. `requirements.txt` com faixas, por exemplo `pandas>=3.0`, `numpy>=2.5`, `scipy>=1.18`, `statsmodels>=0.15`, `scikit-learn>=1.9`, `matplotlib>=3.11`, `notebook`, `pytest`. Registrar em `ambiente_testado.md` as versões exatas da execução de Lucas (Python 3.15.0, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2).
  5. `.gitignore`: `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`.
  6. Escrever `verificar_resultados.py`, generalizando `verificar_entrega.py`.
  7. Copiar este plano para `docs/` e o diário de decisões com DEC-013 a DEC-017 já registrados.
- **Saídas:** repositório com a estrutura e o primeiro commit.
- **Critérios de aceite:** `pip install -r requirements.txt` funciona em Python 3.15 no Windows; `python verificar_resultados.py` imprime "TUDO CONFERE" contra os resultados da Semana 10.
- **Risco:** versões fixadas sem roda pronta para 3.15 (já ocorreu com pandas 3.0.5).

#### WP-02 — Refatorar a Semana 10 em módulos, sem mudar resultados

- **Depende de:** WP-01. **Ferramenta:** Claude Code; revisão pelo Codex.
- **Entradas:** células de código do notebook da Semana 10 (seções 1.3, 2.1, 3.2, 7.1, 8.1, 9–13).
- **Passos:**
  1. Mover para `src/imecd/` as funções `construir_atributos`, `treino_ml`, `linha_teste`, `prever_ingenuo`, `prever_arima`, `prever_ridge`, `escolher_params_rf`, `prever_rf` e `dm_hln`, todas parametrizadas por `h` e `janela`.
  2. Criar um **modo de compatibilidade `semana10`** que reproduz exatamente a configuração da Etapa 2: h = 1, alvos 2013–2025, `TimeSeriesSplit(5)`.
  3. Escrever o teste de regressão `tests/test_regressao_semana10.py`: o modo `semana10` deve reproduzir `t05` da Semana 10 com diferença absoluta máxima < 1e-9 nas quatro colunas de previsão.
  4. Testes anti-vazamento por h (seção 6.3) e testes de tamanho de treino (seção 6.6).
- **Saídas:** `src/imecd/*.py`, testes.
- **Critérios de aceite:** `pytest` verde; o teste de regressão passa; os tamanhos da seção 6.6 conferem.
- **Risco:** pequenas diferenças numéricas por ordem de operações. Tolerância de 1e-9; se falhar, investigar, não afrouxar.

#### WP-03 — Benchmarks para todos os horizontes

- **Depende de:** WP-02. **Ferramenta:** Claude Code.
- **Passos:** implementar `ingenuo`, `media12` e `sazonal` (definições da DEC-013) usando só `y[:m(t)]`. Para janela deslizante, os benchmarks são idênticos (não dependem da janela), mas registrar `janela` na saída.
- **Critérios de aceite:** testes unitários com uma série sintética de valores conhecidos; `sazonal` em h = 12 é igual a y(m(t)).

#### WP-04 — AR-sazonal e SARIMA no mesmo laço

- **Depende de:** WP-02. **Ferramenta:** Claude Code; revisão pelo Codex.
- **Entradas:** `prever_arima` (Semana 10); `GRADE_SARIMA`, `ORDEM_FALLBACK` e `selecionar_e_ajustar_sarima_origem` (V6, `src/modelos_econometricos.py`).
- **Passos:**
  1. AR-sazonal: seleção por AIC uma vez por origem (não depende de h); previsão iterada com `forecast(h)`, guardando o h-ésimo valor. Uma estimação por origem atende todos os horizontes.
  2. SARIMA: portar a grade do V6; seleção na primeira origem e a cada 12; reestimação em toda origem; `get_forecast(h)`; fallback AR(1) com registro.
  3. Janela deslizante: as mesmas funções aplicadas a `y[m(t)−95 : m(t)]`.
- **Critérios de aceite:**
  - em h = 1, alvos 2013–2025, janela expansiva, o AR-sazonal reproduz a coluna `ARIMA` de `t05` (< 1e-9);
  - o SARIMA tem RMSE em h = 1 da mesma ordem de grandeza da verificação cruzada da Semana 10 (cerca de 0,32–0,33). É só um teste de sanidade, **não** de igualdade, porque a amostra difere do V6;
  - o número de *fallbacks* é registrado.
- **Risco:** não convergência do SARIMAX. Registrar avisos; não trocar a grade depois de ver resultados.

#### WP-05 — Ridge e Random Forest diretos por horizonte

- **Depende de:** WP-02. **Ferramenta:** Claude Code.
- **Passos:**
  1. Construir os atributos com as dummies do mês-alvo m(s) + h.
  2. Aplicar o treino da DEC-014.
  3. Validação interna `TimeSeriesSplit(n_splits=3, test_size=12, gap=h−1)` com assert de sub-treino ≥ 24.
  4. Ridge com α em toda origem.
  5. RF com busca na primeira origem e a cada 12, modelo final de 500 árvores e `random_state = 42`.
- **Critérios de aceite:** testes de vazamento por h passam; a validação interna nunca usa rótulo posterior ao primeiro m(s) do bloco de validação (teste explícito); o modo `semana10` continua reproduzindo `t05`.

#### WP-06 — Executor da Etapa 3 com cache

- **Depende de:** WP-03, WP-04, WP-05. **Ferramenta:** Claude Code.
- **Passos:**
  1. `scripts/rodar_etapa3.py --janela expansiva|deslizante96 --h 1 2 3 6 12`.
  2. Laço por origem, com todos os modelos do mesmo h recebendo a mesma informação.
  3. Gravar `e3_previsoes.csv` no esquema da seção 6.5.
  4. Cache por (janela, h, modelo) com hash da configuração.
  5. Log de tempo e de *fallbacks*.
  6. Executar primeiro **só a janela expansiva**.
- **Critérios de aceite:** 144 previsões por (h, modelo); índices de alvo idênticos entre modelos; âncora h = 1 2013–2025 com 156 previsões; tempo registrado.

#### WP-07 — Janela deslizante W = 96

- **Depende de:** WP-06. Rodar a mesma rotina com `deslizante96`.
- **Critério de aceite:** assert de que nenhum dado anterior a m(t) − 95 foi usado; 144 previsões por (h, modelo).

#### WP-08 — Avaliação e inferência

- **Depende de:** WP-06 e WP-07. **Ferramenta:** Codex implementa; Claude Code recalcula de forma independente.
- **Passos:**
  1. Métricas por janela, h e recorte (`e3_t01`).
  2. DM principal, Holm por família, sensibilidades (`e3_t02`).
  3. Atualizar `verificar_resultados.py` para recalcular métricas e DM a partir de `e3_previsoes.csv`.
- **Critérios de aceite:** recálculo independente com diferença < 5e-5 nas métricas e < 5e-4 nos p-valores; contagem de casos com `variancia_fallback`.

#### WP-09 — Diagnósticos que dão profundidade sem ampliar o escopo

- **Depende de:** WP-08.
- **Passos:**
  1. Viés médio por modelo e regime (`e3_t03`).
  2. Trajetória dos coeficientes padronizados da Ridge nas origens de janeiro (`e3_t04`).
  3. Importância por permutação do RF, calculada **no próprio treino** de origens selecionadas (janeiro de cada ano), nunca no teste (`e3_t05`).
  4. **Teste da hipótese de extrapolação do RF:** para cada alvo, marcar se o observado está fora do intervalo [mín., máx.] dos rótulos de treino daquela origem; comparar erros do RF e do AR-sazonal nesses meses e nos demais (`e3_t06`). Interpretar só o que os dados mostrarem.
  5. Opcional: AR-sazonal estimado a partir de 2005-12 (mesma amostra efetiva do ML) em h = 1 (`e3_t07`).
- **Critério de aceite:** cada tabela tem uma frase de leitura no notebook, sem afirmar causalidade.

#### WP-10 — Figuras do artigo

- **Depende de:** WP-08 e WP-09.
- **Figuras:**
  - (F1) série e volatilidade, reaproveitar `fig1` da Semana 10;
  - (F2) sazonalidade/ACF/PACF, reaproveitar `fig2`;
  - (F3) razão RMSE/AR-sazonal por horizonte, com faixas para as janelas;
  - (F4) observado × previsto em h = 1 e h = 6, AR-sazonal e melhor ML pelo critério da DEC-016 ou, sem vencedor, Ridge;
  - (F5) RMSE por subperíodo e horizonte (mapa de calor com escala sequencial);
  - (F6) diagnóstico de extrapolação do RF.
- **Regras:** cor fixa por modelo (as mesmas da Semana 10); sem eixo duplo; legenda; fonte na figura.
- **Critério de aceite:** figuras em PNG de 200 dpi e legíveis em 11,5 cm de largura.

#### WP-11 — Notebook da Etapa 3 e rascunho completo IMRaD (entrega da Semana 13)

- **Depende de:** WP-10 e WP-12. **Ferramenta:** Lucas redige; a IA estrutura e revisa.
- **Passos:**
  1. `notebooks/02_etapa3_robustez.ipynb`, lendo `results/`, com narrativa.
  2. Rascunho do artigo no roteiro da seção 9: todas as seções escritas, tabelas e figuras inseridas e referências completas.
- **Critérios de aceite:** todas as afirmações numéricas rastreáveis a um CSV (seção 9.3); nenhum resultado do V6 citado como resultado; a DEC-016 aplicada literalmente.

#### WP-12 — Revisão bibliográfica (responde à crítica do professor)

- **Começa em paralelo a WP-01.**
- **Passos:**
  1. Para cada estudo da seção 9.4, abrir a fonte original e confirmar país e série, número de preditores, horizontes, modelos, desenho de avaliação e condições em que o ML venceu.
  2. Montar a tabela comparativa.
  3. Buscar outros estudos com inflação brasileira e ML; cada inclusão exige DOI ou link verificado.
- **Critérios de aceite:** pelo menos 8 referências no artigo, como na Etapa 1, com pelo menos 3 internacionais de periódico; nenhuma referência sem verificação.

#### WP-13 — Caderno do IPCA v2 (frontend)

- **Depende de:** WP-08. **Ferramenta:** Antigravity; conferência pelo Claude Code.
- **Especificação:** seção 10.
- **Critérios de aceite:** todos os números exibidos batem com os CSVs (teste automático no exportador); funciona offline e no GitHub Pages; aba de extensão claramente rotulada; PDF de reserva com as telas-chave.

#### WP-14 — Revisão por pares e ajustes

- Entregar o rascunho conforme as instruções da Semana 13.
- Registrar cada comentário recebido numa tabela (comentário, resposta, alteração feita e onde).
- Não mudar o protocolo por causa de comentários sem novo DEC.

#### WP-15 — Artigo final (Semana 15)

- **Passos:** finalizar 15 a 25 páginas, formatação ABNT (seção 9.5), declaração de IA (seção 12) e link do repositório.
- **Critério de aceite:** checklist da seção 14.2 completo; contagem de páginas dentro do limite **sem** reduzir fonte ou margens.

#### WP-16 — Seminário

- **Passos:** slides de 10 minutos (seção 11), roteiro falado, ensaio cronometrado, PDF de reserva do painel, respostas da arguição.
- **Critério de aceite:** dois ensaios completos abaixo de 10 minutos.

#### WP-17 — Release final

- **Passos:** `git tag v1.0-final`; README com o resultado e os comandos; `verificar_resultados.py` passando; declaração de IA no README; link no artigo.
- **Critério de aceite:** clonar o repositório numa pasta nova e rodar os 3 comandos do README com sucesso.

### 8.3 Marco intermediário obrigatório

**Antes de começar WP-11, Lucas confere:**

1. `pytest` verde.
2. `verificar_resultados.py` com "TUDO CONFERE".
3. O modo `semana10` reproduz `t05`.
4. As tabelas `e3_t01` e `e3_t02` estão completas.

### 8.4 Extensões (somente sob a DEC-017)

- **E1 — Focus:** reaproveitar `data/raw/bcb_olinda_focus_ipca_mensal_raw_20261102.json` e a lógica de corte de `src/ingestao_exogenas_nivel2.py` do V6. Usar a expectativa coletada até a data da origem, no mesmo mês-alvo, nos mesmos alvos 2014–2025. Seção própria no artigo.
- **E2 — Exógenas macro:** apenas trabalho futuro.
- **E3 — Renda e território:** apenas `extensions/` e aba exploratória do painel; antes de qualquer uso, substituir os pesos ilustrativos por pesos publicados e verificáveis (seção 3.4).

---

## 9. Artigo final (IMRaD, ABNT, 15 a 25 páginas)

### 9.1 Tese central (não antecipar o resultado da Etapa 3)

O artigo é um **experimento controlado sobre o conjunto de informação**. Todos os modelos recebem só a história do IPCA, com as mesmas origens, alvos e regras de disponibilidade. A pergunta é quanto a flexibilidade do ML acrescenta nessas condições e como isso muda com o horizonte e a janela.

A literatura brasileira que encontra ganhos usa ambientes ricos em dados, o que dá ao trabalho um contraponto bem definido. **Um resultado nulo bem demonstrado é um resultado.** A redação depende dos números da Etapa 3 e segue a DEC-016.

### 9.2 Roteiro com orçamento de páginas

| Seção | Páginas | Conteúdo | Reaproveita da Semana 10 | Escrever do zero |
|---|---|---|---|---|
| Resumo e abstract, palavras-chave | 1 | objetivo, dados, métodos, resultado, contribuição | — | sim, por último |
| 1 Introdução | 2–3 | motivação (meta de inflação, previsões de curto prazo), pergunta do professor, contribuição (contraponto univariado), estrutura | seção 1 do relatório | ampliar a motivação e a contribuição |
| 2 Revisão de literatura | 3–4 | tabela comparativa (9.4); quando o ML vence; previsão direta × iterada; nulos e benchmarks fortes | citações do relatório | quase todo |
| 3 Dados | 1,5–2 | fonte, extração congelada, auditoria, EDA resumida (Tabela 1, Figuras 1–2), treino inicial 2005–2012 | seção 3 do relatório e seções 2–6.4 do notebook | condensar |
| 4 Métodos | 3–4 | protocolo P3, origem m(t), modelos (6.4), atributos, validação interna, janelas, métricas, DM, Holm, DEC-016 | seção 2 do relatório | horizontes, SARIMA, janela deslizante, inferência para h > 1 |
| 5 Resultados | 3–5 | tabela principal por h; F3; DM; subperíodos (F5); janela deslizante; âncora h = 1 2013–2025; diagnósticos | seção 4 do relatório (h = 1) | maior parte |
| 6 Discussão | 2–3 | conjunto de informação; MAE × RMSE; choques; limitações (pseudo-fora-da-amostra, sem vintages, comparações múltiplas, amostra curta); ajustes ao plano; trabalho futuro (Focus, exógenas, renda) | seção 5 do relatório | ampliar |
| 7 Considerações finais | 1 | resposta à pergunta, contribuição e limites | seção 6 do relatório | reescrever |
| Declaração de IA, disponibilidade de código e dados | 0,5 | seção 12 deste plano | declaração da Semana 10 | atualizar |
| Referências | 1,5–2 | ABNT | lista da Semana 10 | novas referências |

### 9.3 Matriz de rastreabilidade (tabelas e figuras)

| Elemento no artigo | Fonte | Situação |
|---|---|---|
| Tabela 1 — Estatísticas descritivas | `t01` (Semana 10) | Mantida |
| Figura 1 — Série e volatilidade | `fig1` (Semana 10) | Mantida |
| Figura 2 — Sazonalidade, ACF, PACF | `fig2` (Semana 10) | Mantida |
| Tabela 2 — Literatura comparada | WP-12 | Nova |
| Quadro 1 — Protocolo P3 | DEC-013 a DEC-016 | Nova |
| Tabela 3 — MAE, RMSE e razões por h (expansiva) | `e3_t01` | Nova; substitui a Tabela 2 da Semana 10 |
| Tabela 4 — DM principal e Holm por h | `e3_t02` | Nova |
| Figura 3 — Razão RMSE por horizonte e janela | `e3_t01` | Nova |
| Figura 4 — Observado × previsto (h = 1 e h = 6) | `e3_previsoes` | Nova; substitui a `fig3` da Semana 10 |
| Tabela 5 — Subperíodos por h | `e3_t01` | Nova; substitui a Tabela 3 da Semana 10 |
| Figura 5 — Mapa de calor de RMSE por subperíodo e h | `e3_t01` | Nova |
| Tabela 6 — Janela deslizante × expansiva | `e3_t01` | Nova |
| Tabela 7 — Viés por regime | `e3_t03` | Nova |
| Figura 6 — Extrapolação do RF | `e3_t06` | Nova (se a análise for informativa) |
| Apêndice — Âncora h = 1 2013–2025 e sensibilidades do DM | Semana 10 `t06`, `t07`, `t10` e `e3_t02` | Nova |

### 9.4 Literatura: núcleo e verificações pendentes

Já verificados na Semana 10:

- **Garcia, Medeiros e Vasconcelos (2017)**, *International Journal of Forecasting*, v. 33, n. 3, p. 679–693: inflação brasileira em tempo real, ambiente rico em dados, previsões Focus como referência e regressor.
- **Araujo e Gaglianone (2023)**, *Latin American Journal of Central Banking*, v. 4, n. 2, 100087: Brasil, 50 métodos, 501 séries, vários horizontes, sem modelo universalmente melhor.
- **Medeiros et al. (2021)**, *Journal of Business & Economic Statistics*, v. 39, n. 1, p. 98–119: **EUA**, mais de 500 preditores, referência de método e não evidência sobre o IPCA.
- **Stock e Watson (2007)**, *Journal of Money, Credit and Banking*.
- **Goulet Coulombe et al. (2022)**, *Journal of Applied Econometrics*.
- Métodos: Diebold e Mariano (1995), Harvey, Leybourne e Newbold (1997), Newey e West (1987), Holm (1979), Hoerl e Kennard (1970), Breiman (2001), Box et al. (2015), Dickey e Fuller (1979), Kwiatkowski et al. (1992).

**A verificar antes de citar (NÃO VERIFICADO):**

- Marcellino, Stock e Watson (2006), sobre previsão direta × iterada (*Journal of Econometrics*);
- Hyndman e Athanasopoulos, *Forecasting: principles and practice* (citado no notebook);
- Carvalho e Lameiras (2017), indicador Ipea por faixa de renda, só se E3 entrar;
- outros estudos brasileiros com ML para o IPCA encontrados no WP-12.

**Colunas da Tabela 2:** Estudo · País/série · Nº de preditores · Horizontes · Modelos · Desenho de avaliação · Quando o ML venceu · Relação com este trabalho.

### 9.5 Padrão ABNT a seguir (mesmo da Semana 10)

- A4; margens 3 cm (superior e esquerda) e 2 cm (inferior e direita).
- Times New Roman 12; espaçamento 1,5; citações longas, notas, legendas e referências em tamanho menor e espaço simples.
- Títulos com estilo real de título (Heading 1/2) no DOCX.
- Legendas: título acima ("Tabela n – …", "Figura n – …") e "Fonte: …" abaixo.
- Equações numeradas.
- Referências NBR 6023, em ordem alfabética, só as citadas.
- Citações NBR 10520 (AUTOR, ano).
- Paginação no canto superior direito.

**Proibido:** reduzir fonte ou margens para caber no limite de páginas. Cortar texto em vez disso.

---

## 10. Frontend — Caderno do IPCA v2

### 10.1 Propósito

Painel de resultados da pesquisa, para:

1. apoiar visualmente o seminário;
2. dar ao leitor do repositório acesso navegável aos resultados;
3. mostrar o controle de vazamento (simulador m(t)), que é o ponto forte metodológico.

Não é um produto independente e não vale nota direta.

### 10.2 Abas (ordem final)

| # | Aba | Conteúdo | Fonte de dados |
|---|---|---|---|
| 1 | Síntese | pergunta; resposta em 3 frases (redigida depois da Etapa 3, sob a DEC-016); um gráfico de razão RMSE por horizonte | `e3_t01`, `e3_t02` |
| 2 | Série do IPCA | 252 meses, sazonalidade, volatilidade | bruto congelado e `t01`–`t04` |
| 3 | Método e origens | simulador m(t): origem, último mês conhecido, alvo, tamanho do treino **por h e por janela**; regra m(s) + h ≤ m(t) visível | lógica P3 (calculada, sem recalcular modelos) |
| 4 | Previsões | escolher h, modelo, janela e ano; observado × previsto; valores exatos | `e3_previsoes` |
| 5 | Placar | MAE, RMSE, razões, DM principal e Holm por h; filtro por subperíodo; nota explicando a DEC-016 | `e3_t01`, `e3_t02` |
| 6 | Robustez (Etapa 3) | janela deslizante × expansiva; sensibilidades do DM; diagnósticos | `e3_t01`–`e3_t06` |
| 7 | Fontes e reprodução | hash da base, links do repositório, relatório e artigo, comandos de reprodução, declaração de IA | `SHA256SUMS.txt` |
| 8 | Extensão exploratória: território e renda | atlas e simulação de perfis, com faixa de aviso permanente | `extensions/` |

### 10.3 Regras técnicas

- **Fonte única de verdade:** `scripts/exportar_painel.py` gera `docs/dados.js` **somente** a partir de `results/` e `data/raw/`. Nada de `reports/tables` do V6. O JavaScript não recalcula modelos nem métricas.
- **Teste do exportador:** confere SHA-256 da base; N = 252 na série; N = 144 por (h, modelo, janela); cada observado igual ao bruto; métricas reexibidas iguais aos CSVs.
- Página estática, funcionando offline (abrir `index.html`) e no GitHub Pages (`/docs`).
- Cores fixas por modelo, iguais às figuras do artigo; sem eixo duplo; tooltips com valores exatos; texto em português.
- Remover `arquivos/relatorio.pdf` e `reproducao.zip` antigos; linkar os finais (Semana 10, Etapa 3 e artigo).
- **PDF de reserva:** exportar 6 a 8 telas-chave para o seminário.

### 10.4 Política da aba de extensão (território e renda)

**Faixa de aviso fixa no topo:**

> Exercício exploratório, fora da pergunta de pesquisa e não avaliado. Pesos ilustrativos, sem fonte publicada verificada. Para municípios sem índice próprio, os preços vêm da área de divulgação do IBGE indicada.

Outras regras:

- Cada número deve indicar se é **observado** (IPCA de uma área do IBGE) ou **simulado** (perfil × pesos ilustrativos).
- Juiz de Fora: identificar explicitamente que os preços são da RM de Belo Horizonte.
- Não aparece no roteiro de 10 minutos.
- Na arguição, se perguntarem sobre aplicações, a resposta é: "é um trabalho futuro; hoje é ilustrativo porque os pesos não têm fonte verificada".
- **Trabalho futuro descrito:**
  1. substituir os pesos por ponderações publicadas do Ipea;
  2. para municípios sem índice, a simulação exigiria uma cesta definida, coleta de preços comparável ao longo de meses e validação contra a área de referência;
  3. medir efeito distributivo exige renda e consumo locais, e não só preços.

---

## 11. Seminário (10 minutos + 5 de arguição)

### 11.1 Roteiro cronometrado

| Tempo | Conteúdo | Apoio |
|---|---|---|
| 0:00–1:00 | Pergunta do professor; por que importa; o contraponto "ambiente rico em dados × só a história do IPCA" | slide 1 |
| 1:00–3:00 | Dados e protocolo: extração congelada, origem m(t), regra m(s) + h ≤ m(t), janela expansiva; demonstrar uma origem no simulador | painel, aba 3 |
| 3:00–7:00 | Resultados: tabela por horizonte, DM e Holm, janela deslizante, subperíodos e o caso jul/2022 | painel, abas 5, 4 e 6 |
| 7:00–9:00 | Interpretação: conjunto de informação, MAE × RMSE e o que os diagnósticos mostraram (só o verificado) | slides |
| 9:00–10:00 | Limitações (pseudo-fora-da-amostra, sem vintages), reprodutibilidade (GitHub) e trabalho futuro (Focus, exógenas, renda) | slide final |

### 11.2 Arguição: perguntas prováveis e respostas curtas

Os itens com [ETAPA 3] devem ser preenchidos com os números do P3.

1. **Por que o "ARIMA" é um AR com dummies?** A PACF tem pico dominante na defasagem 1, a série é estacionária em nível e a sazonalidade é determinística. Isso já se via só com 2005–2012. O SARIMA por MV exata foi usado como robustez [ETAPA 3].
2. **Por que o ML não ganhou (ou ganhou)?** [ETAPA 3]. O conjunto de informação é só a história do IPCA, com 74 a 96 exemplos no início; a literatura com ganhos usa centenas de séries.
3. **Como garantiu que não houve vazamento?** Origem pela publicação de m(t), regra m(s) + h ≤ m(t), validação interna com gap = h − 1, tudo com `assert`.
4. **O que significa p = 0,71 (ou o valor da Etapa 3)?** A diferença não se distingue de ruído amostral; por isso não se declara vencedor (DEC-016).
5. **Por que corrigir por Holm?** Há várias comparações por horizonte; sem correção, a chance de um falso positivo cresce.
6. **O RF tem o menor MAE e um RMSE maior: contradição?** Não. O RMSE pesa mais os erros grandes; nos choques, o RF errou mais [conferir com o WP-09].
7. **Por que "pseudo-fora-da-amostra"?** O período de avaliação já havia sido explorado na versão anterior do projeto; os algoritmos não veem o futuro, mas o pesquisador viu.
8. **Por que não usou o Focus?** Escopo recomendado pelo professor; o Focus fica como extensão, com alinhamento estrito de datas.
9. **Por que alvos de 2014 na Etapa 3 e de 2013 na Etapa 2?** Para que todos os horizontes enfrentem os mesmos meses e o ML tenha exemplos suficientes em h = 12 (74 contra 62); h = 1 em 2013–2025 é mostrado como âncora.
10. **Como alguém reproduz?** Três comandos no README do GitHub; hashes conferidos.

---

## 12. Uso de IA generativa (exigência do plano de curso)

- **Registro contínuo:** `docs/registro_uso_ia.md`, com data, ferramenta, WP, finalidade, o que foi aceito, o que foi rejeitado ou corrigido, e verificação feita.
- **Declaração do artigo e do README:**
  - ChatGPT: planejamento da etapa, revisão crítica e prompt do frontend;
  - Gemini: revisão crítica do plano, código do V6 via Antigravity;
  - Claude: auditoria, notebook da Semana 10, plano de conclusão e implementação [ajustar conforme o uso real];
  - Codex [se usado];
  - NotebookLM [se usado].
- **Uso crítico a declarar:** reexecução independente, testes automáticos, conferência das referências na fonte, críticas externas aceitas e rejeitadas com justificativa (seção 4).
- **Responsabilidade:** escolhas e conclusões do autor.

---

## 13. Cronograma (semanas relativas; datas reais A CONFIRMAR)

| Semana | Entregas e WPs |
|---|---|
| 10 (até 29/11) | WP-00 enviado |
| 11 | WP-01, WP-02 (com o teste de regressão), início do WP-12 |
| 11–12 | WP-03 a WP-07 (execução P3) |
| 12 | WP-08, WP-09, WP-10; marco 8.3 |
| 12–13 | WP-11 (rascunho IMRaD) → **entrega da Etapa 3** |
| 13–14 | WP-13 (painel), WP-14 (revisão por pares), extensões se a DEC-017 permitir |
| 14–15 | WP-15 (artigo final), WP-16 (seminário), WP-17 (release) → **entregas da Semana 15** |

**Folga mínima:** 3 dias antes de cada entrega para conferência e imprevistos.

---

## 14. Checklists

### 14.1 Reprodutibilidade (antes de cada entrega)

- [ ] `pip install -r requirements.txt` em Python 3.13 e 3.15
- [ ] `python verificar_resultados.py` → "TUDO CONFERE"
- [ ] `python -m pytest -q` verde (inclui regressão da Semana 10 e anti-vazamento por h)
- [ ] Clonar o repositório numa pasta nova e rodar os 3 comandos do README
- [ ] Nenhum caminho pessoal em notebooks, scripts ou saídas

### 14.2 Artigo

- [ ] 15 a 25 páginas, ABNT, IMRaD
- [ ] Todo número rastreável a um CSV (seção 9.3)
- [ ] DEC-016 aplicada literalmente; MAE e RMSE relatados
- [ ] Limitações explícitas (pseudo-fora-da-amostra, vintages, comparações múltiplas)
- [ ] Literatura brasileira aprofundada e tabela comparativa
- [ ] Declaração de IA e link do repositório
- [ ] Nenhum resultado do V6 usado como resultado

### 14.3 Critérios do professor × evidência

| Critério | Onde é atendido |
|---|---|
| Clareza e relevância da pergunta; originalidade | Introdução; tese do conjunto de informação (9.1) |
| Rigor metodológico e robustez | P3 pré-registrado; janelas; SARIMA; benchmarks; DM, Holm e sensibilidades |
| Qualidade técnica e reprodutibilidade | repositório, testes, verificador, hashes, cache |
| Redação, ABNT e IMRaD | seção 9 e checklist 14.2 |
| Uso crítico e declarado de IA | seção 12 e registro de uso |

### 14.4 Anti-vazamento (revisão de código)

- [ ] Asserts da seção 6.3 presentes e ativos
- [ ] `gap = h − 1` na validação interna
- [ ] Padronização dentro do pipeline
- [ ] Busca do RF só com o treino da origem
- [ ] Importância por permutação calculada no treino, nunca no teste

---

## 15. Riscos e governança

### 15.1 Riscos

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Tempo insuficiente | Média | Alto | Prioridade fixa; extensões condicionadas (DEC-017) |
| Vazamento em h > 1 | Média | Alto | DEC-014, asserts e testes |
| SARIMAX não convergir | Média | Médio | Fallback registrado; grade não muda depois dos resultados |
| Resultado "fraco" levando à tentação de reespecificar | Média | Alto | DEC-016; mudança só com DEC justificado e relatado |
| Ambiente quebrar em Python 3.15 | Baixa | Médio | Faixas de versão; `ambiente_testado.md` |
| Painel com números divergentes | Baixa | Médio | Exportador com testes |
| Referência inexistente ou errada | Média | Alto | WP-12 com verificação na fonte |
| Projetor falhar no seminário | Baixa | Médio | PDF de reserva |

### 15.2 Definição de pronto

Um WP está pronto quando:

- os critérios de aceite passam na máquina de Lucas;
- o diário está atualizado;
- o relatório do agente lista comandos, testes e pendências;
- Lucas entende o que foi feito e consegue explicar em uma frase.

### 15.3 Formato de registro no diário

`| DEC-0xx | data | fase | tema | situação anterior | decisão | justificativa | impacto | momento (antes/depois de ver resultados) | responsável | status | evidência (arquivo) |`

---

## Apêndice A — Glossário curto

- **Origem m(t):** último mês com IPCA publicado no momento da previsão.
- **Janela expansiva:** o treino cresce a cada origem. **Janela deslizante:** o treino tem tamanho fixo (W = 96).
- **Previsão direta:** um modelo para cada h. **Iterada:** o modelo prevê um passo e reusa a própria previsão.
- **DM-HLN:** teste de Diebold-Mariano com a correção de Harvey, Leybourne e Newbold.
- **Holm:** ajuste de p-valores para comparações múltiplas.
- **Pseudo-fora-da-amostra:** sem informação futura nos algoritmos, mas sem garantia de que o pesquisador não conhecia o período.
- **Vintage:** versão de um dado como estava publicada numa data passada.

## Apêndice B — Caminhos de referência

- **Entrega da Semana 10:** `entrega_semana10/` (notebook, relatório, `data/raw`, `resultados/`)
- **V6:** `Projeto_imecd_/src/modelos_econometricos.py`, `src/modelos_ml.py`, `src/avaliacao.py`, `src/benchmarks.py`, `src/ingestao_exogenas_nivel2.py`, `src/impacto_renda_regional.py`, `docs/diario_decisoes.md`
- **Caderno do IPCA:** `Caderno_IPCA_Atlas.zip` → `dashboard/` (`estudo.js`, `exportar.py`, `atlas/`, `arquivos/`)
