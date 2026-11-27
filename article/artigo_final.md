# Machine learning e previsão da inflação mensal brasileira com informação univariada: avaliação fora da amostra em múltiplos horizontes

Lucas Sanábio Mazzetti Ferreira

Faculdade de Economia, Universidade Federal de Juiz de Fora (UFJF). Artigo final da disciplina
ministrada pelo prof. Dr. Paulo César Coimbra Lisbôa.

> **Situação desta versão (WP-15): versão de trabalho para finalização pelo autor; NÃO é a versão
> de entrega.** O conteúdo parte do rascunho da Etapa 3 (`article/rascunho_etapa3.md`), estruturado
> com apoio de IA generativa. Antes da entrega (Semana 15, data **A CONFIRMAR**) faltam:
>
> 1. **redação final pelo autor** ("Lucas redige; a IA estrutura e revisa", Seção 0.4 do plano);
> 2. **incorporação da revisão por pares** (`article/revisao_pares.md`; nenhum comentário recebido até agora);
> 3. **conferência das referências na fonte original** (WP-12): itens marcados **NÃO VERIFICADO**
>    não podem permanecer na versão de entrega;
> 4. **link do repositório público** (**NÃO VERIFICADO**: URL ainda não definida);
> 5. **diagramação ABNT em DOCX/PDF** (Seção 9.5 do plano), conferindo a contagem de páginas
>    com `scripts/paginar_artigo.py` (15 a 25 páginas, **sem** reduzir fonte ou margens).
>
> As tabelas entre marcadores `<!-- TAB… -->` são geradas por `scripts/montar_tabelas_rascunho.py`
> (CSVs de `results/` e Tabela 2 de `article/literatura_comparada.md`); não devem ser editadas à mão.
> A situação do checklist da Seção 14.2 está em `article/checklist_wp15.md`.

## Resumo (provisório; reescrever por último)

Este trabalho investiga se modelos de machine learning preveem a inflação mensal brasileira
(IPCA, IBGE/SIDRA, Tabela 1737) com maior precisão do que modelos estatísticos tradicionais,
quando avaliados fora da amostra e com **o mesmo conjunto de informação: só a história do
IPCA**. Sob um protocolo pré-registrado (P3), sete modelos (três referências simples,
AR-sazonal, SARIMA, Ridge e Random Forest) geram 144 previsões por horizonte (alvos de 2014
a 2025), para h = 1, 2, 3, 6 e 12 meses, em janela expansiva e deslizante de 96 meses. Em
nenhum dos 20 pares que comparam Ridge ou Random Forest com o AR-sazonal houve evidência
de diferença pelo critério pré-registrado (razão de RMSE < 1 e p-valor de Diebold-Mariano
ajustado por Holm < 0,05); as razões de RMSE dos modelos de ML ficaram entre 1,009 e 1,087.
Com informação univariada, a flexibilidade do ML não produziu ganho detectável sobre um
autorregressivo sazonal.

Palavras-chave: inflação; IPCA; previsão; machine learning; avaliação fora da amostra.

## Abstract (provisório; revisar junto com o resumo)

This paper asks whether machine learning models forecast monthly Brazilian inflation (IPCA,
IBGE/SIDRA, Table 1737) more accurately than traditional statistical models out of sample, when
all models share **the same information set: only the history of the IPCA**. Under a
pre-registered protocol (P3), seven models (three simple benchmarks, a seasonal autoregression,
SARIMA, Ridge and Random Forest) produce 144 forecasts per horizon (targets from 2014 to 2025)
for h = 1, 2, 3, 6 and 12 months, with expanding and 96-month rolling windows. In none of the 20
pairs comparing Ridge or Random Forest with the seasonal autoregression was there evidence of a
difference under the pre-registered criterion (RMSE ratio < 1 and Holm-adjusted Diebold-Mariano
p-value < 0.05); the RMSE ratios of the machine learning models ranged from 1.009 to 1.087. With
univariate information, the flexibility of machine learning produced no detectable gain over a
seasonal autoregression.

Keywords: inflation; IPCA; forecasting; machine learning; out-of-sample evaluation.

## 1 Introdução

O regime de metas de inflação torna as previsões de curto prazo do IPCA um insumo central
para a política monetária e para as decisões privadas. Nos últimos anos, métodos de machine
learning (ML) passaram a ser usados para prever a inflação, e parte da literatura brasileira
relata ganhos sobre modelos tradicionais. A pergunta deste trabalho, formulada pelo
professor da disciplina, é:

> *Modelos de machine learning conseguem prever a inflação mensal brasileira com maior
> precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?*

A contribuição é um **experimento controlado sobre o conjunto de informação**. Os estudos
brasileiros que encontram ganhos do ML trabalham em ambientes ricos em dados, com centenas
de séries (Seção 2). Aqui, todos os modelos recebem apenas a história do IPCA, com as mesmas
origens de previsão, os mesmos alvos e as mesmas regras de disponibilidade da informação.
Isso isola a contribuição da **classe de modelo** (linear regularizado ou árvores, contra
autorregressivo) da contribuição do **conjunto de informação**. Um resultado nulo bem
demonstrado é, nesse desenho, um resultado.

A Etapa 2 (Semana 10) avaliou h = 1 com 156 previsões (alvos de 2013 a 2025): o ARIMA (AR
sazonal) teve o menor RMSE e o Random Forest o menor MAE, sem diferença significativa entre
ARIMA, Ridge e Random Forest. Esta etapa leva o mesmo experimento a cinco horizontes,
acrescenta referências simples e o SARIMA por máxima verossimilhança exata, compara janelas
expansiva e deslizante e fixa, antes de ver os resultados, o critério de decisão (DEC-016).

O texto segue assim: a Seção 2 revisa a literatura; a Seção 3 descreve os dados; a Seção 4,
o protocolo P3; a Seção 5 apresenta os resultados; a Seção 6 discute as condições em que o ML
tende ou não a ganhar; a Seção 7 conclui.

## 2 Revisão da literatura

> Base: `article/literatura_comparada.md`. As células e estudos marcados **NÃO
> VERIFICADO** dependem de conferência na fonte original (WP-12) antes da versão final.

**Evidência brasileira em ambientes ricos em dados.** Garcia, Medeiros e Vasconcelos (2017)
estudam a inflação brasileira em tempo real, em ambiente rico em dados, com as previsões do
Focus como referência e como regressor. Araujo e Gaglianone (2023) comparam 50 métodos com
501 séries para o Brasil, em vários horizontes, e não encontram um modelo universalmente
melhor. O número exato de preditores, os horizontes e as condições em que o ML venceu em
Garcia, Medeiros e Vasconcelos (2017) estão **NÃO VERIFICADOS**.

**Evidência internacional.** Medeiros et al. (2021) usam mais de 500 preditores para os EUA;
servem como referência de método, não como evidência sobre o IPCA. Stock e Watson (2007) e
Goulet Coulombe et al. (2022) constam como verificados na Semana 10, mas o conteúdo a ser
citado (país, preditores, horizontes, desenho e quando o ML venceu) está **NÃO VERIFICADO**
e não é descrito aqui.

**Quando o ML vence: leitura provisória.** Na evidência já documentada, os ganhos do ML
aparecem associados a conjuntos de informação amplos (centenas de séries), e mesmo nesse
caso Araujo e Gaglianone (2023) não encontram um vencedor universal. Este trabalho testa o
caso complementar: o que resta da vantagem do ML quando o conjunto de informação é só a
série a prever.

**Previsão direta × iterada.** Os modelos de ML deste trabalho preveem cada horizonte
diretamente; o AR-sazonal e o SARIMA iteram previsões de um passo. A referência prevista
para essa discussão, Marcellino, Stock e Watson (2006), está **NÃO VERIFICADA**.

**Inferência.** O teste de igual acurácia preditiva de Diebold e Mariano (1995), com a
correção de Harvey, Leybourne e Newbold (1997), a variância de Newey e West (1987) e o ajuste
de Holm (1979) para comparações múltiplas são as referências de método (verificadas na
Semana 10). Os modelos seguem Hoerl e Kennard (1970), para a Ridge, Breiman (2001), para o
Random Forest, e Box et al. (2015), para ARIMA e SARIMA.

**Tabela 2 — Literatura comparada (versão de trabalho; NV = NÃO VERIFICADO).**

<!-- TAB2_LIT -->
| Estudo | País/série | Nº de preditores | Horizontes | Modelos | Desenho de avaliação | Quando o ML venceu | Relação com este trabalho |
|---|---|---|---|---|---|---|---|
| Garcia, Medeiros e Vasconcelos (2017), *International Journal of Forecasting*, v. 33, n. 3, p. 679–693 | Brasil; inflação brasileira em tempo real | NV (o plano diz só "ambiente rico em dados") | NV | NV (o plano cita as previsões Focus como referência e como regressor) | Tempo real; Focus como referência (demais detalhes NV) | NV | Exemplo brasileiro de ambiente rico em dados, o contraponto do desenho univariado deste trabalho |
| Araujo e Gaglianone (2023), *Latin American Journal of Central Banking*, v. 4, n. 2, 100087 | Brasil (série de inflação: NV) | 501 séries | Vários horizontes (quais: NV) | 50 métodos (lista: NV) | NV | Nenhum modelo foi universalmente melhor | Evidência brasileira de que o desempenho depende do caso; contraponto de 501 séries contra só a história do IPCA |
| Medeiros et al. (2021), *Journal of Business & Economic Statistics*, v. 39, n. 1, p. 98–119 | EUA (série: NV) | Mais de 500 | NV | NV | NV | NV | Referência de **método**, não evidência sobre o IPCA |
| Stock e Watson (2007), *Journal of Money, Credit and Banking* (volume e páginas: NV) | NV | NV | NV | NV | NV | NV | NV (definir após a leitura) |
| Goulet Coulombe et al. (2022), *Journal of Applied Econometrics* (volume e páginas: NV) | NV | NV | NV | NV | NV | NV | NV (definir após a leitura) |
| **Este trabalho** (Etapa 3, protocolo P3) | Brasil; IPCA mensal, IBGE/SIDRA Tabela 1737, 2005-01 a 2025-12 | Só a história do IPCA: 26 atributos (`lag_1`…`lag_12`, médias móveis de 3, 6 e 12 meses e 11 dummies do mês-alvo) | 1, 2, 3, 6 e 12 meses | Ingênuo, média de 12 meses, sazonal, AR-sazonal, SARIMA (MV exata), Ridge e Random Forest | Pseudo-fora-da-amostra, alvos de 2014-01 a 2025-12 (N = 144), janelas expansiva e deslizante de 96 meses; DM-HLN com Holm (DEC-013 a DEC-016) | Pela DEC-016, nenhum dos 20 pares Ridge/RF × AR-sazonal mostrou evidência de diferença (`e3_t02_dm.csv`, WP-08) | Contraponto univariado |
<!-- /TAB2_LIT -->

Fonte: Elaboração própria a partir da Seção 9.4 do plano (`article/literatura_comparada.md`). As
células NV dependem de conferência na fonte original (WP-12) e não podem permanecer na versão de
entrega.

## 3 Dados

A série é a variação mensal do IPCA (IBGE/SIDRA, Tabela 1737, variável 63), em pontos
percentuais, de 2005-01 a 2025-12 (252 meses), lida de uma extração congelada em 17/10/2026
cuja integridade é conferida por SHA-256 em cada execução. A Figura 1 mostra a série, a
média móvel e o desvio-padrão móvel de 12 meses; a Figura 2, o padrão sazonal e as funções
de autocorrelação. As estatísticas descritivas (Tabela 1) são as da Semana 10 (`t01`).

**Tabela 1 — Estatísticas descritivas da variação mensal do IPCA (%).**

<!-- TAB1_DESC -->
| Estatística | 2005–2025 | Treino inicial 2005–2012 | Avaliação 2013–2025 | 2013–2016 | 2017–2019 | 2020–2022 | 2023–2025 |
|---|---|---|---|---|---|---|---|
| N | 252 | 96 | 156 | 48 | 36 | 36 | 36 |
| média | 0,4487 | 0,4247 | 0,4635 | 0,5896 | 0,3008 | 0,5481 | 0,3736 |
| mediana | 0,4300 | 0,4350 | 0,4250 | 0,5500 | 0,2850 | 0,6050 | 0,3550 |
| desvio-padrão | 0,3304 | 0,2226 | 0,3819 | 0,3202 | 0,3040 | 0,5242 | 0,2763 |
| mín. | −0,6800 | −0,2100 | −0,6800 | 0,0100 | −0,2300 | −0,6800 | −0,1100 |
| Q1 | 0,2400 | 0,2750 | 0,2400 | 0,3650 | 0,1375 | 0,2500 | 0,2250 |
| Q3 | 0,6025 | 0,5625 | 0,6750 | 0,7825 | 0,4225 | 0,9000 | 0,5225 |
| máx. | 1,6200 | 0,8700 | 1,6200 | 1,3200 | 1,2600 | 1,6200 | 1,3100 |
| assimetria | 0,3364 | −0,1311 | 0,2925 | 0,4442 | 1,2713 | −0,4171 | 1,0671 |
| curtose (excesso) | 1,1331 | −0,1891 | 0,5149 | −0,1438 | 3,1394 | −0,0455 | 2,6635 |
| % meses < 0 | 5,5556 | 2,0833 | 7,6923 | 0,0000 | 11,1111 | 13,8889 | 8,3333 |
| Jarque-Bera (p) | 0,0002 | 0,7792 | 0,1686 | 0,4477 | 0,0001 | 0,6009 | 0,0014 |
<!-- /TAB1_DESC -->

Fonte: `results/semana10/t01_estatisticas_descritivas.csv` (Semana 10, congelado).

**Figura 1 — Série mensal do IPCA e volatilidade (2005–2025).**

![Figura 1](../results/figures/fig1_serie_volatilidade.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

**Figura 2 — Sazonalidade, ACF e PACF do IPCA mensal (2005–2025).**

![Figura 2](../results/figures/fig2_sazonalidade_acf_pacf.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

## 4 Métodos: protocolo P3

O protocolo foi registrado antes da execução (DEC-013 a DEC-016, com DEC-018 e DEC-019) em
`docs/diario_decisoes.md`.

**Origens, alvos e horizontes (DEC-013).** Uma previsão feita na origem m(t) usa apenas o
IPCA publicado até m(t) e mira o mês m(t) + h, com h ∈ {1, 2, 3, 6, 12}. Para todos os
horizontes, os alvos são os mesmos: 2014-01 a 2025-12 (N = 144). A âncora de comparabilidade
com a Semana 10 repete h = 1 com alvos de 2013-01 a 2025-12 (N = 156), no modo de validação
da Semana 10. Os recortes de avaliação são o completo, quatro triênios (2014–2016,
2017–2019, 2020–2022 e 2023–2025) e o completo sem 2020–2022.

**Janelas.** Na janela expansiva, cada origem usa todo o histórico disponível. Na janela
deslizante, usa só os últimos 96 meses (W = 96); no ML, isso significa m(s) ≥ m(t) − 84,
para que a defasagem de 12 meses de cada linha caia dentro da janela, o que dá 85 − h linhas
de treino.

**Modelos (Seção 6.4 do plano).** Ingênuo (último valor publicado), Média de 12 meses,
Sazonal (mesmo mês do ano anterior), AR-sazonal (AR(p) com intercepto e, se o AIC preferir,
dummies mensais, p ∈ {1, …, 6}, escolhido em cada origem e previsto de forma iterada; é o
modelo da Semana 10 e a referência primária), SARIMA (máxima verossimilhança exata, grade de
seis especificações revista na primeira origem e a cada 12 origens, com fallback AR(1)),
Ridge e Random Forest.

**Atributos do ML.** Os 26 atributos da Semana 10: defasagens `lag_1` a `lag_12`, médias
móveis de 3, 6 e 12 meses e 11 dummies do mês-alvo m(s) + h. O ML prevê cada horizonte
diretamente, com um modelo por h.

**Treino e validação interna (DEC-014 e DEC-019).** O treino do ML na origem m(t) usa
linhas com 2005-12 ≤ m(s) ≤ m(t) − h, de modo que nenhum rótulo é posterior a m(t). A
escolha de α da Ridge (13 valores entre 10⁻³ e 10³, em toda origem) e da grade do Random
Forest (`min_samples_leaf` ∈ {3, 5, 10} e `max_features` ∈ {"sqrt", 0,5}, com 200 árvores,
na primeira origem e a cada 12) usa `TimeSeriesSplit(3, test_size = 12, gap = h − 1)`, com
primeiro sub-treino de pelo menos 24 linhas. O Random Forest final tem 500 árvores e
`random_state = 42`. Na janela deslizante, cada revisão periódica usa só os 96 meses da sua
própria data (DEC-019). As regras anti-vazamento são verificadas por `assert`s no código.

**Métricas.** MAE, RMSE e viés (média de observado − previsto) em p.p., e as razões ao
AR-sazonal (RMSE/RMSE do AR-sazonal e MAE/MAE do AR-sazonal).

**Inferência (DEC-015 e DEC-018).** O teste principal é o Diebold-Mariano com correção HLN,
perda quadrática e variância com as autocovariâncias até h − 1 sem ponderação (fallback de
Bartlett se a variância for ≤ 0). As autocovariâncias usam divisor T. O ajuste de Holm é
feito por família e por (janela, h): família primária = {Ridge × AR-sazonal, Random Forest ×
AR-sazonal} (2 pares); família secundária = cada um dos outros seis modelos × Ingênuo,
mais Ridge, Random Forest e AR-sazonal × SARIMA (9 pares). Sensibilidades: Bartlett com
h − 1 defasagens, Newey-West com 4 defasagens e perda absoluta. Pares com diferença de perda
identicamente nula ficam sem p-valor (DEC-018).

**Critério de decisão (DEC-016, fixado antes dos resultados).** Diz-se que um modelo de ML
supera o AR-sazonal no horizonte h **somente se** (1) a razão de RMSE for menor que 1 **e**
(2) o p-valor do DM principal ajustado por Holm na família primária for menor que 0,05. Caso
contrário, a redação é "sem evidência de diferença". Se MAE e RMSE apontarem em direções
diferentes, relatam-se as duas métricas sem eleger vencedor. A mesma regra vale para "o
AR-sazonal supera o ML".

**Reprodutibilidade.** As previsões (`results/predictions/e3_previsoes.csv`, 10.080 linhas)
e as tabelas são geradas por scripts versionados e conferidas por `verificar_resultados.py`,
que recalcula métricas e testes DM sem usar o pacote do projeto. A execução foi testada em
Python 3.15.0; em Python 3.11 e 3.13, **NÃO VERIFICADO**.

## 5 Resultados

### 5.1 Acurácia no recorte completo (2014–2025)

A Tabela 3 traz o RMSE e o MAE de cada modelo na janela expansiva (entre parênteses, a
razão ao AR-sazonal). O menor RMSE coube ao AR-sazonal em h = 2, 3, 6 e 12 e ao SARIMA em
h = 1 (0,3354 contra 0,3355 do AR-sazonal). Ridge e Random Forest tiveram RMSE maior que o
do AR-sazonal em todos os horizontes, com razões de 1,009 a 1,087. Pelo MAE, o quadro
muda em alguns horizontes: o Random Forest teve o menor MAE em h = 1 (0,2487) e a Ridge em
h = 2 (0,2753). As três referências simples ficaram atrás do AR-sazonal em todos os
horizontes pelo RMSE.

**Tabela 3 — RMSE (p.p.) e razão ao AR-sazonal, janela expansiva, recorte completo (N = 144).**

<!-- TAB3_RMSE -->
| Modelo | h = 1 | h = 2 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|
| Ingênuo | 0,3766 (1,122) | 0,4414 (1,204) | 0,4864 (1,296) | 0,5594 (1,493) | 0,4919 (1,298) |
| Média de 12 meses | 0,3741 (1,115) | 0,3892 (1,062) | 0,3990 (1,063) | 0,4140 (1,105) | 0,4628 (1,221) |
| Sazonal | 0,4919 (1,466) | 0,4919 (1,342) | 0,4919 (1,311) | 0,4919 (1,313) | 0,4919 (1,298) |
| AR-sazonal | 0,3355 (1,000) | 0,3665 (1,000) | 0,3753 (1,000) | 0,3747 (1,000) | 0,3791 (1,000) |
| SARIMA (MV exata) | 0,3354 (1,000) | 0,3678 (1,003) | 0,3797 (1,012) | 0,3868 (1,032) | 0,3911 (1,032) |
| Ridge | 0,3386 (1,009) | 0,3701 (1,010) | 0,3787 (1,009) | 0,3890 (1,038) | 0,3966 (1,046) |
| Random Forest | 0,3397 (1,012) | 0,3789 (1,034) | 0,3956 (1,054) | 0,4072 (1,087) | 0,3891 (1,027) |
<!-- /TAB3_RMSE -->

**Tabela 3b — MAE (p.p.) e razão ao AR-sazonal, janela expansiva, recorte completo (N = 144).**

<!-- TAB3_MAE -->
| Modelo | h = 1 | h = 2 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|
| Ingênuo | 0,2862 (1,124) | 0,3402 (1,196) | 0,3742 (1,298) | 0,4157 (1,424) | 0,3694 (1,242) |
| Média de 12 meses | 0,2686 (1,054) | 0,2816 (0,990) | 0,2873 (0,997) | 0,3106 (1,064) | 0,3589 (1,206) |
| Sazonal | 0,3694 (1,450) | 0,3694 (1,298) | 0,3694 (1,282) | 0,3694 (1,266) | 0,3694 (1,242) |
| AR-sazonal | 0,2547 (1,000) | 0,2845 (1,000) | 0,2882 (1,000) | 0,2919 (1,000) | 0,2975 (1,000) |
| SARIMA (MV exata) | 0,2516 (0,988) | 0,2776 (0,976) | 0,2769 (0,961) | 0,2953 (1,012) | 0,2988 (1,005) |
| Ridge | 0,2570 (1,009) | 0,2753 (0,967) | 0,2825 (0,980) | 0,2950 (1,011) | 0,3159 (1,062) |
| Random Forest | 0,2487 (0,976) | 0,2795 (0,982) | 0,2938 (1,019) | 0,3084 (1,057) | 0,3063 (1,030) |
<!-- /TAB3_MAE -->

Fonte: `results/tables/e3_t01_metricas.csv`.

A Figura 3 resume as razões de RMSE por horizonte nas duas janelas, e a Figura 4 compara o
observado com as previsões do AR-sazonal e da Ridge em h = 1 e h = 6. A Ridge aparece porque,
pela regra do WP-10, a figura mostra o vencedor pela DEC-016 e, sem vencedor, a Ridge.

**Figura 3 — Razão RMSE/AR-sazonal por horizonte e janela (alvos 2014–2025).**

![Figura 3](../results/figures/fig3_rmse_relativo_horizonte.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

**Figura 4 — Observado × previsto, h = 1 e h = 6 (janela expansiva).**

![Figura 4](../results/figures/fig4_observado_previsto_h1_h6.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

### 5.2 Testes de Diebold-Mariano e critério da DEC-016

A Tabela 4 aplica literalmente a DEC-016 aos 20 pares da família primária (2 modelos × 5
horizontes × 2 janelas). Em todos, a razão de RMSE ficou acima de 1 e o p-valor de Holm
entre 0,289 e 1,000: **sem evidência de diferença** nos 20 pares. Em vários casos MAE e
RMSE apontaram em direções opostas (por exemplo, Random Forest em h = 1, com MAE relativo
de 0,976 e RMSE relativo de 1,012); como nenhum p-valor de Holm ficou abaixo de 0,05, isso
não muda o enquadramento. Nenhuma das 110 comparações precisou do fallback de variância.

As sensibilidades não alteram a leitura da família primária: o menor p-valor com Bartlett
foi 0,093 e com Newey-West, 0,110 (ambos Random Forest, janela deslizante, h = 3). Pela
perda absoluta, um único par ficou abaixo de 0,05: Random Forest × AR-sazonal, janela
deslizante, h = 12, com p ≈ 2,38e-8. Nesse par, o Random Forest teve MAE e RMSE maiores
(razões de 1,058 e 1,038). O p-valor tão pequeno decorre da variância sem ponderação com 11
defasagens, que ficou em cerca de 7,5% da variância amostral do diferencial de perda (com
pesos de Bartlett, 124%), conforme registrado na conferência do WP-08
(`docs/registro_uso_ia.md`). Pela DEC-016, só o teste principal decide; o caso é relatado
como sensibilidade, sem alterar o critério.

**Tabela 4 — DM principal, Holm (família primária) e sensibilidades; recorte completo.**

<!-- TAB4_DM -->
| Janela | h | Modelo | RMSE rel. | MAE rel. | Δ perda | p principal | p Holm | p Bartlett | p NW(4) | p perda abs. | DEC-016 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| expansiva | 1 | Ridge | 1,009 | 1,009 | 0,0020 | 0,707 | 1,000 | 0,707 | 0,664 | 0,776 | sem evidência de diferença |
| expansiva | 1 | Random Forest | 1,012 | 0,976 | 0,0028 | 0,768 | 1,000 | 0,768 | 0,779 | 0,590 | sem evidência de diferença |
| expansiva | 2 | Ridge | 1,010 | 0,967 | 0,0026 | 0,778 | 1,000 | 0,766 | 0,786 | 0,420 | sem evidência de diferença |
| expansiva | 2 | Random Forest | 1,034 | 0,982 | 0,0092 | 0,524 | 1,000 | 0,476 | 0,515 | 0,724 | sem evidência de diferença |
| expansiva | 3 | Ridge | 1,009 | 0,980 | 0,0026 | 0,824 | 0,824 | 0,809 | 0,807 | 0,681 | sem evidência de diferença |
| expansiva | 3 | Random Forest | 1,054 | 1,019 | 0,0156 | 0,268 | 0,536 | 0,219 | 0,230 | 0,726 | sem evidência de diferença |
| expansiva | 6 | Ridge | 1,038 | 1,011 | 0,0109 | 0,398 | 0,398 | 0,355 | 0,346 | 0,776 | sem evidência de diferença |
| expansiva | 6 | Random Forest | 1,087 | 1,057 | 0,0254 | 0,158 | 0,316 | 0,127 | 0,120 | 0,250 | sem evidência de diferença |
| expansiva | 12 | Ridge | 1,046 | 1,062 | 0,0136 | 0,238 | 0,476 | 0,255 | 0,211 | 0,150 | sem evidência de diferença |
| expansiva | 12 | Random Forest | 1,027 | 1,030 | 0,0077 | 0,425 | 0,476 | 0,497 | 0,477 | 0,270 | sem evidência de diferença |
| deslizante96 | 1 | Ridge | 1,016 | 1,005 | 0,0038 | 0,598 | 1,000 | 0,598 | 0,622 | 0,895 | sem evidência de diferença |
| deslizante96 | 1 | Random Forest | 1,014 | 0,976 | 0,0033 | 0,743 | 1,000 | 0,743 | 0,781 | 0,582 | sem evidência de diferença |
| deslizante96 | 2 | Ridge | 1,043 | 1,035 | 0,0123 | 0,308 | 0,615 | 0,299 | 0,344 | 0,409 | sem evidência de diferença |
| deslizante96 | 2 | Random Forest | 1,057 | 1,031 | 0,0166 | 0,315 | 0,615 | 0,263 | 0,350 | 0,512 | sem evidência de diferença |
| deslizante96 | 3 | Ridge | 1,050 | 1,051 | 0,0148 | 0,234 | 0,289 | 0,206 | 0,205 | 0,253 | sem evidência de diferença |
| deslizante96 | 3 | Random Forest | 1,065 | 1,042 | 0,0194 | 0,145 | 0,289 | 0,093 | 0,110 | 0,429 | sem evidência de diferença |
| deslizante96 | 6 | Ridge | 1,023 | 1,031 | 0,0074 | 0,485 | 0,865 | 0,446 | 0,437 | 0,431 | sem evidência de diferença |
| deslizante96 | 6 | Random Forest | 1,037 | 1,034 | 0,0120 | 0,433 | 0,865 | 0,390 | 0,380 | 0,473 | sem evidência de diferença |
| deslizante96 | 12 | Ridge | 1,030 | 1,048 | 0,0097 | 0,518 | 0,518 | 0,496 | 0,442 | 0,290 | sem evidência de diferença |
| deslizante96 | 12 | Random Forest | 1,038 | 1,058 | 0,0123 | 0,167 | 0,334 | 0,242 | 0,280 | 2,38e-08 | sem evidência de diferença |
<!-- /TAB4_DM -->

Fonte: `results/tables/e3_t01_metricas.csv` e `results/tables/e3_t02_dm.csv`. RMSE rel. e
MAE rel.: razões ao AR-sazonal. Δ perda: média de e²(ML) − e²(AR-sazonal); positivo indica
perda maior do ML.

**Família secundária.** Das 90 comparações secundárias, 2 não são aplicáveis (Sazonal ×
Ingênuo em h = 12, cujas previsões coincidem) e 28 tiveram p de Holm < 0,05. Em 26 delas o
modelo teve perda menor que o Ingênuo, todas em h = 1 a 6; nas outras 2, o Sazonal teve perda
maior que o Ingênuo em h = 1. Nenhuma comparação com o SARIMA (Ridge, Random Forest e
AR-sazonal × SARIMA) teve p de Holm < 0,05, e nenhuma comparação em h = 12 foi significativa.

### 5.3 Subperíodos

A Figura 5 e a Tabela 5 mostram o RMSE por triênio. O triênio 2020–2022 concentra os maiores
erros de todos os modelos. Em alguns subperíodos, Ridge ou Random Forest tiveram razão de
RMSE menor que 1 (por exemplo, na janela expansiva, Random Forest em 2017–2019 em h = 1 a 3 e
Ridge em 2023–2025 em h = 1); como não há teste por subperíodo, essas diferenças são apenas
descritivas. Sem 2020–2022, as razões de RMSE de Ridge e Random Forest na janela expansiva
foram de 0,9999 (Ridge, h = 2) a 1,086.

**Tabela 5 — RMSE (p.p.) e razão ao AR-sazonal por recorte, janela expansiva.**

<!-- TAB5_SUB -->
| Recorte | Modelo | h = 1 | h = 2 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|---|
| 2014-2016 | AR-sazonal | 0,2597 (1,000) | 0,3072 (1,000) | 0,3144 (1,000) | 0,3345 (1,000) | 0,3394 (1,000) |
| 2014-2016 | SARIMA (MV exata) | 0,2586 (0,996) | 0,3114 (1,014) | 0,3177 (1,010) | 0,3381 (1,011) | 0,3465 (1,021) |
| 2014-2016 | Ridge | 0,2700 (1,040) | 0,3233 (1,053) | 0,3261 (1,037) | 0,3575 (1,069) | 0,3502 (1,032) |
| 2014-2016 | Random Forest | 0,2798 (1,077) | 0,3394 (1,105) | 0,3751 (1,193) | 0,3813 (1,140) | 0,3425 (1,009) |
| 2017-2019 | AR-sazonal | 0,3248 (1,000) | 0,3624 (1,000) | 0,3522 (1,000) | 0,3537 (1,000) | 0,3557 (1,000) |
| 2017-2019 | SARIMA (MV exata) | 0,3335 (1,027) | 0,3748 (1,034) | 0,3545 (1,006) | 0,3588 (1,014) | 0,3704 (1,041) |
| 2017-2019 | Ridge | 0,3252 (1,001) | 0,3443 (0,950) | 0,3457 (0,982) | 0,3497 (0,989) | 0,3941 (1,108) |
| 2017-2019 | Random Forest | 0,3173 (0,977) | 0,3468 (0,957) | 0,3487 (0,990) | 0,3606 (1,019) | 0,3815 (1,073) |
| 2020-2022 | AR-sazonal | 0,4578 (1,000) | 0,5071 (1,000) | 0,5332 (1,000) | 0,5168 (1,000) | 0,5229 (1,000) |
| 2020-2022 | SARIMA (MV exata) | 0,4416 (0,965) | 0,4879 (0,962) | 0,5294 (0,993) | 0,5330 (1,031) | 0,5357 (1,025) |
| 2020-2022 | Ridge | 0,4661 (1,018) | 0,5174 (1,020) | 0,5347 (1,003) | 0,5400 (1,045) | 0,5245 (1,003) |
| 2020-2022 | Random Forest | 0,4571 (0,998) | 0,5264 (1,038) | 0,5449 (1,022) | 0,5664 (1,096) | 0,5201 (0,995) |
| 2023-2025 | AR-sazonal | 0,2604 (1,000) | 0,2334 (1,000) | 0,2370 (1,000) | 0,2399 (1,000) | 0,2442 (1,000) |
| 2023-2025 | SARIMA (MV exata) | 0,2771 (1,064) | 0,2559 (1,096) | 0,2641 (1,114) | 0,2673 (1,114) | 0,2602 (1,066) |
| 2023-2025 | Ridge | 0,2502 (0,961) | 0,2388 (1,023) | 0,2490 (1,051) | 0,2523 (1,052) | 0,2761 (1,131) |
| 2023-2025 | Random Forest | 0,2713 (1,042) | 0,2486 (1,065) | 0,2583 (1,090) | 0,2587 (1,079) | 0,2690 (1,102) |
| sem_2020_2022 | AR-sazonal | 0,2833 (1,000) | 0,3056 (1,000) | 0,3050 (1,000) | 0,3133 (1,000) | 0,3169 (1,000) |
| sem_2020_2022 | SARIMA (MV exata) | 0,2915 (1,029) | 0,3178 (1,040) | 0,3143 (1,030) | 0,3238 (1,033) | 0,3291 (1,038) |
| sem_2020_2022 | Ridge | 0,2836 (1,001) | 0,3056 (1,000) | 0,3098 (1,016) | 0,3234 (1,032) | 0,3436 (1,084) |
| sem_2020_2022 | Random Forest | 0,2902 (1,024) | 0,3148 (1,030) | 0,3312 (1,086) | 0,3378 (1,078) | 0,3343 (1,055) |
<!-- /TAB5_SUB -->

Fonte: `results/tables/e3_t01_metricas.csv`.

**Figura 5 — RMSE por subperíodo e horizonte (janela expansiva).**

![Figura 5](../results/figures/fig5_heatmap_rmse_subperiodos.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

### 5.4 Janela deslizante × expansiva

Na janela deslizante (Tabela 6), AR-sazonal, SARIMA, Ridge e Random Forest tiveram RMSE maior
que na expansiva em todos os horizontes; as três referências simples usam no máximo os
últimos 12 meses e são idênticas nas duas janelas. O SARIMA teve razão de RMSE abaixo de 1 em
h = 2, 6 e 12 (de 0,988 a 0,998), e o menor RMSE coube ao AR-sazonal em h = 1 e 3 e ao SARIMA
em h = 2, 6 e 12. Os 10 pares primários da janela deslizante também ficaram "sem evidência
de diferença" (Tabela 4).

**Tabela 6 — RMSE (p.p.) e razão ao AR-sazonal, janela deslizante de 96 meses, recorte completo.**

<!-- TAB6_DESL -->
| Modelo | h = 1 | h = 2 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|
| Ingênuo | 0,3766 (1,114) | 0,4414 (1,176) | 0,4864 (1,285) | 0,5594 (1,409) | 0,4919 (1,231) |
| Média de 12 meses | 0,3741 (1,106) | 0,3892 (1,037) | 0,3990 (1,054) | 0,4140 (1,042) | 0,4628 (1,158) |
| Sazonal | 0,4919 (1,455) | 0,4919 (1,311) | 0,4919 (1,299) | 0,4919 (1,239) | 0,4919 (1,231) |
| AR-sazonal | 0,3382 (1,000) | 0,3752 (1,000) | 0,3787 (1,000) | 0,3971 (1,000) | 0,3997 (1,000) |
| SARIMA (MV exata) | 0,3386 (1,001) | 0,3745 (0,998) | 0,3859 (1,019) | 0,3943 (0,993) | 0,3948 (0,988) |
| Ridge | 0,3437 (1,016) | 0,3913 (1,043) | 0,3978 (1,050) | 0,4064 (1,023) | 0,4116 (1,030) |
| Random Forest | 0,3431 (1,014) | 0,3967 (1,057) | 0,4034 (1,065) | 0,4119 (1,037) | 0,4148 (1,038) |
<!-- /TAB6_DESL -->

**Tabela 6b — RMSE (p.p.) e razão ao AR-sazonal por recorte, janela deslizante de 96 meses.**

<!-- TAB6_DESL_SUB -->
| Recorte | Modelo | h = 1 | h = 2 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|---|
| 2014-2016 | AR-sazonal | 0,2623 (1,000) | 0,3084 (1,000) | 0,3117 (1,000) | 0,3291 (1,000) | 0,3330 (1,000) |
| 2014-2016 | SARIMA (MV exata) | 0,2755 (1,050) | 0,3346 (1,085) | 0,3302 (1,059) | 0,3503 (1,065) | 0,3382 (1,016) |
| 2014-2016 | Ridge | 0,2881 (1,098) | 0,3470 (1,125) | 0,3618 (1,161) | 0,3641 (1,106) | 0,3693 (1,109) |
| 2014-2016 | Random Forest | 0,2786 (1,062) | 0,3493 (1,133) | 0,3665 (1,176) | 0,3639 (1,106) | 0,3388 (1,017) |
| 2017-2019 | AR-sazonal | 0,3527 (1,000) | 0,4020 (1,000) | 0,3532 (1,000) | 0,4001 (1,000) | 0,4045 (1,000) |
| 2017-2019 | SARIMA (MV exata) | 0,3343 (0,948) | 0,3743 (0,931) | 0,3652 (1,034) | 0,3697 (0,924) | 0,3913 (0,967) |
| 2017-2019 | Ridge | 0,3113 (0,883) | 0,3638 (0,905) | 0,3557 (1,007) | 0,3773 (0,943) | 0,4298 (1,062) |
| 2017-2019 | Random Forest | 0,3230 (0,916) | 0,3631 (0,903) | 0,3791 (1,073) | 0,3834 (0,958) | 0,4405 (1,089) |
| 2020-2022 | AR-sazonal | 0,4387 (1,000) | 0,4875 (1,000) | 0,5217 (1,000) | 0,5299 (1,000) | 0,5329 (1,000) |
| 2020-2022 | SARIMA (MV exata) | 0,4413 (1,006) | 0,4889 (1,003) | 0,5258 (1,008) | 0,5339 (1,007) | 0,5329 (1,000) |
| 2020-2022 | Ridge | 0,4728 (1,078) | 0,5326 (1,093) | 0,5453 (1,045) | 0,5447 (1,028) | 0,5308 (0,996) |
| 2020-2022 | Random Forest | 0,4641 (1,058) | 0,5443 (1,117) | 0,5371 (1,029) | 0,5562 (1,050) | 0,5461 (1,025) |
| 2023-2025 | AR-sazonal | 0,2680 (1,000) | 0,2624 (1,000) | 0,2818 (1,000) | 0,2856 (1,000) | 0,2838 (1,000) |
| 2023-2025 | SARIMA (MV exata) | 0,2759 (1,030) | 0,2643 (1,007) | 0,2770 (0,983) | 0,2783 (0,974) | 0,2686 (0,947) |
| 2023-2025 | Ridge | 0,2630 (0,981) | 0,2757 (1,051) | 0,2792 (0,991) | 0,2980 (1,043) | 0,2736 (0,964) |
| 2023-2025 | Random Forest | 0,2710 (1,011) | 0,2818 (1,074) | 0,2907 (1,032) | 0,2999 (1,050) | 0,2852 (1,005) |
| sem_2020_2022 | AR-sazonal | 0,2972 (1,000) | 0,3294 (1,000) | 0,3169 (1,000) | 0,3416 (1,000) | 0,3440 (1,000) |
| sem_2020_2022 | SARIMA (MV exata) | 0,2965 (0,998) | 0,3276 (0,994) | 0,3262 (1,029) | 0,3351 (0,981) | 0,3365 (0,978) |
| sem_2020_2022 | Ridge | 0,2881 (0,969) | 0,3310 (1,005) | 0,3344 (1,055) | 0,3482 (1,019) | 0,3633 (1,056) |
| sem_2020_2022 | Random Forest | 0,2918 (0,982) | 0,3333 (1,012) | 0,3476 (1,097) | 0,3509 (1,027) | 0,3606 (1,048) |
<!-- /TAB6_DESL_SUB -->

Fonte: `results/tables/e3_t01_metricas.csv`.

### 5.5 Âncora h = 1, 2013–2025

A âncora reproduz a Semana 10: RMSE de 0,3657 (Ingênuo), 0,3251 (AR-sazonal), 0,3253 (Ridge)
e 0,3288 (Random Forest), N = 156. O SARIMA, novo nesta etapa, teve RMSE de 0,3255. Na
família primária, os p-valores do DM principal foram 0,9835 (Ridge) e 0,7830 (Random Forest),
com p de Holm de 1,000: sem evidência de diferença. Na família secundária, AR-sazonal
(p de Holm 0,0473) e SARIMA (0,0382) tiveram perda menor que o Ingênuo, e o Sazonal perda
maior (0,0317); para Ridge (0,1371) e Random Forest (0,3530), sem evidência de diferença em
relação ao Ingênuo.
Fonte: `results/tables/e3_t01_ancora_h1.csv` e `e3_t02_ancora_h1.csv`.

### 5.6 Diagnósticos

**Viés por regime (Tabela 7, `e3_t03`).** No recorte completo, o viés (observado − previsto)
de AR-sazonal, Ridge e Random Forest é pequeno em h = 1 e h = 12 (até 0,019 p.p. em valor
absoluto na janela expansiva e até 0,031 na deslizante). Por triênio, na janela expansiva, o
sinal alterna: positivo (os modelos subestimaram a inflação) em 2014–2016 e 2020–2022,
negativo (superestimaram) em 2017–2019 e 2023–2025. Em h = 12, os três modelos têm o mesmo
sinal nos quatro triênios; em h = 1, também, exceto em 2020–2022. O viés
cresce com o horizonte; o maior em valor absoluto foi −0,275 p.p. (Ridge, janela deslizante,
h = 12, 2017–2019).

**Tabela 7 — Viés médio (p.p., observado − previsto) por regime, janela expansiva.**

<!-- TAB7_VIES -->
| Recorte | Modelo | h = 1 | h = 3 | h = 12 |
|---|---|---|---|---|
| 2014-2016 | AR-sazonal | 0,064 | 0,134 | 0,176 |
| 2014-2016 | Ridge | 0,025 | 0,080 | 0,103 |
| 2014-2016 | Random Forest | 0,057 | 0,096 | 0,125 |
| 2017-2019 | AR-sazonal | −0,047 | −0,106 | −0,164 |
| 2017-2019 | Ridge | −0,031 | −0,073 | −0,218 |
| 2017-2019 | Random Forest | −0,050 | −0,107 | −0,186 |
| 2020-2022 | AR-sazonal | 0,036 | 0,076 | 0,101 |
| 2020-2022 | Ridge | 0,008 | 0,046 | 0,091 |
| 2020-2022 | Random Forest | −0,013 | 0,042 | 0,087 |
| 2023-2025 | AR-sazonal | −0,043 | −0,075 | −0,101 |
| 2023-2025 | Ridge | −0,032 | −0,063 | −0,050 |
| 2023-2025 | Random Forest | −0,036 | −0,061 | −0,097 |
| completo | AR-sazonal | 0,003 | 0,007 | 0,003 |
| completo | Ridge | −0,008 | −0,002 | −0,019 |
| completo | Random Forest | −0,010 | −0,007 | −0,018 |
<!-- /TAB7_VIES -->

Fonte: `results/tables/e3_t03_vies_regime.csv`.

**Coeficientes da Ridge (`e3_t04`).** Nas origens de janeiro, `lag_1` teve o maior
coeficiente padronizado médio em h = 1 (0,083 na janela expansiva e 0,071 na deslizante),
positivo nas 12 origens. Em h ≥ 3, predominam as dummies de julho e agosto, com sinal
negativo. O α escolhido chegou ao limite superior da grade (10³) em algumas origens de todos
os pares (janela, h), o que indica regularização forte nesses casos.

**Importância por permutação do Random Forest (`e3_t05`).** Calculada no próprio treino de
cada origem de janeiro (nunca no teste), a importância foi maior para `lag_1` em h = 1
(aumento do EQM de 0,033 p.p.² nas duas janelas) e para `lag_7` em h = 6. É importância no
treino, não poder preditivo fora da amostra.

**Extrapolação do Random Forest (`e3_t06`).** Uma árvore de regressão só prevê valores
dentro do intervalo dos rótulos de treino; a hipótese a testar é se isso explica parte dos
erros do Random Forest. O observado saiu do intervalo [mín., máx.] dos rótulos de treino em
8 a 13 dos 144 alvos por (janela, h), concentrados em 2015-01 e 2015-03, 2017-06, 2020-04 e
2020-05, 2020-12, 2022-03 e 2022-07 (em h = 12, também em 2014-03, 2015-02, 2015-11, 2015-12
e 2016-01). Fora do intervalo, todos os modelos erram muito mais, e a razão de RMSE do Random
Forest ao AR-sazonal ficou acima de 1 nos 10 pares (janela, h), de 1,020 a 1,193; dentro do
intervalo, ficou entre 0,954 e 1,066. O padrão é compatível com a hipótese, mas são poucos
meses, sem teste formal, e não estabelece causalidade.

**Tabela 8 — RMSE (p.p.) de AR-sazonal e Random Forest dentro e fora do intervalo dos rótulos de treino.**

<!-- TAB_EXTRAP -->
| Janela | h | N fora | RMSE AR-sazonal dentro | RMSE RF dentro | RF/AR dentro | RMSE AR-sazonal fora | RMSE RF fora | RF/AR fora |
|---|---|---|---|---|---|---|---|---|
| expansiva | 1 | 8 | 0,302 | 0,289 | 0,956 | 0,687 | 0,810 | 1,179 |
| expansiva | 2 | 9 | 0,321 | 0,322 | 1,002 | 0,774 | 0,860 | 1,111 |
| expansiva | 3 | 9 | 0,325 | 0,338 | 1,040 | 0,817 | 0,887 | 1,087 |
| expansiva | 6 | 10 | 0,327 | 0,349 | 1,066 | 0,766 | 0,871 | 1,136 |
| expansiva | 12 | 13 | 0,326 | 0,328 | 1,006 | 0,723 | 0,772 | 1,067 |
| deslizante96 | 1 | 8 | 0,305 | 0,291 | 0,954 | 0,692 | 0,826 | 1,193 |
| deslizante96 | 2 | 9 | 0,331 | 0,337 | 1,018 | 0,778 | 0,900 | 1,157 |
| deslizante96 | 3 | 9 | 0,325 | 0,345 | 1,062 | 0,845 | 0,907 | 1,074 |
| deslizante96 | 6 | 10 | 0,346 | 0,355 | 1,024 | 0,815 | 0,872 | 1,069 |
| deslizante96 | 12 | 13 | 0,345 | 0,361 | 1,046 | 0,755 | 0,770 | 1,020 |
<!-- /TAB_EXTRAP -->

Fonte: `results/tables/e3_t06_extrapolacao_rf.csv`.

**Figura 6 — Extrapolação do Random Forest: RMSE dentro e fora do intervalo de treino.**

![Figura 6](../results/figures/fig6_extrapolacao_rf.png)

Fonte: Elaboração própria com dados do IBGE/SIDRA (Tabela 1737).

**AR-sazonal na mesma amostra do ML (`e3_t07`, sensibilidade opcional).** Estimado só com
dados a partir de 2005-12 (o primeiro mês-base do treino do ML), o AR-sazonal teve RMSE de
0,3356 em h = 1 na janela expansiva, contra 0,3355 do AR-sazonal oficial. Ridge e Random
Forest, comparados a ele, tiveram razões de RMSE de 1,009 e 1,012, com p de Holm de 1,000.
A diferença de amostra não altera a análise principal.

## 6 Discussão

**Resposta pela DEC-016.** Com apenas a história do IPCA, nenhum modelo de ML superou o
AR-sazonal em nenhum horizonte ou janela, e o AR-sazonal também não superou o ML: os 20 pares
primários ficaram "sem evidência de diferença". As estimativas pontuais favorecem o
AR-sazonal pelo RMSE (razões do ML de 1,009 a 1,087), mas a diferença não é estatisticamente
distinguível de zero com 144 alvos.

**Conjunto de informação.** O resultado é coerente com a leitura de que os ganhos do ML
relatados para o Brasil vêm acompanhados de muito mais informação (501 séries em Araujo e
Gaglianone, 2023; ambiente rico em dados em Garcia, Medeiros e Vasconcelos, 2017). Este
trabalho não testa o caso multivariado, de modo que não permite atribuir esses ganhos à
informação adicional; mostra apenas que, sem ela, a flexibilidade do ML não produziu ganho
detectável sobre um autorregressivo sazonal.

**Horizonte.** Não houve horizonte em que Ridge ou Random Forest tivessem RMSE menor que o
AR-sazonal no recorte completo. As razões não crescem de forma monótona com h (Random Forest
na janela expansiva: 1,012, 1,034, 1,054, 1,087 e 1,027). Contra o Ingênuo, os ganhos
significativos de todos os modelos se concentram em h = 1 a 6.

**MAE × RMSE e episódios extremos.** O Random Forest teve o menor MAE em h = 1 nas duas
janelas, mas RMSE maior que o do AR-sazonal. Como o RMSE pesa mais os erros grandes, isso
indica erros maiores em poucos meses. O diagnóstico de extrapolação aponta na mesma direção:
nos meses em que o observado saiu do intervalo de treino (deflação de 2017 e de 2020, picos
de 2015, 2020-12 e 2022-03 e a deflação de 2022-07), a desvantagem relativa do Random Forest
foi maior. Com 8 a 13 meses por (janela, h), a evidência é descritiva.

**Janela.** A janela deslizante de 96 meses aumentou o RMSE de todos os modelos estimados e
não mudou a conclusão.

**Limitações.**

- **Avaliação pseudo-fora-da-amostra:** usa a série atual, sem as versões publicadas em cada
  data (vintages).
- **Amostra curta:** 144 alvos por horizonte, com o triênio 2020–2022 concentrando os maiores
  erros.
- **Comparações múltiplas:** controladas por Holm dentro de cada família e (janela, h), não
  entre horizontes nem entre janelas.
- **Sensibilidade dependente do estimador:** o p-valor da perda absoluta em Random Forest ×
  AR-sazonal (janela deslizante, h = 12) depende do estimador de variância (Seção 5.2).
- **Uma única semente** (42) no Random Forest.
- **Ambiente:** execução testada em Python 3.15.0; em 3.11 e 3.13, NÃO VERIFICADO.
- **Literatura:** parte das referências e o conteúdo da Tabela 2 seguem NÃO VERIFICADOS (WP-12).

**Trabalho futuro.** Expectativas Focus, variáveis macroeconômicas disponíveis na data da
previsão e inflação por faixa de renda (extensões da DEC-017), que permitiriam testar
diretamente o papel do conjunto de informação.

## 7 Considerações finais

A pergunta era se modelos de ML preveem a inflação mensal brasileira com mais precisão do que
modelos tradicionais fora da amostra. Com a mesma informação univariada para todos, sob um
protocolo pré-registrado com cinco horizontes e duas janelas, a resposta é que **não houve
evidência de diferença**: Ridge e Random Forest não superaram o AR-sazonal em nenhum dos 20
pares, e os resultados pontuais favoreceram levemente o AR-sazonal pelo RMSE. Todos os
modelos estimados (AR-sazonal, SARIMA, Ridge e Random Forest) tiveram perda significativamente
menor que a do Ingênuo em parte dos horizontes de 1 a 6 meses. A contribuição
é delimitar a condição: sem informação além da própria série, a flexibilidade do ML não
basta para ganhar de um autorregressivo sazonal bem especificado.

## Declaração de uso de inteligência artificial generativa

> Rascunho a confirmar pelo autor (Seção 12 do plano: "ajustar conforme o uso real").

O registro contínuo, com data, ferramenta, pacote de trabalho, finalidade, o que foi aceito, o que
foi rejeitado ou corrigido e a verificação feita, está em `docs/registro_uso_ia.md`. Pelo
registro do repositório e pela Seção 4 do plano, foram usadas:

- **Claude Code (Claude Opus 5.5):** implementação do núcleo econométrico e de ML, executor, métricas e
  inferência, diagnósticos, figuras, painel, notebook da Etapa 3 e estruturação deste texto;
- **Codex:** revisões independentes do código e recálculo cruzado de métricas e testes;
- **Antigravity:** estrutura inicial do repositório e do ambiente (WP-01, registrado como
  "Antigravity / Codex");
- **ChatGPT e Gemini:** revisões críticas do plano de conclusão (Seção 4 do plano). O uso nas
  etapas anteriores deve ser conferido pelo autor e declarado conforme o uso real.

O uso foi crítico: as implementações foram conferidas por testes automáticos, por um verificador
que recalcula métricas e testes sem o pacote do projeto e por revisões cruzadas; as críticas
externas aceitas e rejeitadas estão justificadas na Seção 4 do plano. As escolhas metodológicas,
pré-registradas em `docs/diario_decisoes.md`, e as conclusões são de responsabilidade do autor.

## Disponibilidade de código e dados

Código, dados congelados (com SHA-256), previsões, tabelas, figuras, notebook e painel estão no
repositório do projeto. Link do repositório público: **NÃO VERIFICADO** (a definir antes da
entrega). Reprodução: `python verificar_resultados.py`; `python scripts\rodar_etapa3.py`;
`python scripts\gerar_tabelas_figuras.py`.

## Referências (provisórias)

Entradas completas em ABNT (NBR 6023), com título, volume, páginas e DOI, devem ser copiadas
da lista já conferida da Semana 10 ou conferidas na fonte (WP-12). Abaixo, só o que consta na
Seção 9.4 do plano.

- ARAUJO; GAGLIANONE (2023). *Latin American Journal of Central Banking*, v. 4, n. 2, 100087.
- BOX et al. (2015). Dados completos: copiar da Semana 10.
- BREIMAN (2001). Dados completos: copiar da Semana 10.
- DIEBOLD; MARIANO (1995). Dados completos: copiar da Semana 10.
- GARCIA; MEDEIROS; VASCONCELOS (2017). *International Journal of Forecasting*, v. 33, n. 3, p. 679–693.
- HARVEY; LEYBOURNE; NEWBOLD (1997). Dados completos: copiar da Semana 10.
- HOERL; KENNARD (1970). Dados completos: copiar da Semana 10.
- HOLM (1979). Dados completos: copiar da Semana 10.
- MEDEIROS et al. (2021). *Journal of Business & Economic Statistics*, v. 39, n. 1, p. 98–119.
- NEWEY; WEST (1987). Dados completos: copiar da Semana 10.
- GOULET COULOMBE et al. (2022). *Journal of Applied Econometrics*. Conteúdo citado: NÃO VERIFICADO.
- STOCK; WATSON (2007). *Journal of Money, Credit and Banking*. Conteúdo citado: NÃO VERIFICADO.
- MARCELLINO; STOCK; WATSON (2006). *Journal of Econometrics*. NÃO VERIFICADO.
