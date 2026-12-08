# Machine learning e previsão da inflação mensal brasileira com informação univariada: avaliação fora da amostra em múltiplos horizontes

Lucas Sanábio Mazzetti Ferreira

Faculdade de Economia, Universidade Federal de Juiz de Fora (UFJF). Artigo final da disciplina
ministrada pelo prof. Dr. Paulo César Coimbra Lisbôa.

## Resumo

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

## Abstract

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
brasileiros que encontram ganhos do ML trabalham em ambientes ricos em dados, com 501 séries
(ARAUJO; GAGLIANONE, 2022) (Seção 2). Aqui, todos os modelos recebem apenas a história do IPCA,
com as mesmas origens de previsão, os mesmos alvos e as mesmas regras de disponibilidade da
informação. O desenho compara classes de modelo com o mesmo conjunto de informação (só a
história do IPCA); em h > 1, a comparação também mistura previsão direta (ML) e iterada
(AR/SARIMA). Um resultado nulo bem demonstrado é, nesse desenho, um resultado.

A Etapa 2 (Semana 10) avaliou h = 1 com 156 previsões (alvos de 2013 a 2025): o ARIMA (AR
sazonal) teve o menor RMSE e o Random Forest o menor MAE, sem diferença significativa entre
ARIMA, Ridge e Random Forest. Esta etapa leva o mesmo experimento a cinco horizontes,
acrescenta referências simples e o SARIMA por máxima verossimilhança exata, compara janelas
expansiva e deslizante e fixa, antes de ver os resultados, o critério de decisão (DEC-016).

O texto segue assim: a Seção 2 revisa a literatura; a Seção 3 descreve os dados; a Seção 4,
o protocolo P3; a Seção 5 apresenta os resultados; a Seção 6 discute as condições em que o ML
tende ou não a ganhar; a Seção 7 conclui.

## 2 Revisão da literatura

**Evidência brasileira em ambientes ricos em dados.** Garcia, Medeiros e Vasconcelos (2017)
preveem o IPCA mensal em tempo real (jan/2003–dez/2015) com 93 preditores candidatos (59
macroeconômicos e 34 de previsões de especialistas), em horizontes de 1 a 12 meses com
previsão direta; a previsão de h = 1 é feita cinco dias antes da divulgação. Com janela móvel
de 9 anos e 48 previsões (jan/2012–dez/2015), avaliadas por RMSE, MAE, MCS e o teste de
Giacomini-White, os modelos tipo LASSO tiveram os menores erros em h = 1 e 2 (em h = 1, sem
diferença estatística do Focus), e o CSR, em h = 3 a 12. Araujo e Gaglianone (2022; 2023)
comparam 50 métodos, de ARMA, VAR e curva de Phillips a ridge, lasso, elastic net, Random
Forest, XGBoost, redes neurais, Focus e combinações, com 501 séries (167 variáveis × 3
defasagens), para o IPCA mensal e em 12 meses (jan/2004–ago/2021) e h = 1 a 18. Em janela
expansiva, com 92 previsões fora da amostra avaliadas por EQM e pelo teste de Diebold-Mariano
contra o ARMA, nenhum método é o melhor em todos os casos, e o ML supera os modelos
econométricos tradicionais em muitos casos.

**Evidência internacional.** A literatura internacional discute se o aprendizado de máquina
ajuda a prever a inflação em ambientes ricos em dados (MEDEIROS et al., 2021) e, de modo mais
geral, em séries macroeconômicas (GOULET COULOMBE et al., 2022). Stock e Watson (2007)
discutem por que a inflação dos EUA ficou mais difícil de prever. Marcellino, Stock e Watson
(2006) comparam previsões diretas e iteradas em vários passos com modelos AR; esse ponto
importa aqui porque, em h > 1, o Ridge e o RF usam previsão direta e o AR-sazonal e o SARIMA
usam previsão iterada.

**Onde aparecem os ganhos do ML.** Na evidência brasileira descrita acima, os ganhos do ML
aparecem com conjuntos de informação amplos (93 candidatos em Garcia, Medeiros e Vasconcelos,
2017; 501 séries em Araujo e Gaglianone, 2022), e mesmo nesse caso nenhum método é o melhor
em todos os casos (ARAUJO; GAGLIANONE, 2022). Este trabalho testa o caso complementar: o que
resta da vantagem do ML quando o conjunto de informação é só a série a prever.

**Inferência.** O teste de igual acurácia preditiva de Diebold e Mariano (1995), com a
correção de Harvey, Leybourne e Newbold (1997), a variância de Newey e West (1987) e o ajuste
de Holm (1979) para comparações múltiplas são as referências de método. Os modelos seguem
Hoerl e Kennard (1970), para a Ridge, Breiman (2001), para o Random Forest, e Box et al.
(2015), para ARIMA e SARIMA.

**Tabela 1 — Literatura comparada.**

| Estudo | Série e período | Preditores | Horizontes | Modelos | Desenho de avaliação | Resultado relatado |
|---|---|---|---|---|---|---|
| Garcia, Medeiros e Vasconcelos (2017) | IPCA mensal, jan/2003–dez/2015 | 93 candidatos (59 macroeconômicos + 34 de previsões de especialistas) | h = 1 a 12, previsão direta; h = 1 feita cinco dias antes da divulgação | AR e passeio aleatório; fatores; LASSO, adaLASSO; Random Forest; CSR; Focus | Tempo real; janela móvel de 9 anos; 48 previsões (jan/2012–dez/2015); RMSE, MAE, MCS, Giacomini-White | h = 1 e 2: modelos tipo LASSO com menores erros (em h = 1, sem diferença estatística do Focus); h = 3 a 12: CSR com menores erros |
| Araujo e Gaglianone (2022; 2023) | IPCA mensal e em 12 meses, jan/2004–ago/2021 | 501 séries (167 variáveis × 3 defasagens) | h = 1 a 18 | 50 métodos, incluindo ARMA, VAR, curva de Phillips, ridge, lasso, elastic net, RF, XGBoost, redes, Focus e combinações | Janela expansiva; 92 previsões fora da amostra; EQM, Diebold-Mariano contra ARMA | Nenhum método é o melhor em todos os casos; ML supera os modelos econométricos tradicionais em muitos casos |
| Presente estudo | IPCA mensal (SIDRA 1737), 2005–2025; alvos 2014–2025 (N = 144) | Só a história do IPCA (26 atributos) | h ∈ {1, 2, 3, 6, 12} | Ingênuo, média 12, sazonal, AR-sazonal, SARIMA, Ridge, RF | Pseudo-fora-da-amostra; janelas expansiva e deslizante (96); DM-HLN com Holm | Sem evidência de diferença entre ML e AR-sazonal pelo critério da DEC-016 nos 20 pares Ridge/RF × AR-sazonal (razões de RMSE de 1,009 a 1,087; p de Holm de 0,289 a 1,000) |

Fonte: Elaboração própria a partir de Garcia, Medeiros e Vasconcelos (2017) e Araujo e
Gaglianone (2022).

## 3 Dados

A série é a variação mensal do IPCA (IBGE/SIDRA, Tabela 1737, variável 63), em % ao mês,
de 2005-01 a 2025-12 (252 meses), lida de uma extração congelada em 17/10/2026
cuja integridade é conferida por SHA-256 em cada execução. A Figura 1 mostra a série, a
média móvel e o desvio-padrão móvel de 12 meses; a Figura 2, o padrão sazonal e as funções
de autocorrelação. As estatísticas descritivas (Tabela 2) são as da Semana 10 (`t01`).

**Tabela 2 — Estatísticas descritivas da variação mensal do IPCA (%).**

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

![Figura 1](../../results/figures/fig1_serie_volatilidade.png)

**Figura 2 — Sazonalidade, ACF e PACF do IPCA mensal (2005–2025).**

![Figura 2](../../results/figures/fig2_sazonalidade_acf_pacf.png)

## 4 Métodos: protocolo P3

O desenho do protocolo (DEC-013 a DEC-016) foi registrado em 25/11/2026, antes da execução,
em `docs/diario_decisoes.md`. Duas decisões complementares vieram depois, das revisões
independentes do código, também antes de ver os resultados: a DEC-018, registrada em
25/11/2026 na revisão do WP-02 (normalização do DM, pares degenerados e ajuste de Holm com
p-valores ausentes), e a DEC-019, registrada em 26/11/2026 na revisão do WP-04 (alcance da
janela deslizante nas revisões periódicas e calendário fixo do SARIMA).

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

**Modelos.** Ingênuo (último valor publicado), Média de 12 meses,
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
primeiro sub-treino de pelo menos 24 linhas. Na origem do primeiro alvo comum (2014-01), esse
primeiro sub-treino tem 27 linhas (janela expansiva) e 26 linhas (deslizante) em h = 12, para
26 atributos (Tabela 10, Seção 5.6). O Random Forest final tem 500 árvores e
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
identicamente nula ficam sem p-valor (DEC-018). O Holm primário controla o erro por célula (janela, h), com m = 2; um Holm global com m = 20 seria mais conservador e não muda o veredito. Os 20 pares usam os mesmos 144 alvos e não são evidências independentes.

**Critério de decisão (DEC-016, fixado antes dos resultados).** Diz-se que um modelo de ML
supera o AR-sazonal no horizonte h **somente se** (1) a razão de RMSE for menor que 1 **e**
(2) o p-valor do DM principal ajustado por Holm na família primária for menor que 0,05. Caso
contrário, a redação é "sem evidência de diferença". Se MAE e RMSE apontarem em direções
diferentes, relatam-se as duas métricas sem apontar superioridade. A mesma regra vale para "o
AR-sazonal supera o ML".

**Reprodutibilidade.** As previsões (`results/predictions/e3_previsoes.csv`, 10.080 linhas)
e as tabelas são geradas por scripts versionados e conferidas por `verificar_resultados.py`,
que recalcula métricas e testes DM sem usar o pacote do projeto. Código testado em Python
3.15.0.

## 5 Resultados

### 5.1 Acurácia no recorte completo (2014–2025)

As Tabelas 3 e 3b trazem o RMSE e o MAE de cada modelo na janela expansiva (entre parênteses, a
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

Fonte: `results/tables/e3_t01_metricas.csv`.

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
observado com as previsões do AR-sazonal e da Ridge em h = 1 e h = 6. A Ridge aparece porque a
regra de escolha da figura mostra o modelo de ML que supere o AR-sazonal pela DEC-016 e, se
nenhum o supera, a Ridge.

**Figura 3 — Razão RMSE/AR-sazonal por horizonte e janela (alvos 2014–2025).**

![Figura 3](../../results/figures/fig3_rmse_relativo_horizonte.png)

**Figura 4 — Observado × previsto, h = 1 e h = 6 (janela expansiva).**

![Figura 4](../../results/figures/fig4_observado_previsto_h1_h6.png)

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
pesos de Bartlett, 124%), conforme registrado em `docs/registro_uso_ia.md`. Pela DEC-016, só o teste principal decide; o caso é relatado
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

![Figura 5](../../results/figures/fig5_heatmap_rmse_subperiodos.png)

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

Fonte: `results/tables/e3_t01_metricas.csv`.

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
sinal nos quatro triênios; em h = 1, também, exceto em 2020–2022. Em geral, o
viés cresce em valor absoluto com o horizonte: nos 24 casos por triênio (janela, triênio,
modelo), ele é maior em h = 12 que em h = 1, mas cresce a cada horizonte (h = 1, 2, 3, 6 e
12) em apenas 14 deles. O maior em valor absoluto foi −0,275 p.p. (Ridge, janela deslizante,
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

![Figura 6](../../results/figures/fig6_extrapolacao_rf.png)

**AR-sazonal na mesma amostra do ML (`e3_t07`, sensibilidade opcional).** Estimado só com
dados a partir de 2005-12 (o primeiro mês-base do treino do ML), o AR-sazonal teve RMSE de
0,3356 em h = 1 na janela expansiva, contra 0,3355 do AR-sazonal oficial. Ridge e Random
Forest, comparados a ele, tiveram razões de RMSE de 1,009 e 1,012, com p de Holm de 1,000.
A diferença de amostra não altera a análise principal.

**Distribuição dos erros (Tabela 9, `e3_t10`).** Na janela expansiva, em h = 1, entre os três
modelos da Tabela 9 (AR-sazonal, Ridge e Random Forest), o Random Forest teve a menor mediana do erro absoluto (0,176 p.p., contra 0,216 do AR-sazonal e 0,210
da Ridge), mas o maior erro absoluto máximo (1,548 p.p., contra 1,309 e 1,381) e a maior
participação dos 5 maiores erros quadráticos no EQM (0,341, contra 0,320 e 0,318). Esse padrão
descreve a divergência entre MAE e RMSE do Random Forest em h = 1. Nos 70 grupos (janela, h,
modelo), os 5 maiores erros quadráticos, isto é, 5 dos 144 alvos, responderam por 0,194 a
0,355 da soma dos erros quadráticos.

**Tabela 9 — Distribuição do erro absoluto (p.p.) e peso dos 5 maiores erros, janela expansiva (N = 144).**

| Modelo | h | Mediana do erro abs. | Quantil 90% do erro abs. | Máximo do erro abs. | 5 maiores e² / soma de e² |
|---|---|---|---|---|---|
| AR-sazonal | 1 | 0,216 | 0,505 | 1,309 | 0,320 |
| AR-sazonal | 2 | 0,230 | 0,593 | 1,198 | 0,270 |
| AR-sazonal | 3 | 0,237 | 0,634 | 1,272 | 0,264 |
| AR-sazonal | 6 | 0,242 | 0,637 | 1,041 | 0,223 |
| AR-sazonal | 12 | 0,257 | 0,637 | 1,100 | 0,225 |
| Ridge | 1 | 0,210 | 0,535 | 1,381 | 0,318 |
| Ridge | 2 | 0,225 | 0,562 | 1,447 | 0,322 |
| Ridge | 3 | 0,215 | 0,579 | 1,535 | 0,311 |
| Ridge | 6 | 0,212 | 0,667 | 1,250 | 0,258 |
| Ridge | 12 | 0,272 | 0,655 | 1,132 | 0,207 |
| Random Forest | 1 | 0,176 | 0,538 | 1,548 | 0,341 |
| Random Forest | 2 | 0,221 | 0,621 | 1,411 | 0,317 |
| Random Forest | 3 | 0,221 | 0,650 | 1,458 | 0,280 |
| Random Forest | 6 | 0,232 | 0,678 | 1,292 | 0,266 |
| Random Forest | 12 | 0,241 | 0,678 | 1,172 | 0,216 |

Fonte: `results/tables/e3_t10_distribuicao_erros.csv`. Convenções: quantis pela interpolação
linear padrão do NumPy; a última coluna é uma fração de 0 a 1 (soma dos 5 maiores erros
quadráticos dividida pela soma de todos, igual à razão entre as médias, pois o N é o mesmo).

**Tamanho do treino e das dobras internas (Tabela 10, `e3_t08`).** No exemplo da origem
2013-07 com h = 6 (alvo 2014-01), o treino do ML vai de m(s) = 2005-12 a 2013-01 na janela
expansiva (86 linhas) e de 2006-07 a 2013-01 na deslizante (79 linhas); o último rótulo usado
é o de 2013-07, o próprio m(t). Para o mesmo alvo, em h = 12, o primeiro sub-treino da
validação interna tem 27 (expansiva) e 26 (deslizante) linhas para 26 atributos, cerca de
uma linha por atributo; em h = 1, tem 60 e 48.

**Tabela 10 — Treino do ML e primeiro sub-treino da validação interna, alvo 2014-01.**

| Janela | h | Origem m(t) | Primeiro m(s) | Último m(s) | Último rótulo | n de treino | Primeiro sub-treino | Sub-treino por atributo (26) |
|---|---|---|---|---|---|---|---|---|
| expansiva | 6 | 2013-07 | 2005-12 | 2013-01 | 2013-07 | 86 | 45 | 1,73 |
| expansiva | 1 | 2013-12 | 2005-12 | 2013-11 | 2013-12 | 96 | 60 | 2,31 |
| expansiva | 12 | 2013-01 | 2005-12 | 2012-01 | 2013-01 | 74 | 27 | 1,04 |
| deslizante96 | 6 | 2013-07 | 2006-07 | 2013-01 | 2013-07 | 79 | 38 | 1,46 |
| deslizante96 | 1 | 2013-12 | 2006-12 | 2013-11 | 2013-12 | 84 | 48 | 1,85 |
| deslizante96 | 12 | 2013-01 | 2006-01 | 2012-01 | 2013-01 | 73 | 26 | 1,00 |

Fonte: `results/tables/e3_t08_exemplo_origem_h6.csv`. Convenção: h = 1 e h = 12 usam a
origem do mesmo alvo do exemplo (2014-01, o primeiro alvo comum); o primeiro sub-treino é o
de `TimeSeriesSplit(3, test_size = 12, gap = h − 1)`, igual a n − 36 − (h − 1).

## 6 Discussão

**Resposta pela DEC-016.** Com apenas a história do IPCA, nenhum modelo de ML superou o
AR-sazonal em nenhum horizonte ou janela, e o AR-sazonal também não superou o ML: os 20 pares
primários ficaram "sem evidência de diferença". As estimativas pontuais favorecem o
AR-sazonal pelo RMSE (razões do ML de 1,009 a 1,087), mas a diferença não é estatisticamente
distinguível de zero com 144 alvos.

**Conjunto de informação.** O resultado é coerente com a leitura de que os ganhos do ML
relatados para o Brasil vêm acompanhados de muito mais informação (501 séries em Araujo e
Gaglianone, 2022; 93 preditores candidatos em Garcia, Medeiros e Vasconcelos, 2017). Este
trabalho não testa o caso multivariado, de modo que não permite atribuir esses ganhos à
informação adicional; mostra apenas que, sem ela, a flexibilidade do ML não produziu ganho
detectável sobre um autorregressivo sazonal.

**Horizonte.** Não houve horizonte em que Ridge ou Random Forest tivessem RMSE menor que o
AR-sazonal no recorte completo. As razões não crescem de forma monótona com h (Random Forest
na janela expansiva: 1,012, 1,034, 1,054, 1,087 e 1,027). Contra o Ingênuo, os ganhos
significativos de todos os modelos se concentram em h = 1 a 6.

**MAE × RMSE e episódios extremos.** O Random Forest teve o menor MAE em h = 1 nas duas
janelas, mas RMSE maior que o do AR-sazonal. Como o RMSE pesa mais os erros grandes, isso
indica erros maiores em poucos meses, o que a Tabela 9 mostra diretamente (maior erro máximo e
maior peso dos 5 maiores erros em h = 1). O diagnóstico de extrapolação aponta na mesma direção:
nos meses em que o observado saiu do intervalo de treino (deflação de 2017 e de 2020, picos
de 2015, 2020-12 e 2022-03 e a deflação de 2022-07), a desvantagem relativa do Random Forest
foi maior. Com 8 a 13 meses por (janela, h), a evidência é descritiva.

**Janela.** A janela deslizante de 96 meses aumentou o RMSE de todos os modelos estimados e
não mudou a conclusão.

**Sazonalidade (Tabela 11, `e3_t09`).** As 11 dummies mensais explicam 36,0% da variância da
série em 2005–2012 e 18,0% em 2013–2025 (16,8% em 2014–2025), contra um R² esperado sem
sazonalidade de 11,6%, 7,1% e 7,7%; o teste F com variância HAC(12) rejeita a ausência de
sazonalidade nos três recortes (p < 0,001). A queda do R² acompanha o aumento da variância
dentro do mês, de 0,036 para 0,129 %², enquanto a variância entre meses corrigida ficou entre
0,014 e 0,017 %². Descritivamente, a variância entre meses corrigida mudou pouco, e a
variância dentro do mês cresceu; a tabela não identifica a causa dessa mudança.

**Tabela 11 — Sazonalidade determinística da variação mensal do IPCA por recorte.**

| Medida | 2005-2012 | 2013-2025 | 2014-2025 |
|---|---|---|---|
| n (meses) | 96 | 156 | 144 |
| R² | 0,3598 | 0,1799 | 0,1679 |
| R² ajustado | 0,2759 | 0,1173 | 0,0986 |
| R² esperado sem sazonalidade | 0,1158 | 0,0710 | 0,0769 |
| F (HAC 12) | 8,64 | 7,11 | 5,88 |
| p | < 0,001 | < 0,001 | < 0,001 |
| Variância total (%²) | 0,0490 | 0,1449 | 0,1521 |
| Variância dentro do mês (%²) | 0,0359 | 0,1287 | 0,1380 |
| Variância entre meses, bruta (%²) | 0,0176 | 0,0261 | 0,0255 |
| Variância entre meses, corrigida (%²) | 0,0135 | 0,0170 | 0,0150 |
| Amplitude das médias mensais (%) | 0,424 | 0,568 | 0,585 |
| Amplitude das medianas mensais (%) | 0,455 | 0,610 | 0,630 |

Fonte: `results/tables/e3_t09_sazonalidade.csv`. MQO com constante e 11 dummies de mês
(janeiro como referência). Convenções: R² esperado sem sazonalidade = 11/(n − 1); variância
total = SQ_total/n; variância dentro do mês = SQ_dentro/(n − 12); variância entre meses bruta =
SQ_entre/n e corrigida = SQ_entre/n − 11 × (variância dentro do mês)/n.

**Viés pseudo-fora-da-amostra.** Dois mecanismos costumam separar uma avaliação
pseudo-fora-da-amostra de uma avaliação em tempo real. O primeiro, a revisão dos dados, não
atinge o IPCA: a política de revisão do IBGE classifica o IPCA como "Não revisar" (IBGE, 2015,
Quadro 2, p. 9), de modo que a série usada aqui coincide com a que estava publicada em cada
origem. O segundo permanece por desenho: o protocolo foi definido em 2026, depois de toda a
série 2005–2025 ter sido divulgada, e o autor já conhecia esse período, porque o projeto
anterior e a Etapa 2 (Semana 10) avaliaram modelos em 2013–2025. Esse conhecimento prévio pode
tornar otimista a avaliação de escolhas inspiradas no período, e a direção do efeito sobre a
comparação entre ML e AR-sazonal é indeterminada. O que limita o viés é que o desenho
(DEC-013 a DEC-016) e o critério de decisão foram fixados em 25/11/2026, antes de qualquer
resultado do protocolo P3.

**Limitações.**

- **Avaliação pseudo-fora-da-amostra:** o IPCA não é revisado (IBGE, 2015), mas o desenho foi
  feito depois de a série ser divulgada (ver acima).
- **Amostra curta:** 144 alvos por horizonte, com o triênio 2020–2022 concentrando os maiores
  erros; em h = 12, o primeiro sub-treino da validação interna tem cerca de uma linha por
  atributo (Tabela 10).
- **Comparações múltiplas:** controladas por Holm dentro de cada família e (janela, h), não
  entre horizontes nem entre janelas (Seção 4).
- **Sensibilidade dependente do estimador:** o p-valor da perda absoluta em Random Forest ×
  AR-sazonal (janela deslizante, h = 12) depende do estimador de variância (Seção 5.2).
- **Uma única semente** (42) no Random Forest.
- **Ambiente:** código testado em Python 3.15.0.

**Extensão em andamento (DEC-026).** Para testar diretamente o papel do conjunto de
informação, a extensão compara três conjuntos: G0 (só IPCA), G1 (+ Focus mensal do mês-alvo) e
G2 (+ Focus + Selic, câmbio, IBC-Br e EPU em transformação estacionária). Só entra informação
disponível até o dia 15 do mês seguinte a m(t). Os modelos são o ARX-sazonal (MQO), com a mesma
informação de G1 e G2, Ridge, LASSO e RF; a inferência usa Holm próprio da família "extensão",
e o veredito segue a DEC-016. O ARX-sazonal separa o ganho de informação do ganho de
flexibilidade do modelo. Nenhum dado da extensão foi baixado até esta versão.

**Quadro 1 — Desenho da extensão em andamento (Focus e variáveis exógenas).**

| Série | Conjuntos | Transformação | Disponibilidade na origem m(t) | Revisão |
|---|---|---|---|---|
| IPCA | G0, G1 e G2 | Variação mensal (%) | Até o dia 15 do mês seguinte a m(t) | não revisado (IBGE, 2015) |
| Focus mensal do mês-alvo | G1 e G2 (preditor e referência) | Expectativa mensal do mês-alvo | Até o dia 15 do mês seguinte a m(t) | fonte e defasagem documentadas antes de rodar (Fase EXT) |
| Selic | G2 | Variação ou diferença (nunca o nível bruto) | Até o dia 15 do mês seguinte a m(t) | fonte e defasagem documentadas antes de rodar (Fase EXT) |
| Câmbio | G2 | Variação ou diferença (nunca o nível bruto) | Até o dia 15 do mês seguinte a m(t) | fonte e defasagem documentadas antes de rodar (Fase EXT) |
| IBC-Br | G2 | Variação ou diferença (nunca o nível bruto) | Até o dia 15 do mês seguinte a m(t) | revisado, sem vintages (limitação declarada, DEC-026) |
| EPU | G2 | Variação ou diferença (nunca o nível bruto) | Até o dia 15 do mês seguinte a m(t) | fonte e defasagem documentadas antes de rodar (Fase EXT) |

Fonte: Elaboração própria (DEC-026). Modelos: ARX-sazonal (MQO), Ridge, LASSO e RF em G1 e G2.
Inferência: Holm próprio da família "extensão"; veredito pela DEC-016. Em h = 1, o Focus do
dia 15 funciona quase como um *nowcast* do mês-alvo, o que dá a G1 e G2 uma vantagem de
informação nesse horizonte (DEC-026).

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

O registro contínuo, com data, ferramenta, pacote de trabalho, finalidade, o que foi aceito, o que
foi rejeitado ou corrigido e a verificação feita, está em `docs/registro_uso_ia.md`. O Quadro 2
resume, por ferramenta, a etapa e o uso e o que o autor conferiu.

**Quadro 2 — Declaração de uso de inteligência artificial generativa.**

| Ferramenta | Etapa e uso | O que o autor conferiu |
|---|---|---|
| Gemini (Gem "Coordenador IMECD") | Etapa 3: revisão crítica do Plano de Conclusão v7 e sequência dos prompts para Claude Code, Codex e Antigravity | Cada crítica foi aceita ou rejeitada com justificativa (Seção 4 do plano); as evidências de cada pedido são as saídas literais dos comandos, coladas pelo autor |
| Gemini com Antigravity | Antes da Etapa 2: código do repositório anterior (V6); Etapa 3: estrutura inicial do repositório e do ambiente (registrada como "Antigravity / Codex") | Resultados do V6 não usados neste artigo; SHA-256 dos dados congelados, verificador e testes do ambiente |
| ChatGPT | Etapa 3: planejamento da etapa, revisão crítica do plano e prompt do painel | Críticas aceitas e rejeitadas com justificativa (Seção 4 do plano) |
| Claude (claude.ai) | Etapa 2: notebook da Semana 10; Etapa 3: auditoria, Plano de Conclusão v7 e especificação do projeto | Notebook da Semana 10 reexecutado no computador do autor com resultados idênticos; decisões metodológicas aprovadas pelo autor e registradas em `docs/diario_decisoes.md` |
| Claude Code (Claude Opus 5.5) | Etapa 3: implementação do protocolo P3, métricas e inferência, diagnósticos, figuras, painel, notebook da Etapa 3, estruturação deste texto e diagramação do DOCX e do PDF | Testes automáticos e verificador que recalcula métricas e testes sem o pacote do projeto, com as saídas literais em cada relatório |
| Codex | Etapa 3: revisões independentes do código e recálculo cruzado de métricas e testes | Pendências de cada revisão corrigidas e conferidas de novo antes da incorporação ao repositório |

Fonte: Elaboração própria a partir de `docs/registro_uso_ia.md`.

O uso foi crítico: as implementações foram conferidas por testes automáticos, por um verificador
que recalcula métricas e testes sem o pacote do projeto e por revisões cruzadas; as críticas
externas aceitas e rejeitadas estão justificadas em `docs/plano_conclusao_imecd.md`. As escolhas metodológicas,
pré-registradas em `docs/diario_decisoes.md`, e as conclusões são de responsabilidade do autor.

## Disponibilidade de código e dados

Código, dados congelados (com SHA-256), previsões, tabelas, figuras, notebook e painel estão no
repositório público do projeto: https://github.com/LucasMazzetti/imecd. Reprodução: `python verificar_resultados.py`; `python scripts\rodar_etapa3.py`;
`python scripts\gerar_tabelas_figuras.py`.

## Referências

- ARAUJO, G. S.; GAGLIANONE, W. P. **Machine learning methods for inflation forecasting in Brazil**: new contenders versus classical models. Brasília: Banco Central do Brasil, 2022. (Working Paper Series, n. 561). Disponível em: https://www.bcb.gov.br/pec/wps/ingl/wps561.pdf.
- ARAUJO, G. S.; GAGLIANONE, W. P. Machine learning methods for inflation forecasting in Brazil: new contenders versus classical models. **Latin American Journal of Central Banking**, v. 4, n. 2, 100087, 2023. DOI: 10.1016/j.latcb.2023.100087.
- BOX, G. E. P.; JENKINS, G. M.; REINSEL, G. C.; LJUNG, G. M. **Time series analysis**: forecasting and control. 5. ed. Hoboken: Wiley, 2015.
- BREIMAN, L. Random forests. **Machine Learning**, v. 45, n. 1, p. 5-32, 2001.
- DIEBOLD, F. X.; MARIANO, R. S. Comparing predictive accuracy. **Journal of Business & Economic Statistics**, v. 13, n. 3, p. 253-263, 1995.
- GARCIA, M. G. P.; MEDEIROS, M. C.; VASCONCELOS, G. F. R. Real-time inflation forecasting with high-dimensional models: the case of Brazil. **International Journal of Forecasting**, v. 33, n. 3, p. 679-693, 2017. DOI: 10.1016/j.ijforecast.2017.02.002.
- GOULET COULOMBE, P.; LEROUX, M.; STEVANOVIC, D.; SURPRENANT, S. How is machine learning useful for macroeconomic forecasting? **Journal of Applied Econometrics**, v. 37, n. 5, p. 920-964, 2022. DOI: 10.1002/jae.2910.
- HARVEY, D.; LEYBOURNE, S.; NEWBOLD, P. Testing the equality of prediction mean squared errors. **International Journal of Forecasting**, v. 13, n. 2, p. 281-291, 1997.
- HOERL, A. E.; KENNARD, R. W. Ridge regression: biased estimation for nonorthogonal problems. **Technometrics**, v. 12, n. 1, p. 55-67, 1970.
- HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of Statistics**, v. 6, n. 2, p. 65-70, 1979.
- IBGE. **Política de revisão de dados divulgados das operações estatísticas do IBGE**. Rio de Janeiro: IBGE, 2015. Disponível em: https://biblioteca.ibge.gov.br/visualizacao/livros/liv98008.pdf.
- IBGE. **Tabela 1737**: IPCA — série histórica com número-índice e variação mensal. Rio de Janeiro: IBGE, SIDRA. Disponível em: https://sidra.ibge.gov.br/tabela/1737. Acesso em: 17 out. 2026.
- MARCELLINO, M.; STOCK, J. H.; WATSON, M. W. A comparison of direct and iterated multistep AR methods for forecasting macroeconomic time series. **Journal of Econometrics**, v. 135, n. 1-2, p. 499-526, 2006. DOI: 10.1016/j.jeconom.2005.07.020.
- MEDEIROS, M. C.; VASCONCELOS, G. F. R.; VEIGA, Á.; ZILBERMAN, E. Forecasting inflation in a data-rich environment: the benefits of machine learning methods. **Journal of Business & Economic Statistics**, v. 39, n. 1, p. 98-119, 2021. DOI: 10.1080/07350015.2019.1637745.
- NEWEY, W. K.; WEST, K. D. A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. **Econometrica**, v. 55, n. 3, p. 703-708, 1987.
- STOCK, J. H.; WATSON, M. W. Why has U.S. inflation become harder to forecast? **Journal of Money, Credit and Banking**, v. 39, supl. 1, p. 3-33, 2007. DOI: 10.1111/j.1538-4616.2007.00014.x.
