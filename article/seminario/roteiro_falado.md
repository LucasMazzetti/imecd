# Roteiro falado do seminário (WP-16)

> Rascunho para o autor adaptar à própria fala. Cada bloco segue a Seção 11.1 do plano
> (10 minutos + 5 de arguição). A duração estimada é calculada por
> `scripts/gerar_seminario.py` a partir do número de palavras, com a premissa ajustável de
> 130 palavras por minuto; **só os ensaios cronometrados** (`article/seminario/ensaios.md`)
> valem para o critério de aceite. Os números citados vêm dos CSVs de `results/` e são
> conferidos por `tests/test_seminario.py`.

## [0:00–1:00] Pergunta e contraponto (slides 1 e 2)

A pergunta deste trabalho foi formulada pelo professor: modelos de machine learning
conseguem prever a inflação mensal brasileira com mais precisão do que modelos estatísticos
tradicionais, quando avaliados fora da amostra? A literatura brasileira que encontra ganhos
do machine learning trabalha com muita informação: Araujo e Gaglianone, por exemplo,
comparam cinquenta métodos com 501 séries. Aqui eu faço o experimento oposto. Todos os
modelos recebem só a história do IPCA. Assim, consigo medir quanto a flexibilidade do
machine learning acrescenta quando não há informação adicional.

## [1:00–3:00] Dados e protocolo (slide 3 e painel, seção "Como uma previsão é feita")

Os dados são o IPCA mensal do IBGE, tabela 1737 do SIDRA, de janeiro de 2005 a dezembro de
2025, numa extração congelada cuja integridade é conferida por hash a cada execução. O
protocolo, que chamo de P3, foi registrado antes de rodar qualquer modelo. A origem de cada
previsão é o mês m(t) cujo IPCA já foi publicado. O modelo prevê o mês m(t) mais h, com h
igual a 1, 2, 3, 6 e 12 meses. Todos os horizontes enfrentam os mesmos 144 meses-alvo, de
janeiro de 2014 a dezembro de 2025. A regra central contra vazamento é esta: uma linha de
treino com mês-base m(s) só entra se m(s) mais h for menor ou igual a m(t). No painel, eu
escolho uma origem e mostro o último mês conhecido, o alvo e o tamanho do treino de cada
modelo. Comparo sete modelos: três referências simples, o AR-sazonal da Etapa 2, o SARIMA
por máxima verossimilhança exata, a Ridge e o Random Forest. E uso duas janelas: a
expansiva, com todo o histórico, e a deslizante, com os últimos 96 meses.

## [3:00–7:00] Resultados (slides 4 a 6 e painel, seções "Placar", "Previsões" e "As diferenças são significativas?")

Começo pela regra de decisão, fixada antes dos resultados. Um modelo de machine learning só
supera o AR-sazonal se tiver razão de RMSE menor que 1 e, ao mesmo tempo, p-valor de
Diebold-Mariano ajustado por Holm menor que 5%. O resultado é direto. Nos 20 pares que
comparam Ridge e Random Forest com o AR-sazonal, cinco horizontes nas duas janelas, não há
evidência de diferença. As razões de RMSE da Ridge e do Random Forest ficaram entre 1,009 e
1,087, e os p-valores de Holm entre 0,289 e 1,000. Ou seja, pontualmente o AR-sazonal erra
um pouco menos, mas a diferença não se distingue de ruído com 144 meses.

Contra o ingênuo é diferente: os modelos estimados têm perdas significativamente menores
em vários horizontes de 1 a 6 meses. Na janela deslizante, todos os modelos estimados
tiveram RMSE maior que na expansiva, sem mudar a conclusão.

Por subperíodo, o triênio 2020 a 2022 concentra os maiores erros de todos os modelos. O
caso mais extremo é julho de 2022, quando o IPCA foi de menos 0,68%. Em h igual a 1, todos os
modelos previram inflação positiva: o AR-sazonal errou por 1,31 ponto percentual, a Ridge
por 1,38 e o Random Forest por 1,55.

## [7:00–9:00] Interpretação (slides 7 e 8)

O que isso diz sobre o conjunto de informação? Com só a história do IPCA, a flexibilidade do
machine learning não produziu ganho detectável sobre um autorregressivo sazonal. Isso não
prova que os ganhos da literatura vêm da informação adicional, porque eu não testei o caso
multivariado, mas delimita a condição.

Há um detalhe que vale explicar. O Random Forest teve o menor MAE em h igual a 1, mas RMSE
maior que o do AR-sazonal. Como o RMSE pesa mais os erros grandes, isso indica erros maiores
em poucos meses. Um diagnóstico ajuda a entender: uma árvore de regressão não prevê fora do
intervalo dos rótulos de treino. Nos poucos meses em que o observado saiu desse intervalo,
entre 8 e 13 de 144, a razão de RMSE do Random Forest ao AR-sazonal ficou entre 1,020 e
1,193; nos demais, entre 0,954 e 1,066. É um padrão compatível com essa explicação, mas
descritivo, com poucos meses e sem teste formal.

## [9:00–10:00] Limitações, reprodutibilidade e trabalho futuro (slide 9)

As limitações principais são três. A avaliação é pseudo-fora-da-amostra, porque usa a série
atual, sem as versões publicadas em cada data. A amostra tem 144 meses por horizonte. E o
ajuste de Holm é feito dentro de cada horizonte e janela. Tudo é reprodutível: o repositório
tem os dados congelados, os testes e um verificador que recalcula métricas e testes de forma
independente. Como trabalho futuro, ficam as expectativas do Focus, variáveis
macroeconômicas disponíveis na data da previsão e a inflação por faixa de renda, que
permitiriam testar diretamente o papel do conjunto de informação. Obrigado.
