# Arguição: perguntas prováveis e respostas curtas (WP-16)

> Base: Seção 11.2 do plano, com os itens marcados [ETAPA 3] preenchidos a partir dos CSVs do
> protocolo P3 (`results/tables/`, `results/predictions/`). Os números são conferidos por
> `tests/test_seminario.py`. Respostas a adaptar à fala do autor; nenhuma afirma causalidade
> nem declara vencedor fora da DEC-016.

1. **Por que o "ARIMA" é um AR com dummies?** A PACF tem pico dominante na defasagem 1, a
   série é estacionária em nível e a sazonalidade é determinística. Isso já se via só com
   2005–2012. O SARIMA por máxima verossimilhança exata entrou como robustez: no recorte
   completo, a razão de RMSE do SARIMA ao AR-sazonal ficou entre 0,988 e 1,032, e o teste DM
   AR-sazonal × SARIMA não foi significativo em nenhum horizonte nem janela (p de Holm ≥ 0,05).

2. **Por que o ML não ganhou?** Pela DEC-016, os 20 pares Ridge e Random Forest × AR-sazonal
   ficaram "sem evidência de diferença" (razões de RMSE de 1,009 a 1,087; p de Holm de 0,289 a
   1,000). O conjunto de informação é só a história do IPCA, com 74 a 96 exemplos de treino na
   primeira origem (h = 12 e h = 1, janela expansiva); a literatura com ganhos usa centenas de
   séries. Isso delimita a condição, mas não prova a causa.

3. **Como garantiu que não houve vazamento?** Origem pela publicação de m(t), regra
   m(s) + h ≤ m(t), validação interna com `gap = h − 1` e importância do Random Forest
   calculada só no treino, tudo com `assert` e testes; o verificador recalcula métricas e DM
   de forma independente.

4. **O que significa um p-valor como 0,768?** É o p-valor do DM principal do Random Forest
   contra o AR-sazonal em h = 1 (janela expansiva); depois do ajuste de Holm, fica em 1,000.
   A diferença não se distingue de ruído amostral, por isso não se declara vencedor (DEC-016).

5. **Por que corrigir por Holm?** Há várias comparações por horizonte e janela; sem correção,
   a chance de um falso positivo cresce.

6. **O Random Forest tem o menor MAE e um RMSE maior: contradição?** Não. Em h = 1 (janela
   expansiva), o MAE do Random Forest foi 0,2487, contra 0,2547 do AR-sazonal, e o RMSE foi
   0,3397, contra 0,3355. O RMSE pesa mais os erros grandes. No diagnóstico do WP-09, nos 8 a
   13 meses (de 144) em que o observado saiu do intervalo dos rótulos de treino, a razão de
   RMSE do Random Forest ao AR-sazonal ficou entre 1,020 e 1,193; nos demais, entre 0,954 e
   1,066. O padrão é compatível com a dificuldade das árvores de extrapolar, mas é descritivo.

7. **Por que "pseudo-fora-da-amostra"?** O período de avaliação já havia sido explorado na
   versão anterior do projeto; os algoritmos não veem o futuro, mas o pesquisador viu. Além
   disso, usa-se a série atual, sem as versões publicadas em cada data.

8. **Por que não usou o Focus?** Escopo recomendado pelo professor; o Focus fica como
   extensão, com alinhamento estrito de datas (DEC-017).

9. **Por que alvos de 2014 na Etapa 3 e de 2013 na Etapa 2?** Para que todos os horizontes
   enfrentem os mesmos meses e o ML tenha exemplos suficientes em h = 12 (74 contra 62); h = 1
   em 2013–2025 é mostrado como âncora, que reproduz a Semana 10 (RMSE de 0,3251 do
   AR-sazonal, 0,3253 da Ridge e 0,3288 do Random Forest).

10. **Como alguém reproduz?** Pelos comandos do README, com os hashes da base conferidos por
    `verificar_resultados.py`. Link do repositório público: **NÃO VERIFICADO** (a definir).
