# Literatura comparada: base da revisão bibliográfica (WP-12)

> **Situação deste documento:** estrutura de trabalho. As células da Tabela 2 trazem
> **somente** o que está escrito na Seção 9.4 de `docs/plano_conclusao_imecd.md`. Tudo
> que a Seção 9.4 não declara está marcado como **NÃO VERIFICADO**. Nada deste arquivo
> vai para o artigo sem conferência na fonte original (passo 1 do WP-12). Não há DOI nem
> link aqui: nenhum foi conferido nesta etapa.

## 1. A lacuna apontada pelo professor

Na avaliação da Etapa 1 (Seção 2.3 do plano), a proposta perdeu nota na literatura (4,0/5).
O professor pediu duas coisas:

1. aprofundar os resultados já obtidos na **previsão da inflação brasileira**;
2. discutir **em que condições o machine learning supera os métodos tradicionais**.

A resposta do artigo se apoia na tese do **conjunto de informação** (Seções 1 e 9.1 do
plano). Os estudos brasileiros que encontram ganhos do ML trabalham em **ambientes ricos em
dados**, com centenas de séries. A Seção 9.4 registra 501 séries em Araujo e Gaglianone
(2023) e, para os EUA, mais de 500 preditores em Medeiros et al. (2021). Este trabalho faz
o experimento oposto: todos os modelos recebem **só a história do IPCA**, com as mesmas
origens, os mesmos alvos e as mesmas regras de disponibilidade. Mede-se, assim, quanto a
flexibilidade do ML acrescenta quando não há informação adicional, e como isso muda com o
horizonte (h = 1, 2, 3, 6 e 12) e com a janela (expansiva ou deslizante de 96 meses).

A comparação com a literatura deve, portanto, separar duas fontes de ganho:

- o **conjunto de informação** (quantos e quais preditores o modelo recebe);
- a **classe de modelo** (linear regularizado, árvores ou econométrico univariado).

O plano registra que "um resultado nulo bem demonstrado é um resultado" (Seção 9.1). A
redação da revisão não deve antecipar o resultado da Etapa 3 e segue a DEC-016.

## 2. Tabela 2: literatura comparada (rascunho)

Legenda: **NV** = NÃO VERIFICADO (não consta na Seção 9.4; conferir na fonte original).

| Estudo | País/série | Nº de preditores | Horizontes | Modelos | Desenho de avaliação | Quando o ML venceu | Relação com este trabalho |
|---|---|---|---|---|---|---|---|
| Garcia, Medeiros e Vasconcelos (2017), *International Journal of Forecasting*, v. 33, n. 3, p. 679–693 | Brasil; inflação brasileira em tempo real | NV (o plano diz só "ambiente rico em dados") | NV | NV (o plano cita as previsões Focus como referência e como regressor) | Tempo real; Focus como referência (demais detalhes NV) | NV | Exemplo brasileiro de ambiente rico em dados, o contraponto do desenho univariado deste trabalho |
| Araujo e Gaglianone (2023), *Latin American Journal of Central Banking*, v. 4, n. 2, 100087 | Brasil (série de inflação: NV) | 501 séries | Vários horizontes (quais: NV) | 50 métodos (lista: NV) | NV | Nenhum modelo foi universalmente melhor | Evidência brasileira de que o desempenho depende do caso; contraponto de 501 séries contra só a história do IPCA |
| Medeiros et al. (2021), *Journal of Business & Economic Statistics*, v. 39, n. 1, p. 98–119 | EUA (série: NV) | Mais de 500 | NV | NV | NV | NV | Referência de **método**, não evidência sobre o IPCA |
| Stock e Watson (2007), *Journal of Money, Credit and Banking* (volume e páginas: NV) | NV | NV | NV | NV | NV | NV | NV (definir após a leitura) |
| Goulet Coulombe et al. (2022), *Journal of Applied Econometrics* (volume e páginas: NV) | NV | NV | NV | NV | NV | NV | NV (definir após a leitura) |
| **Este trabalho** (Etapa 3, protocolo P3) | Brasil; IPCA mensal, IBGE/SIDRA Tabela 1737, 2005-01 a 2025-12 | Só a história do IPCA: 26 atributos (`lag_1`…`lag_12`, médias móveis de 3, 6 e 12 meses e 11 dummies do mês-alvo) | 1, 2, 3, 6 e 12 meses | Ingênuo, média de 12 meses, sazonal, AR-sazonal, SARIMA (MV exata), Ridge e Random Forest | Pseudo-fora-da-amostra, alvos de 2014-01 a 2025-12 (N = 144), janelas expansiva e deslizante de 96 meses; DM-HLN com Holm (DEC-013 a DEC-016) | Pela DEC-016, nenhum dos 20 pares Ridge/RF × AR-sazonal mostrou evidência de diferença (`e3_t02_dm.csv`, WP-08) | Contraponto univariado |

A linha deste trabalho vem do próprio projeto (Seções 6.1 a 6.4, DEC-013 a DEC-016 e
`results/tables/e3_t02_dm.csv`), não da literatura.

### 2.1 Referências de método (fora da Tabela 2)

A Seção 9.4 lista como **já verificadas na Semana 10** as referências de método abaixo. Elas
sustentam a seção de Métodos, não a comparação de resultados. Os dados bibliográficos
completos (título, periódico, volume, páginas e DOI) não constam no plano e devem ser
copiados da lista de referências da Semana 10, já conferida, e não redigidos de memória.

- Diebold e Mariano (1995): teste de igual acurácia preditiva.
- Harvey, Leybourne e Newbold (1997): correção HLN do teste DM.
- Newey e West (1987): variância HAC.
- Holm (1979): ajuste para comparações múltiplas.
- Hoerl e Kennard (1970): regressão Ridge.
- Breiman (2001): Random Forest.
- Box et al. (2015): modelos ARIMA/SARIMA.
- Dickey e Fuller (1979): teste de raiz unitária (ADF).
- Kwiatkowski et al. (1992): teste de estacionariedade (KPSS).

## 3. Itens NÃO VERIFICADOS: pendentes de conferência de fonte original, DOI ou link

| Item | Uso pretendido (Seção 9.4) | Situação |
|---|---|---|
| Marcellino, Stock e Watson (2006), *Journal of Econometrics* | Previsão direta × iterada (o ML deste trabalho é direto; o AR-sazonal e o SARIMA, iterados) | **NÃO VERIFICADO**: pendente de conferência de fonte original, DOI ou link |
| Hyndman e Athanasopoulos, *Forecasting: principles and practice* | Referência geral de previsão (citada no notebook da Semana 10); edição e ano: NV | **NÃO VERIFICADO**: pendente de conferência de fonte original, DOI ou link |
| Carvalho e Lameiras (2017) | Indicador Ipea de inflação por faixa de renda; citar **só se a extensão E3 entrar** (DEC-017) | **NÃO VERIFICADO**: pendente de conferência de fonte original, DOI ou link |
| Outros estudos brasileiros com ML para o IPCA | Ampliar a evidência brasileira (passo 3 do WP-12) | **NÃO VERIFICADO**: nenhum identificado nesta etapa; cada inclusão exige DOI ou link verificado |

Mesmo os cinco estudos da Tabela 2 marcados como "já verificados na Semana 10" têm células
NV. A verificação da Semana 10 confirmou a existência e os dados de publicação, mas não o
detalhamento por coluna que a Tabela 2 exige.

## 4. Checklist para Lucas (antes do WP-15)

Para **cada** estudo da Tabela 2 e da Seção 3, na fonte original:

- [ ] Abrir o PDF ou a página do periódico e anotar DOI ou link estável.
- [ ] Confirmar autores, ano, título, periódico, volume, número e páginas (NBR 6023).
- [ ] Preencher, com página de referência, as colunas: país/série, número de preditores,
      horizontes, modelos, desenho de avaliação e quando o ML venceu.
- [ ] Substituir cada **NV** pelo dado conferido ou retirar o estudo da tabela.
- [ ] Escrever a coluna "Relação com este trabalho" em uma frase, ligada à tese do
      conjunto de informação.
- [ ] Incluir estudos brasileiros novos só com DOI ou link verificado (passo 3 do WP-12).
- [ ] Conferir o critério de aceite do WP-12: pelo menos 8 referências no artigo, com
      pelo menos 3 internacionais de periódico, e nenhuma sem verificação.
- [ ] Copiar os dados das referências de método da lista já conferida da Semana 10.
- [ ] Decidir sobre Carvalho e Lameiras (2017) só depois da decisão sobre a extensão E3
      (DEC-017).
