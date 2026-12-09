# Previsão do IPCA Mensal: Machine Learning versus Modelos Estatísticos Fora da Amostra

**Autor:** Lucas Sanábio Mazzetti Ferreira (Faculdade de Economia — UFJF)  
**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (IMECD) — Prof. Dr. Paulo César Coimbra Lisbôa

## Entrega da Etapa 3

- **Artigo (PDF, padrão ABNT):** [`article/entrega_etapa3/artigo_etapa3.pdf`](article/entrega_etapa3/artigo_etapa3.pdf); versão editável em [`artigo_etapa3.docx`](article/entrega_etapa3/artigo_etapa3.docx).
- **Fonte única do texto:** [`article/entrega_etapa3/artigo_etapa3.md`](article/entrega_etapa3/artigo_etapa3.md); o DOCX e o PDF são gerados dela por `python scripts\gerar_entrega_etapa3.py`.
- **Notebooks:** [`notebooks/03_reproducao_do_autor.ipynb`](notebooks/03_reproducao_do_autor.ipynb) (reprodução manual do autor: RMSE recalculado à mão), [`notebooks/02_etapa3_robustez.ipynb`](notebooks/02_etapa3_robustez.ipynb) (leitura dos resultados da Etapa 3) e [`notebooks/01_semana10_EDA_modelagem.ipynb`](notebooks/01_semana10_EDA_modelagem.ipynb) (Etapa 2, congelado).
- **Dados:** [`data/raw/`](data/raw/), extração congelada da Tabela 1737 do SIDRA (17/10/2026), com SHA-256 em [`data/raw/SHA256SUMS.txt`](data/raw/SHA256SUMS.txt).
- **Resultados:** pasta [`results/`](results/), com previsões em [`results/predictions/`](results/predictions/), tabelas em [`results/tables/`](results/tables/) e figuras em [`results/figures/`](results/figures/).
- **Decisões pré-registradas:** [`docs/diario_decisoes.md`](docs/diario_decisoes.md).
- **Reprodução:** os 3 comandos da seção [Reprodução em 3 Comandos](#reprodução-em-3-comandos-powershell).
- **Uso de IA generativa:** seção [Declaração de Uso de IA Generativa](#declaração-de-uso-de-ia-generativa) e registro detalhado em [`docs/registro_uso_ia.md`](docs/registro_uso_ia.md).
- **Repositório público:** https://github.com/LucasMazzetti/imecd.

## Objetivo e Pergunta de Pesquisa

Este repositório investiga de forma empírica e auditável a seguinte pergunta de pesquisa:

> **"Modelos de machine learning conseguem prever a inflação mensal brasileira com maior precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?"**

O estudo avalia previsões para a variação mensal do IPCA (IBGE/SIDRA, Tabela 1737, variável 63, amostra 2005–2025) sob controle estrito contra vazamento temporal (*look-ahead bias*). Todos os modelos recebem **só a história do IPCA**: o experimento mede quanto a flexibilidade do machine learning acrescenta sem informação adicional.

## Resultado

- **Etapa 3 (protocolo P3 pré-registrado; alvos 2014-01 a 2025-12, N = 144; h ∈ {1, 2, 3, 6, 12}; janelas expansiva e deslizante de 96 meses; 7 modelos):** pelo critério fixado antes dos resultados (DEC-016: razão RMSE < 1 **e** p-valor Diebold-Mariano/HLN ajustado por Holm < 0,05), **nos 20 pares que comparam Ridge e Random Forest com o AR-sazonal não há evidência de diferença**. As razões de RMSE da Ridge e do Random Forest ao AR-sazonal ficaram entre 1,009 e 1,087, e os p-valores de Holm entre 0,289 e 1,000.
- **Etapa 2 (Semana 10; h = 1, alvos 2013–2025, N = 156):** o AR-sazonal (`ARIMA(p,0,0)` com dummies) teve o menor RMSE (0,3251 p.p.) e o Random Forest o menor MAE (0,2401 p.p.), sem diferença significativa entre AR-sazonal, Ridge e Random Forest. A Etapa 3 reproduz esses números na âncora h = 1.
- Fontes: `results/tables/e3_t01_metricas.csv` e `results/tables/e3_t02_dm.csv` (Etapa 3) e `results/semana10/` (Etapa 2, congelado). Os números deste README são conferidos por `tests/test_encerramento.py`.

## Reprodução em 3 Comandos (PowerShell)

No Windows PowerShell, a partir da raiz de um clone do repositório:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt
python verificar_resultados.py
python scripts\rodar_etapa3.py; python scripts\gerar_tabelas_figuras.py
```

O segundo comando confere os hashes da base congelada e recalcula métricas e testes DM de forma independente (deve terminar com `TUDO CONFERE`). O terceiro reexecuta todo o protocolo P3 (as duas janelas, os 5 horizontes, os 7 modelos e a âncora; sem cache, cerca de 35 minutos para as previsões e 10 para tabelas, diagnósticos e figuras) e regrava `results/`. Ao fim da janela expansiva aparece um `[aviso]` de combinações da janela deslizante ainda ausentes; ele é resolvido na passagem seguinte, que completa as 10.080 previsões.

Esses 3 comandos foram executados numa pasta nova, sem `.venv` nem cache, com Python 3.15.0 (27/11/2026): `TUDO CONFERE` antes e depois de regerar, e previsões, tabelas e figuras regeneradas idênticas byte a byte às versionadas (só o log de execução difere, nos tempos).

Outros comandos úteis:

```powershell
python -m pytest -q                        # suíte de testes (cerca de 20 minutos)
python scripts\exportar_painel.py          # atualiza o painel em docs/ (Observatório de Inflação e Renda)
python scripts\montar_tabelas_rascunho.py  # sincroniza as tabelas do rascunho e do artigo final
python scripts\paginar_artigo.py           # prévia ABNT do artigo e contagem de páginas
python scripts\gerar_entrega_etapa3.py     # DOCX e PDF da entrega da Etapa 3 a partir da fonte .md
python scripts\gerar_seminario.py          # slides, PDF de reserva do painel e conferência dos ensaios
python scripts\conferir_encerramento.py    # pendências para a release final (WP-17)
```

## Estrutura

- `data/raw/`: extração congelada do SIDRA (SHA-256 em `SHA256SUMS.txt`).
- `src/imecd/`: dados, atributos, protocolo, benchmarks, econometria, ML, inferência, avaliação e figuras.
- `results/`: previsões (`predictions/`), tabelas (`tables/`), figuras (`figures/`) e a entrega congelada da Semana 10 (`semana10/`).
- `notebooks/`: Semana 10 (congelado), `02_etapa3_robustez.ipynb` (leitura da Etapa 3) e `03_reproducao_do_autor.ipynb` (reprodução manual do autor: RMSE recalculado à mão).
- `docs/`: painel Observatório de Inflação e Renda (`index.html`; nome definido em `NOME_SITE`, `scripts/exportar_painel.py`), plano, diário de decisões e registro de uso de IA.

Painel: abrir docs\index.html

**Como abrir o painel:** dê dois cliques em `docs/index.html` (abre no navegador, funciona sem internet; tecla P liga o modo apresentação; tecla S liga o modo seminário, que percorre as telas citadas no roteiro do seminário). Depois de publicar o repositório, o mesmo painel pode ser servido pelo GitHub Pages a partir da pasta `docs/` (Settings → Pages → branch principal, pasta `/docs`).
- `article/`: rascunho, artigo final (versão de trabalho), literatura comparada, revisão por pares e seminário; `article/entrega_etapa3/artigo_etapa3.md` é a fonte única da entrega da Etapa 3 (DOCX e PDF gerados por `scripts\gerar_entrega_etapa3.py`).

## Situação da Entrega Final

A release final (`git tag v1.0-final`, WP-17) ainda **não** foi criada, porque dependem de ação do autor:

- **WP-14:** entrega do rascunho e registro dos comentários da revisão por pares (`article/revisao_pares.md`);
- **WP-15:** redação final do artigo e conferência das referências na fonte (itens NÃO VERIFICADO em `article/artigo_final.md`; `article/checklist_wp15.md`);
- **WP-16:** dois ensaios cronometrados abaixo de 10 minutos (`article/seminario/ensaios.md`).

Link do repositório público: https://github.com/LucasMazzetti/imecd. A lista atualizada é impressa por `scripts\conferir_encerramento.py`.

## Declaração de Uso de IA Generativa

Em conformidade com o plano de curso da disciplina IMECD, foram usadas ferramentas de IA generativa, registradas por pacote de trabalho em [`docs/registro_uso_ia.md`](docs/registro_uso_ia.md) (data, ferramenta, finalidade, o que foi aceito, o que foi rejeitado ou corrigido e como foi verificado):

- **Claude Code:** implementação do núcleo econométrico e de ML, executor, métricas e inferência, diagnósticos, figuras, painel, notebook da Etapa 3 e estruturação do texto do artigo e do seminário;
- **Codex:** revisões independentes do código e recálculo cruzado de métricas e testes;
- **Antigravity:** estrutura inicial do repositório e do ambiente;
- **ChatGPT e Gemini:** revisões críticas do plano de conclusão (Seção 4 do plano).

O uso foi crítico: as implementações foram conferidas por testes automáticos, por um verificador independente e por revisões cruzadas. Todas as decisões metodológicas (pré-registradas em `docs/diario_decisoes.md`), conferências e interpretações econômicas são de responsabilidade do autor.
