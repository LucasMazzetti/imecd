# Previsão do IPCA Mensal: Machine Learning versus Modelos Estatísticos Fora da Amostra

**Autor:** Lucas Sanábio Mazzetti Ferreira (Faculdade de Economia — UFJF)  
**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (IMECD) — Prof. Dr. Paulo César Coimbra Lisbôa

## Objetivo e Pergunta de Pesquisa

Este repositório investiga de forma empírica e auditável a seguinte pergunta de pesquisa:

> **"Modelos de machine learning conseguem prever a inflação mensal brasileira com maior precisão do que modelos estatísticos tradicionais, quando avaliados fora da amostra?"**

O estudo avalia previsões para a variação mensal do IPCA (IBGE/SIDRA, Tabela 1737, variável 63, amostra 2005–2025) sob controle estrito contra vazamento temporal (*look-ahead bias*), comparando modelos de aprendizado de máquina (Ridge e Random Forest) a benchmarks estatísticos e econométricos univariados.

## Resultado de Referência (Etapa 2) e Estado Atual

- **Síntese da Etapa 2 ($h = 1$, 2013–2025, $N = 156$ origens):** Na avaliação com apenas a história univariada do IPCA em janela expansiva, o modelo econométrico `ARIMA(p,0,0)` com dummies sazonais obteve o menor RMSE (`0,3251 p.p.`), enquanto o `Random Forest` obteve o menor MAE (`0,2401 p.p.`), seguidos de perto pela regressão `Ridge` (RMSE `0,3253 p.p.`, MAE `0,2424 p.p.`). Pelo teste de Diebold-Mariano com correção HLN e ajuste de Holm, todos superam a referência ingênua ou dela se aproximam, mas **não há diferença estatisticamente significativa** entre `ARIMA`, `Ridge` e `Random Forest`.
- **Estado atual do projeto:**
  - **Etapa 2 (Semana 10):** Concluída e congelada em `notebooks/01_semana10_EDA_modelagem.ipynb` e `results/semana10/`.
  - **Etapa 3 (Semana 13):** Em construção sob o protocolo pré-registrado **P3** (`docs/plano_conclusao_imecd.md` e `DEC-013` a `DEC-017` em `docs/diario_decisoes.md`), expandindo a análise para $h \in \{1, 2, 3, 6, 12\}$, janelas expansiva e deslizante ($W = 96$) e robustez com `SARIMA` por máxima verossimilhança exata.

## Reprodução em 3 Comandos (PowerShell)

No Windows PowerShell, a partir da raiz do repositório:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt
python verificar_resultados.py
python scripts\rodar_etapa3.py; python scripts\gerar_tabelas_figuras.py
```

Para executar a suíte de testes automatizados:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Declaração de Uso de IA Generativa

Em conformidade com as exigências do plano de curso da disciplina IMECD, ferramentas de Inteligência Artificial generativa (ChatGPT, Google Gemini / Antigravity, Claude e OpenAI Codex) foram utilizadas como apoio para planejamento, revisão crítica de código, estruturação de testes automatizados e verificação de reprodutibilidade.

- O registro contínuo e detalhado por pacote de trabalho (data, ferramenta, finalidade, o que foi aceito, o que foi rejeitado/corrigido e como foi verificado) encontra-se em [`docs/registro_uso_ia.md`](docs/registro_uso_ia.md).
- Todas as decisões metodológicas, execuções empíricas, conferências de integridade SHA-256 e interpretações econômicas são de responsabilidade do autor.
