# Projeto IMECD — instruções para o Claude Code (executor)

Projeto acadêmico de Lucas Sanábio Mazzetti Ferreira (Economia/UFJF): previsão da variação mensal do IPCA, machine learning × modelos estatísticos, avaliação fora da amostra. Lucas é iniciante em programação: explique em português, de forma simples, o que fez e por quê.

## Leia antes de qualquer tarefa
1. `docs/ESPECIFICACAO_IMECD.md` — fonte de verdade (estado atual, decisões, plano, regras).
2. `docs/diario_decisoes.md` — decisões registradas (DECs). Nunca altere uma DEC existente.
3. `docs/plano_conclusao_imecd.md` — protocolo P3 (seção 6) e regras do artigo (seção 9), quando a tarefa pedir.

## Regras invioláveis
- Não invente números, resultados, referências, DOIs, datas ou caminhos. Se não puder verificar, escreva NÃO VERIFICADO ou NÃO DISPONÍVEL e pare naquele ponto.
- Arquivos protegidos (não altere sem autorização explícita da tarefa): `data/raw/`, `results/` existentes, `notebooks/01_semana10_EDA_modelagem.ipynb`, DECs já registradas, `src/imecd/` fora do escopo pedido.
- Dados novos só em pastas próprias (`data/raw_extensao/`) com SHA-256.
- Sem vazamento: só informação disponível na origem m(t); mantenha e acrescente `assert`s; nunca afrouxe ou remova um `assert` para o código passar.
- O alvo em h é a variação mensal pontual do mês m(t)+h (não a acumulada).
- Vereditos só pela DEC-016 (razão RMSE < 1 E p de Holm < 0,05); fora disso, "sem evidência de diferença". Sem "vence", "melhor modelo" ou causalidade.
- Painel: nenhum número digitado à mão (tudo via `scripts/exportar_painel.py` → `docs/dados.js`); sem CDN ou recurso externo.
- Toda função nova: docstring em português e pelo menos um teste em `tests/`.
- Trabalhe numa branch nova. Não faça push, merge nem tag.

## Ambiente (Windows, PowerShell)
- Use `.\.venv\Scripts\python.exe` (nunca `python` solto).
- Durante correções, rode só os testes relevantes + `verificar_resultados.py`. A suíte completa (`-m pytest -q`, ~20 min) só quando a tarefa pedir ou antes de merge.

## Relatório final obrigatório
Arquivos criados/alterados · comandos executados · saídas literais (últimas linhas) do `verificar_resultados.py` e dos testes · decisões tomadas · o que NÃO foi feito · comandos git prontos para Lucas revisar e commitar.
Se a tarefa for uma REVISÃO de código que você mesmo escreveu, pare e avise: revisões são do Codex.
