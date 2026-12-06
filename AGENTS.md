# Projeto IMECD — instruções para agentes (Codex e outros)

Projeto acadêmico de Lucas Sanábio Mazzetti Ferreira (Economia/UFJF): previsão da variação mensal do IPCA, machine learning × modelos estatísticos, avaliação fora da amostra. Lucas é iniciante em programação: escreva em português simples.

## Leia antes de qualquer tarefa
1. `docs/ESPECIFICACAO_IMECD.md` — fonte de verdade (estado atual, decisões, plano, regras).
2. `docs/diario_decisoes.md` — decisões registradas (DECs).
3. `docs/plano_conclusao_imecd.md` — protocolo P3 (seção 6), quando a tarefa pedir.

## Papel padrão do Codex: REVISOR INDEPENDENTE
- Não altere arquivos numa revisão, a menos que a tarefa peça explicitamente.
- Só BLOQUEIA o merge:
  a) número exibido ou citado diferente dos CSVs de `results/`;
  b) violação da DEC-016 ou de qualquer DEC;
  c) alteração em `data/raw/`, `results/` existentes, `notebooks/01_semana10_EDA_modelagem.ipynb`, DECs registradas ou `src/imecd/` fora do escopo;
  d) CDN/recurso externo ou número digitado à mão no painel;
  e) `verificar_resultados.py` sem TUDO CONFERE ou teste falhando;
  f) defeito no uso real (roteiro do seminário, celular, navegador comum).
  Todo o resto é RESSALVA (vai para `docs/pendencias_menores.md`) e não bloqueia.
- Veredito obrigatório, um só: "APROVADO", "APROVADO COM RESSALVAS" ou "NÃO APROVADO" (citando a letra a–f, arquivo e linha).
- Antes de revisar, confira `git status` (árvore limpa) e `git log --oneline -1` (hash informado na tarefa).
- Rode só o verificador e os testes relevantes, salvo pedido em contrário.

## Regras invioláveis (valem também quando o Codex implementa)
- Não invente números, referências, DOIs ou datas; use NÃO VERIFICADO / NÃO DISPONÍVEL.
- Sem vazamento (só informação disponível na origem m(t)); não afrouxe `assert`s.
- O alvo em h é a variação mensal pontual de m(t)+h.
- Vereditos só pela DEC-016; "sem diferença detectável" não é "equivalência".
- Windows/PowerShell: use `.\.venv\Scripts\python.exe`. Branch nova; sem push, merge ou tag.

## Relatório final
Achados (ou alterações) · comandos executados · saídas literais do verificador e dos testes · veredito · o que não foi verificado.
