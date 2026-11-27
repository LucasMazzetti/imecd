# WP-15 — Situação do artigo final (checklist da Seção 14.2)

> Estado em 2026-11-26. **O WP-15 não está concluído:** o critério de aceite exige o checklist
> da Seção 14.2 completo, e três itens dependem do autor ou de verificação externa (redação
> final, literatura conferida e link do repositório). Nada abaixo foi marcado como feito sem
> evidência no repositório.

Arquivo de trabalho: `article/artigo_final.md`. As tabelas são sincronizadas com os CSVs por
`scripts/montar_tabelas_rascunho.py`, e a prévia de paginação é feita por `scripts/paginar_artigo.py`.

## Checklist da Seção 14.2

| Item | Situação | Evidência ou pendência |
|---|---|---|
| 15 a 25 páginas, ABNT, IMRaD | **Parcial** | IMRaD: sim (Resumo/Abstract, Seções 1 a 7, Referências). Prévia de paginação: **19 páginas** com A4, margens de 3/2 cm, Times New Roman 12 e entrelinha 1,5 (Seção 9.5), sem reduzir fonte ou margens do corpo (`scripts/paginar_artigo.py`). Pendentes: a versão de entrega em DOCX/PDF (recontar páginas no editor), as referências em NBR 6023 e a numeração de página no canto superior direito, que está no CSS mas cuja renderização no PDF está **NÃO VERIFICADA** |
| Todo número rastreável a um CSV (Seção 9.3) | **Sim, para o texto atual** | As tabelas 1 e 3 a 8 são geradas dos CSVs; os números da prosa são conferidos por `tests/test_artigo_final.py`. Reconferir depois da reescrita pelo autor |
| DEC-016 aplicada literalmente; MAE e RMSE relatados | **Sim** | Tabela 4 com o veredito literal nos 20 pares; MAE e RMSE nas Tabelas 3 e 4 |
| Limitações explícitas (pseudo-fora-da-amostra, vintages, comparações múltiplas) | **Sim** | Seção 6, "Limitações" |
| Literatura brasileira aprofundada e tabela comparativa | **Não** | A Tabela 2 está no artigo, mas com células e referências **NÃO VERIFICADAS** (WP-12 pendente) |
| Declaração de IA e link do repositório | **Parcial** | Declaração redigida a partir de `docs/registro_uso_ia.md` e da Seção 4 do plano, a confirmar pelo autor; link do repositório **NÃO VERIFICADO** |
| Nenhum resultado do V6 usado como resultado | **Sim** | O artigo não cita o V6; os números vêm só de `results/` (P3) e de `results/semana10/` (Tabela 1) |

## Formatação da Seção 9.5 (prévia HTML/PDF)

| Regra | Situação |
|---|---|
| A4; margens 3 cm (superior e esquerda) e 2 cm (inferior e direita) | Aplicada no CSS da prévia |
| Times New Roman 12; entrelinha 1,5 | Aplicada no corpo |
| Citações longas, notas, legendas e referências menores, com espaço simples | Aplicada (legendas, fontes e citações em 10 pt; tabelas em 9 pt) |
| Títulos com estilo real de título | Na prévia, sim; no DOCX, a fazer na diagramação final |
| Legendas com título acima e "Fonte: …" abaixo | Sim, em tabelas e figuras |
| Equações numeradas | Não se aplica ao texto atual (sem equações exibidas) |
| Referências NBR 6023 e citações NBR 10520 | **Pendente** (WP-12) |
| Paginação no canto superior direito | No CSS; renderização **NÃO VERIFICADA** |

## Próximos passos do autor

1. Reescrever `article/artigo_final.md` (redação autoral), mantendo intactos os blocos `<!-- TAB… -->`.
2. Incorporar a revisão por pares registrada em `article/revisao_pares.md`.
3. Concluir o WP-12, eliminando todos os NÃO VERIFICADO de literatura e referências.
4. Definir o link do repositório público.
5. Rodar `scripts\montar_tabelas_rascunho.py`, `scripts\paginar_artigo.py`, `verificar_resultados.py` e `pytest -q`.
6. Diagramar em DOCX/PDF pela Seção 9.5 e recontar as páginas no editor.
