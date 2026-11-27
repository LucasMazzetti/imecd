# Revisão por pares do rascunho da Etapa 3 (WP-14)

> **Situação (2026-11-26): entrega e revisão ainda não ocorreram.** Nenhum comentário foi
> recebido até agora; a tabela da Seção 3 está vazia de propósito. Comentários só entram
> aqui depois de recebidos, com data e autoria reais. Nada nesta página é simulado.

## 1. Entrega do rascunho (instruções da Semana 13)

O plano de curso pede, na Etapa 3 (Semana 13), "Rascunho (draft) completo do artigo
científico, estrutura IMRaD, para revisão por pares" (Seção 2.2 do plano).

| Item | Situação |
|---|---|
| Data da entrega da Semana 13 | **A CONFIRMAR** com Lucas (Seção 2.1 do plano: a estimativa por contagem simples não deve ser usada como prazo) |
| Formato de envio (só o rascunho ou também o notebook) | **A CONFIRMAR** (Seção 2.2 do plano: não especificado no plano de curso) |
| Quem revisa (colegas, professor ou ambos) | **A CONFIRMAR** (Seção 2.2 do plano) |
| Instruções escritas da Semana 13 | **NÃO VERIFICADO**: não constam no repositório |

### 1.1 Checklist antes de entregar

Material disponível no repositório (estado atual, sem juízo sobre o que será exigido):

- [x] Rascunho IMRaD: `article/rascunho_etapa3.md` (tabelas geradas dos CSVs por
      `scripts/montar_tabelas_rascunho.py`; números conferidos por `tests/test_artigo_notebook_p3.py`).
- [x] Notebook da Etapa 3: `notebooks/02_etapa3_robustez.ipynb`.
- [x] Figuras F1–F6: `results/figures/`.
- [x] Painel: `docs/index.html` (Caderno do IPCA v2).
- [ ] **Reescrita do rascunho pelo autor.** O plano diz "Lucas redige; a IA estrutura e
      revisa" (WP-11), e o rascunho atual foi estruturado com apoio de IA.
- [ ] **Literatura conferida na fonte (WP-12).** A Tabela 2 e várias referências seguem NÃO
      VERIFICADAS em `article/literatura_comparada.md`. Decidir se o rascunho vai à revisão
      com esses avisos visíveis (recomendado) ou só depois da conferência.
- [ ] Conversão para o formato pedido na entrega (DOCX/PDF/ABNT): depende do formato **A CONFIRMAR**.
- [ ] Rodar `verificar_resultados.py` (TUDO CONFERE) e `pytest -q` imediatamente antes de enviar.

## 2. Regras para tratar os comentários

1. **Registrar todo comentário recebido** na tabela da Seção 3, inclusive os que não
   geram alteração (com a resposta explicando por quê).
2. **Não mudar o protocolo P3 por causa de um comentário sem novo DEC.** Qualquer
   alteração de amostra, alvos, horizontes, janelas, modelos, atributos, validação,
   inferência ou critério de decisão (DEC-013 a DEC-019) exige um DEC novo (DEC-020 em
   diante) registrado em `docs/diario_decisoes.md` **antes** de reexecutar. Nesses casos,
   a coluna "Altera protocolo?" recebe `sim` e a coluna "DEC" cita o novo DEC.
3. **DEC-016 continua valendo literalmente.** Pedidos para "declarar vencedor" sem cumprir
   o critério são respondidos citando a DEC-016, sem alterar o texto dos resultados.
4. **Números só mudam se os CSVs mudarem.** Correções de texto não alteram tabelas
   geradas; se um comentário apontar erro numérico, corrige-se a origem (código ou CSV, sob
   DEC quando couber) e regeneram-se as tabelas e o rascunho.
5. **Referências sugeridas por revisores** entram como NÃO VERIFICADO até a conferência de
   DOI ou link na fonte original (WP-12).

A conferência automática destas regras (campos preenchidos, `sim`/`não` em "Altera
protocolo?" e DEC novo existente no diário quando houver alteração de protocolo) é feita
por `scripts/conferir_revisao_pares.py`.

## 3. Registro dos comentários

Colunas: identificador; data em que o comentário foi recebido (AAAA-MM-DD); revisor;
comentário (resumo fiel); resposta; alteração feita (ou "nenhuma"); onde (arquivo e seção);
se altera o protocolo (`sim`/`não`); DEC que autoriza a alteração (ou `—`).

<!-- REGISTRO -->
| ID | Data | Revisor | Comentário | Resposta | Alteração feita | Onde | Altera protocolo? | DEC |
|---|---|---|---|---|---|---|---|---|
<!-- /REGISTRO -->
