# Pendências menores (não bloqueantes)

Este arquivo registra pendências menores, **não bloqueantes**, apontadas em revisões independentes do projeto.
Cada seção corresponde a uma revisão e reproduz fielmente as ressalvas do revisor, com o status de cada item.
Uma pendência registrada aqui não impediu a aprovação da etapa revisada e não altera resultados, tabelas nem as
decisões do `docs/diario_decisoes.md`.

## Parte A — Observatório de Inflação e Renda (identidade, "Sobre o estudo" e Modo Seminário)

- **Data:** 2026-11-29
- **Escopo:** Parte A — Observatório de Inflação e Renda (identidade, "Sobre o estudo" e Modo Seminário)
- **Branch de origem / estado:** `extensao-territorio-renda` (incorporada em `main`)
- **Commit revisado:** `c20db90`
- **Revisor e veredito:** Codex — APROVADO COM RESSALVAS (0 bloqueios pela Regra 1)
- **Verificações informadas pelo revisor:** `verificar_resultados.py` com `TUDO CONFERE` e 80 testes rápidos passando.

### Ressalvas

1. Se o seminário for iniciado pelo menu móvel com a primeira seção já aberta, o menu reaparece aberto ao sair.
   A navegação pelos controles do seminário continua disponível. (`docs/caderno.js:929`)
   — **Status:** Pendente (não bloqueante)

## Pedido EXT-3 — extensão Focus + exógenas (DEC-026, DEC-029 e DEC-030)

- **Data do registro:** 2026-12-12
- **Escopo:** Pedido EXT-3 — `scripts/executar_extensao_dec026.py` e `tests/test_extensao_dec026.py`
- **Branch de origem / estado:** `e3-ext3-dec026` (incorporada em `main`)
- **Commit revisado:** `2d6a971`
- **Revisor e veredito:** Codex — Rodada 2 de 2; as duas ressalvas abaixo são não bloqueantes (texto do veredito: NÃO INFORMADO no pedido de registro)
- **Verificações informadas pelo revisor:** NÃO INFORMADO no pedido de registro.

### Ressalvas

1. O docstring de `parametros_ar_g0` diz que a função levanta `AssertionError`, de forma genérica, mas um JSON
   sintaticamente malformado na coluna `parametros` levanta `JSONDecodeError`. Só o docstring fica impreciso: o
   resultado e os asserts não mudam. (`scripts/executar_extensao_dec026.py:240`)
   — **Status:** Pendente (não bloqueante)
2. O docstring do teste de métricas (`test_metricas_recalculadas`) anuncia 13 linhas por `(janela, h)`, mas o
   assert conta 130 linhas no total. A inspeção direta do revisor confirmou 13 linhas em cada um dos 10 grupos do
   CSV. (`tests/test_extensao_dec026.py:362`)
   — **Status:** Pendente (não bloqueante)
