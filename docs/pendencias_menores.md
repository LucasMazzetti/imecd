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
