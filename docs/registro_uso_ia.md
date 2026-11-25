# Registro Contínuo de Uso de IA Generativa — Projeto IMECD

Este documento registra todas as interações e apoios de ferramentas de Inteligência Artificial generativa ao longo da execução do Plano de Conclusão v7 (`docs/plano_conclusao_imecd.md`), em cumprimento à exigência de transparência e uso crítico do plano de curso da disciplina IMECD (Faculdade de Economia/UFJF).

| Data | Ferramenta | WP | Finalidade | Aceito | Rejeitado/Corrigido | Verificação |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-11-25 | Antigravity / Codex | WP-01 | Estrutura do repositório e ambiente (`imecd-previsao-ipca`), cópia dos artefatos congelados da Semana 10, pré-registro de `DEC-013` a `DEC-017`, criação de `verificar_resultados.py` e suíte de testes `tests/test_wp01_ambiente.py`. | Arquitetura da Seção 7, `requirements.txt` com faixas compatíveis com Python 3.13/3.15, `verificar_resultados.py` com caminhos relativos (`pathlib`) e testes automatizados de integridade e ausência de caminhos pessoais. | Execução inicial interrompida preventivamente até a gravação integral de `docs/plano_conclusao_imecd.md`; rejeitado o uso de versões fixadas (`==`) que impediam instalação via wheel em Python 3.15. | Conferência de hashes SHA-256 contra `SHA256SUMS.txt` e metadados da Semana 10, execução de `verificar_resultados.py` (`TUDO CONFERE`) e `pytest -q` (100% aprovado). |
