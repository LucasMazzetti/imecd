"""Confere as pendências para a release final (WP-17) e imprime a situação de cada item.

Uso, a partir da raiz do repositório (PowerShell):

    .\\.venv\\Scripts\\python.exe scripts\\conferir_encerramento.py

Itens conferidos (WP-14 a WP-17 do plano), só a partir de arquivos do repositório:

- WP-14: comentários da revisão por pares registrados em ``article/revisao_pares.md`` e conformes
  (``scripts/conferir_revisao_pares.py``);
- WP-15: artigo final sem marcas "NÃO VERIFICADO" nem aviso de versão de trabalho;
- WP-16: dois ensaios completos abaixo de 10 minutos em ``article/seminario/ensaios.md``
  (``scripts/gerar_seminario.py``);
- WP-17: README com os 3 comandos de reprodução e a declaração de IA, e tag ``v1.0-final``.

Não executa o verificador nem os testes (rode-os à parte). Devolve 0 se tudo estiver pronto para
a release e 1 se houver pendência.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
TAG_RELEASE = "v1.0-final"
# "NÃO VERIFICADO" (ou "NAO VERIFICADO") com qualquer separação: espaços, tabulações, quebras de
# linha e marcadores de citação ("> ") do Markdown; vale também para VERIFICADA/VERIFICADOS.
RE_NAO_VERIFICADO = re.compile(r"N[ÃA]O(?:[ \t]|\r?\n[ \t]*(?:>[ \t]*)*)+VERIFICAD")
COMANDOS_README = (
    "python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1; python -m pip install -r requirements.txt",
    "python verificar_resultados.py",
    "python scripts\\rodar_etapa3.py; python scripts\\gerar_tabelas_figuras.py",
)


def _modulo(nome: str, raiz: Path = RAIZ):
    """Importa ``scripts/<nome>.py`` (do repositório deste script) como módulo."""
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def contar_nao_verificado(texto: str) -> int:
    """Conta as marcações "NÃO VERIFICADO"/"NAO VERIFICADO" em ``texto``, inclusive quando quebradas entre linhas.

    Reconhece a marcação com um ou mais espaços, tabulações ou quebras de linha entre as duas
    palavras (também dentro de citação em Markdown, com "> " no início da linha seguinte).
    """
    return len(RE_NAO_VERIFICADO.findall(texto))


def tag_existe(raiz: Path = RAIZ, tag: str = TAG_RELEASE) -> bool:
    """``True`` se a tag existe no repositório git de ``raiz``."""
    r = subprocess.run(["git", "-C", str(raiz), "tag", "--list", tag], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == tag


def item(wp: str, descricao: str, pronto: bool, evidencia: str) -> dict:
    """Um item do checklist de encerramento."""
    return {"wp": wp, "item": descricao, "pronto": bool(pronto), "evidencia": evidencia}


def pendencias(raiz: Path = RAIZ, verificar_tag: bool = True) -> list[dict]:
    """Lista os itens do encerramento (WP-14 a WP-17) com ``pronto`` e a evidência lida dos arquivos de ``raiz``."""
    itens = []
    rev = _modulo("conferir_revisao_pares")
    registros = rev.ler_registro((raiz / rev.ARQ_REGISTRO).read_text(encoding="utf-8"))
    problemas = rev.conferir_registro(registros, rev.decs_do_diario((raiz / rev.ARQ_DIARIO).read_text(encoding="utf-8")))
    itens.append(item("WP-14", "comentários da revisão por pares registrados e conformes",
                      len(registros) > 0 and not problemas,
                      f"{len(registros)} comentário(s), {len(problemas)} problema(s) em article/revisao_pares.md"))
    artigo = (raiz / "article" / "artigo_final.md").read_text(encoding="utf-8")
    n_nv = contar_nao_verificado(artigo)
    itens.append(item("WP-15", "artigo final sem itens NÃO VERIFICADO (literatura, referências e link)", n_nv == 0,
                      f"{n_nv} ocorrência(s) de NÃO VERIFICADO em article/artigo_final.md"))
    trabalho = "NÃO é a versão" in artigo
    itens.append(item("WP-15", "artigo final redigido pelo autor (sem o aviso de versão de trabalho)", not trabalho,
                      "aviso de versão de trabalho presente" if trabalho else "aviso removido"))
    sem = _modulo("gerar_seminario")
    atende, msg = sem.conferir_ensaios(sem.ler_ensaios((raiz / sem.ARQ_ENSAIOS).read_text(encoding="utf-8")))
    itens.append(item("WP-16", "dois ensaios completos abaixo de 10 minutos", atende, msg))
    readme = (raiz / "README.md").read_text(encoding="utf-8")
    faltam = [c for c in COMANDOS_README if c not in readme]
    itens.append(item("WP-17", "README com os 3 comandos de reprodução", not faltam,
                      "3 comandos presentes" if not faltam else f"faltam: {faltam}"))
    itens.append(item("WP-17", "declaração de IA no README", "Declaração de Uso de IA" in readme and "registro_uso_ia.md" in readme,
                      "seção presente com link para docs/registro_uso_ia.md"))
    link_ok = "Link do repositório público: **NÃO VERIFICADO**" not in readme
    itens.append(item("WP-17", "link do repositório definido (README e artigo)", link_ok,
                      "link ainda NÃO VERIFICADO" if not link_ok else "link presente"))
    if verificar_tag:
        itens.append(item("WP-17", f"tag {TAG_RELEASE}", tag_existe(raiz), "git tag --list"))
    return itens


def main(raiz: Path = RAIZ, informar=print) -> int:
    """Imprime o checklist de encerramento; devolve 0 se tudo estiver pronto e 1 se houver pendência."""
    itens = pendencias(raiz)
    for i in itens:
        informar(f"[{'ok' if i['pronto'] else 'pendente'}] {i['wp']}: {i['item']} — {i['evidencia']}")
    faltam = [i for i in itens if not i["pronto"]]
    informar(f"[info] {len(itens) - len(faltam)} de {len(itens)} itens prontos; "
             + ("pronto para a release." if not faltam else "release final ainda NÃO pronta."))
    return 0 if not faltam else 1


if __name__ == "__main__":
    sys.exit(main())
