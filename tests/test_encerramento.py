"""Testes do WP-17 (release final): README e `scripts/conferir_encerramento.py`.

Conferem que o README traz o resultado com os números dos CSVs e a DEC-016 literal, os 3 comandos
de reprodução e a declaração de IA; e que o conferidor de encerramento aponta as pendências
reais (WP-14 a WP-17) e só declara a release pronta quando todos os itens estiverem cumpridos.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
README = (RAIZ / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def enc():
    """Módulo ``scripts/conferir_encerramento.py``."""
    spec = importlib.util.spec_from_file_location("conferir_encerramento", RAIZ / "scripts" / "conferir_encerramento.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _v(x: float, casas: int = 3) -> str:
    """Número com vírgula decimal."""
    return f"{x:.{casas}f}".replace(".", ",")


# ===================================================================================== README
def test_readme_resultado_bate_com_os_csvs() -> None:
    """As faixas da Etapa 3 e os números da Etapa 2 citados no README vêm dos CSVs."""
    t01 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_metricas.csv")
    t02 = pd.read_csv(RAIZ / "results" / "tables" / "e3_t02_dm.csv")
    ml = t01[(t01["recorte"] == "completo") & t01["modelo"].isin(["ridge", "rf"])]["RMSE_rel_ar"]
    prim = t02[t02["familia"] == "primaria"]["p_holm"]
    assert f"entre {_v(ml.min())} e {_v(ml.max())}" in README
    assert f"entre {_v(prim.min())} e {_v(prim.max())}" in README
    anc = pd.read_csv(RAIZ / "results" / "tables" / "e3_t01_ancora_h1.csv").set_index("modelo")
    assert f"({_v(anc.loc['ar_sazonal', 'RMSE'], 4)} p.p.)" in README and f"({_v(anc.loc['rf', 'MAE'], 4)} p.p.)" in README


def test_readme_aplica_dec016_sem_declarar_vencedor() -> None:
    """O README cita o critério literal da DEC-016 e não afirma superioridade do ML nem do AR-sazonal."""
    corrido = " ".join(README.split())
    assert "razão RMSE < 1 **e** p-valor Diebold-Mariano/HLN ajustado por Holm < 0,05" in corrido
    assert "não há evidência de diferença" in corrido
    assert not re.search(r"(supera|superou|vence|venceu|melhor que)", corrido, re.IGNORECASE)


def test_readme_comandos_declaracao_e_pendencias(enc) -> None:
    """README com os 3 comandos exatos, declaração de IA com link para o registro e pendências da release."""
    for comando in enc.COMANDOS_README:
        assert comando in README, comando
    assert "## Declaração de Uso de IA Generativa" in README and "docs/registro_uso_ia.md" in README
    assert "`git tag v1.0-final`" in README
    assert "Link do repositório público: https://github.com/LucasMazzetti/imecd" in README
    assert "Link do repositório público: **NÃO VERIFICADO**" not in README
    for wp in ("WP-14", "WP-15", "WP-16"):
        assert f"**{wp}:**" in README
    trechos = [r"[A-Za-z]:\\" + "Users", "/" + "home/", "PIC" + "HAU", r"C:\\" + "projetos"]
    assert not re.search("|".join(trechos), README, re.IGNORECASE)


def test_scripts_citados_no_readme_existem() -> None:
    """Todo script citado no README existe no repositório."""
    for nome in set(re.findall(r"scripts\\(\w+\.py)", README)):
        assert (RAIZ / "scripts" / nome).exists(), nome


# ======================================================================= conferidor
def test_pendencias_atuais_refletem_os_arquivos(enc) -> None:
    """Hoje: README e link prontos; revisão, artigo final e ensaios pendentes; o item da tag acompanha o git."""
    itens = {(i["wp"], i["item"]): i for i in enc.pendencias(RAIZ)}
    pront = lambda wp, trecho: next(i["pronto"] for (w, d), i in itens.items() if w == wp and trecho in d)  # noqa: E731
    assert pront("WP-17", "3 comandos") and pront("WP-17", "declaração de IA")
    assert not pront("WP-14", "revisão por pares") and not pront("WP-16", "ensaios")
    assert not pront("WP-15", "NÃO VERIFICADO") and pront("WP-17", "link do repositório")
    assert pront("WP-17", "tag") == enc.tag_existe(RAIZ)
    assert enc.main(RAIZ, informar=lambda *_: None) == 1


def test_pendencias_prontas_numa_raiz_sintetica(enc, tmp_path: Path) -> None:
    """Com revisão registrada, artigo sem NV nem aviso, dois ensaios válidos e link definido, tudo fica pronto."""
    (tmp_path / "article" / "seminario").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "article" / "revisao_pares.md").write_text(
        "<!-- REGISTRO -->\n| ID | Data | Revisor | Comentário | Resposta | Alteração feita | Onde | Altera protocolo? | DEC |\n"
        "|---|---|---|---|---|---|---|---|---|\n| R1 | 2026-12-21 | Colega | Clareza | ok | texto | Seção 5 | não | — |\n"
        "<!-- /REGISTRO -->\n", encoding="utf-8")
    (tmp_path / "docs" / "diario_decisoes.md").write_text("### DEC-019 — x\n", encoding="utf-8")
    (tmp_path / "article" / "artigo_final.md").write_text("# Artigo\n\nTexto final.\n", encoding="utf-8")
    (tmp_path / "article" / "seminario" / "ensaios.md").write_text(
        "<!-- ENSAIOS -->\n| Nº | Data | Duração | Completo | Observações |\n|---|---|---|---|---|\n"
        "| 1 | 2026-12-10 | 9:40 | sim | — |\n| 2 | 2026-12-11 | 9:30 | sim | — |\n<!-- /ENSAIOS -->\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("\n".join(enc.COMANDOS_README)
                                        + "\n## Declaração de Uso de IA\nver docs/registro_uso_ia.md\n", encoding="utf-8")
    itens = enc.pendencias(tmp_path, verificar_tag=False)
    assert all(i["pronto"] for i in itens), [i for i in itens if not i["pronto"]]


@pytest.mark.parametrize("texto, esperado", [
    ("Link: **NÃO VERIFICADO**.", 1),                                   # mesma linha
    ("conteúdo NÃO\nVERIFICADO aqui", 1),                               # quebrado em duas linhas
    ("> as células **NÃO\n> VERIFICADO** dependem", 1),                 # quebrado dentro de citação
    ("NÃO   VERIFICADA e NAO\r\n  VERIFICADOS; NÃO\t VERIFICADO", 3),   # espaços, CRLF, sem til, tabulação
    ("NÃO\n\nVERIFICADO", 1),                                           # linha em branco no meio
    ("NÃO é VERIFICADO; NÃOVERIFICADO; verificado", 0),                 # não são a marcação
])
def test_contar_nao_verificado(enc, texto: str, esperado: int) -> None:
    """A contagem acha NÃO/NAO VERIFICADO na mesma linha e quebrado entre linhas (inclusive em citação)."""
    assert enc.contar_nao_verificado(texto) == esperado


def test_pendencia_detecta_nv_quebrado(enc, tmp_path: Path) -> None:
    """Um artigo cujo único NÃO VERIFICADO está quebrado em duas linhas continua pendente no WP-15."""
    (tmp_path / "article" / "seminario").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "article" / "revisao_pares.md").write_text(
        "<!-- REGISTRO -->\n| ID | Data | Revisor | Comentário | Resposta | Alteração feita | Onde | Altera protocolo? | DEC |\n"
        "|---|---|---|---|---|---|---|---|---|\n| R1 | 2026-12-21 | Colega | Clareza | ok | texto | Seção 5 | não | — |\n"
        "<!-- /REGISTRO -->\n", encoding="utf-8")
    (tmp_path / "docs" / "diario_decisoes.md").write_text("### DEC-019 — x\n", encoding="utf-8")
    (tmp_path / "article" / "artigo_final.md").write_text("# A\n\nReferência NÃO\nVERIFICADO.\n", encoding="utf-8")
    (tmp_path / "article" / "seminario" / "ensaios.md").write_text(
        "<!-- ENSAIOS -->\n| Nº | Data | Duração | Completo | Observações |\n|---|---|---|---|---|\n"
        "| 1 | 2026-12-10 | 9:40 | sim | — |\n| 2 | 2026-12-11 | 9:30 | sim | — |\n<!-- /ENSAIOS -->\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("\n".join(enc.COMANDOS_README)
                                        + "\n## Declaração de Uso de IA\nver docs/registro_uso_ia.md\n", encoding="utf-8")
    nv = next(i for i in enc.pendencias(tmp_path, verificar_tag=False) if "NÃO VERIFICADO" in i["item"])
    assert not nv["pronto"] and nv["evidencia"].startswith("1 ocorrência")


def test_item_e_tag_inexistente(enc) -> None:
    """``item`` monta o dicionário esperado e uma tag inexistente não é encontrada."""
    assert enc.item("WP-17", "x", 1, "e") == {"wp": "WP-17", "item": "x", "pronto": True, "evidencia": "e"}
    assert not enc.tag_existe(RAIZ, "tag-que-nao-existe-xyz")
