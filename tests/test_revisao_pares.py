"""Testes do registro da revisão por pares (WP-14): `article/revisao_pares.md` e `scripts/conferir_revisao_pares.py`.

Conferem a estrutura do registro (colunas pedidas pelo WP-14), que nenhum comentário foi
simulado, e que o conferidor aplica a regra "não mudar o protocolo sem novo DEC".
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
REGISTRO = RAIZ / "article" / "revisao_pares.md"
CABECALHO = ("| ID | Data | Revisor | Comentário | Resposta | Alteração feita | Onde | Altera protocolo? | DEC |\n"
             "|---|---|---|---|---|---|---|---|---|\n")


@pytest.fixture(scope="module")
def conf():
    """Módulo ``scripts/conferir_revisao_pares.py``."""
    spec = importlib.util.spec_from_file_location("conferir_revisao_pares", RAIZ / "scripts" / "conferir_revisao_pares.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _tabela(*linhas: str) -> str:
    """Monta um registro mínimo com as linhas dadas entre os marcadores."""
    return "<!-- REGISTRO -->\n" + CABECALHO + "".join(l + "\n" for l in linhas) + "<!-- /REGISTRO -->\n"


def test_registro_do_repositorio_conforme_e_sem_comentarios_simulados(conf) -> None:
    """O registro versionado tem as colunas do WP-14, está vazio (nenhum comentário recebido) e passa no conferidor."""
    texto = REGISTRO.read_text(encoding="utf-8")
    assert conf.ler_registro(texto) == []
    corrido = " ".join(texto.replace(">", " ").split())
    assert "Nenhum comentário foi recebido até agora" in corrido
    assert conf.main(RAIZ, informar=lambda *_: None) == 0


def test_registro_marca_pendencias_como_a_confirmar() -> None:
    """Data, formato e revisores da Semana 13 aparecem como A CONFIRMAR, e as instruções como NÃO VERIFICADO."""
    texto = REGISTRO.read_text(encoding="utf-8")
    assert texto.count("**A CONFIRMAR**") >= 3 and "**NÃO VERIFICADO**" in texto
    assert "Não mudar o protocolo P3 por causa de um comentário sem novo DEC" in texto


def test_decs_do_diario_incluem_013_a_019(conf) -> None:
    """``decs_do_diario`` encontra DEC-013 a DEC-019 no diário e nenhum DEC-020 ainda."""
    decs = conf.decs_do_diario((RAIZ / "docs" / "diario_decisoes.md").read_text(encoding="utf-8"))
    assert set(range(13, 20)) <= decs and 20 not in decs


def test_linha_valida_sem_alteracao_de_protocolo(conf) -> None:
    """Comentário respondido sem alterar o protocolo passa no conferidor."""
    reg = conf.ler_registro(_tabela("| R1 | 2026-12-21 | Colega A | Pede vencedor | DEC-016: sem evidência | nenhuma | — | não | — |"))
    assert len(reg) == 1 and conf.conferir_registro(reg, {13, 14, 15, 16, 17, 18, 19}) == []


@pytest.mark.parametrize("dec,decs,esperado", [
    ("—", {19}, "sem DEC novo"),
    ("DEC-016", {16}, "sem DEC novo"),
    ("DEC-020", {19}, "não está registrado"),
])
def test_alteracao_de_protocolo_exige_dec_novo_registrado(conf, dec: str, decs: set[int], esperado: str) -> None:
    """Alteração de protocolo sem DEC, com DEC antigo ou com DEC novo ausente do diário é recusada."""
    reg = conf.ler_registro(_tabela(f"| R2 | 2026-12-21 | Prof. | Trocar janela | aceito | W = 120 | DEC-013 | sim | {dec} |"))
    problemas = conf.conferir_registro(reg, decs)
    assert any(esperado in p for p in problemas), problemas


def test_alteracao_de_protocolo_com_dec_novo_registrado_passa(conf) -> None:
    """Com DEC-020 citado e registrado no diário, a alteração de protocolo é aceita."""
    reg = conf.ler_registro(_tabela("| R3 | 2026-12-21 | Prof. | Trocar janela | aceito | W = 120 | DEC-013 | sim | DEC-020 |"))
    assert conf.conferir_registro(reg, {19, 20}) == []


def test_campos_vazios_id_repetido_data_e_valor_invalidos(conf) -> None:
    """Campos vazios, ID repetido, data fora do formato e 'Altera protocolo?' inválido são apontados."""
    reg = conf.ler_registro(_tabela(
        "| R1 | 21/12/2026 | Colega |  | ok | nenhuma | — | talvez | — |",
        "| R1 | 2026-12-22 | Colega | X | ok | nenhuma | — | não | — |",
    ))
    problemas = " ".join(conf.conferir_registro(reg, set()))
    for trecho in ("campos vazios", "ID repetido", "AAAA-MM-DD", "'sim' ou 'não'"):
        assert trecho in problemas


def test_registro_sem_marcadores_ou_cabecalho_errado(conf) -> None:
    """Sem marcadores, com cabeçalho diferente ou linha com colunas a menos, ``ler_registro`` levanta ``ValueError``."""
    with pytest.raises(ValueError):
        conf.ler_registro("sem tabela")
    with pytest.raises(ValueError):
        conf.ler_registro("<!-- REGISTRO -->\n| A | B |\n|---|---|\n<!-- /REGISTRO -->")
    with pytest.raises(ValueError):
        conf.ler_registro(_tabela("| R1 | 2026-12-21 |"))


def test_main_devolve_1_com_problemas(conf, tmp_path: Path) -> None:
    """``main`` devolve 1 quando o registro tem alteração de protocolo sem DEC novo."""
    (tmp_path / "article").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "article" / "revisao_pares.md").write_text(
        _tabela("| R9 | 2026-12-21 | Prof. | Mudar h | aceito | h = 24 | DEC-013 | sim | — |"), encoding="utf-8")
    (tmp_path / "docs" / "diario_decisoes.md").write_text("### DEC-019 — x\n", encoding="utf-8")
    mensagens: list[str] = []
    assert conf.main(tmp_path, informar=mensagens.append) == 1
    assert any(m.startswith("[falha]") for m in mensagens)
