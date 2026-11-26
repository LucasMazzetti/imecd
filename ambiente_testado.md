# Ambiente Testado e Versões de Referência — Projeto IMECD

Este documento registra as versões exatas das ferramentas e bibliotecas utilizadas nas execuções de referência da Semana 10 (Etapa 2) e no ambiente virtual `.venv` recém-configurado para a Etapa 3 (WP-01).

## 1. Ambiente de Referência Original (`entrega_semana10/requirements.txt`)

Execução original de referência da entrega da Semana 10 (Python 3.13):

| Pacote | Versão em `entrega_semana10/requirements.txt` |
| :--- | :--- |
| Python | 3.13 |
| `numpy` | `2.5.3` |
| `pandas` | `3.0.5` |
| `scipy` | `1.18.1` |
| `statsmodels` | `0.15.0` |
| `scikit-learn` | `1.9.1` |
| `matplotlib` | `3.11.2` |
| `notebook` | qualquer versão recente |

## 2. Reexecução Independente da Semana 10 no Windows (Seção 3.1 e WP-01 do Plano)

Ambiente da reexecução independente do notebook da Semana 10 na máquina do autor (com resultados numéricos idênticos):

| Componente / Pacote | Versão |
| :--- | :--- |
| Sistema Operacional | Windows (64-bit), PowerShell |
| Python | `3.15.0` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.1` |
| `scipy` | `1.18.1` |
| `statsmodels` | `0.15.0` |
| `scikit-learn` | `1.9.1` |
| `matplotlib` | `3.11.2` |

## 3. Versões Reais Instaladas no `.venv` deste Repositório (WP-01 — 25/11/2026)

Comando de instalação executado com sucesso (apenas pacotes binários pré-compilados / wheels):

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

### Pacotes Principais Instalados

| Pacote | Versão Instalada (`.venv`) | Especificação em `requirements.txt` |
| :--- | :--- | :--- |
| Python | `3.15.0` | `requires-python >=3.11` (ver Seção 4) |
| `pandas` | `3.1.1` | `pandas>=3.0; python_version >= "3.15"` |
| `numpy` | `2.5.5` | `numpy>=2.5; python_version >= "3.15"` |
| `scipy` | `1.18.1` | `scipy>=1.18; python_version >= "3.15"` |
| `statsmodels` | `0.15.0` | `statsmodels>=0.15; python_version >= "3.15"` |
| `scikit-learn` | `1.9.1` | `scikit-learn>=1.9; python_version >= "3.15"` |
| `matplotlib` | `3.11.2` | `matplotlib>=3.11; python_version >= "3.15"` |
| `notebook` | `7.6.5` | `notebook` |
| `pytest` | `9.2.0` | `pytest` |

### Lista Completa (`pip list` no `.venv`)

```text
Package                   Version
------------------------- -----------
anyio                     4.16.0
argon2-cffi               25.1.0
argon2-cffi-bindings      26.2.0
arrow                     1.4.0
asttokens                 3.0.2
async-lru                 2.4.0
attrs                     26.1.0
babel                     2.19.0
beautifulsoup4            4.15.0
bleach                    6.4.0
certifi                   2026.11.20
cffi                      2.1.1
charset-normalizer        3.5.3
cloudpickle               3.1.3
colorama                  0.4.6
comm                      0.2.3
contourpy                 1.4.0
cycler                    0.12.1
debugpy                   1.8.22
defusedxml                0.7.1
executing                 2.3.0
fastjsonschema            2.22.3
fonttools                 4.69.1
formulaic                 1.2.2
fqdn                      1.6.0
h11                       0.16.0
httpcore                  1.0.9
httpx                     0.28.1
idna                      3.20
iniconfig                 2.3.1
interface-meta            2.0.1
ipykernel                 7.4.0
ipython                   9.19.1
ipython_pygments_lexers   1.1.1
isoduration               20.11.0
jedi                      0.20.1
Jinja2                    3.1.6
joblib                    1.6.0
json5                     0.17.3
jsonpointer               3.12
jsonschema                4.26.0
jsonschema-specifications 2025.9.1
jupyter-builder           1.3.0
jupyter_client            8.10.0
jupyter_core              5.9.1
jupyter-events            0.12.1
jupyter-lsp               2.3.1
jupyter_server            2.21.1
jupyter_server_terminals  0.5.4
jupyterlab                4.6.6
jupyterlab_pygments       0.3.0
jupyterlab_server         2.28.1
kiwisolver                1.5.1
lark                      1.3.1
MarkupSafe                3.0.4
matplotlib                3.11.2
matplotlib-inline         0.2.2
mistune                   3.4.0
narwhals                  2.29.0
nbclient                  0.11.0
nbconvert                 7.17.2
nbformat                  5.11.1
nest_asyncio2             1.7.4
notebook                  7.6.5
notebook_shim             0.2.4
numpy                     2.5.5
packaging                 26.4
pandas                    3.1.1
pandocfilters             1.5.1
parso                     0.8.7
patsy                     1.0.3
pillow                    13.0.0
pip                       26.2.1
platformdirs              4.14.8
pluggy                    1.7.0
prometheus_client         0.26.0
prompt_toolkit            3.0.53
psutil                    7.2.2
pure_eval                 0.2.4
pycparser                 3.12
Pygments                  2.21.0
pyparsing                 3.3.3
pytest                    9.2.0
python-dateutil           4.0.0
python-json-logger        4.2.0
pywinpty                  3.1.2
PyYAML                    6.0.4
pyzmq                     27.3.0
referencing               0.37.0
requests                  2.34.2
rfc3339-validator         0.1.4
rfc3986-validator         0.1.1
rfc3987-syntax            1.1.0
rpds-py                   2026.9.1
scikit-learn              1.9.1
scipy                     1.18.1
Send2Trash                2.2.0
six                       1.17.0
soupsieve                 4.1.3
stack-data                0.6.3
statsmodels               0.15.0
terminado                 0.18.1
threadpoolctl             3.8.0
tinycss2                  1.5.1
tornado                   6.6.1
traitlets                 5.16.1
typing_extensions         4.16.0
tzdata                    2026.6
uri-template              1.3.0
urllib3                   2.8.0
wcwidth                   0.9.5
webcolors                 25.10.0
webencodings              0.6.1
websocket-client          1.9.2
wrapt                     2.6.0.dev1
```

## 4. Compatibilidade declarada com Python >= 3.11 (correção do WP-02 — 25/11/2026)

`pyproject.toml` (`requires-python = ">=3.11"`) e `requirements.txt` usam marcadores de ambiente PEP 508 para separar os pisos de dependência por versão do Python. Os pisos de Python 3.15 permanecem os da Seção 3; nenhum pacote do `.venv` foi reinstalado nem rebaixado.

| Pacote | Python 3.11–3.14 (`python_version < "3.15"`) | Python 3.15 (`python_version >= "3.15"`) |
| :--- | :--- | :--- |
| `pandas` | `>=2.2` | `>=3.0` |
| `numpy` | `>=1.26` | `>=2.5` |
| `scipy` | `>=1.13` | `>=1.18` |
| `statsmodels` | `>=0.14` | `>=0.15` |
| `scikit-learn` | `>=1.5` | `>=1.9` |
| `matplotlib` | `>=3.8` | `>=3.11` |

- O código de `src/imecd/` e `tests/` usa apenas sintaxe compatível com Python >= 3.11 (`from __future__ import annotations`, `X | None`, `tomllib` da biblioteca padrão).
- Verificado em Python 3.15.0 (Windows): os marcadores são válidos (`packaging.requirements`) e as versões instaladas no `.venv` satisfazem os requisitos aplicáveis (teste `tests/test_modulos_wp02.py::test_dependencias_marcadores_pep508`).
- **Execução em Python 3.11 e 3.13: NÃO VERIFICADO localmente** (a máquina do autor possui apenas Python 3.15.0). Os pisos de 3.11–3.14 não foram instalados nem testados; os resultados numéricos de referência valem apenas para o ambiente da Seção 3.
