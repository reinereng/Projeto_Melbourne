# Projeto Melbourne — consumo de energia da Eastern Treatment Plant (ETP)

Reiner Requião de Souza e Victor Ferraz Lourenço — UFBA/PEI.

O repositório tem duas partes, com propósitos diferentes:

| Pasta | Para quê | Conteúdo |
|---|---|---|
| `disciplina/` | Trabalho da disciplina ENG437 (base da apresentação) | Notebook `ENG437_Case2_Melbourne_Disciplina.ipynb` e as bases de entrada em `dados/` |
| `artigo/` | Artigo científico (versão para publicação) | `main.tex` e `figuras/` (projeto Overleaf), `reproducao_artigo.ipynb`, scripts e `resultados/` |

As bases de entrada ficam só em `disciplina/dados/` e os scripts do artigo leem dali. Todos os resultados citados no artigo (comparação padronizada, investigação pluviométrica, filtros e figuras) estão em `artigo/resultados/` e são refeitos pelo notebook `artigo/reproducao_artigo.ipynb`.

Os arquivos diários de chuva do Bureau of Meteorology (produto IDCJAC0009, estações 086077 e 086210) não são redistribuídos: baixe-os em <https://www.bom.gov.au/climate/data/> e coloque os dois ZIPs em `artigo/resultados/` para rodar a investigação pluviométrica.

Fonte da base principal: Bagherzadeh, F. (2021). *Full Scale Wastewater Treatment Plant Data*. Mendeley Data, v. 1. doi:10.17632/pprkvz3vbd.1.
