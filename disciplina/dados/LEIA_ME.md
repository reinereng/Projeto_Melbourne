# Dados — ENG437: Eastern Treatment Plant

Reiner Requião de Souza e Victor Ferraz Lourenço (UFBA/PEI).

Bases de entrada usadas pelo notebook da disciplina e pelos scripts do artigo:

- `Data-Melbourne_F.csv` e `Data-Melbourne_F_fixed.csv`: base principal (1.382 registros, 2014 a 27/06/2019);
- `energia_diaria_integrada.csv`: alimentadores da rede e geração própria (registros oficiais da Melbourne Water);
- `cargas_afluentes_e_energia.csv`: cargas afluentes medidas e energia, por data.

Os resultados consolidados no artigo (prefixos `etp_`, `chuva_`, `filtros_`, `ajuste_` e `correlacao_`) foram movidos para `artigo/resultados/`. O protocolo original de parâmetros fixos (notebook da disciplina) é distinto da comparação padronizada com reajuste mensal (artigo).

Fontes: Bagherzadeh et al. (2021), https://doi.org/10.1016/j.psep.2021.08.040; Bagherzadeh (2021), Mendeley Data, https://doi.org/10.17632/pprkvz3vbd.1; Melbourne Water/DataVic, https://discover.data.vic.gov.au/; Australian Bureau of Meteorology (BoM), https://www.bom.gov.au/climate/data/ (produto IDCJAC0009, estações 086077 Moorabbin Airport e 086210 Bonbeach/Carrum). Os arquivos pluviométricos brutos devem ser obtidos diretamente do fornecedor conforme as condições de uso; o repositório disponibiliza somente os resultados derivados.
