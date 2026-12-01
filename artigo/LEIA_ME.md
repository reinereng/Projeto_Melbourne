# Artigo — Modelagem e previsão do consumo elétrico em uma estação de tratamento de águas residuárias

Reiner Requião de Souza e Victor Ferraz Lourenço — UFBA/PEI. Versão revisada: 13 páginas, 4 tabelas e 14 figuras.

## Conteúdo

| Arquivo ou pasta | O que é |
|---|---|
| `main.tex`, `figuras/` | Projeto do Overleaf (pdfLaTeX). Para compilar, envie `main.tex` e `figuras/` |
| `reproducao_artigo.ipynb` | Refaz e confere os números e as figuras do artigo (executado, com saídas) |
| `requirements.txt` | Versões com que os resultados se reproduzem exatamente |
| `gerar_figuras_revisao.py` | Desenha as figuras do artigo a partir de `resultados/` |
| `gerar_series_filtros.py` | Ajuste visual do Ridge e do ARMAX, filtros causais e médias modeladas diretamente |
| `resultados/comparacao_etp_protocolo.py` | Comparação padronizada dos 12 modelos e testes de Diebold–Mariano |
| `resultados/investigacao_chuva.py` | Auditoria pluviométrica e sensibilidade à chuva |
| `resultados/*.csv` | Métricas, previsões e testes usados no texto |
| `suplementar/` | Figuras retiradas do corpo do texto (séries dos filtros e validação) |

As bases de entrada ficam em `../disciplina/dados/`. Os números do protocolo original (grade estática, OLS, grades ARMA/SARIMAX, agregação, componente irregular e balanço energético) vêm do notebook da disciplina; a seção 10 do notebook do artigo indica onde.

## Como reproduzir

1. Crie um ambiente com Python 3.12 e `pip install -r requirements.txt`. Com versões mais novas do scikit-learn e do statsmodels, o Ensemble e os SARIMAX mudam na segunda ou terceira casa decimal.
2. Para refazer a investigação pluviométrica, baixe do Bureau of Meteorology (produto IDCJAC0009) os arquivos diários das estações 086077 (Moorabbin Airport) e 086210 (Bonbeach/Carrum) e coloque os dois ZIPs em `resultados/`. Eles não são redistribuídos aqui.
3. Abra `reproducao_artigo.ipynb` na pasta `artigo/` e execute tudo (cerca de 10 minutos). Os resultados refeitos vão para `_verificacao/` e são comparados com `resultados/`; as figuras são redesenhadas em `figuras/`.

## Validação temporal

O artigo usa quatro blocos de 120 registros a partir do registro 487 (avaliando os registros 488 a 967). A seção 9 do notebook refaz a comparação com quatro blocos de 130 registros a partir do registro 496, que terminam exatamente no registro 1.016. Para usar esse esquema nos scripts, defina `ETP_VALIDACAO=1016` antes de rodá-los.
