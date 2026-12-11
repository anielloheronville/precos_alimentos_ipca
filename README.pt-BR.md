# Preço da soja x inflação de alimentos no Brasil

[English](README.md) | **Português**

Pipeline em PySpark + Databricks e estudo econométrico que medem quanto da variação do preço da soja, em reais, chega aos preços de alimentos do IPCA, e em quantos meses, de janeiro de 2020 em diante.

**Status:** os testes unitários passam localmente, e os três notebooks rodaram de ponta a ponta na Databricks Free Edition (serverless) em novembro de 2026, com dados de janeiro de 2020 a outubro de 2026.

## Visão geral

- **Pergunta:** quando a soja encarece em reais, quanto o óleo de soja, as carnes, o frango e o ovo acompanham, e com que defasagem?
- **O que faz:** baixa os dados de mercado e de inflação, confere as respostas antes de sobrescrever qualquer tabela, monta as camadas Bronze/Silver/Gold em Delta no Unity Catalog, roda os testes econométricos e registra métricas e gráficos no MLflow. Um dashboard AI/BI lê os resultados direto do MLflow.
- **Para quem:** analistas e economistas que acompanham a inflação de alimentos, e quem procura um exemplo prático de pipeline testado e reprodutível no Databricks.

A documentação completa, com todo o código e as decisões de metodologia, está em [projeto_soja_x_alimentos_databricks_e_pyspark.md](projeto_soja_x_alimentos_databricks_e_pyspark.md).

## Principais recursos

- **Ingestão conferida:** o Yahoo Finance às vezes responde sem erro, mas com uma tabela vazia ou parcial. O notebook 01 tenta cada fonte até 3 vezes e confere a cobertura antes de sobrescrever a Bronze. Se uma fonte continuar incompleta, o notebook falha e as tabelas ficam como estavam.
- **Séries sem saltos de calendário:** nenhum retorno ou defasagem é calculado atravessando um mês ausente, tanto no Spark (`months_between == 1`) quanto no teste de Granger (a série é colocada no calendário mensal completo antes).
- **MQO com defasagens distribuídas e erros-padrão de Newey-West (HAC):** a elasticidade acumulada é a soma dos coeficientes das defasagens, e o erro-padrão dela vem da matriz de covariância HAC completa.
- **Causalidade de Granger por defasagem** (1 a 4 meses), com correção de Bonferroni no menor p-valor.
- **Registro no MLflow:** a curva de repasse de cada subitem é registrada com a defasagem como `step` do MLflow, e por isso aparece como gráfico no run.
- **Dashboard como código:** o JSON do dashboard AI/BI é gerado por um script a partir de arquivos SQL, e um teste falha se o JSON versionado for diferente do gerado.
- **37 testes com pytest**, que rodam localmente sem Databricks.

## Tecnologias

PySpark · Delta Lake · Unity Catalog (Liquid Clustering) · Databricks AI/BI (Lakeview) · MLflow · pandas · statsmodels · Matplotlib · yfinance · pytest

## Método

- **Soja em R$ por saca de 60 kg:** o contrato contínuo da soja na CBOT (`ZS=F`, em centavos de dólar por bushel) vezes o dólar (`USDBRL=X`). A série é a média mensal dos dias em que os dois mercados abriram; meses com menos de 10 dias válidos são descartados.
- **Inflação de alimentos:** variação mensal do IPCA (IBGE/SIDRA, tabela 7060) para cinco subitens: óleo de soja, carnes, frango inteiro, frango em pedaços e ovo de galinha.
- **As duas séries** entram como log-retorno mensal em %.
- **Para cada subitem:**
  - elasticidade de repasse acumulada em até 4 meses: MQO do retorno do subitem sobre o retorno da soja nas defasagens de 0 a 4, com erros-padrão de Newey-West (`maxlags=3`), e erro-padrão, p-valor e intervalo de confiança de 95% para a soma;
  - a mesma regressão somada até cada defasagem (a curva de repasse);
  - um teste F de Granger para cada ordem de defasagem de 1 a 4, com o menor p-valor corrigido por Bonferroni.

## Pipeline

```text
yfinance (ZS=F, USDBRL=X) + IBGE SIDRA 7060
        │  01_bronze_ingestao (confere as respostas antes de gravar)
        ▼
Bronze   cotações diárias e variações mensais brutas
        │  02_silver_gold_transformacoes
        ▼
Silver   soja em R$/saca (média mensal) · IPCA por mês × subitem
        ▼
Gold     log-retornos + defasagens de 1 a 6 meses
        │  03_analise_mlflow
        ▼
MLflow   elasticidade, curva de repasse, R² ajustado, p-valores de Granger e gráficos por subitem
```

As tabelas ficam em `workspace.agro`, no Unity Catalog. Para usar outro catálogo ou schema, altere `CATALOG` e `SCHEMA` no início de cada notebook.

## Resultados (janeiro de 2020 a outubro de 2026)

Os gráficos saem do notebook 03 e também ficam guardados no run do MLflow, em **Artifacts → figuras**, junto com a tabela-resumo. As imagens em [`reports/figuras/`](reports/figuras/) são as da execução de novembro de 2026.

![Soja e alimentos](reports/figuras/soja_e_alimentos.png)

De janeiro de 2020 a outubro de 2026, a soja em reais subiu 70%, com pico em meados de 2022. O óleo de soja acompanhou a soja de perto e subiu 93%. As carnes subiram 65%, e os frangos e o ovo, cerca de 48%.

| Subitem | Elasticidade (até 4 meses) | IC de 95% | p-valor | Granger: menor p, com Bonferroni |
|---|---:|---|---:|---:|
| Óleo de soja | 0,54 | −0,13 a 1,20 | 0,113 | 0,244 |
| Carnes | 0,26 | 0,04 a 0,48 | 0,021 | 0,285 |
| Ovo de galinha | 0,26 | 0,03 a 0,49 | 0,025 | 1,000 |
| Frango inteiro | 0,05 | −0,15 a 0,26 | 0,618 | 1,000 |
| Frango em pedaços | 0,01 | −0,20 a 0,22 | 0,929 | 0,271 |

São 77 meses por subitem, porque as 4 defasagens consomem os primeiros meses da série.

![Elasticidade acumulada](reports/figuras/elasticidade_acumulada.png)

- **Carnes e ovo:** cada 1% de alta da soja em reais vem acompanhado, em até 4 meses, de uma alta de cerca de 0,26% no subitem, e o intervalo de 95% não inclui zero.
- **Óleo de soja:** tem a maior estimativa (0,54), mas o intervalo é largo e inclui zero.
- **Frangos:** a elasticidade não se distingue de zero.
- **Ressalva:** foram testados cinco subitens. Com a correção de Bonferroni para 5 testes (limite de 1%), nenhum p-valor seria significativo. Carnes e ovo são um indício, não uma prova.

![Curvas de repasse](reports/figuras/curvas_de_repasse.png)

- **Carnes:** o repasse começa no mesmo mês (0,09) e chega a 0,23 em 2 meses. Depois disso, quase não muda.
- **Óleo de soja:** é o repasse mais rápido e o maior: 0,53 em 1 mês e 0,67 em 2 meses, com intervalos que não incluem zero do 1º ao 3º mês. No 4º mês a estimativa cai para 0,54, e o intervalo volta a incluir zero. Olhar vários horizontes também aumenta a chance de um deles excluir zero por acaso.
- **Ovo:** sobe aos poucos e só se distingue de zero no 4º mês.

![Teste de Granger](reports/figuras/granger_p_valores.png)

Nenhum subitem passa no teste de Granger, nem sem correção: o menor p-valor é 0,061 (óleo de soja, com até 4 defasagens). Os meses anteriores da soja não ajudam a prever o subitem além do que o próprio histórico do subitem já prevê.

A diferença entre os dois testes tem uma explicação provável: o Granger controla pelos meses anteriores do próprio subitem, e a regressão de repasse não. Então parte da associação medida no repasse pode ser a inércia do preço do alimento, ou choques que movem as duas séries juntas, como o câmbio.

## Estrutura do projeto

```text
notebooks/              notebooks do Databricks, executados em ordem (01 → 02 → 03)
src/soja_alimentos/     conferência da ingestão (ingestao.py), transformações PySpark (transforms.py),
                        testes estatísticos (analise.py) e gráficos em Matplotlib (graficos.py)
reports/figuras/        gráficos da última execução (os mesmos do MLflow)
dashboards/             dashboard AI/BI: gerador, consultas SQL e o .lvdash.json gerado
tests/                  testes com pytest, que rodam localmente sem Databricks
requirements.txt        bibliotecas a instalar no cluster
requirements-dev.txt    ambiente local de testes
```

## Como começar

### Rodar no Databricks

Requer Databricks Runtime 14 ou mais recente (os notebooks importam `src/` a partir da própria pasta).

1. Clone este repositório como Git folder no workspace (**Workspace → Create → Git folder**).
2. Os notebooks 01 e 03 instalam com `%pip` as bibliotecas do `requirements.txt` (yfinance, requests, statsmodels, matplotlib). pyspark, pandas, numpy e mlflow já vêm no runtime.
3. Execute `01_bronze_ingestao`, `02_silver_gold_transformacoes` e `03_analise_mlflow`, nessa ordem.

Os resultados ficam no experimento MLflow `/Shared/soja_alimentos_analise`: as métricas em **Metrics**, os gráficos e a tabela-resumo em **Artifacts → figuras**. A curva de repasse de cada subitem (`<subitem>_repasse_acumulado` e o intervalo de 95%) é registrada com a defasagem (0 a 4) como `step`. Não são necessárias credenciais nem variáveis de ambiente: os notebooks chamam APIs públicas e usam a sessão Spark do próprio workspace.

### Rodar os testes localmente

Requer Python 3.10 ou mais recente e Java 17.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Windows
# .venv/bin/python -m pip install -r requirements-dev.txt     # Linux/macOS
.venv/Scripts/python -m pytest -v
```

Os testes cobrem o dashboard (o JSON versionado igual ao gerado, a grade, os campos e os nomes das métricas lidos pelo SQL), a conferência das respostas do Yahoo Finance e do SIDRA e as novas tentativas, a curva de repasse e o registro dela no MLflow, a geração dos gráficos, o log-retorno e as defasagens sem vazamento de dados, os meses ausentes, a limpeza de `NaN` e dos valores especiais do SIDRA, o erro-padrão HAC da elasticidade acumulada e o teste de Granger, conferido contra o do statsmodels.

## Dashboard AI/BI

O dashboard **Soja × inflação de alimentos** lê os resultados no MLflow, pelas tabelas de sistema `system.mlflow`, e as séries de preço na Gold. Como as consultas rodam a cada visualização, ele mostra cada run novo sozinho assim que o run chega às tabelas de sistema (cerca de 20 minutos depois, na execução de novembro de 2026).

- **Página de resultados:** a alta da soja desde janeiro de 2020, a contagem de subitens significativos, o índice de preços (jan/2020 = 100), as elasticidades com intervalo de 95%, os p-valores do Granger em escala log, a curva de repasse de 0 a 4 meses por subitem e uma tabela-resumo.
- **Página de execuções:** a elasticidade de cada run do MLflow que terminou com sucesso, em horário de Brasília.

`dashboards/gerar_dashboard.py` gera o `soja_x_inflacao_alimentos.lvdash.json` a partir das consultas em `dashboards/sql/`. Para publicar com o Databricks CLI:

```bash
python dashboards/gerar_dashboard.py --corpo corpo.json \
  --warehouse-id <id do SQL warehouse> --parent-path /Workspace/Users/<seu usuário>/dashboards
databricks lakeview create --json @corpo.json          # devolve o dashboard_id
databricks lakeview publish <dashboard_id> --warehouse-id <id do SQL warehouse> --embed-credentials
```

Para atualizar um dashboard que já existe, gere o corpo sem `--parent-path`, rode `databricks lakeview update <dashboard_id> --json @corpo.json` e publique de novo. As consultas usam `workspace.agro` e `/Shared/soja_alimentos_analise`; se os seus forem outros, altere `dashboards/sql/` antes. Com `--embed-credentials`, quem vê o dashboard consulta os dados com as credenciais de quem o publicou.

## Fontes de dados

- [IBGE SIDRA, tabela 7060](https://sidra.ibge.gov.br/tabela/7060): IPCA, variação mensal por subitem, desde janeiro de 2020.
- Yahoo Finance, via [yfinance](https://github.com/ranaroussi/yfinance): `ZS=F` (soja na CBOT) e `USDBRL=X` (dólar). O uso dos dados segue os termos do Yahoo Finance.

Todos os dados são públicos e reais, baixados na execução; nenhum arquivo de dados é versionado no repositório.

## Limitações

- `ZS=F` emenda contratos futuros sucessivos, e cada troca de contrato pode criar um salto artificial no preço.
- A soja em reais mistura o preço em Chicago com o câmbio, e o câmbio também afeta os alimentos por outros caminhos. A elasticidade medida não separa os dois efeitos.
- O preço é o internacional convertido para reais, não o preço pago no Brasil (não inclui prêmio de porto nem frete).
- O teste de Granger indica precedência no tempo, não causalidade no sentido econômico.

## Próximos passos

- Incluir o câmbio como regressor separado, para separar o efeito da CBOT do efeito do câmbio.
- Incluir as defasagens do próprio subitem na regressão de repasse (especificação ARDL), para controlar pela inércia de preço como faz o teste de Granger.
- Trocar o preço da CBOT convertido por uma série de preço doméstico da soja no Brasil.
