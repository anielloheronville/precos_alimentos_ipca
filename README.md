# Soybean Prices vs. Food Inflation in Brazil

**English** | [Português](README.pt-BR.md)

A PySpark + Databricks pipeline and econometric study that measures how much of a change in the soybean price, in Brazilian reais, reaches food prices in Brazil's consumer price index (IPCA), and how many months it takes, from January 2020 onward.

**Status:** the unit tests pass locally, and the three notebooks ran end to end on Databricks Free Edition (serverless) in November 2026, on data from January 2020 to October 2026.

## Overview

- **Question:** when soybeans get more expensive in BRL, how much do soybean oil, beef and other meats, chicken and eggs follow, and with what lag?
- **What it does:** downloads market and inflation data, validates it before overwriting anything, builds Bronze/Silver/Gold Delta tables in Unity Catalog, runs the econometric tests, and logs metrics and charts to MLflow. An AI/BI dashboard reads the results straight from MLflow.
- **Audience:** analysts and economists following food inflation, and anyone looking for a worked example of a tested, reproducible Databricks pipeline.

A longer write-up (in Portuguese), with all the code and the reasoning behind each methodology decision, is in [projeto_soja_x_alimentos_databricks_e_pyspark.md](projeto_soja_x_alimentos_databricks_e_pyspark.md).

## Key features

- **Validated ingestion:** Yahoo Finance sometimes returns no error but an empty or partial table. Notebook 01 retries each source up to 3 times and checks coverage before overwriting the Bronze layer. If a source is still incomplete, the notebook fails and the tables stay as they were.
- **Gap-safe time series:** no return or lag is ever computed across a missing month, both in Spark (`months_between == 1`) and in the Granger test (the series is reindexed to a full monthly calendar first).
- **Distributed-lag OLS with Newey-West (HAC) standard errors:** the cumulative elasticity is the sum of the lag coefficients, and its standard error comes from the full HAC covariance matrix.
- **Granger causality per lag** (1 to 4 months), with a Bonferroni correction on the smallest p-value.
- **MLflow tracking:** each subitem's pass-through curve is logged with the lag as the MLflow `step`, so it renders as a chart in the run.
- **Dashboard as code:** the AI/BI dashboard JSON is generated from SQL files by a script, and a test fails if the committed JSON differs from the generated one.
- **37 pytest tests** that run locally without Databricks.

## Tech stack

PySpark · Delta Lake · Unity Catalog (Liquid Clustering) · Databricks AI/BI (Lakeview) · MLflow · pandas · statsmodels · Matplotlib · yfinance · pytest

## Method

- **Soybeans in BRL per 60 kg bag:** the continuous CBOT soybean contract (`ZS=F`, in US cents per bushel) multiplied by the USD/BRL rate (`USDBRL=X`). The series is the monthly average over the days when both markets were open; months with fewer than 10 valid days are dropped.
- **Food inflation:** monthly IPCA change (IBGE/SIDRA, table 7060) for five subitems: soybean oil, meats, whole chicken, chicken parts and eggs.
- **Both series** enter as monthly log returns in %.
- **For each subitem:**
  - cumulative pass-through elasticity over up to 4 months: OLS of the subitem's return on the soybean return at lags 0 to 4, with Newey-West standard errors (`maxlags=3`), and a standard error, p-value and 95% confidence interval for the sum;
  - the same regression summed up to each lag (the pass-through curve);
  - a Granger F-test for each lag order from 1 to 4, with the smallest p-value Bonferroni-corrected.

## Pipeline

```text
yfinance (ZS=F, USDBRL=X) + IBGE SIDRA 7060
        │  01_bronze_ingestao (validates responses before writing)
        ▼
Bronze   raw daily quotes and raw monthly changes
        │  02_silver_gold_transformacoes
        ▼
Silver   soybeans in BRL/bag (monthly average) · IPCA by month × subitem
        ▼
Gold     log returns + lags of 1 to 6 months
        │  03_analise_mlflow
        ▼
MLflow   elasticity, pass-through curve, adjusted R², Granger p-values and charts per subitem
```

Tables live in `workspace.agro` in Unity Catalog. To use another catalog or schema, change `CATALOG` and `SCHEMA` at the top of each notebook.

## Results (January 2020 to October 2026)

The charts come from notebook 03 and are also stored in the MLflow run under **Artifacts → figuras**, together with the summary table. The images in [`reports/figuras/`](reports/figuras/) are from the November 2026 run.

![Soybeans and food prices](reports/figuras/soja_e_alimentos.png)

From January 2020 to October 2026, soybeans in BRL rose 70%, peaking in mid-2022. Soybean oil tracked soybeans closely and rose 93%. Meats rose 65%, and chicken and eggs about 48%.

| Subitem | Elasticity (up to 4 months) | 95% CI | p-value | Granger: smallest p, Bonferroni |
|---|---:|---|---:|---:|
| Soybean oil | 0.54 | −0.13 to 1.20 | 0.113 | 0.244 |
| Meats | 0.26 | 0.04 to 0.48 | 0.021 | 0.285 |
| Eggs | 0.26 | 0.03 to 0.49 | 0.025 | 1.000 |
| Whole chicken | 0.05 | −0.15 to 0.26 | 0.618 | 1.000 |
| Chicken parts | 0.01 | −0.20 to 0.22 | 0.929 | 0.271 |

Each subitem has 77 monthly observations, because the 4 lags use up the first months of the series.

![Cumulative elasticity](reports/figuras/elasticidade_acumulada.png)

- **Meats and eggs:** each 1% rise in soybeans (BRL) is followed, within 4 months, by a rise of about 0.26% in the subitem, and the 95% interval excludes zero.
- **Soybean oil:** the largest estimate (0.54), but the interval is wide and includes zero.
- **Chicken:** the elasticity is indistinguishable from zero.
- **Caveat:** five subitems were tested. With a Bonferroni correction for 5 tests (1% threshold), no p-value would be significant. Meats and eggs are evidence, not proof.

![Pass-through curves](reports/figuras/curvas_de_repasse.png)

- **Meats:** pass-through starts in the same month (0.09) and reaches 0.23 within 2 months, then barely changes.
- **Soybean oil:** the fastest and largest pass-through: 0.53 after 1 month and 0.67 after 2, with intervals that exclude zero from month 1 to month 3. At month 4 the estimate falls to 0.54 and the interval includes zero again. Looking at several horizons also raises the chance that one of them excludes zero by chance.
- **Eggs:** rises gradually and only becomes distinguishable from zero at month 4.

![Granger test](reports/figuras/granger_p_valores.png)

No subitem passes the Granger test, even before correction: the smallest p-value is 0.061 (soybean oil, up to 4 lags). Past soybean prices do not help predict the subitem beyond what the subitem's own history already predicts.

The likely reason the two tests disagree: Granger controls for the subitem's own past, and the pass-through regression does not. Part of the association in the pass-through regression may therefore be food-price inertia, or shocks that move both series together, such as the exchange rate.

## Project structure

```text
notebooks/              Databricks notebooks, run in order (01 → 02 → 03)
src/soja_alimentos/     ingestion checks (ingestao.py), PySpark transforms (transforms.py),
                        statistical tests (analise.py) and Matplotlib charts (graficos.py)
reports/figuras/        charts from the latest run (same as in MLflow)
dashboards/             AI/BI dashboard: generator, SQL queries and the generated .lvdash.json
tests/                  pytest suite, runs locally without Databricks
requirements.txt        libraries to install on the cluster
requirements-dev.txt    local test environment
```

## Getting started

### Run on Databricks

Requires Databricks Runtime 14 or later (the notebooks import `src/` relative to their own folder).

1. Clone this repository as a Git folder in your workspace (**Workspace → Create → Git folder**).
2. Notebooks 01 and 03 install the libraries in `requirements.txt` (yfinance, requests, statsmodels, matplotlib) with `%pip`. pyspark, pandas, numpy and mlflow come with the runtime.
3. Run `01_bronze_ingestao`, `02_silver_gold_transformacoes` and `03_analise_mlflow`, in that order.

Results go to the MLflow experiment `/Shared/soja_alimentos_analise`: metrics under **Metrics**, charts and the summary table under **Artifacts → figuras**. The pass-through curve of each subitem (`<subitem>_repasse_acumulado` and its 95% interval) is logged with the lag (0 to 4) as `step`. No credentials or environment variables are needed: the notebooks call public APIs and use the workspace's own Spark session.

### Run the tests locally

Requires Python 3.10+ and Java 17.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Windows
# .venv/bin/python -m pip install -r requirements-dev.txt     # Linux/macOS
.venv/Scripts/python -m pytest -v
```

The tests cover the dashboard (committed JSON equals generated JSON, layout grid, fields and metric names read by the SQL), the Yahoo Finance and SIDRA validation and retries, the pass-through curve and its MLflow logging, chart generation, log returns and leakage-free lags, missing months, cleanup of `NaN` and SIDRA special values, the HAC standard error of the cumulative elasticity, and the Granger test, checked against statsmodels.

## AI/BI dashboard

The **Soja × inflação de alimentos** dashboard reads results from MLflow through the `system.mlflow` system tables, and price series from the Gold table. Queries run on every view, so the dashboard picks up each new run automatically once it reaches the system tables (about 20 minutes after the November 2026 run).

- **Results page:** soybean rise since January 2020, count of significant subitems, price index (Jan 2020 = 100), elasticities with 95% intervals, Granger p-values on a log scale, the 0-to-4-month pass-through curve per subitem, and a summary table.
- **Runs page:** the elasticity from every successful MLflow run, in Brasília time.

`dashboards/gerar_dashboard.py` builds `soja_x_inflacao_alimentos.lvdash.json` from the queries in `dashboards/sql/`. To deploy it with the Databricks CLI:

```bash
python dashboards/gerar_dashboard.py --corpo corpo.json \
  --warehouse-id <sql-warehouse-id> --parent-path /Workspace/Users/<your-user>/dashboards
databricks lakeview create --json @corpo.json          # returns the dashboard_id
databricks lakeview publish <dashboard_id> --warehouse-id <sql-warehouse-id> --embed-credentials
```

To update an existing dashboard, generate the body without `--parent-path`, run `databricks lakeview update <dashboard_id> --json @corpo.json` and publish again. The queries use `workspace.agro` and `/Shared/soja_alimentos_analise`; edit `dashboards/sql/` first if yours differ. With `--embed-credentials`, viewers query the data with the publisher's credentials.

## Data sources

- [IBGE SIDRA, table 7060](https://sidra.ibge.gov.br/tabela/7060): IPCA monthly change by subitem, from January 2020.
- Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance): `ZS=F` (CBOT soybeans) and `USDBRL=X` (exchange rate). Use of the data is subject to Yahoo Finance's terms.

All data are real public data downloaded at run time; no data files are committed to the repository.

## Limitations

- `ZS=F` stitches successive futures contracts together, and each roll can create an artificial price jump.
- Soybeans in BRL combine the Chicago price and the exchange rate, and the exchange rate also affects food prices through other channels. The measured elasticity does not separate the two.
- The price is the international price converted to BRL, not the price paid in Brazil (no port premium or freight).
- Granger causality indicates precedence in time, not economic causation.

## Next steps

- Add the exchange rate as a separate regressor to split the CBOT effect from the currency effect.
- Add the subitem's own lags to the pass-through regression (an ARDL specification), so it controls for price inertia the way the Granger test does.
- Replace the converted CBOT price with a domestic Brazilian soybean price series.
