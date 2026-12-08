# Machine-Learning Views, Geopolitical Risk and Black–Litterman Allocation in Commodity Futures

Replication package for the manuscript of the same title by Ana Lorena Jiménez-Preciado, Ambrosio Ortíz-Ramírez and Josue Alan Cantu-Esquivel (Escuela Superior de Economía, Instituto Politécnico Nacional), prepared for *Commodities* (MDPI). Contact: ajimenezp@ipn.mx.

Repository: https://github.com/AnaJZP/commodities

Everything in the paper — every number, table and figure — is produced by the scripts in this repository from public data. Nothing is typed by hand.

## What the study does

1. Builds monthly excess returns for 15 commodity futures (energy, precious metals, industrial metals and grains) from end-of-month futures curves, January 1990 to April 2023.
2. Forecasts each commodity's **relative** return for the next month with XGBoost, using carry, momentum, basis momentum, volatility, value, market and dollar signals, the global Geopolitical Risk (GPR) index of Caldara and Iacoviello (2022) and a **producer-country GPR index** built for each commodity.
3. Turns the forecasts into Black–Litterman views. The uncertainty of each view (Ω) is the model's own recent out-of-sample error, so the portfolio leans on the model only as much as the model has earned.
4. Compares the result, out of sample from January 2003 to April 2023, against equal weights, inverse volatility (the Black–Litterman prior), sample mean–variance, mean–variance on raw XGBoost forecasts, and Black–Litterman with ridge views or with XGBoost views that ignore geopolitics.
5. Opens the model with SHAP values to see which signals drive the views, and whether geopolitics matters more when the world is tense.
6. Runs a post-sample stress test on all 15 commodities from May 2023 to November 2026 using free proxies (LME cash/3-month prices and gold and silver spot for eight metals; rolled front-month futures for energy, grains and platinum), validated against the archive before May 2023, with the design frozen.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make all          # fetch data, build panel, forecast, backtest, figures, tables, paper
```

Step 6 (the post-sample stress test) needs two files that are not distributed here because their providers do not allow redistribution: `data/external/westmetall_monthend_2008_2026.csv` (LME prices; rebuild it with `scripts/extract_westmetall.js`) and `data/external/yahoo_front_month_daily.csv` (Yahoo Finance; rebuild it with `scripts/extract_yahoo.js`). Instructions are inside each script. Everything else runs from public sources.

Or step by step:

| Step | Command | Output |
|---|---|---|
| 0 | `bash scripts/00_fetch_data.sh` | raw data in `data/raw/` (pinned commits); `REFRESH_GPR=1` also refreshes the GPR file |
| 1 | `python3 scripts/01_build_data.py` | panel in `data/processed/`, `results/tables/data_validation.csv` |
| 2 | `python3 scripts/02_forecast.py` | walk-forward forecasts, CV errors, SHAP values (~10 min, 2 cores) |
| 3 | `python3 scripts/03_backtest.py` | forecast accuracy, performance, tests, robustness |
| 4 | `python3 scripts/04_figures.py` | figures in `results/figures/` |
| 6 | `python3 scripts/06_post_sample.py` | post-sample stress test on all 15 commodities with free proxies, May 2023–Nov 2026 (~30 min) |
| 5 | `python3 scripts/05_latex_tables.py` | LaTeX tables in `paper/tables/` (run after step 6) |
| 6 | `cd paper && latexmk -pdf manuscript.tex` | the manuscript |

All design choices (universe, roll calendars, producer countries, hyperparameter grid, Black–Litterman parameters, costs) live in `src/blcx/config.py`. The random seed is fixed.

## Data

| Source | Content | Licence |
|---|---|---|
| Farag, Snudden & Upton (2024), [SSEconomics/commodity-spot-and-futures-data](https://github.com/SSEconomics/commodity-spot-and-futures-data) | End-of-month futures settlements by nearby contract, 17 commodities, 1990–2023; end-of-month spot prices | CC BY 4.0, academic use |
| Caldara & Iacoviello (2022), GPR index, official file from [matteoiacoviello.com/gpr.htm](https://www.matteoiacoviello.com/gpr.htm). Pinned copy in `data/external/data_gpr_export.xls` (downloaded 2026-12-08, data through Nov-2026, SHA-256 `78b4329f…9c7d`) | Global GPR, threats, acts, and 44 country-level series | free for research |
| Federal Reserve H.10 via [datasets/exchange-rates](https://github.com/datasets/exchange-rates) | Monthly exchange rates, used for a DXY-weighted dollar index | public domain |
| [Westmetall](https://www.westmetall.com/en/markdaten.php), pinned copy `data/external/westmetall_monthend_2008_2026.csv` (month-end values, extracted 2026-12-08) | LME official cash and 3-month prices (Cu, Al, Pb, Ni, Sn, Zn), London gold fixing, fine silver (EUR/kg), ECB EUR/USD | post-sample stress test only. **LME prices are licensed data: keep this file out of public repositories** (it is in `.gitignore`); rebuild it with `scripts/extract_westmetall.js` |
| Yahoo Finance, front-month continuous futures CL=F, HO=F, NG=F, ZC=F, ZW=F, ZS=F, PL=F; local copy `data/external/yahoo_front_month_daily.csv` (daily settlements, extracted 2026-12-08) | Proxies for WTI, heating oil, natural gas, corn, wheat, soybeans and platinum | post-sample stress test only. Not redistributed (it is in `.gitignore`); rebuild it with `scripts/extract_yahoo.js` |
| FRED, series TB3MS, pinned copy `data/external/TB3MS.csv` | 3-month Treasury bill rate | post-sample stress test only |

`scripts/01_build_data.py` checks every futures series against its spot price: the correlation is 0.84–0.997 and the average futures-minus-spot gap matches the average carry, which confirms that contracts are matched correctly across rolls.

## LaTeX

The manuscript uses the official MDPI APA template (`paper/Definitions/mdpi.cls` v6.5e, 2026-11-09; *Commodities* uses APA author–date references) with the bibliography in `paper/references.bib`. Compile with `latexmk -pdf` (runs BibTeX automatically). On Debian/Ubuntu you need `texlive-latex-extra`, `texlive-plain-generic`, `texlive-font-utils`, `texlive-fonts-extra` and `texlive-humanities`; a full TeX Live or MacTeX installation already has everything.

## Layout

```
src/blcx/        library code (data, features, models, Black–Litterman, backtest, tests)
scripts/         numbered pipeline steps
data/raw/        downloaded sources (not edited)
data/processed/  derived panel, forecasts, weights, SHAP values
results/         tables (CSV) and figures (PDF/PNG)
paper/           MDPI LaTeX manuscript
```

## Data licences

The data remain under the terms of their original providers; please cite the original sources listed above.
