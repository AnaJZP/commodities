# Full replication: make all   (about 15 minutes on a 2-core laptop)
PY ?= python3

all: data forecasts backtest figures post tables paper

data:
	bash scripts/00_fetch_data.sh
	$(PY) scripts/01_build_data.py

forecasts:
	$(PY) scripts/02_forecast.py

backtest:
	$(PY) scripts/03_backtest.py

figures:
	$(PY) scripts/04_figures.py

post:
	$(PY) scripts/06_post_sample_metals.py

tables:
	$(PY) scripts/05_latex_tables.py

paper: tables
	cd paper/Definitions && for f in logo-mdpi logo-ccby logo-updates; do [ -f $$f-eps-converted-to.pdf ] || epstopdf $$f.eps --outfile=$$f-eps-converted-to.pdf; done
	cd paper && latexmk -pdf -interaction=nonstopmode manuscript.tex

clean:
	rm -rf data/processed/* results/tables/* results/figures/*

.PHONY: all data forecasts backtest figures post tables paper clean
