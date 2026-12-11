# One-word entry points for the artifact. PYTHON and WORKERS can be overridden: make c1 WORKERS=4
PYTHON ?= python
export PYTHON

.PHONY: help test figures data c1 c3 quick rerun-figures check c2 predictors oracle trace-figures sigma

help:
	@echo "make test           unit tests (under a minute)"
	@echo "make figures        redraw the report's scheduling figures from results/sweeps (seconds)"
	@echo "make c2             claim C2: real vLLM against the simulator (seconds)"
	@echo "make data           download and prepare the trace (10-20 min, once)"
	@echo "make quick          C1 and C3 on two days, then compare with the report (minutes)"
	@echo "make c1 / make c3   the full sweeps behind claims C1 and C3 (see README for times)"
	@echo "make rerun-figures  draw the figures from a full rerun (results/rerun)"
	@echo "make check          compare a full rerun with the report's results"
	@echo "make predictors     claim C4: the predictor gates of Table 4 (about 15 min, 14 GB)"
	@echo "make oracle         claim C5: the oracle experiments (about 3 min)"
	@echo "make trace-figures  report Figures 1-2 (after make predictors, which builds the trace rows)"
	@echo "make sigma          report Table 13, the forecasts' log error (after make predictors; about 7 min, 13 GB)"

test:
	$(PYTHON) -m pytest -q tests

figures:
	$(PYTHON) scripts/final_slides.py --results results/sweeps --out figures

c2:
	$(PYTHON) scripts/compare_vllm_edf.py results/traces/pressure-741827*

data:
	bash experiments/prepare_data.sh

quick:
	QUICK=1 bash experiments/c1_ordering.sh
	QUICK=1 bash experiments/c3_forecast_error.sh
	$(PYTHON) experiments/compare.py results/rerun_quick

c1:
	bash experiments/c1_ordering.sh

c3:
	bash experiments/c3_forecast_error.sh

rerun-figures:
	$(PYTHON) scripts/final_slides.py --results results/rerun --out figures/rerun

check:
	$(PYTHON) experiments/compare.py results/rerun

predictors:
	bash experiments/c4_predictors.sh

oracle:
	bash experiments/c5_oracle.sh

trace-figures:
	$(PYTHON) -m analysis.presentation.trace_figures

sigma:
	$(PYTHON) -m analysis.dag.combined_eval --week tune --workers 1
	$(PYTHON) -m analysis.dag.predictions_vs_actual --week tune
	$(PYTHON) -m analysis.dag.predictions_vs_actual --week validation
	$(PYTHON) -m analysis.dag.forecast_sigma
