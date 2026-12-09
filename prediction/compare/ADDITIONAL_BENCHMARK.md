# Additional next-tool models

The extension adds CatBoost, LightGBM and ExtraTrees to the existing comparison registry. Each uses the same seven categorical and four numeric admission fields as GBT, including the step cap of 200. The canonical loader takes features from event A and links event R only to obtain the supervised label. All three estimators map their probability columns back to the shared ordering of 17 classes.

- CatBoost takes categorical strings with an explicit missing token. It one-hot encodes low-cardinality fields and computes categorical statistics during fitting for higher-cardinality fields. Missing numerics retain NaN.
- LightGBM splits categoricals natively using vocabularies from the fit rows, with unseen levels routed as missing. It handles numeric NaNs natively.
- ExtraTrees uses sparse one-hot encoding with vocabularies from the fit rows. An unseen level produces zeros for that field. Missing numerics are filled with zero and identified by separate missingness indicators.

The frozen configurations give each model two candidates, one fixed seed and five CPU threads. Train on May 17–Aug 15, pick by Brier on Aug 16–22, and refit the selected setting on May 17–Aug 22. Validate once on Aug 23–Sep 1, a window the team had already viewed. This export contains 2,171,252 events on 108 dates ending Sep 1, 2026. The held-out dates Sep 2–5 were excluded from the run.

## Reproduce

From the repository root with a date-bounded canonical `data/freeinference/dag_all/online_rows.csv.gz`:

```sh
python -m pip install -e '.[predictors]'
python -m pip install catboost==1.2.10 lightgbm==4.7.0 scikit-learn==1.7.2 pandas==2.3.3 matplotlib==3.10.9
python -m prediction.compare.additional_benchmark --mode tune
python -m prediction.compare.additional_benchmark --mode validate --matched-dir /path/to/matched
python -m prediction.compare.run --leaderboard
git fetch origin track3/gradient-boosting-predictor
python -m prediction.compare.present_additional
python -m pytest -q tests/test_compare.py tests/test_compare_additional.py tests/test_tool.py tests/test_dag.py
```

LightGBM on macOS also requires the OpenMP runtime. The run JSONs record the Python, platform and library versions. The validation command needs the prior matched audit's local `m.json`, `x.json`, and five per-model `.npy` arrays. The two JSONs contain request keys, labels and class order for the shared models and XGBoost, respectively. The arrays contain the corresponding probabilities in that row order and are kept outside Git. These cached reconstructions let the benchmark reuse the original runner's scoring, step weighting and paired session bootstrap without refitting the established models. Each new model writes an ignored per-request CSV and a small committed JSON.

The main CSV carries the original published results for all five established models. Exact request-key, label and step matching was verified against their archived reconstructions. The original prediction files for the shared models were unavailable, so the original runs cannot be matched independently at row level. Relative Brier improvements all use the shared historical baseline, averaging the four step-specific reductions. The original XGBoost publication used its own prior-tool baseline and reported 8.23%. Its common-baseline reduction is recomputed from the published step means.

The comparison is descriptive. XGBoost tuned Aug 9–15, refit through Aug 15, and uses a different feature encoding. The historical and statistical tables use smaller feature sets, softmax uses transformed and crossed inputs, and shared GBT uses an internal fit-only split for early stopping. The new models use the full fit window with fixed iteration limits and different categorical handling.
