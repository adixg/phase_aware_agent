# Presentation figures (prediction)

```sh
pip install -e '.[analysis,predictors]'
python -m analysis.presentation.figures
```

Writes `data/freeinference/presentation/figures/*.png` (200 dpi) and `tables/*.csv` (the numbers behind each figure).
Neither is tracked; rerun the script to rebuild them.

**It scores nothing new.** It reads only the per-row predicted-against-actual files that the validation runs already
wrote, so no week is read a second time:

| Source | Week | Made by |
|---|---|---|
| `data/freeinference/predictions/validation/*.csv` | Aug 16-22 (validation of predictors 1-3 and the combined forecast) | `python -m analysis.dag.predictions_vs_actual`, `analysis/dag/combined_eval.py` |
| `data/freeinference/compare/next_tool/*.csv` | Aug 23 - Sep 1 (validation of the model comparison) | `python -m prediction.compare.run --validate` |
| `data/freeinference/compare/next_tool/gbt_next_tool_internals.json` | importance: fit to Aug 15, scored Aug 16-22 | `python -m prediction.compare.explain_gbt` |
| `data/freeinference/compare/tool_duration/gbt_duration_internals.json`, `gbt_duration_tune_rows.csv` | importance and per-tool scores: fit to Aug 15, scored Aug 16-22 | `python -m prediction.compare.explain_gbt --model gbt_duration` |

The two groups use **different weeks**; each figure names its week, and their numbers should not share one table.
To attach each request's harness to the comparison files, the script also rebuilds the next-tool feature rows of
Aug 23 - Sep 1 (features only, no scoring).

## Figures

| File | Shows | Week |
|---|---|---|
| `01_gates` | Each predictor's score reduction over its baseline, with 95% interval and the 5% bar: predictors 1 and 3 pass, 2 and the combined forecast fail | Aug 16-22 |
| `02_next_tool_brier` | Brier of the four next-tool models; trees +2.9% over predictor 1, softmax level with it | Aug 23 - Sep 1 |
| `03_next_tool_accuracy` | Top-1 and top-3 accuracy of the same four | Aug 23 - Sep 1 |
| `04_next_tool_by_step` | Brier at steps 3, 5, 10, 20 | Aug 23 - Sep 1 |
| `05_next_tool_by_harness` | Trees against predictor 1 per harness (rows pooled across steps, harnesses with >= 30 sessions) | Aug 23 - Sep 1 |
| `06_next_tool_reliability` | Reliability of each model's top guess, with its calibration error | Aug 23 - Sep 1 |
| `07_next_tool_confusion` | The trees' top guess for each actual tool, as a share of the row | Aug 23 - Sep 1 |
| `08_feature_importance` | Rise in Brier when each of the trees' features is shuffled | Aug 16-22 |
| `09_time_calibration` | Where the actual falls inside each time forecast (flat = calibrated), and coverage below p10/p50/p90 | Aug 16-22 |
| `10_time_left_by_length` | Predictor 3's forecast against the actual time left, log scale, with binned medians | Aug 16-22 |
| `11_time_left_ranking` | Share of session pairs put in the right shortest-first order (same day, same turn index, users with a history) | Aug 16-22 |
| `12_combined_by_step` | The online forecast and predictor 3 alone against the history baseline, at each step of the turn | Aug 16-22 |
| `13_combined_attribution` | Where the online forecast's gain comes from: all three vs the baseline, predictor 3 alone vs the baseline, predictors 1 + 2 added to predictor 3; and the share of the actual time left that lies in the rest of the current turn | Aug 16-22 |
| `15_duration_crps` | CRPS of every validated tool-duration challenger (gradient-boosted trees, softmax over time bins, log-normal regression), predictor 2 and the category table, with each challenger's reduction over predictor 2 and its 95% interval (from `prediction/compare/results/tool_duration/<model>.json`) | Aug 23 - Sep 1 |
| `14_duration_trees` | The tool-duration trees: rise in CRPS when each feature is shuffled, and their CRPS reduction over predictor 2 per tool (skipped until `explain_gbt --model gbt_duration` has run) | Aug 16-22 |

## Method notes

* Reductions are `1 - mean(model score) / mean(baseline score)`, averaged over the decision steps unless the figure says
  pooled; intervals come from 1,000 bootstrap draws over sessions (seed 0), as in the gates.
* Calibration of the time forecasts uses the randomised probability integral transform: a value drawn between the
  `cdf_below_actual` and `cdf_at_actual` columns, uniform on 0-1 when the forecast is calibrated.
* Ranking counts a tie in the forecast as half right. The baseline (turn-index table) gives every session at the same
  turn the same forecast, so it scores exactly 50%.
* Colours follow the entity across figures: trees blue, softmax green, the table predictors orange, the combined
  forecast violet, baselines grey.
