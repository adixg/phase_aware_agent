# Remaining Session Time Prediction

CatBoost MultiQuantile had the lowest retrospective CRPS at **3,104.78 s**, ahead of quantile HistGradientBoosting by **0.43 s**. CatBoost reduced CRPS by **4.17%** against the statistical reference (95% paired session-bootstrap CI **2.25% to 6.24%**), below the earlier **5%** threshold. Its estimated improvement over the original distributional GBT was **0.58%** (CI **−0.80% to 1.97%**).

| Model | CRPS (s) | Median MAE (s) | Reduction vs historical | Reduction vs reference | P10 / P50 / P90 coverage |
|---|---:|---:|---:|---:|---:|
| Historical baseline | 3,446.09 | 3,938.59 | — | −6.18% | 8.07% / 46.11% / 86.44% |
| Statistical reference | 3,243.17 | 3,872.75 | +5.81% | — | 10.70% / 49.92% / 89.17% |
| Original distributional GBT | 3,120.37 | **3,745.86** | +9.19% [6.66, 11.68] | +3.60% [1.60, 5.76] | 9.81% / 48.75% / 87.37% |
| LightGBM quantile | 3,119.24 | 3,757.59 | +9.31% [7.17, 11.68] | +3.72% [1.78, 5.88] | 10.43% / 48.93% / 86.63% |
| CatBoost MultiQuantile | **3,104.78** | 3,755.34 | +9.74% [7.46, 12.17] | +4.17% [2.25, 6.24] | 10.96% / 49.70% / 86.45% |
| Quantile HistGradientBoosting | 3,105.22 | 3,761.90 | +9.71% [7.39, 12.23] | +4.14% [2.19, 6.31] | 10.74% / 49.63% / 86.61% |

CRPS and median MAE equally weight decisions at turns 0, 1, 2, and 5. Relative improvements average per-turn reductions with 1,000 paired session-bootstrap draws for challengers. Coverage pools all scored rows. The slide shows observed minus nominal coverage in percentage points so differences near the calibration target remain visible. The CSV includes the exact per-turn CRPS and coverage.

### Long sessions

The fit+tune turn-0 P90 cutoff was 4,834.06 s. The validation tail contained 323 sessions and 1,188 scored rows.

| Model | Pooled long-session CRPS (s) | Turn-averaged reduction vs reference (95% CI) | Long-session P90 coverage |
|---|---:|---:|---:|
| Historical baseline | 16,250.36 | — | 22.73% |
| Statistical reference | 14,385.91 | — | 54.63% |
| Original distributional GBT | 14,250.48 | +1.35% [−1.09, 3.61] | 47.14% |
| LightGBM quantile | 14,378.03 | +0.34% [−1.83, 2.39] | 46.13% |
| CatBoost MultiQuantile | 14,271.39 | +1.15% [−1.09, 3.15] | 47.47% |
| Quantile HistGradientBoosting | 14,246.77 | +1.26% [−0.88, 3.37] | 46.21% |

For all three quantile models, the long-session CRPS intervals against both the reference and original GBT include zero. The statistical reference retained the highest P90 coverage in both the full cohort and the realized-long subset.

### Scheduling implication

CatBoost is the first learned candidate to test for P50-based LLF at user-turn starts. Keep the statistical reference in the replay comparison, particularly for policies that rely on P90. The original GBT had the lowest median MAE, and the learned models have similar retrospective CRPS. Request-ready updates and policy impact require a separate replay with matched deadlines and resources. This experiment measured offline forecasts.

### Protocol and reproducibility

The runners used the canonical turn-start feature allowlist and `rem_path_s` label. The three grids were committed in `3260401` before scoring. Models fit on May 17–Aug 15, selected settings on Aug 16–22, and refit on May 17–Aug 22 before scoring Aug 23–Sep 1, 2026 once per model. Sep 2–5 was excluded. The matched cohort had 6,843 turns from 2,220 sessions. The split check found disjoint sessions and unique keys, the 3,000-turn fit audit found zero feature changes after future scrambling, and 103 targeted tests passed.

All selected models trained 19 fixed quantiles on `log1p(rem_path_s)`. Forecasts were monotonically rearranged, interpolated to the shared 200 equal-weight points on the log scale, and transformed to seconds. No maximum duration was imposed. The original GBT and control summaries came from its saved diagnostics. New runner files matched its row keys, rounded labels, and both controls' metrics. Direct paired comparisons with original GBT use shared runner CSV scores rounded to four decimals.

The result JSON in this folder records package versions and the cohort digest. The new tuning and validation JSON files are in [the time-left results directory](../../prediction/compare/results/time_left). To regenerate only the presentation artifacts, run `python presentation-analysis/remaining-session-time-additional/plot.py` from the repository root. This uses saved aggregates.
