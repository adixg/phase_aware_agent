# Model comparison

A shared place to test any model on the three prediction tasks, under one set of rules, against the same references.
Results live in `results/` (in git, so the team sees each other's), and per-row predicted-against-actual files in
`data/freeinference/compare/<task>/<model>.csv`.

| Task | One row per | Predict | Scored by (lower is better) | Decision steps |
|---|---|---|---|---|
| `next_tool` | request, at admission | which tool its response calls: 17 probabilities (16 tools, or the turn ends) | Brier score | 3, 5, 10, 20 |
| `tool_duration` | request whose response called a tool | the round's time, seconds (capped at 3,600) | CRPS, seconds | 1, 2, 5, 10, 20 |
| `time_left` | user turn, at its start | the system's own seconds left in the session | CRPS, seconds | turns 0, 1, 2, 5 |

Also reported: log loss, top-1 and top-3 accuracy and top-1 calibration error for `next_tool`; MAE of the median and
how often the actual falls below the forecast's 10th, 50th and 90th percentiles for the time tasks.

## Rules (protocol.py)

* **Fit** May 17 - Aug 15, **tune** Aug 16 - 22, **validate** Aug 23 - Sep 1, **held out** Sep 2 - 5 (never read).
* A model is a config in `configs/<name>.json`. **Commit it before running anything**; the runner refuses an
  uncommitted or edited config, so the settings are on record before any score is seen.
* A config's grid holds at most 12 settings. `--tune` tries them all on the tuning week and keeps the best.
* `--validate` refits the chosen setting on fit + tune and scores the validation week **once per model name**; a second
  run is refused. A new idea is a new config with a new name.
* Every validation also scores the task's **baseline** (a simple table) and **reference** (our current table model) on
  the same rows: the relative reduction of the primary score, averaged over the decision steps, with a 95% bootstrap
  interval over sessions. Our earlier bar was a 5% reduction with the interval above zero.

## Run

```sh
pip install -e '.[predictors]'           # numpy, orjson, zstandard, huggingface_hub, scikit-learn
# the rows: see analysis/dag/README.md section 1 (download, build --week all, online and session rows)
python -m prediction.compare.run --model softmax_next_tool --tune
python -m prediction.compare.run --model softmax_next_tool --validate
python -m prediction.compare.run --leaderboard
```

**Predicted-against-actual file for a next-tool model** (one row per request, the model next to predictor 1 and the
baseline, every class's probability; the columns are in the README written beside it):

```sh
python -m analysis.dag.predictions_vs_actual --split compare --week validation             # the trees, Aug 23 - Sep 1
python -m analysis.dag.predictions_vs_actual --split compare --week fit                    # the same, on their training days (in-sample)
python -m analysis.dag.predictions_vs_actual --split compare --week tune --model softmax_next_tool
```

Output: `data/freeinference/predictions/compare/<week>/next_tool_<model>.csv`. The trees reuse the model saved by
`python -m prediction.compare.explain_gbt` if present, otherwise refit (about 5 minutes).

## Add your model

1. Write a class in `models/` with this interface, and register it in `models/__init__.py`:

   ```python
   class MyModel:
       task = "next_tool"                    # or "tool_duration", "time_left"
       def __init__(self, **settings): ...   # one entry of your config's grid
       def fit(self, rows): ...              # rows of the fit window: dicts (fields below)
       def proba(self, rows): ...            # next_tool: array rows x 17, each row a probability over CLASSES
       def points(self, rows): ...           # time tasks: one array per row of samples or percentiles, in seconds
   ```

   For the time tasks, return enough points to describe the distribution (the tables return 200 evenly spaced
   percentiles). One point per row is allowed: CRPS then equals the absolute error.

2. Add `configs/<name>.json`: `{"task", "kind": <registry name>, "role": "challenger", "grid": [settings, ...], "notes"}`.
3. Commit both, then `--tune` (if the grid has more than one setting) and `--validate`. Commit `results/` afterwards.

**Fields.** Rows come from the existing loaders (`tasks.py`), so their fields are documented there:
`analysis/dag/tool_eval.py` (next tool: previous three tools, step, harness, model, dominant tool, previous round's
errors, width, result tokens and finish reason), `analysis/dag/duration_eval_16w.py` (tool duration: the tool, the one
before, width, previous round's time, the same tool's last time this session, harness, model) and
`analysis/dag/session.py` (time left: turn index, user history, previous turns, first prompt size, harness, model).
Every feature is known at the decision point. **Never use a label field as a feature**: `next_cat`, `dur_ms`, and in
turn rows `rem_*`, `cur_*` and `fut_*` (listed in `tasks.LABEL_FIELDS`).

## Models registered

| Name | Task | Role |
|---|---|---|
| `prev_tool_table` | next_tool | baseline: step and previous tool |
| `table_next_tool` | next_tool | reference: predictor 1, previous three tools, harness, dominant tool |
| `softmax_next_tool` | next_tool | challenger: multinomial logistic regression, 6 settings |
| `gbt_next_tool` | next_tool | challenger: gradient-boosted trees, 6 settings |
| `gbt_duration` | tool_duration | challenger: gradient-boosted trees over 33 time bins (a full distribution), 6 settings |
| `lognormal_duration` | tool_duration | challenger: ridge regression of log time, constant or modelled spread (a log-normal), 8 settings |
| `softmax_duration` | tool_duration | challenger: multinomial logistic regression over the trees' 33 time bins, 6 settings |
| `category_table` | tool_duration | baseline: tool category |
| `table_duration` | tool_duration | reference: predictor 2, category, same tool's last time, previous round's time |
| `turn_index_table` | time_left | baseline: turn index |
| `table_time_left` | time_left | reference: predictor 3, user's past session time, harness |
