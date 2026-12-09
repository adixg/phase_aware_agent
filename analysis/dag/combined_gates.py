"""Decision rules for the online combined time-left predictor, fixed before it was scored.

What it predicts. At the admission of every request (event A), the system's own time the session still needs: the rest
of the current turn (this request included) plus every later turn, each as modelled GPU work plus the round times between
requests. User pauses are left out, as in predictor 3. The forecast updates at every request as the session unfolds.

The forecasts compared (analysis/replay/timeleft_sidecar.py builds all three from the same fitted models):
  hist   rest of the turn from a history table (step bucket, previous tool); later turns from the turn-index-only table
                                                                                                  (the baseline)
  p3     rest of the turn as in hist; later turns from predictor 3's chain (user's past session time, harness)
  comb   rest of the turn simulated forward with predictor 1 (next tool, or the turn ends) and predictor 2 (how long that
         tool takes), each request's own model time drawn from history; later turns as in p3     (the predictor tested)
Each is a distribution: 16 rest-of-turn points (evenly spaced percentiles for hist and p3, simulated paths for comb) plus
200 evenly spaced percentiles of the later-turns distribution, every pair summed (3,200 points).

Nothing is tuned. Every component keeps the settings its own test froze (tools16w, duration16w, session16w), and the
combination's settings (16 rest points, 200 future points, at most 200 simulated requests per turn, history-table
strength 80) were fixed when the forecast builder was written, before any of it was scored.

Data. The 16-week split (analysis/dag/splits.py). The gated read is the validation week, Aug 16-22, ONCE, with every model
fitted on May 17 - Aug 15, as each predictor's own validation was. The combined forecast has never been scored there;
its components were scored there one at a time. Aug 23 - Sep 1 stays unused, kept fresh for the model-class comparison;
Sep 2-5 stays held out. The tuning week (Aug 9-15, models fitted on the fit weeks) is also written out for inspection and
decides nothing.

Gate.
  Metric    CRPS in seconds of the forecast distribution against the actual time left (the rest of the turn plus the
            later turns, from the DAG labels rem_path_s and fut_path_s), at the decision steps in GATE_STEPS (requests
            already started in the turn), each turn counted once per step; the relative reduction of comb over hist is
            averaged over the steps, with a paired 95% bootstrap interval over sessions (BOOTSTRAP draws).
  Pass      relative reduction >= OFFLINE_MIN and the interval's lower end above 0.
  Reported  comb against p3 (what predictors 1 and 2 add), p3 against hist (what predictor 3 adds), and per step the
            mean, the scores and how often the actual falls below the forecast's 10th, 50th and 90th percentiles.
"""

from analysis.dag.splits import FIT_DAYS, HELDOUT_DAYS, TUNE_DAYS, VALIDATION_DAYS  # noqa: F401

OFFLINE_MIN = 0.05
GATE_STEPS = (0, 1, 2, 5, 10)
BOOTSTRAP = 1000
MAIN, BASELINE = "comb", "hist"
