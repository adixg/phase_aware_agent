"""The rules every model in the comparison follows. Change nothing here without telling the team: results are only
comparable while these stay fixed.

Windows (in time order; analysis/dag/splits.py holds the days):
  fit         May 17 - Aug 15   what a model learns from while it is being tuned
  tune        Aug 16 - Aug 22   where a model's settings are chosen, as often as its config's grid allows
  validation  Aug 23 - Sep 1    read ONCE per model, after its settings are frozen and it is refitted on fit + tune
  held out    Sep 2 - Sep 5     never read

The first table models were tuned on Aug 9-15 and validated on Aug 16-22; in this comparison those weeks are training
and tuning data. No 16-week model has read Aug 23 - Sep 1, so it is fresh for every model, the reference models included.

Decision points per task are the ones each predictor's own test gated: the steps where every reference chain can act.
"""

from __future__ import annotations

import os
import subprocess

from analysis.dag import splits

FIT_DAYS = splits.FIT_DAYS + splits.TUNE_DAYS                  # May 17 - Aug 15
TUNE_DAYS = splits.VALIDATION_DAYS                             # Aug 16 - Aug 22
VALIDATION_DAYS = splits.EXPOSED_DAYS                          # Aug 23 - Sep 1
HELDOUT_DAYS = splits.HELDOUT_DAYS                             # Sep 2 - Sep 5

STEPS = {"next_tool": (3, 5, 10, 20), "tool_duration": (1, 2, 5, 10, 20), "time_left": (0, 1, 2, 5)}
PRIMARY = {"next_tool": "brier", "tool_duration": "crps", "time_left": "crps"}   # lower is better for all three
MAX_GRID = 12                                                  # settings a model may try on the tuning week
BOOTSTRAP = 1000

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(HERE, "configs")
RESULTS = os.path.join(HERE, "results")                        # small JSON results, kept in git so the team shares them
ROWS_OUT = "data/freeinference/compare"                        # per-row predicted-against-actual files (not in git)

assert FIT_DAYS[-1] < TUNE_DAYS[0] and TUNE_DAYS[-1] < VALIDATION_DAYS[0] and VALIDATION_DAYS[-1] < HELDOUT_DAYS[0]


def committed(path: str) -> bool:
    """True when the file is tracked by git and has no uncommitted change: a config counts only once it is on record."""
    rel = os.path.relpath(path)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], capture_output=True).returncode == 0
    clean = subprocess.run(["git", "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip() == ""
    return tracked and clean


def head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
