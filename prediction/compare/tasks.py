"""The three tasks: their rows, their label, and the decision steps they are scored at.

  next_tool      one row per request at its admission (event A): which tool its response calls, one of 17 classes
                 (prediction.predictor.tool_baseline.CLASSES: 16 tool categories, then "__none__" = the turn ends)
  tool_duration  one row per request whose response called a tool (event R): the round's time, seconds, capped at 3,600
  time_left      one row per user turn at its start: the system's own seconds left in the session, this turn included

Rows are dicts from the existing loaders, so every field those loaders give is a feature a model may use. All fields
come from what is known at the decision point (the leak audits in analysis/dag cover them); the label fields are
`next_cat`, `dur_ms` and `rem_path_s` (plus the other `rem_*`, `fut_*` and `cur_*` fields of a turn row, which are
future too and must not be used as features).
"""

from __future__ import annotations

from analysis.dag import duration_eval_16w, tool_eval
from analysis.dag.session_eval import load as load_sessions
from prediction.compare import protocol as P
from prediction.predictor.tool_baseline import CODE

ONLINE = "data/freeinference/dag_all/online_rows.csv.gz"
SESSIONS = "data/freeinference/dag_all/session_rows.csv.gz"
TASKS = ("next_tool", "tool_duration", "time_left")
LABEL_FIELDS = {"next_cat", "dur_ms", "rem_path_s", "rem_calls", "cur_calls", "fut_turns", "fut_calls", "fut_work_s",
                "cur_path_s", "fut_path_s"}


def load(task: str, days) -> list[dict]:
    if task == "next_tool":
        return tool_eval.load(ONLINE, days)
    if task == "tool_duration":
        return duration_eval_16w.load(ONLINE, days)
    if task == "time_left":
        return load_sessions(SESSIONS, days)
    raise ValueError(f"unknown task {task!r}: use one of {TASKS}")


def step_of(task: str, row: dict) -> int:
    return row["turn_idx"] if task == "time_left" else row["step"]


def scored(task: str, rows: list[dict]) -> list[dict]:
    """The rows at the task's decision steps."""
    steps = set(P.STEPS[task])
    return [r for r in rows if step_of(task, r) in steps]


def actual(task: str, row: dict):
    """The label: the class index for next_tool, seconds for the two time tasks."""
    if task == "next_tool":
        return CODE[row["next_cat"]]
    if task == "tool_duration":
        return row["dur_ms"] / 1000
    return row["rem_path_s"]


def key(task: str, row: dict) -> tuple:
    """What identifies a row in the per-row files."""
    if task == "time_left":
        return (row["session"], row["day"], row["turn_idx"])
    return (row["session"], row["day"], row.get("turn", ""), row["step"])


def split(rows: list[dict], days) -> list[dict]:
    days = set(days)
    return [r for r in rows if r["day"] in days]
