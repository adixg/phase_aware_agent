"""Export the turn forecaster's real forecasts of the current turn's time left (rem_path_s), for the replay.

At each admitted request (A event of Mallika's online rows) on the --test days, it writes the forecaster's
p10 / p50 / p90 of rem_path_s next to the actual value. The replay (sim.py, Config.pred_table) applies the forecast's
error ratio (quantile / actual) to its own remaining time, so the real predictor's errors (their size, their
correlation within a session, its stated spread) carry over to the simulated server.

Same model as scripts/turn_forecast_eval.py (her online hierarchy, chain cat+hist, the one it chose for rem_path_s),
fit on --fit-first .. the day before the test days. Fitting on all 12 weeks needs 10-15 GB; 4 weeks fits a laptop.

    cd <track1 checkout> && PYTHONPATH=.:<this repo>/scripts python <this repo>/scripts/turn_forecast_export.py OUT.jsonl
"""

from __future__ import annotations

import argparse
import json

from analysis.dag import splits
from turn_forecast_eval import CHAINS, Turn, load

TARGET = "rem_path_s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--fit-first", default="2026-07-12")
    ap.add_argument("--fit-last", default="2026-08-08")
    ap.add_argument("--test-first", default="2026-08-09")
    ap.add_argument("--test-last", default="2026-08-15")
    ap.add_argument("--chain", default="cat+hist")
    ap.add_argument("--strength", type=float, default=320)
    args = ap.parse_args()
    fit_days, test_days = splits.days(args.fit_first, args.fit_last), splits.days(args.test_first, args.test_last)
    assert fit_days[-1] < test_days[0]
    rows = load(fit_days + test_days)
    fit = [r for r in rows if r["day"] in set(fit_days)]
    test = [r for r in rows if r["day"] in set(test_days)]
    del rows
    print(f"fit {len(fit):,} admitted requests ({fit_days[0]}..{fit_days[-1]}), test {len(test):,}", flush=True)
    model = Turn(fit, TARGET, CHAINS[args.chain], args.strength)
    del fit
    with open(args.out, "w") as fh:
        for r in test:
            p10, p50, p90, _ = model.forecast(r) if r[TARGET] is not None else (None,) * 4
            fh.write(json.dumps({"session": r["session"], "day": r["day"], "turn": r["turn"], "step": r["step"],
                                 "actual": r[TARGET], "p10": p10, "p50": p50, "p90": p90}) + "\n")
    print("written", args.out, flush=True)


if __name__ == "__main__":
    main()
