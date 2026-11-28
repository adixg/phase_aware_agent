"""Run frozen next-tool grids with saved row-level controls from the prior audit.

Usage: python -m prediction.compare.additional_benchmark --matched-dir PATH --mode tune
       python -m prediction.compare.additional_benchmark --matched-dir PATH --mode validate
"""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np

from prediction.compare import metrics, protocol as P, run, tasks as T
from prediction.predictor.tool_baseline import CLASSES

TASK = "next_tool"
MODELS = ("catboost_next_tool", "lightgbm_next_tool", "extra_trees_next_tool")
ROWS = 24864
COHORT_HASH = "c07a3d39196294cd46b73d2b8aedfa803ee509220765dc2d5b5ef4772aeb263d"


def read_json(path):
    return json.loads(path.read_text())


def controls(directory, rows):
    keys = [T.key(TASK, row) for row in rows]
    labels = [row["next_cat"] for row in rows]
    counts = Counter(key[-1] for key in keys)
    digest = hashlib.sha256(json.dumps(sorted(zip(keys, labels))).encode()).hexdigest()
    if len(set(keys)) != ROWS or len(keys) != ROWS or digest != COHORT_HASH:
        raise ValueError("Canonical validation keys, steps or labels differ from the previous audit")
    scores = {}
    for source, names in (
        ("m", ("prev_tool_table", "table_next_tool", "softmax_next_tool", "gbt_next_tool")),
        ("x", ("xgb",)),
    ):
        saved = read_json(directory / f"{source}.json")
        index = {tuple(key): i for i, key in enumerate(saved["keys"])}
        if len(index) != ROWS or len(saved["keys"]) != ROWS or set(index) != set(keys):
            raise ValueError(f"Request keys differ for saved source {source}")
        order = [index[key] for key in keys]
        if list(CLASSES) != saved["classes"] or labels != [saved["labels"][i] for i in order]:
            raise ValueError(f"Labels or class ordering differ for saved source {source}")
        for name in names:
            probabilities = np.load(directory / f"{name}.npy")[order]
            scores[name] = metrics.next_tool(probabilities, [T.actual(TASK, row) for row in rows])
    cohort = {"key_label_sha256": digest, "step_counts": dict(counts),
              "sessions": len({row["session"] for row in rows}), "classes": list(CLASSES)}
    return scores, cohort


def write_json(path, result):
    with path.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("tune", "validate"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--matched-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "validate" and args.matched_dir is None:
        parser.error("--validate requires --matched-dir")
    fit_days = P.FIT_DAYS if args.mode == "tune" else P.FIT_DAYS + P.TUNE_DAYS
    score_days = P.TUNE_DAYS if args.mode == "tune" else P.VALIDATION_DAYS
    if set(fit_days + score_days) & set(P.HELDOUT_DAYS):
        raise ValueError("Held-out dates in benchmark window")
    out = Path(P.RESULTS) / TASK
    configs = [run.config(name) for name in ((args.model,) if args.model else MODELS)]
    for config in configs:
        if not P.committed(config["path"]):
            raise SystemExit(f"Commit {config['path']} before scoring")
        if (out / f"{config['name']}.json").exists():
            raise SystemExit(f"{config['name']} was already validated")
        tuning = out / f"{config['name']}.tune.json"
        if args.mode == "validate":
            record = read_json(tuning)
            if [entry["settings"] for entry in record["tried"]] != config["grid"]:
                raise ValueError(f"Tuning grid differs from frozen grid in {tuning}")
            config["chosen"] = record["chosen"]
        elif tuning.exists():
            raise SystemExit(f"{tuning} already exists")

    print(f"Loading {fit_days[0]} through {score_days[-1]} via the canonical loader", flush=True)
    rows = T.load(TASK, fit_days + score_days)
    train = T.split(rows, fit_days)
    evaluation = T.scored(TASK, T.split(rows, score_days))
    del rows
    print(f"{len(train):,} training rows and {len(evaluation):,} scored rows", flush=True)
    if args.mode == "validate":
        if {row["session"] for row in train} & {row["session"] for row in evaluation}:
            raise ValueError("Training and validation share sessions")
        saved, cohort = controls(args.matched_dir, evaluation)

    versions = {package: version(package) for package in
                ("catboost", "lightgbm", "scikit-learn", "numpy", "scipy", "pandas")}
    versions["python"] = platform.python_version()
    versions["platform"] = platform.platform()
    for config in configs:
        name = config["name"]
        result = {"model": name, "task": TASK, "role": config["role"], "commit": P.head(),
                  "fit_on": [fit_days[0], fit_days[-1]], "fit_rows": len(train), "versions": versions}
        if args.mode == "tune":
            tried = []
            for settings in config["grid"]:
                start = time.monotonic()
                model = run.build(config, settings)
                model.fit(train)
                brier = run.primary(TASK, evaluation, run.score(TASK, model, evaluation))
                tried.append({"settings": settings, "brier": brier})
                print(f"{name}: {settings} -> {brier:.6f} ({time.monotonic() - start:.1f}s)", flush=True)
            chosen = min(tried, key=lambda entry: entry["brier"])["settings"]
            result.update(tuned_on=[score_days[0], score_days[-1]], tried=tried, chosen=chosen)
            write_json(out / f"{name}.tune.json", result)
        else:
            settings = config["chosen"]
            model = run.build(config, settings)
            start = time.monotonic()
            model.fit(train)
            scores = run.score(TASK, model, evaluation)
            result.update(settings=settings, validated_on=[score_days[0], score_days[-1]], cohort=cohort,
                          summary=run.summary(TASK, evaluation, scores),
                          per_step_brier=run.per_step(TASK, evaluation, scores, "brier"),
                          fit_and_score_seconds=time.monotonic() - start)
            for label, other in (("vs_baseline", "prev_tool_table"), ("vs_reference", "table_next_tool"),
                                 ("vs_reconstructed_gbt", "gbt_next_tool")):
                result[label] = {"against": other, **run.compare(TASK, evaluation, scores, saved[other])}
            result["rows_file"] = run.write_rows(TASK, name, evaluation, scores)
            write_json(out / f"{name}.json", result)
            print(f"{name}: {result['summary']}", flush=True)


if __name__ == "__main__":
    main()
