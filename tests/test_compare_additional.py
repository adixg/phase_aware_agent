"""Check admission-only inference and class alignment for the added models."""

import numpy as np
import pytest

from prediction.compare.additional_benchmark import MODELS
from prediction.compare.models.gbt import CATEGORICAL, NUMERIC
from prediction.compare.run import build, config
from prediction.predictor.tool_baseline import CLASSES, CODE


@pytest.mark.parametrize(("name", "library", "rounds", "threads"), [
    (MODELS[0], "catboost", "iterations", "thread_count"),
    (MODELS[1], "lightgbm", "n_estimators", "n_jobs"),
    (MODELS[2], "sklearn", "n_estimators", "n_jobs"),
])
def test_additional_models_predict_canonical_classes_from_admission_features(name, library, rounds, threads):
    pytest.importorskip(library)
    c = config(name)
    assert len(c["grid"]) == 2
    model = build(c, dict(c["grid"][0], **{rounds: 12, threads: 1}))
    generic = dict.fromkeys((*CATEGORICAL, *NUMERIC))
    data = [
        dict(generic, step=3, prev1_cat=tool, dom=tool, next_cat=tool)
        for tool in ("Edit", "Read", "MCP") for _ in range(120)
    ]
    model.fit(data)
    examples = [dict(data[i], harness="unseen-harness") for i in (0, 120, 240)]
    probabilities = model.proba(examples)
    assert probabilities.shape == (3, len(CLASSES))
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
    assert probabilities.argmax(axis=1).tolist() == [CODE[r["next_cat"]] for r in examples]
    assert (probabilities[:, CODE["__none__"]] < 1e-8).all()
    unlabeled = [{key: value for key, value in r.items() if key != "next_cat"} for r in examples]
    np.testing.assert_array_equal(probabilities, model.proba(unlabeled))
