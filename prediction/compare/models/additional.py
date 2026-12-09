"""Additional next-tool estimators using the shared GBT admission features."""

import numpy as np

from prediction.compare.models.gbt import CATEGORICAL, MAX_STEP, NUMERIC
from prediction.predictor.tool_baseline import CLASSES, CODE


def feature_columns(rows):
    columns = {}
    for field in CATEGORICAL:
        # Prefix genuine values so the missing token cannot collide with one.
        columns[field] = ["missing" if row[field] is None else "value:" + row[field] for row in rows]
    for field in NUMERIC:
        values = np.asarray([row[field] for row in rows], dtype=np.float32)
        columns[field] = np.minimum(values, MAX_STEP) if field == "step" else values
    return columns


class NextToolClassifier:
    task = "next_tool"

    def fit(self, rows):
        y = np.asarray([CODE[row["next_cat"]] for row in rows])
        self.model.fit(self.matrix(rows, fitting=True), y)

    def proba(self, rows):
        if not len(rows):
            return np.empty((0, len(CLASSES)))
        probabilities = self.model.predict_proba(self.matrix(rows))
        aligned = np.full((len(rows), len(CLASSES)), 1e-9)
        aligned[:, self.model.classes_.astype(int)] = probabilities
        return aligned / aligned.sum(axis=1, keepdims=True)


class CatBoostNextTool(NextToolClassifier):
    def __init__(self, **settings):
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier(
            loss_function="MultiClass", cat_features=list(CATEGORICAL),
            allow_writing_files=False, verbose=False, **settings,
        )

    def matrix(self, rows, fitting=False):
        import pandas as pd

        return pd.DataFrame(feature_columns(rows))


class LightGBMNextTool(NextToolClassifier):
    def __init__(self, **settings):
        from lightgbm import LGBMClassifier

        self.model = LGBMClassifier(
            objective="multiclass", deterministic=True, force_col_wise=True,
            verbosity=-1, **settings,
        )

    def matrix(self, rows, fitting=False):
        import pandas as pd

        frame = pd.DataFrame(feature_columns(rows))
        if fitting:
            self.categories = {field: sorted(frame[field].unique()) for field in CATEGORICAL}
        for field in CATEGORICAL:
            frame[field] = pd.Categorical(frame[field], categories=self.categories[field])
        return frame


class ExtraTreesNextTool(NextToolClassifier):
    def __init__(self, **settings):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.preprocessing import OneHotEncoder

        self.model = ExtraTreesClassifier(**settings)
        self.encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)

    def matrix(self, rows, fitting=False):
        from scipy.sparse import hstack

        columns = feature_columns(rows)
        categorical = np.column_stack([columns[field] for field in CATEGORICAL])
        encoded = self.encoder.fit_transform(categorical) if fitting else self.encoder.transform(categorical)
        numeric = np.column_stack([columns[field] for field in NUMERIC])
        missing = np.isnan(numeric)
        # The indicators preserve missingness, while filling supports sparse trees.
        numeric[missing] = 0
        return hstack((encoded, numeric, missing), format="csr", dtype=np.float32)
