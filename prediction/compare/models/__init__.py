"""The registry: a model kind's name -> its class. A config (prediction/compare/configs/<name>.json) picks a kind and its
settings. To add a model, write a class with the interface below, add it here, and add a config.

  task                      "next_tool", "tool_duration" or "time_left"
  __init__(**settings)      one entry of the config's grid
  fit(rows)                 rows of the fit window (dicts; see prediction/compare/tasks.py for the fields)
  next_tool:  proba(rows)   -> array (rows x 17), each row a probability over prediction.predictor.tool_baseline.CLASSES
  time tasks: points(rows)  -> one array per row: samples or evenly spaced percentiles of the forecast, in seconds
"""

from prediction.compare.models.additional import CatBoostNextTool, ExtraTreesNextTool, LightGBMNextTool
from prediction.compare.models.duration_models import KNNDuration, LognormalDuration, MLPDuration, SoftmaxDuration
from prediction.compare.models.gbt import GBTNextTool
from prediction.compare.models.gbt_duration import GBTDuration
from prediction.compare.models.gbt_time_left import GBTTimeLeft
from prediction.compare.models.quantile_time_left import (
    CatBoostTimeLeft, HGBQuantileTimeLeft, LightGBMTimeLeft,
)
from prediction.compare.models.softmax import SoftmaxNextTool
from prediction.compare.models.tables import TableDuration, TableNextTool, TableTimeLeft

KINDS = {"table_next_tool": TableNextTool, "table_duration": TableDuration, "table_time_left": TableTimeLeft,
         "softmax_next_tool": SoftmaxNextTool, "gbt_next_tool": GBTNextTool, "gbt_duration": GBTDuration,
         "gbt_time_left": GBTTimeLeft, "lightgbm_time_left": LightGBMTimeLeft,
         "catboost_time_left": CatBoostTimeLeft, "hgb_quantile_time_left": HGBQuantileTimeLeft,
         "lognormal_duration": LognormalDuration, "softmax_duration": SoftmaxDuration, "mlp_duration": MLPDuration,
         "knn_duration": KNNDuration}

KINDS.update(catboost_next_tool=CatBoostNextTool, lightgbm_next_tool=LightGBMNextTool,
             extra_trees_next_tool=ExtraTreesNextTool)
