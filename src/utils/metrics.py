from typing import Dict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
	"""Compute standard regression metrics.

	Returns a dict with rmse, mae, and r2.
	"""
	rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
	mae = float(mean_absolute_error(y_true, y_pred))
	r2 = float(r2_score(y_true, y_pred))
	return {"rmse": rmse, "mae": mae, "r2": r2}

