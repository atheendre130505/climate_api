from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


@dataclass
class EvaluationResult:
	"""Container for regression evaluation metrics."""
	rmse: float
	mae: float
	r2: float

	def to_dict(self) -> Dict[str, float]:
		return {"rmse": self.rmse, "mae": self.mae, "r2": self.r2}


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> EvaluationResult:
	"""Compute RMSE, MAE, and R^2 for regression predictions."""
	rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
	mae = float(mean_absolute_error(y_true, y_pred))
	r2 = float(r2_score(y_true, y_pred))
	return EvaluationResult(rmse=rmse, mae=mae, r2=r2)

