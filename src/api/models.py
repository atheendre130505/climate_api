from pydantic import BaseModel, Field
from typing import List
from enum import Enum


class CropType(str, Enum):
	wheat = "wheat"
	rice = "rice"
	corn = "corn"
	soybean = "soybean"
	cotton = "cotton"
	barley = "barley"
	oats = "oats"
	sugarcane = "sugarcane"


class SoilType(str, Enum):
	clay = "clay"
	sandy = "sandy"
	loam = "loam"
	silty = "silty"
	peaty = "peaty"


class FarmingPractice(str, Enum):
	conventional = "conventional"
	organic = "organic"
	no_till = "no-till"
	precision = "precision"
	integrated = "integrated"


class PredictionInput(BaseModel):
	"""Input schema for single prediction."""
	temperature: float = Field(..., ge=-20, le=50, description="Temperature in Celsius")
	rainfall: float = Field(..., ge=0, le=3000, description="Rainfall in mm")
	crop_type: CropType = Field(..., description="Type of crop")
	soil_type: SoilType = Field(..., description="Type of soil")
	farming_practice: FarmingPractice = Field(..., description="Farming practice used")
	farm_size: float = Field(..., gt=0, le=10000, description="Farm size in hectares")
	fertilizer_usage: float = Field(..., ge=0, le=1000, description="Fertilizer usage in kg/hectare")
	
	class Config:
		schema_extra = {
			"example": {
				"temperature": 25.5,
				"rainfall": 650,
				"crop_type": "wheat",
				"soil_type": "loam",
				"farming_practice": "organic",
				"farm_size": 50.0,
				"fertilizer_usage": 120.0,
			}
		}


class PredictionOutput(BaseModel):
	"""Output schema for prediction."""
	co2_emissions: float = Field(..., description="Predicted CO2 emissions in tons/hectare")
	confidence_interval: tuple[float, float] = Field(..., description="95% confidence interval")
	recommendation: str = Field(..., description="Sustainability recommendation")


class BatchPredictionInput(BaseModel):
	"""Input schema for batch predictions."""
	predictions: List[PredictionInput] = Field(..., max_items=100)


class BatchPredictionOutput(BaseModel):
	"""Output schema for batch predictions."""
	results: List[PredictionOutput]
	total_emissions: float = Field(..., description="Total predicted emissions")
	average_emissions: float = Field(..., description="Average emissions per input")


class HealthResponse(BaseModel):
	"""Health check response."""
	status: str
	model_loaded: bool
	mlflow_run_id: str | None
	version: str


class MetricsResponse(BaseModel):
	"""Model performance metrics."""
	model_type: str
	test_rmse: float
	test_mae: float
	test_r2: float
	training_date: str
	n_features: int

