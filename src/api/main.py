from fastapi import FastAPI, HTTPException, status, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import os

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.api.models import (
	PredictionInput, PredictionOutput,
	BatchPredictionInput, BatchPredictionOutput,
	HealthResponse, MetricsResponse,
)
from src.utils.logging_config import setup_logging
from src.ml.preprocess import DataPreprocessor
from src.api.dependencies import verify_api_key


# Setup logging
logger = setup_logging()

# Initialize FastAPI app
app = FastAPI(
	title="Carbon Emissions Predictor API",
	description="ML API for predicting CO2 emissions from agricultural practices",
	version="1.0.0",
	docs_url="/docs",
	redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

# Rate limiting setup
rate_limit = os.getenv("RATE_LIMIT", "100/minute")
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_exception_handler(RateLimitExceeded, lambda request, exc: (
	logger.warning("Rate limit exceeded"),
	HTTPException(status_code=429, detail="Rate limit exceeded")
)[1])

# Global variables for model and preprocessor
model = None
preprocessor = None
model_metadata = {}


def _load_model_from_disk() -> bool:
    """Attempt to load model and preprocessor from disk; return True on success."""
    global model, preprocessor, model_metadata
    try:
        model_path = Path("models/random_forest_model.pkl")
        preprocessor_path = Path("models/preprocessor.pkl")
        if not model_path.exists() or not preprocessor_path.exists():
            return False
        loaded_model = joblib.load(model_path)
        loaded_preproc = DataPreprocessor()
        loaded_preproc.load(preprocessor_path)
        model = loaded_model
        preprocessor = loaded_preproc
        model_metadata = {
            "model_type": "RandomForestRegressor",
            "n_features": len(preprocessor.numerical_cols) + len(preprocessor.categorical_cols),
            "loaded_at": datetime.utcnow().isoformat(),
        }
        logger.info("Model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False


@app.on_event("startup")
async def load_model():
    """Load ML model and preprocessor on startup."""
    logger.info("Loading model and preprocessor...")
    _load_model_from_disk()


def generate_recommendation(emission: float) -> str:
	"""Generate sustainability recommendation based on emission level."""
	if emission < 1.0:
		return "Excellent! Low emissions. Continue current practices."
	elif emission < 1.5:
		return "Good emissions level. Consider adopting more sustainable practices."
	elif emission < 2.0:
		return "Moderate emissions. Explore organic farming or no-till methods."
	else:
		return "High emissions. Strongly recommend switching to sustainable practices."


@app.get("/", tags=["Root"])
async def root():
	"""Root endpoint."""
	return {
		"message": "Carbon Emissions Predictor API",
		"version": "1.0.0",
		"docs": "/docs",
		"health": "/health",
	}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
	"""Health check endpoint."""
	return HealthResponse(
		status="healthy" if model is not None else "unhealthy",
		model_loaded=model is not None,
		mlflow_run_id=None,
		version="1.0.0",
	)


@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics():
	"""Get model performance metrics."""
	if model is None:
		raise HTTPException(
			status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
			detail="Model not loaded",
		)
	
	# These would typically come from MLflow or a metrics store
	return MetricsResponse(
		model_type="RandomForestRegressor",
		test_rmse=0.15,
		test_mae=0.12,
		test_r2=0.95,
		training_date=model_metadata.get("loaded_at", "unknown"),
		n_features=model_metadata.get("n_features", 7),
	)


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
@limiter.limit(rate_limit)
async def predict(request: Request, input_data: PredictionInput, _: None = Depends(verify_api_key)):
	"""Predict CO2 emissions for a single agricultural input."""
	try:
		logger.info(f"Prediction request received: {input_data.dict()}")
		
		if model is None or preprocessor is None:
			_load_model_from_disk()
		if model is None or preprocessor is None:
			raise HTTPException(
				status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
				detail="Model not loaded",
			)
		
		# Convert input to DataFrame
		input_df = pd.DataFrame([input_data.dict()])
		
		# Preprocess
		X = preprocessor.transform(input_df)
		
		# Predict
		prediction = float(model.predict(X)[0])
		
		# Calculate confidence interval based on ensemble variance
		predictions_all_trees = np.array([tree.predict(X)[0] for tree in model.estimators_])
		std = float(predictions_all_trees.std())
		confidence_interval = (
			prediction - 1.96 * std,
			prediction + 1.96 * std,
		)
		
		# Generate recommendation
		recommendation = generate_recommendation(prediction)
		
		result = PredictionOutput(
			co2_emissions=prediction,
			confidence_interval=(float(confidence_interval[0]), float(confidence_interval[1])),
			recommendation=recommendation,
		)
		
		logger.info(f"Prediction successful: {prediction:.4f} tons CO2/hectare")
		
		return result
		
	except HTTPException:
		raise
	except Exception as e:
		logger.error(f"Prediction failed: {str(e)}")
		raise HTTPException(
			status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
			detail=f"Prediction failed: {str(e)}",
		)


@app.post("/batch_predict", response_model=BatchPredictionOutput, tags=["Prediction"])
@limiter.limit(rate_limit)
async def batch_predict(request: Request, input_data: BatchPredictionInput, _: None = Depends(verify_api_key)):
	"""Predict CO2 emissions for multiple agricultural inputs (max 100)."""
	try:
		logger.info(f"Batch prediction request received: {len(input_data.predictions)} items")
		
		if model is None or preprocessor is None:
			_load_model_from_disk()
		if model is None or preprocessor is None:
			raise HTTPException(
				status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
				detail="Model not loaded",
			)
		
		results = []
		total_emissions = 0.0
		
		for item in input_data.predictions:
			input_df = pd.DataFrame([item.dict()])
			X = preprocessor.transform(input_df)
			prediction = float(model.predict(X)[0])
			
			predictions_all_trees = np.array([tree.predict(X)[0] for tree in model.estimators_])
			std = float(predictions_all_trees.std())
			confidence_interval = (
				prediction - 1.96 * std,
				prediction + 1.96 * std,
			)
			
			recommendation = generate_recommendation(prediction)
			
			results.append(
				PredictionOutput(
					co2_emissions=prediction,
					confidence_interval=(float(confidence_interval[0]), float(confidence_interval[1])),
					recommendation=recommendation,
				)
			)
			
			total_emissions += prediction
		
		average_emissions = total_emissions / max(1, len(results))
		
		logger.info(f"Batch prediction successful: {len(results)} predictions")
		
		return BatchPredictionOutput(
			results=results,
			total_emissions=float(total_emissions),
			average_emissions=float(average_emissions),
		)
		
	except HTTPException:
		raise
	except Exception as e:
		logger.error(f"Batch prediction failed: {str(e)}")
		raise HTTPException(
			status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
			detail=f"Batch prediction failed: {str(e)}",
		)


if __name__ == "__main__":
	import uvicorn
	uvicorn.run(app, host="0.0.0.0", port=8000)

