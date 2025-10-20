from fastapi.testclient import TestClient
from src.api.main import app
import os
import pathlib
import subprocess


def _ensure_model_trained():
	models_dir = pathlib.Path("models")
	model_file = models_dir / "random_forest_model.pkl"
	pre_file = models_dir / "preprocessor.pkl"
	if not (model_file.exists() and pre_file.exists()):
		subprocess.check_call(["python", "-m", "src.ml.train", "--n_estimators", "10", "--max_depth", "5"])  # speed up in CI


_ensure_model_trained()
client = TestClient(app)


def test_root():
	"""Test root endpoint."""
	response = client.get("/")
	assert response.status_code == 200
	assert "message" in response.json()


def test_health_check():
	"""Test health check endpoint."""
	response = client.get("/health")
	assert response.status_code == 200
	data = response.json()
	assert "status" in data
	assert "model_loaded" in data


def test_predict_endpoint():
	"""Test prediction endpoint."""
	payload = {
		"temperature": 25.5,
		"rainfall": 650,
		"crop_type": "wheat",
		"soil_type": "loam",
		"farming_practice": "organic",
		"farm_size": 50.0,
		"fertilizer_usage": 120.0,
	}

	response = client.post("/predict", json=payload)
	assert response.status_code == 200
	data = response.json()
	assert "co2_emissions" in data
	assert "confidence_interval" in data
	assert "recommendation" in data
	assert data["co2_emissions"] > 0


def test_predict_validation():
	"""Test input validation."""
	invalid_payload = {
		"temperature": 100,
		"rainfall": -50,
		"crop_type": "invalid_crop",
		"soil_type": "loam",
		"farming_practice": "organic",
		"farm_size": 50.0,
		"fertilizer_usage": 120.0,
	}

	response = client.post("/predict", json=invalid_payload)
	assert response.status_code == 422


def test_batch_predict():
	"""Test batch prediction endpoint."""
	payload = {
		"predictions": [
			{
				"temperature": 25.5,
				"rainfall": 650,
				"crop_type": "wheat",
				"soil_type": "loam",
				"farming_practice": "organic",
				"farm_size": 50.0,
				"fertilizer_usage": 120.0,
			},
			{
				"temperature": 22.0,
				"rainfall": 700,
				"crop_type": "rice",
				"soil_type": "clay",
				"farming_practice": "conventional",
				"farm_size": 30.0,
				"fertilizer_usage": 150.0,
			},
		]
	}

	response = client.post("/batch_predict", json=payload)
	assert response.status_code == 200
	data = response.json()
	assert "results" in data
	assert len(data["results"]) == 2
	assert "total_emissions" in data
	assert "average_emissions" in data

