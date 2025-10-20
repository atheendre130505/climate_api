import os
import subprocess
from fastapi.testclient import TestClient
from src.api.main import app


def test_end_to_end_training_and_prediction(tmp_path):
	# Ensure a small, fast training run
	subprocess.check_call(["python", "-m", "src.ml.train", "--n_estimators", "10", "--max_depth", "5", "--random_state", "1"])

	client = TestClient(app)
	# If API_KEY is set in env, include header; otherwise call without
	api_key = os.getenv("API_KEY", "")
	headers = {"X-API-Key": api_key} if api_key else {}

	payload = {
		"temperature": 24.0,
		"rainfall": 600,
		"crop_type": "wheat",
		"soil_type": "loam",
		"farming_practice": "organic",
		"farm_size": 40.0,
		"fertilizer_usage": 100.0,
	}

	r = client.post("/predict", json=payload, headers=headers)
	assert r.status_code == 200
	data = r.json()
	assert data["co2_emissions"] > 0

