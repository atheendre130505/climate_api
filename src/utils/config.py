from dataclasses import dataclass
import os


@dataclass
class Settings:
	"""Application settings loaded from environment variables."""
	log_level: str = os.getenv("LOG_LEVEL", "INFO")
	mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
	mlflow_experiment: str = os.getenv("MLFLOW_EXPERIMENT", "carbon_emissions_prediction")


def get_settings() -> Settings:
	return Settings()

