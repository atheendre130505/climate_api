import argparse
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from pathlib import Path
import joblib

from src.data.data_generator import generate_synthetic_data
from src.ml.preprocess import DataPreprocessor
from sklearn.model_selection import train_test_split


def train_model(
	n_estimators: int = 100,
	max_depth: int = 20,
	min_samples_split: int = 5,
	random_state: int = 42,
) -> dict:
	"""Train Random Forest model with MLflow tracking.

	Returns:
		Dict with model metrics and run_id
	"""
	
	# Set MLflow tracking URI and experiment
	mlflow.set_tracking_uri("file:./mlruns")
	mlflow.set_experiment("carbon_emissions_prediction")
	
	with mlflow.start_run(run_name="random_forest_training"):
		# Log parameters
		mlflow.log_param("model_type", "RandomForestRegressor")
		mlflow.log_param("n_estimators", n_estimators)
		mlflow.log_param("max_depth", max_depth)
		mlflow.log_param("min_samples_split", min_samples_split)
		mlflow.log_param("random_state", random_state)
		
		# Generate data
		print("Generating synthetic data...")
		df = generate_synthetic_data(n_samples=10000, random_state=random_state)
		mlflow.log_param("n_samples", len(df))
		
		# Log dataset statistics
		mlflow.log_metric("mean_emissions", float(df['co2_emissions'].mean()))
		mlflow.log_metric("std_emissions", float(df['co2_emissions'].std()))
		
		# Preprocess data
		print("Preprocessing data...")
		preprocessor = DataPreprocessor()
		X, y = preprocessor.fit_transform(df)
		
		# Split data
		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=0.2, random_state=random_state
		)
		mlflow.log_param("train_size", int(len(X_train)))
		mlflow.log_param("test_size", int(len(X_test)))
		
		# Train model
		print("Training Random Forest model...")
		model = RandomForestRegressor(
			n_estimators=n_estimators,
			max_depth=max_depth,
			min_samples_split=min_samples_split,
			random_state=random_state,
			n_jobs=-1,
		)
		model.fit(X_train, y_train)
		
		# Evaluate on train set
		y_train_pred = model.predict(X_train)
		train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
		train_mae = float(mean_absolute_error(y_train, y_train_pred))
		train_r2 = float(r2_score(y_train, y_train_pred))
		
		# Evaluate on test set
		y_test_pred = model.predict(X_test)
		test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
		test_mae = float(mean_absolute_error(y_test, y_test_pred))
		test_r2 = float(r2_score(y_test, y_test_pred))
		
		# Log metrics
		mlflow.log_metric("train_rmse", train_rmse)
		mlflow.log_metric("train_mae", train_mae)
		mlflow.log_metric("train_r2", train_r2)
		mlflow.log_metric("test_rmse", test_rmse)
		mlflow.log_metric("test_mae", test_mae)
		mlflow.log_metric("test_r2", test_r2)
		
		print(f"\nModel Performance:")
		print(
			f"Train RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}"
		)
		print(f"Test RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")
		
		# Feature importance
		feature_names = [
			'temperature', 'rainfall', 'crop_type', 'soil_type',
			'farming_practice', 'farm_size', 'fertilizer_usage'
		]
		for name, importance in zip(feature_names, model.feature_importances_):
			mlflow.log_metric(f"feature_importance_{name}", float(importance))
		
		# Save model and preprocessor
		Path("models").mkdir(exist_ok=True)
		model_path = "models/random_forest_model.pkl"
		preprocessor_path = "models/preprocessor.pkl"
		
		joblib.dump(model, model_path)
		preprocessor.save(preprocessor_path)
		
		# Log model to MLflow
		mlflow.sklearn.log_model(
			model,
			"model",
			registered_model_name="carbon_emissions_predictor",
		)
		
		# Log artifacts
		mlflow.log_artifact(preprocessor_path, "preprocessor")
		
		run_id = mlflow.active_run().info.run_id
		print(f"\nMLflow Run ID: {run_id}")
		
		return {
			"run_id": run_id,
			"test_rmse": test_rmse,
			"test_mae": test_mae,
			"test_r2": test_r2,
			"model_path": model_path,
			"preprocessor_path": preprocessor_path,
		}


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--n_estimators", type=int, default=100)
	parser.add_argument("--max_depth", type=int, default=20)
	parser.add_argument("--min_samples_split", type=int, default=5)
	parser.add_argument("--random_state", type=int, default=42)
	args = parser.parse_args()

	results = train_model(
		n_estimators=args.n_estimators,
		max_depth=args.max_depth,
		min_samples_split=args.min_samples_split,
		random_state=args.random_state,
	)
	print(f"\nTraining completed. Model saved to {results['model_path']}")

