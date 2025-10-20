from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import joblib
from typing import Tuple
import numpy as np


class DataPreprocessor:
	"""Preprocess agricultural data for ML model."""
	
	def __init__(self):
		self.scaler = StandardScaler()
		self.label_encoders = {}
		self.categorical_cols = ['crop_type', 'soil_type', 'farming_practice']
		self.numerical_cols = ['temperature', 'rainfall', 'farm_size', 'fertilizer_usage']
		
	def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
		"""Fit and transform training data."""
		X = df.drop('co2_emissions', axis=1).copy()
		y = df['co2_emissions'].values
		
		# Encode categorical variables
		for col in self.categorical_cols:
			self.label_encoders[col] = LabelEncoder()
			X[col] = self.label_encoders[col].fit_transform(X[col])
		
		# Scale numerical features
		X[self.numerical_cols] = self.scaler.fit_transform(X[self.numerical_cols])
		
		return X.values, y
	
	def transform(self, df: pd.DataFrame) -> np.ndarray:
		"""Transform new data using fitted preprocessor."""
		X = df.copy()
		
		# Encode categorical variables
		for col in self.categorical_cols:
			X[col] = self.label_encoders[col].transform(X[col])
		
		# Scale numerical features
		X[self.numerical_cols] = self.scaler.transform(X[self.numerical_cols])
		
		return X.values
	
	def save(self, path: str):
		"""Save preprocessor to disk."""
		joblib.dump({
			'scaler': self.scaler,
			'label_encoders': self.label_encoders
		}, path)
	
	def load(self, path: str):
		"""Load preprocessor from disk."""
		data = joblib.load(path)
		self.scaler = data['scaler']
		self.label_encoders = data['label_encoders']

