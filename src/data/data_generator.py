import pandas as pd
import numpy as np


def generate_synthetic_data(n_samples: int = 10000, random_state: int = 42) -> pd.DataFrame:
	"""Generate synthetic agricultural carbon emissions data.

	Features influence on CO2 emissions:
	- Higher temperatures increase emissions (drought stress)
	- Optimal rainfall reduces emissions (400-600mm)
	- Different crops have different carbon footprints
	- Conventional farming > organic in emissions
	- Larger farms have economies of scale
	- More fertilizer = more emissions
	"""
	np.random.seed(random_state)
	
	# Define categorical options
	crop_types = ['wheat', 'rice', 'corn', 'soybean', 'cotton', 'barley', 'oats', 'sugarcane']
	soil_types = ['clay', 'sandy', 'loam', 'silty', 'peaty']
	farming_practices = ['conventional', 'organic', 'no-till', 'precision', 'integrated']
	
	# Emission factors for different crops (base emissions in tons CO2/hectare)
	crop_emission_factors = {
		'wheat': 1.2, 'rice': 2.5, 'corn': 1.5, 'soybean': 0.8,
		'cotton': 1.8, 'barley': 1.0, 'oats': 0.9, 'sugarcane': 1.6
	}
	
	# Emission multipliers for farming practices
	practice_multipliers = {
		'conventional': 1.0, 'organic': 0.7, 'no-till': 0.85,
		'precision': 0.75, 'integrated': 0.80
	}
	
	data = {
		'temperature': np.random.normal(25, 8, n_samples).clip(5, 45),
		'rainfall': np.random.gamma(2, 200, n_samples).clip(50, 1500),
		'crop_type': np.random.choice(crop_types, n_samples),
		'soil_type': np.random.choice(soil_types, n_samples),
		'farming_practice': np.random.choice(farming_practices, n_samples),
		'farm_size': np.random.lognormal(3, 1, n_samples).clip(1, 500),
		'fertilizer_usage': np.random.gamma(2, 50, n_samples).clip(10, 400)
	}
	
	df = pd.DataFrame(data)
	
	# Calculate CO2 emissions based on features
	emissions = []
	for _, row in df.iterrows():
		base_emission = crop_emission_factors[row['crop_type']]
		practice_mult = practice_multipliers[row['farming_practice']]
		
		# Temperature effect (optimal around 20-25°C)
		temp_factor = 1 + 0.02 * abs(row['temperature'] - 22)
		
		# Rainfall effect (optimal around 500mm)
		rain_factor = 1 + 0.0005 * abs(row['rainfall'] - 500)
		
		# Fertilizer effect (linear relationship)
		fert_factor = 1 + 0.002 * row['fertilizer_usage']
		
		# Farm size effect (larger farms more efficient)
		size_factor = 1 / (1 + 0.005 * row['farm_size'])
		
		# Calculate final emission
		emission = (
			base_emission * practice_mult * temp_factor * 
			rain_factor * fert_factor * size_factor
		)
		
		# Add some noise
		emission *= np.random.normal(1, 0.1)
		emissions.append(max(0, emission))
	
	df['co2_emissions'] = emissions
	
	return df

