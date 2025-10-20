from src.data.data_generator import generate_synthetic_data
from src.ml.preprocess import DataPreprocessor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def test_training_pipeline_smoke():
	df = generate_synthetic_data(500, random_state=1)
	pre = DataPreprocessor()
	X, y = pre.fit_transform(df)
	X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)
	model = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=1)
	model.fit(X_tr, y_tr)
	assert model.score(X_te, y_te) > 0.5

