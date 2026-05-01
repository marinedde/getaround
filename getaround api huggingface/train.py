"""
Réentraîne le modèle localement pour éviter les conflits de version sklearn.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("get_around_pricing_project.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

TARGET = "rental_price_per_day"
cat_cols = ["model_key", "fuel", "paint_color", "car_type"]
bool_cols = ["private_parking_available", "has_gps", "has_air_conditioning",
             "automatic_car", "has_getaround_connect", "has_speed_regulator", "winter_tires"]
num_cols = ["mileage", "engine_power"]

y = df[TARGET]
X = df.drop(columns=[TARGET])
X[bool_cols] = X[bool_cols].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), num_cols + bool_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
    ))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.2f} | R2: {r2:.3f}")

joblib.dump(pipeline, "getaround_model.pkl")
print("Model saved: getaround_model.pkl")
