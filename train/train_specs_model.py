"""
Train a specs-based model to predict WLTP-like range (km) using the EV specs dataset.
Saves model to model/specs_range_model.pkl
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

DATA_PATH = os.getenv("EV_SPECS_DATA", "data/electric_vehicles_spec_2025.csv")
df = pd.read_csv(DATA_PATH)

# Basic cleaning: coerce numerics, drop rows without target
target = "range_km"
# Identify potential feature columns
numeric_cols = [
    "battery_capacity_kWh", "number_of_cells", "efficiency_wh_per_km", "top_speed_kmh",
    "acceleration_0_100_s", "fast_charging_power_kw_dc", "towing_capacity_kg",
    "cargo_volume_l", "seats", "length_mm", "width_mm", "height_mm"
]
categorical_cols = ["brand", "model", "battery_type", "fast_charge_port", "drivetrain", "segment", "car_body_type"]

# Coerce numeric cols if they exist
for c in numeric_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
# Ensure categorical exist
categorical_cols = [c for c in categorical_cols if c in df.columns]
numeric_cols = [c for c in numeric_cols if c in df.columns]

# Drop rows without target
df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

# Select features present
features = numeric_cols + categorical_cols
X = df[features].copy()
y = df[target].astype(float)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# Preprocess
pre = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)
model = RandomForestRegressor(n_estimators=300, random_state=42)
pipe = Pipeline(steps=[("pre", pre), ("rf", model)])
pipe.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
joblib.dump(pipe, "model/specs_range_model.pkl")

# Save a small metadata file
meta = {
    "features_numeric": numeric_cols,
    "features_categorical": categorical_cols,
    "target": target,
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}
import json
with open("model/specs_range_model.meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Training done. Model saved to model/specs_range_model.pkl")