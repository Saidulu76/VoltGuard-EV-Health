"""Simple training script for EV Battery Health Predictor (uses sample_ev_telemetry.csv)"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

df = pd.read_csv('data/sample_ev_telemetry.csv')
X = df[['mileage_km','avg_temp_c','charge_cycles','fast_charges_pct','avg_soc_pct']]
y = df['battery_health_pct']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.15, random_state=42)
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, 'model/battery_health_model.pkl')
print('Model trained and saved to model/battery_health_model.pkl')