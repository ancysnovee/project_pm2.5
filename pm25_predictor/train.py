import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "pm25_model.pkl")

def train_model(csv_path):
    # Load dataset
    df = pd.read_csv(csv_path)

    # Drop rows where pm2.5 is missing
    df = df.dropna(subset=["pm2.5"])

    # Features and target
    X = df[["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]]
    y = df["pm2.5"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)

    print(f"✅ Model trained and saved to {MODEL_PATH}")
