import joblib
import os
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "pm25_model.pkl")

def categorize_pm25(pm25_value):
    if pm25_value <= 30:
        return "Safe"
    elif pm25_value <= 60:
        return "Moderate"
    elif pm25_value <= 90:
        return "Unhealthy"
    elif pm25_value <= 120:
        return "Very Unhealthy"
    else:
        return "Hazardous"

def predict_pm25(input_data):
    model = joblib.load(MODEL_PATH)

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    elif isinstance(input_data, list):
        input_data = pd.DataFrame(input_data)

    predictions = model.predict(input_data)
    
    # Convert NumPy float64 to native float and categorize
    categorized = [(float(p), categorize_pm25(p)) for p in predictions]
    
    return categorized
