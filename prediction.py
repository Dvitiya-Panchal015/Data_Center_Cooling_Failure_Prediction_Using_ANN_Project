
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow.keras.models import load_model

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

# Load configuration
with open(ARTIFACT_DIR / "model_config.json", "r") as f:
    config = json.load(f)

FEATURES = config["features"]
LOOKBACK = config["lookback"]

# Load trained ANN model
model = load_model(
    ARTIFACT_DIR / "cooling_ann_multioutput.keras"
)

# Load saved scalers
scaler_X = joblib.load(
    ARTIFACT_DIR / "scaler_X_multi.pkl"
)

scaler_y = joblib.load(
    ARTIFACT_DIR / "scaler_y_multi.pkl"
)


def predict_temperature():

    # Read processed sensor data
    df = pd.read_csv(
        DATA_DIR / "processed_sensor_data.csv"
    )

    # Select latest 12 records
    latest_data = df.tail(LOOKBACK).copy()

    if len(latest_data) < LOOKBACK:
        raise ValueError("Not enough sensor records")

    # Arrange features in training order
    input_data = latest_data[FEATURES].to_numpy(
        dtype=np.float32
    )

    # Flatten historical data
    input_data = input_data.reshape(1, -1)

    # Scale input
    input_scaled = scaler_X.transform(input_data)

    # ANN prediction
    prediction_scaled = model.predict(
        input_scaled,
        verbose=0
    )

    # Convert predictions to original temperature scale
    prediction = scaler_y.inverse_transform(
        prediction_scaled
    )

    return {
        "predicted_temperature_30min": round(
            float(prediction[0][0]), 2
        ),
        "predicted_temperature_60min": round(
            float(prediction[0][1]), 2
        )
    }
