
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from prediction import predict_temperature


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed_sensor_data.csv"


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Data Center Cooling Prediction API",
    description=(
        "ANN-based Data Center Cooling Failure "
        "Prediction and Sensor Monitoring System"
    ),
    version="1.1.0"
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Data Center Cooling Prediction API is running!",
        "status": "Success",
        "version": "1.1.0"
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "project": "Data Center Cooling Failure Prediction Using ANN",
        "api": "Running"
    }


# ============================================================
# ANN TEMPERATURE PREDICTION ENDPOINT
# ============================================================

@app.get("/predict")
def get_prediction():

    try:

        prediction = predict_temperature()

        if not isinstance(prediction, dict):
            raise ValueError(
                "Prediction function must return a dictionary."
            )

        return prediction

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================================
# SENSOR DATA ENDPOINT
# ============================================================

@app.get("/sensors")
def get_sensor_data(
    limit: int = Query(default=100, ge=1, le=1000)
):

    try:

        # Check dataset availability
        if not DATA_FILE.exists():

            raise HTTPException(
                status_code=404,
                detail=f"Sensor dataset not found: {DATA_FILE}"
            )

        # Load dataset
        df = pd.read_csv(DATA_FILE)

        if df.empty:

            raise HTTPException(
                status_code=404,
                detail="Sensor dataset is empty."
            )

        # Required columns
        required_columns = [
            "timestamp",
            "inlet",
            "outlet",
            "power",
            "temp_difference"
        ]

        # Validate columns
        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            raise HTTPException(
                status_code=500,
                detail=f"Missing dataset columns: {missing_columns}"
            )

        # Select latest records
        latest = df.tail(limit).copy()

        # Convert timestamp to string
        latest["timestamp"] = (
            latest["timestamp"].astype(str)
        )

        # Replace missing numeric values with JSON null
        numeric_columns = [
            "inlet",
            "outlet",
            "power",
            "temp_difference"
        ]

        for column in numeric_columns:

            latest[column] = pd.to_numeric(
                latest[column],
                errors="coerce"
            )

        latest = latest.astype(object).where(
            pd.notna(latest),
            None
        )

        # Return sensor response
        return {
            "status": "success",
            "total_records": int(len(df)),
            "returned_records": int(len(latest)),
            "latest_timestamp": str(
                df.iloc[-1]["timestamp"]
            ),
            "data": latest[required_columns].to_dict(
                orient="records"
            )
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to load sensor data: {str(e)}"
        )


# ============================================================
# API INFORMATION ENDPOINT
# ============================================================

@app.get("/api/info")
def api_info():

    return {
        "project": "Data Center Cooling Intelligence",
        "model": "Artificial Neural Network",
        "forecast_horizons": [
            "30 minutes",
            "60 minutes"
        ],
        "sensor_endpoint": "/sensors",
        "prediction_endpoint": "/predict",
        "health_endpoint": "/health",
        "documentation": "/docs"
    }
