
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prediction import predict_temperature

app = FastAPI(
    title="Data Center Cooling Prediction API",
    description="ANN based cooling temperature prediction system",
    version="1.0.0"
)

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def home():
    return {
        "message": "Data Center Cooling Prediction API is running!",
        "status": "Success"
    }

@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "project": "Data Center Cooling Prediction Using ANN"
    }
@app.get("/predict")
def get_prediction():
    try:
        return predict_temperature()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )