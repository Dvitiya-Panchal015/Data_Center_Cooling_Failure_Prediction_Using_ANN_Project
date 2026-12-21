# 🌡️ Data Center Cooling Failure Prediction Using ANN

### AI-Powered Predictive Analytics for Data Center Cooling Temperature Monitoring

## 📌 Project Overview

The **Data Center Cooling Failure Prediction System** is an AI-powered predictive analytics application designed to forecast future server inlet temperatures and demonstrate early identification of potential cooling-related risks in data centers.

Data centers contain hundreds or thousands of servers that continuously generate heat. Maintaining suitable operating temperatures is essential for server reliability, efficient performance, and preventing hardware damage.

This project uses an **Artificial Neural Network (ANN)** trained on historical sensor measurements to predict future server inlet temperatures at 30-minute and 60-minute intervals.

The system integrates a trained deep learning model with a FastAPI backend and an interactive React dashboard to demonstrate an end-to-end predictive monitoring application.

> **Note:** This is an educational and research-oriented project using historical sensor data. It does not currently connect to live data center hardware or provide validated real-time cooling failure detection.

---

## 🎯 Project Objectives

- Analyze historical data center sensor measurements.
- Understand temperature patterns and cooling-system behavior.
- Develop an ANN-based temperature forecasting model.
- Predict future server inlet temperatures.
- Integrate the trained model with a FastAPI backend.
- Build an interactive dashboard for monitoring and visualization.
- Demonstrate temperature-related alert monitoring.

---

## ✨ Key Features

- **Historical Data Analysis:** Analyze sensor measurements and temperature trends.
- **ANN-Based Prediction:** Use a trained Artificial Neural Network for temperature forecasting.
- **Multi-Output Forecasting:** Predict inlet temperatures for 30 and 60 minutes ahead.
- **Sensor Monitoring:** Visualize historical inlet temperature, outlet temperature, and power measurements.
- **Interactive Dashboard:** Explore project information through a React-based interface.
- **Model Performance:** Evaluate model performance using MAE, RMSE, and R².
- **Alert Monitoring:** Demonstrate normal and warning notification categories.
- **Model Artifacts:** Maintain trained model and preprocessing files for inference.

---

## 🧠 Machine Learning Model

The project uses an **Artificial Neural Network (ANN)** for supervised regression.

### Model Configuration

| Parameter | Description |
|---|---|
| Model Type | Artificial Neural Network |
| Learning Type | Supervised Learning |
| Task | Regression |
| Architecture | Multi-output ANN |
| Historical Lookback | 60 minutes |
| Input Time Steps | 12 |
| First Prediction | 30 minutes ahead |
| Second Prediction | 60 minutes ahead |
| Target Variable | Server Inlet Temperature |

The model learns patterns from historical sensor measurements and generates future inlet temperature predictions.

---

## 📊 Dataset Information

The project uses a historical sensor dataset containing:

- **Total Records:** 101,143
- **Total Columns:** 9
- **Data Type:** Historical time-series sensor data

### Dataset Features

| Feature | Description |
|---|---|
| timestamp | Date and time of sensor measurement |
| inlet | Server inlet temperature |
| outlet | Server outlet temperature |
| power | Power measurement |
| temp_difference | Temperature difference |
| inlet_avg | Average inlet temperature |
| power_avg | Average power measurement |
| hour_sin | Cyclic hour encoding (sine) |
| hour_cos | Cyclic hour encoding (cosine) |

**Dataset File:**

`data/processed_sensor_data.csv`

---

## 📈 Model Performance

The ANN model was evaluated using historical dataset evaluation.

| Evaluation Metric | 30-Minute Prediction | 60-Minute Prediction |
|---|---:|---:|
| MAE | 0.6834°C | 0.9366°C |
| RMSE | 0.9009°C | 1.1990°C |
| R² Score | 0.7919 | 0.6315 |

### Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted temperatures.
- **RMSE (Root Mean Squared Error):** Measures prediction error while giving greater weight to larger errors.
- **R² Score:** Measures how well the model explains the variation in the target variable.

The results show that the model achieved an R² score of 0.7919 for the 30-minute forecast and 0.6315 for the 60-minute forecast.

---

## 🏗️ System Architecture

The application follows an end-to-end machine learning workflow:

```text
       Historical Sensor Dataset
                  |
                  v
          Data Preprocessing
                  |
                  v
         Feature Engineering
                  |
                  v
          Feature Scaling
                  |
                  v
       ANN Model Training
                  |
                  v
        Trained ANN Model
                  |
                  v
          FastAPI Backend
                  |
                  v
         Prediction API
                  |
                  v
        React Dashboard
                  |
                  v
      Temperature Forecasting
       and Alert Demonstration
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | React, TypeScript |
| Build Tool | Vite |
| Visualization | Recharts |
| Icons | Lucide React |
| Model Evaluation | Scikit-learn |
| Dataset Format | CSV |

---

## 📁 Project Structure

```text
DataCenterCoolingProject/
│
├── backend/
│   ├── main.py
│   ├── venv/
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   └── ...
│   ├── public/
│   ├── package.json
│   └── ...
│
├── data/
│   └── processed_sensor_data.csv
│
├── artifacts/
│   ├── cooling_ann_multioutput.keras
│   ├── model_config.json
│   ├── scaler_X_multi.pkl
│   └── scaler_y_multi.pkl
│
└── README.md
```

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

```bash
cd DataCenterCoolingProject
```

### 2. Start the Backend

Create and activate a Python virtual environment if one is not already available.

```bash
python -m venv venv
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install fastapi uvicorn pandas numpy tensorflow scikit-learn joblib
```

Start the FastAPI server from the project root:

```bash
uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001
```

Backend API:

`http://127.0.0.1:8001`

Swagger API Documentation:

`http://127.0.0.1:8001/docs`

### 3. Start the Frontend

Open another terminal:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the React development server:

```bash
npm run dev
```

Open the local URL displayed in your terminal.

---

## 🔌 API Endpoints

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Backend health status |
| GET | `/predict` | Generate temperature
