from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent.parent
data_dir = base / "data"
data_dir.mkdir(exist_ok=True)

n = 288
timestamps = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=n, freq="5min")
hours = timestamps.hour + timestamps.minute / 60

inlet = 23.5 + 1.2*np.sin(2*np.pi*(hours-8)/24) + 0.15*np.sin(np.arange(n)/8)
outlet = inlet + 8 + 0.3*np.sin(np.arange(n)/12)
power = 90 + 8*np.sin(2*np.pi*(hours-10)/24) + 2*np.sin(np.arange(n)/10)

df = pd.DataFrame({
    "timestamp": timestamps,
    "inlet": inlet,
    "outlet": outlet,
    "power": power,
    "temp_difference": outlet - inlet,
})

df["inlet_avg"] = df["inlet"].rolling(12, min_periods=1).mean()
df["power_avg"] = df["power"].rolling(12, min_periods=1).mean()
df["hour_sin"] = np.sin(2*np.pi*hours/24)
df["hour_cos"] = np.cos(2*np.pi*hours/24)
df["data_source"] = "SIMULATED - NOT REAL SENSOR DATA"

df.to_csv(data_dir / "processed_sensor_data.csv", index=False)
print("Demo dataset created:", len(df), "simulated records")
