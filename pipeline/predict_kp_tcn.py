import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from pathlib import Path

# Setup paths
BASE_DIR = Path(__file__).resolve().parents[1] # Steps up to the project root!
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

print("Loading industry-grade TCN space weather models...")
# 1. Load the Scaler and Keras Models
with open(MODELS_DIR / 'omni_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

model_3h = tf.keras.models.load_model(MODELS_DIR / 'tcn_kp_forecast_3h.keras', compile=False)
model_6h = tf.keras.models.load_model(MODELS_DIR / 'tcn_kp_forecast_6h.keras', compile=False)

# 2. Load the last 24 hours of live telemetry
# (Assuming 'omni_features_live.csv' contains your latest fetched satellite data)
live_df = pd.read_csv(DATA_DIR / "omni_features_live.csv")
live_df['time'] = pd.to_datetime(live_df['time'])
live_df.set_index('time', inplace=True)

# Ensure we have exactly 24 hours of data for the TCN sequence window
df_24h = live_df.tail(24).copy()

if len(df_24h) == 24:
    print("Engineering physical features for inference...")
    
    # 3. Apply the exact same feature engineering used in Colab
    df_24h['electric_field'] = (df_24h['flow_speed'] * df_24h['bz_gse'] * -1.0) / 1000.0
    df_24h['hour_sin'] = np.sin(2 * np.pi * df_24h.index.hour / 24.0)
    df_24h['hour_cos'] = np.cos(2 * np.pi * df_24h.index.hour / 24.0)
    
    features = ['flow_speed', 'bz_gse', 'p_dyn', 'electric_field', 'hour_sin', 'hour_cos']
    
    # 4. Scale the data using the Colab scaler
    scaled_data = scaler.transform(df_24h[features])
    
    # Reshape for TCN: [samples(1), timesteps(24), features(6)]
    sequence = scaled_data.reshape((1, 24, 6))
    
    # 5. Execute Predictions
    kp_3h_pred = float(model_3h.predict(sequence, verbose=0)[0][0])
    kp_6h_pred = float(model_6h.predict(sequence, verbose=0)[0][0])
    
    # Hard-cap physically impossible bounds
    kp_3h_pred = max(0.0, min(9.0, kp_3h_pred))
    kp_6h_pred = max(0.0, min(9.0, kp_6h_pred))
    
    print(f"TARGET ACQUIRED | +3H Kp: {kp_3h_pred:.2f} | +6H Kp: {kp_6h_pred:.2f}")
    
    # 6. Save to CSVs for the FastAPI backend to read
    # We name the column 'kp_pred' to make it easy for the API
    pd.DataFrame({
        "time": [df_24h.index[-1]], 
        "kp_pred": [kp_3h_pred]
    }).to_csv(DATA_DIR / "kp_predictions_lead3h.csv", index=False)
    
    pd.DataFrame({
        "time": [df_24h.index[-1]], 
        "kp_pred": [kp_6h_pred]
    }).to_csv(DATA_DIR / "kp_predictions_lead6h.csv", index=False)
else:
    print(f"Insufficient data for TCN sequence. Need 24 rows, got {len(df_24h)}.")