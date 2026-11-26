"""
Operational storm alert generator (Unified 3h & 6h)
Adapted for Deep Learning TCN scalar predictions
"""

import pandas as pd
from pathlib import Path
import yaml

# ============================
# Paths & Configuration
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_FILE = BASE_DIR / "config" / "alert_config.yaml"

# Standard NOAA G-Scale Thresholds
THRESHOLDS = {
    "SEVERE": 7.0,  # NOAA G3 - G5 Severe Storms
    "WARNING": 5.0, # NOAA G1 - G2 Minor/Moderate Storms
    "WATCH": 4.0,   # Active/Unsettled Conditions
}

def assign_alert(kp_val):
    if kp_val >= THRESHOLDS["SEVERE"]:
        return "SEVERE"
    if kp_val >= THRESHOLDS["WARNING"]:
        return "WARNING"
    if kp_val >= THRESHOLDS["WATCH"]:
        return "WATCH"
    return "LOW"

# ============================
# Unified Execution Loop
# ============================
def generate_alerts():
    horizons = [3, 6]
    
    for lead in horizons:
        print(f"\n🚨 Generating storm alerts (+{lead}h)...")
        
        input_file = BASE_DIR / "data" / "processed" / f"kp_predictions_lead{lead}h.csv"
        output_file = BASE_DIR / "data" / "processed" / f"kp_storm_alerts_{lead}h.csv"
        
        if not input_file.exists():
            print(f"⚠️ Warning: {input_file.name} not found. Skipping +{lead}h alerts.")
            continue
            
        # Load TCN scalar predictions
        df = pd.read_csv(input_file, parse_dates=["time"])
        
        if "kp_pred" not in df.columns:
            raise ValueError(f"❌ Missing 'kp_pred' column in {input_file.name}")
            
        # Assign NOAA-calibrated alerts
        alert_col = f"storm_alert_{lead}h"
        df[alert_col] = df["kp_pred"].apply(assign_alert)
        
        # Save output
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)
        
        print(f"📊 Alert assigned: {df[alert_col].iloc[-1]} (Kp: {df['kp_pred'].iloc[-1]:.2f})")
        print(f"✅ Saved to: {output_file.name}")

if __name__ == "__main__":
    generate_alerts()
    print("\n🚀 Unified operational storm alerting complete.")