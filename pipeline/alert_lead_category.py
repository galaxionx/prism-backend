"""
Alert lead-time categorization (Unified 3h & 6h)
Uses static model horizons for deep learning outputs
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ============================
# Paths & Configuration
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

# Dictionary mapping each horizon to its specific column logic
CONFIG = {
    3: {
        "input": "kp_storm_events_3h.csv",
        "output": "kp_storm_events_lead_3h.csv",
        "check_col": "storm_event_alert_3h",
        "new_col": "alert_lead_category_3h",
        "category_label": "SHORT-TERM"
    },
    6: {
        "input": "kp_storm_events_6h.csv",
        "output": "kp_storm_events_lead_6h.csv",
        "check_col": "max_alert",  # 6h uses aggregated event blocks
        "new_col": "lead_category_6h",
        "category_label": "MEDIUM_LEAD"
    }
}

def process_lead_category(horizon):
    cfg = CONFIG[horizon]
    input_file = DATA_DIR / cfg["input"]
    output_file = DATA_DIR / cfg["output"]

    if not input_file.exists():
        print(f"⚠️ Warning: {input_file.name} not found. Skipping +{horizon}h lead categorization.")
        return

    print(f"⏱️ Categorizing alert lead times (+{horizon}h)...")
    df = pd.read_csv(input_file)

    if cfg["check_col"] not in df.columns:
        print(f"⚠️ Warning: Column '{cfg['check_col']}' missing in {input_file.name}.")
        return

    # Vectorized assignment: If an alert exists, assign the specific lead time label
    df[cfg["new_col"]] = np.where(
        df[cfg["check_col"]] != "NONE",
        cfg["category_label"],
        "NONE"
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    
    print(f"✅ Lead-time categorized alerts saved to: {output_file.name}")

# ============================
# Execution Entrypoint
# ============================
def main():
    process_lead_category(3)
    process_lead_category(6)
    print("\n🚀 Unified alert lead categorization complete.")

if __name__ == "__main__":
    main()