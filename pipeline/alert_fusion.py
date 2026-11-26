"""
Operational Alert Fusion
Safely merges time-aligned 3h continuous alerts with 6h event blocks.
"""

import pandas as pd
from pathlib import Path

# =========================
# Paths & Configuration
# =========================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

FILE_3H = DATA_DIR / "kp_storm_alerts_operational_3h.csv"
FILE_6H = DATA_DIR / "kp_storm_alerts_operational_6h.csv"
OUT_FILE = DATA_DIR / "kp_storm_alerts_fused.csv"

ALERT_RANK = {
    "LOW": 0,
    "WATCH": 1,
    "WARNING": 2,
    "SEVERE": 3,
}

# =========================
# Helpers
# =========================
def normalize(a):
    if pd.isna(a):
        return "LOW"
    if isinstance(a, str):
        a = a.split(" ")[0].strip() # Strips out the "(SHORT-TERM)" tag for the comparison
    if a == "NONE" or a == "MISS":
        return "LOW"
    return a

# =========================
# Main Execution
# =========================
def main():
    print("🔀 Fusing 3h and 6h operational alerts (Time-Aligned)...")

    if not FILE_3H.exists() or not FILE_6H.exists():
        print("⚠️ Warning: Missing input files. Skipping fusion.")
        return

    # Load and ensure chronological sorting
    df3 = pd.read_csv(FILE_3H, parse_dates=["time"]).sort_values("time")
    df6 = pd.read_csv(FILE_6H, parse_dates=["time"]).sort_values("time")

    # Time-aligned merge: Maps the active 6h event block to the exact 3h timestamp
    fused = pd.merge_asof(
        df3,
        df6[["time", "alert_level_6h", "lead_category_6h"]],
        on="time",
        direction="backward"
    )

    # Fusion Logic: Take the highest severity between the two horizons
    fused["storm_alert_fused"] = fused.apply(
        lambda r: max(
            normalize(r.get("storm_alert_operational_3h", "LOW")),
            normalize(r.get("alert_level_6h", "LOW")),
            key=lambda x: ALERT_RANK.get(x, 0)
        ),
        axis=1
    )

    # Pass the required UI columns through to the final output
    out = fused[["time", "storm_alert_fused", "alert_lead_category_3h", "lead_category_6h"]]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)

    print("\n📊 Fused alert distribution:")
    print(out["storm_alert_fused"].value_counts(normalize=True).round(3))
    print(f"✅ Fused alerts saved to: {OUT_FILE.name}")
    print("🚀 Alert fusion complete.")

if __name__ == "__main__":
    main()