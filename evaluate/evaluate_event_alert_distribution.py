# ============================================================
# Event-based Alert Distribution (Operational Verification)
# ============================================================

import pandas as pd
from pathlib import Path

# -----------------------
# Config
# -----------------------
DATA_DIR = Path("data/processed")

EVENT_FILES = {
    "3h": DATA_DIR / "kp_storm_events_3h.csv",
    "6h": DATA_DIR / "kp_storm_events_6h.csv",
}

# Severity ranking (higher = worse)
SEVERITY_RANK = {
    "LOW": 0,
    "WATCH": 1,
    "WARNING": 2,
    "SEVERE": 3,
}

# -----------------------
# Helper
# -----------------------
def find_alert_column(df):
    for col in [
        "storm_alert_fused",
        "storm_alert_3h",
        "storm_alert_6h",
        "max_alert",
    ]:
        if col in df.columns:
            return col
    raise ValueError("No alert column found")

# -----------------------
# Main
# -----------------------
for lead, file in EVENT_FILES.items():
    print(f"\n📊 Event-based Alert Distribution (+{lead})")
    print("-" * 45)

    df = pd.read_csv(file)

    ALERT_COL = find_alert_column(df)

    # Each event already represents a collapsed alert period
    event_alerts = df[ALERT_COL].value_counts(normalize=True)

    # Sort by severity
    event_alerts = event_alerts.sort_index(
        key=lambda x: [SEVERITY_RANK.get(v, -1) for v in x]
    )

    print(event_alerts)

    # Save
    out_file = DATA_DIR / f"event_alert_distribution_{lead}.csv"
    event_alerts.rename("proportion").to_csv(out_file)

    print(f"💾 Saved to: {out_file.resolve()}")

print("\n✅ Event-based alert distribution complete.")