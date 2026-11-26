# ============================================================
# Alert Duration Diagnostics (Computed from time series)
# ============================================================

import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

FILES = {
    "3h": DATA_DIR / "kp_storm_events_3h.csv",
    "6h": DATA_DIR / "kp_storm_events_6h.csv",
}

ALERT_COLS = {
    "3h": "storm_event_alert_3h",
    "6h": "max_alert",
}

TIME_COL = "time"
TIME_STEP_HOURS = 1  # adjust if your cadence differs

def compute_durations(df, alert_col):
    # Identify alert changes
    df["_change"] = df[alert_col] != df[alert_col].shift()
    df["_segment"] = df["_change"].cumsum()

    # Duration per alert segment
    durations = (
        df.groupby(["_segment", alert_col])
          .size()
          .reset_index(name="steps")
    )

    durations["duration_hours"] = durations["steps"] * TIME_STEP_HOURS
    return durations

for lead, file in FILES.items():
    print(f"\n📊 Alert Duration Diagnostics (+{lead})")
    print("=" * 45)

    df = pd.read_csv(file)

    if ALERT_COLS[lead] not in df.columns:
        raise ValueError(f"Missing alert column in {file.name}")

    durations = compute_durations(df, ALERT_COLS[lead])

    stats = (
        durations.groupby(ALERT_COLS[lead])["duration_hours"]
        .describe()
        .round(2)
    )

    print(stats)

    out_file = DATA_DIR / f"alert_duration_stats_{lead}.csv"
    stats.to_csv(out_file)

    print(f"\n💾 Saved to: {out_file.resolve()}")

print("\n✅ Alert duration diagnostics complete.")