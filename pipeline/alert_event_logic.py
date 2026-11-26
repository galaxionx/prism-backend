"""
Operational storm event logic (Unified 3h Persistence & 6h Event Aggregation)
"""

import pandas as pd
from pathlib import Path

# ============================
# Paths & Config
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

TIME_COL = "time"

# 3H Persistence rules
MIN_PERSISTENCE_3H = {
    "WATCH": 2,
    "WARNING": 2,
    "SEVERE": 1,
}

# 6H Severity rank
ALERT_RANK_6H = {
    "LOW": 0,
    "WATCH": 1,
    "WARNING": 2,
    "SEVERE": 3
}


# ============================
# +3h Logic: Persistence Filter
# ============================
def process_event_logic_3h():
    input_file = DATA_DIR / "kp_storm_alerts_3h.csv"
    output_file = DATA_DIR / "kp_storm_events_3h.csv"

    if not input_file.exists():
        print(f"⚠️ Warning: {input_file.name} not found. Skipping +3h event logic.")
        return

    print("🔄 Processing +3h persistence filtering...")
    df = pd.read_csv(input_file, parse_dates=[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    df["storm_event_alert_3h"] = "NONE"
    current_level = "LOW"
    counter = 0

    for i, row in df.iterrows():
        level = row.get("storm_alert_3h", "LOW")

        if level == current_level:
            counter += 1
        else:
            current_level = level
            counter = 1

        if level != "LOW" and counter >= MIN_PERSISTENCE_3H.get(level, 999):
            df.at[i, "storm_event_alert_3h"] = level

        if level == "LOW":
            current_level = "LOW"
            counter = 0

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"✅ +3h events saved to: {output_file.name}")


# ============================
# +6h Logic: Event Aggregator
# ============================
def process_event_logic_6h():
    input_file = DATA_DIR / "kp_storm_alerts_6h.csv"
    output_file = DATA_DIR / "kp_storm_events_6h.csv"

    if not input_file.exists():
        print(f"⚠️ Warning: {input_file.name} not found. Skipping +6h event logic.")
        return

    print("🧠 Aggregating +6h storm event blocks...")
    df = pd.read_csv(input_file, parse_dates=[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    alert_col = "storm_alert_6h"
    if alert_col not in df.columns:
        print(f"⚠️ Warning: '{alert_col}' missing in {input_file.name}.")
        return

    df["event_id"] = (df[alert_col] != df[alert_col].shift()).cumsum()

    def resolve_max_alert(x):
        x = x.dropna()
        if x.empty:
            return "NONE"
        ranks = x.map(ALERT_RANK_6H)
        if ranks.isna().all():
            return "NONE"
        return x.loc[ranks.idxmax()]

    events = (
        df.groupby("event_id")
        .agg(
            start_time=(TIME_COL, "first"),
            end_time=(TIME_COL, "last"),
            max_alert=(alert_col, resolve_max_alert),
            duration=("event_id", "size"),
        )
        .reset_index(drop=True)
    )

    events = events[events["max_alert"] != "NONE"]
    events["time"] = events["start_time"]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(output_file, index=False)
    print(f"💾 +6h events saved to: {output_file.name}")


# ============================
# Execution Entrypoint
# ============================
def main():
    process_event_logic_3h()
    process_event_logic_6h()
    print("🚨 Alert suppression & event logic complete.")


if __name__ == "__main__":
    main()