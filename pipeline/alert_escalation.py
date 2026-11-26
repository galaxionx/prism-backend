"""
Operational alert escalation & cooldown logic (Unified 3h & 6h)
"""

import pandas as pd
from pathlib import Path
from datetime import timedelta

# ============================
# Paths & Configuration
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

# ============================
# +3h Logic: Cooldowns & State Machine
# ============================
ALERT_ORDER_3H = ["LOW", "WATCH", "WARNING", "SEVERE"]
ALERT_RANK_3H = {a: i for i, a in enumerate(ALERT_ORDER_3H)}
COOLDOWN_HOURS = {"WATCH": 6, "WARNING": 6, "SEVERE": 3}

def process_escalation_3h():
    input_file = DATA_DIR / "kp_storm_events_lead_3h.csv"
    output_file = DATA_DIR / "kp_storm_alerts_operational_3h.csv"

    if not input_file.exists():
        print(f"⚠️ Warning: {input_file.name} not found. Skipping +3h escalation.")
        return

    print("🚨 Applying +3h escalation & cooldown logic...")
    df = pd.read_csv(input_file, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)

    df["storm_alert_operational_3h"] = "NONE"
    
    current_level = "LOW"
    last_issued_time = {}

    for i, row in df.iterrows():
        now = row["time"]
        level = row["storm_event_alert_3h"]

        if level == "NONE" or level == "LOW":
            current_level = "LOW"
            last_issued_time.clear()
            continue

        # Enforce escalation-only
        if ALERT_RANK_3H.get(level, 0) < ALERT_RANK_3H.get(current_level, 0):
            continue

        # Cooldown check
        cooldown = COOLDOWN_HOURS.get(level, 0)
        last_time = last_issued_time.get(level)

        if last_time and (now - last_time) < timedelta(hours=cooldown):
            continue

        # Issue alert
        df.at[i, "storm_alert_operational_3h"] = f"{level} ({row['alert_lead_category_3h']})"
        current_level = level
        last_issued_time[level] = now

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"✅ +3h Operational alerts saved to: {output_file.name}")


# ============================
# +6h Logic: Confidence Matrix Lookup
# ============================
LEAD_CATEGORY_MAP = {
    "SHORT-TERM": "EXCELLENT",
    "MEDIUM_LEAD": "GOOD",
    "LONG_LEAD": "LIMITED",
}

ESCALATION_MATRIX = {
    "SEVERE":  {"EXCELLENT": "WARNING", "GOOD": "WARNING", "LIMITED": "WATCH", "LATE": "WATCH", "MISS": "MISS"},
    "WARNING": {"EXCELLENT": "WARNING", "GOOD": "WATCH",   "LIMITED": "WATCH", "LATE": "LOW",   "MISS": "MISS"},
    "WATCH":   {"EXCELLENT": "WATCH",   "GOOD": "WATCH",   "LIMITED": "LOW",   "LATE": "LOW",   "MISS": "MISS"},
    "LOW":     {"EXCELLENT": "LOW",     "GOOD": "LOW",     "LIMITED": "LOW",   "LATE": "LOW",   "MISS": "MISS"},
}

def escalate_matrix(severity: str, lead_cat_raw: str) -> str:
    lead_cat = LEAD_CATEGORY_MAP.get(lead_cat_raw, "MISS")
    return ESCALATION_MATRIX.get(severity, {}).get(lead_cat, "MISS")

def process_escalation_6h():
    input_file = DATA_DIR / "kp_storm_events_lead_6h.csv"
    output_file = DATA_DIR / "kp_storm_alerts_operational_6h.csv"

    if not input_file.exists():
        print(f"⚠️ Warning: {input_file.name} not found. Skipping +6h escalation.")
        return

    print("🚦 Escalating +6h storm event blocks...")
    df = pd.read_csv(input_file, parse_dates=["start_time", "end_time"])
    
    if df["start_time"].dt.year.min() < 2000:
        raise RuntimeError("❌ Historical timestamps detected in +6h events.")

    df = df.sort_values("start_time").reset_index(drop=True)

    required_cols = {"start_time", "end_time", "max_alert", "lead_category_6h"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Matrix Escalation
    df["alert_level_6h"] = df.apply(
        lambda r: escalate_matrix(r["max_alert"], r["lead_category_6h"]),
        axis=1
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"✅ +6h Escalated events saved to: {output_file.name}")


# ============================
# Execution Entrypoint
# ============================
def main():
    process_escalation_3h()
    process_escalation_6h()
    print("\n🛡️ Unified alert escalation & cooldown enforcement complete.")

if __name__ == "__main__":
    main()