# evaluate/evaluate_lead_time_skill.py
import pandas as pd

df = pd.read_csv("data/processed/kp_storm_alerts_fused.csv")

# -----------------------
# Find lead category column (FINAL)
# -----------------------
LEAD_COL_CANDIDATES = [
    "alert_lead_category_3h",   # canonical
    "lead_category",
    "lead_category_6h",
    "lead_category_fused",
]

lead_col = None
for c in LEAD_COL_CANDIDATES:
    if c in df.columns:
        lead_col = c
        break

if lead_col is None:
    raise ValueError(
        f"No lead category column found. Available columns: {list(df.columns)}"
    )

print(f"\n📌 Using lead category column: {lead_col}")

# -----------------------
# Lead-time skill sanity check
# -----------------------
print("\n📊 Lead-time category by fused alert:")
print(
    df.groupby("storm_alert_fused")[lead_col]
      .value_counts(normalize=True)
      .round(3)
)