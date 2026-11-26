"""
Operational Alert Fusion
Safely merges time-aligned 3h continuous alerts with 6h event blocks.
"""

from pathlib import Path
import pandas as pd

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


def normalize(a):
    if pd.isna(a):
        return "LOW"
    if isinstance(a, str):
        a = a.split(" ")[0].strip()
    if a in ("NONE", "MISS", ""):
        return "LOW"
    return a


def fuse_alerts(df3: pd.DataFrame, df6: pd.DataFrame) -> pd.DataFrame:
    """Fuses persistence-verified +3h state, +3h notification state, and +6h event blocks."""
    cols = ["time", "storm_alert_fused", "alert_lead_category_3h", "lead_category_6h"]
    if df3.empty:
        return pd.DataFrame(columns=cols)

    df3_sorted = df3.sort_values("time").copy()

    if not df6.empty and "time" in df6.columns:
        df6_sorted = df6.sort_values("time").copy()
        fused = pd.merge_asof(
            df3_sorted,
            df6_sorted[["time", "alert_level_6h", "lead_category_6h"]],
            on="time",
            direction="backward",
        )
    else:
        fused = df3_sorted.copy()
        fused["alert_level_6h"] = "LOW"
        fused["lead_category_6h"] = "NONE"

    # Combine notification-level +3h alert, persistence-verified +3h storm state (so cooldown does
    # not mask an active storm), and +6h escalated event severity.
    fused["storm_alert_fused"] = fused.apply(
        lambda r: max(
            normalize(r.get("storm_alert_operational_3h", "LOW")),
            normalize(r.get("storm_event_alert_3h", "LOW")),
            normalize(r.get("alert_level_6h", "LOW")),
            key=lambda x: ALERT_RANK.get(x, 0),
        ),
        axis=1,
    )

    if "lead_category_6h" not in fused.columns:
        fused["lead_category_6h"] = "NONE"
    fused["lead_category_6h"] = fused["lead_category_6h"].fillna("NONE")

    if "alert_lead_category_3h" not in fused.columns:
        fused["alert_lead_category_3h"] = "NONE"
    fused["alert_lead_category_3h"] = fused["alert_lead_category_3h"].fillna("NONE")

    return fused[cols]


def main():
    print("🔀 Fusing 3h and 6h operational alerts (Time-Aligned)...")

    if not FILE_3H.exists() or not FILE_6H.exists():
        print("⚠️ Warning: Missing input files. Skipping fusion.")
        return

    df3 = pd.read_csv(FILE_3H, parse_dates=["time"])
    df6 = pd.read_csv(FILE_6H, parse_dates=["time"])

    out = fuse_alerts(df3, df6)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)

    if not out.empty:
        print("\n📊 Fused alert distribution:")
        print(out["storm_alert_fused"].value_counts(normalize=True).round(3))
    print(f"✅ Fused alerts saved to: {OUT_FILE.name}")
    print("🚀 Alert fusion complete.")


if __name__ == "__main__":
    main()
