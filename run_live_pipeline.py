import subprocess
import sys
from pathlib import Path

STALE_FILES = [
    # Updated to clear the new deep learning CSVs
    "data/processed/kp_predictions_lead3h.csv",
    "data/processed/kp_predictions_lead6h.csv",
    "data/processed/kp_storm_alerts_3h.csv",
    "data/processed/kp_storm_alerts_6h.csv",
    "data/processed/kp_storm_events_3h.csv",
    "data/processed/kp_storm_events_6h.csv",
    "data/processed/kp_storm_alerts_operational_3h.csv",
    "data/processed/kp_storm_alerts_operational_6h.csv",
    "data/processed/kp_storm_alerts_fused.csv",
    "data/processed/solar_flare_forecast.csv"
]

for f in STALE_FILES:
    p = Path(f)
    if p.exists():
        p.unlink()

STEPS = [
    "pipeline.live_ingest_noaa",
    "pipeline.build_features",

    # NEW: Single Deep Learning TCN prediction (Replaces both quantile scripts)
    "pipeline.predict_kp_tcn",

    # Storm alerts
    "pipeline.predict_storm_alerts",

    # Event logic
    "pipeline.alert_event_logic",

    # Lead categories
    "pipeline.alert_lead_category",

    # Escalation + fusion
    "pipeline.alert_escalation",
    "pipeline.alert_fusion",

    # 2. SDO Multi-Spectral Computer Vision Engine
    "pipeline.live_ingest_sdo",
    "pipeline.predict_flare_cnn",
]

for step in STEPS:
    print(f"\n▶ Running {step}")
    subprocess.run([sys.executable, "-m", step], check=True)

DONE_FILE = Path("data/processed/.pipeline_complete")
DONE_FILE.parent.mkdir(parents=True, exist_ok=True)
DONE_FILE.write_text("ok")

print("\n🌍 Live alert pipeline complete.")