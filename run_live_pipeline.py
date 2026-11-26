import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import (
    live_ingest_noaa,
    build_features,
    predict_kp_tcn,
    predict_storm_alerts,
    alert_event_logic,
    alert_lead_category,
    alert_escalation,
    alert_fusion,
    live_ingest_sdo,
    predict_flare_cnn,
)

STALE_FILES = [
    "data/processed/kp_predictions_lead3h.csv",
    "data/processed/kp_predictions_lead6h.csv",
    "data/processed/kp_storm_alerts_3h.csv",
    "data/processed/kp_storm_alerts_6h.csv",
    "data/processed/kp_storm_events_3h.csv",
    "data/processed/kp_storm_events_6h.csv",
    "data/processed/kp_storm_events_lead_3h.csv",
    "data/processed/kp_storm_events_lead_6h.csv",
    "data/processed/kp_storm_alerts_operational_3h.csv",
    "data/processed/kp_storm_alerts_operational_6h.csv",
    "data/processed/kp_storm_alerts_fused.csv",
    "data/processed/solar_flare_forecast.csv",
]

STEPS = [
    ("pipeline.live_ingest_noaa", live_ingest_noaa.main),
    ("pipeline.build_features", build_features.main),
    ("pipeline.predict_kp_tcn", predict_kp_tcn.main),
    ("pipeline.predict_storm_alerts", predict_storm_alerts.generate_alerts),
    ("pipeline.alert_event_logic", alert_event_logic.main),
    ("pipeline.alert_lead_category", alert_lead_category.main),
    ("pipeline.alert_escalation", alert_escalation.main),
    ("pipeline.alert_fusion", alert_fusion.main),
    ("pipeline.live_ingest_sdo", live_ingest_sdo.main),
    ("pipeline.predict_flare_cnn", predict_flare_cnn.main),
]


def clear_stale_outputs(base_dir: Path = BASE_DIR):
    for rel in STALE_FILES:
        p = base_dir / rel
        if p.exists():
            p.unlink()


def run_pipeline(skip_ingest: bool = False):
    clear_stale_outputs()
    steps = (
        [
            (name, fn)
            for name, fn in STEPS
            if not skip_ingest or name not in ("pipeline.live_ingest_noaa", "pipeline.live_ingest_sdo")
        ]
    )

    for name, fn in steps:
        print(f"\n▶ Running {name}")
        fn()

    done_file = BASE_DIR / "data" / "processed" / ".pipeline_complete"
    done_file.parent.mkdir(parents=True, exist_ok=True)
    done_file.write_text("ok", encoding="utf-8")
    print("\n🌍 Live alert pipeline complete.")


if __name__ == "__main__":
    run_pipeline()
