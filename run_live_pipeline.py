import sys
from pathlib import Path
from typing import Callable, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

STALE_FILES = [
    "data/processed/kp_predictions_lead1h.csv",
    "data/processed/kp_predictions_lead3h.csv",
    "data/processed/kp_predictions_lead6h.csv",
    "data/processed/kp_v3_2_summary.json",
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
    "data/processed/solar_flare_details.json",
    "data/processed/sep_forecast.csv",
    "data/processed/sep_details.json",
    "data/processed/cme_forecast.csv",
    "data/processed/cme_details.json",
]


def _load_full_steps():
    from pipeline import (
        alert_escalation,
        alert_event_logic,
        alert_fusion,
        alert_lead_category,
        build_features,
        fetch_donki_cme,
        fetch_gfz_hp60,
        live_ingest_noaa,
        live_ingest_sdo,
        model_loader,
        predict_cme_v1,
        predict_flare_cnn,
        predict_flare_v4,
        predict_kp_tcn,
        predict_kp_v2,
        predict_kp_v3_2,
        predict_sep_v1,
        predict_storm_alerts,
    )

    kp_ver = model_loader.get_kp_model_version()
    if kp_ver == "v1":
        kp_step = ("pipeline.predict_kp_tcn", predict_kp_tcn.main)
    elif kp_ver == "v2_1":
        kp_step = ("pipeline.predict_kp_v2", predict_kp_v2.main)
    else:
        kp_step = ("pipeline.predict_kp_v3_2", predict_kp_v3_2.main)
    flare_step = (
        ("pipeline.predict_flare_cnn", predict_flare_cnn.main)
        if model_loader.get_flare_model_version() == "v2_5"
        else ("pipeline.predict_flare_v4", predict_flare_v4.main)
    )
    steps = [
        ("pipeline.live_ingest_noaa", live_ingest_noaa.main),
        ("pipeline.fetch_gfz_hp60", fetch_gfz_hp60.main),
        ("pipeline.build_features", build_features.main),
        kp_step,
        ("pipeline.predict_storm_alerts", predict_storm_alerts.generate_alerts),
        ("pipeline.alert_event_logic", alert_event_logic.main),
        ("pipeline.alert_lead_category", alert_lead_category.main),
        ("pipeline.alert_escalation", alert_escalation.main),
        ("pipeline.alert_fusion", alert_fusion.main),
        ("pipeline.live_ingest_sdo", live_ingest_sdo.main),
        flare_step,
    ]
    if model_loader.get_sep_model_version() != "off":
        steps.append(("pipeline.predict_sep_v1", predict_sep_v1.main))
    if model_loader.get_cme_model_version() != "off":
        steps.append(("pipeline.fetch_donki_cme", fetch_donki_cme.main))
        steps.append(("pipeline.predict_cme_v1", predict_cme_v1.main))
    return steps


def _load_fast_steps():
    from pipeline import (
        build_features,
        fetch_gfz_hp60,
        live_ingest_noaa,
        live_ingest_sdo,
        model_loader,
        predict_cme_v1,
        predict_flare_cnn,
        predict_flare_v4,
        predict_kp_v3_2,
        predict_sep_v1,
    )

    flare_fast_step = (
        ("pipeline.predict_flare_cnn.refresh_goes_cache", predict_flare_cnn.refresh_goes_calibration_from_cache)
        if model_loader.get_flare_model_version() == "v2_5"
        else ("pipeline.predict_flare_v4.refresh_goes_cache", predict_flare_v4.refresh_goes_calibration_from_cache)
    )
    steps = [
        ("pipeline.live_ingest_noaa", live_ingest_noaa.main),
        ("pipeline.fetch_gfz_hp60", lambda: fetch_gfz_hp60.main(throttle_sec=fetch_gfz_hp60.DEFAULT_FAST_THROTTLE_SEC)),
        ("pipeline.build_features", build_features.main),
        ("pipeline.live_ingest_sdo", live_ingest_sdo.main),
        flare_fast_step,
    ]
    if model_loader.get_kp_model_version() == "v3_2":
        steps.append(("pipeline.predict_kp_v3_2.refresh_fast", predict_kp_v3_2.refresh_kp_fast_ingest))
    if model_loader.get_sep_model_version() != "off":
        steps.append(("pipeline.predict_sep_v1.refresh_fast", predict_sep_v1.refresh_sep_fast_ingest))
    if model_loader.get_cme_model_version() != "off":
        steps.append(("pipeline.predict_cme_v1.refresh_fast", predict_cme_v1.refresh_cme_fast_ingest))
    return steps


def clear_stale_outputs(base_dir: Path = BASE_DIR):
    for rel in STALE_FILES:
        p = base_dir / rel
        if p.exists():
            p.unlink()


def run_fast_ingest(progress_callback: Optional[Callable[[int, int, str, str], None]] = None):
    """Lightweight TensorFlow/LightGBM/sklearn-free ingest & pure-NumPy G/R/S refresh (<150 MB RAM)."""
    steps = _load_fast_steps()
    total = len(steps)

    for idx, (name, fn) in enumerate(steps, start=1):
        print(f"\nRunning {name}")
        if progress_callback:
            progress_callback(idx, total, name, "running")
        fn()
        if progress_callback:
            progress_callback(idx, total, name, "completed")

    print("\nFast telemetry, imagery & pure-NumPy ingest complete.")


def run_pipeline(
    skip_ingest: bool = False,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
):
    clear_stale_outputs()
    steps = [
        (name, fn)
        for name, fn in _load_full_steps()
        if not skip_ingest or name not in (
            "pipeline.live_ingest_noaa",
            "pipeline.fetch_gfz_hp60",
            "pipeline.live_ingest_sdo",
            "pipeline.fetch_donki_cme",
        )
    ]
    total = len(steps)

    for idx, (name, fn) in enumerate(steps, start=1):
        print(f"\nRunning {name}")
        if progress_callback:
            progress_callback(idx, total, name, "running")
        fn()
        if progress_callback:
            progress_callback(idx, total, name, "completed")

    done_file = BASE_DIR / "data" / "processed" / ".pipeline_complete"
    done_file.parent.mkdir(parents=True, exist_ok=True)
    done_file.write_text("ok", encoding="utf-8")
    print("\nLive triad alert pipeline complete.")


if __name__ == "__main__":
    run_pipeline()
