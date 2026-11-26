import asyncio
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

app = FastAPI(title="Space Weather Operations API", version="2.0.0")

_origins_env = os.getenv("PRISM_ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = (
    ["*"]
    if _origins_env == "*"
    else [o.strip() for o in _origins_env.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
SDO_DIR = RAW_DIR / "sdo"
MODELS_DIR = BASE_DIR / "models"

SDO_LAYERS = {
    "aia_193": ("latest_aia_193.jpg", "image/jpeg"),
    "hmi_mag": ("latest_hmi_mag.jpg", "image/jpeg"),
    "physics_rgb": ("latest_physics_rgb.png", "image/png"),
}

PIPELINE_TOTAL_STEPS = 10

_sync_lock = threading.Lock()
_is_syncing = False
_sync_state: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "step": 0,
    "total_steps": PIPELINE_TOTAL_STEPS,
    "current_step": "",
    "error": None,
    "last_completed_at": None,
}


def _clean_records(df: pd.DataFrame) -> list[dict]:
    """Converts a DataFrame into JSON-safe Python dicts (replacing NaN/Inf with None)."""
    if df.empty:
        return []
    clean = df.replace([float("inf"), float("-inf")], pd.NA)
    return [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in clean.to_dict(orient="records")
    ]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if pd.isna(f) else f
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return default if pd.isna(val) else int(val)
    except (TypeError, ValueError):
        return default


def _csv_row_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return len(pd.read_csv(path))
    except Exception:
        return 0


@app.get("/api/health")
def get_health():
    complete_flag = DATA_DIR / ".pipeline_complete"
    last_complete_iso = None
    if complete_flag.exists():
        mtime = complete_flag.stat().st_mtime
        last_complete_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()

    models_present = {
        "omni_scaler": (MODELS_DIR / "omni_scaler.pkl").exists(),
        "tcn_3h": (MODELS_DIR / "tcn_kp_forecast_3h.keras").exists(),
        "tcn_6h": (MODELS_DIR / "tcn_kp_forecast_6h.keras").exists(),
        "sdo_cnn_v2": (MODELS_DIR / "sdo_flare_cnn_v2.keras").exists(),
        "sdo_meta_v2_5": (MODELS_DIR / "sdo_flare_meta_v2_5.json").exists(),
    }

    sdo_ready = {
        layer: (SDO_DIR / fname).exists() for layer, (fname, _) in SDO_LAYERS.items()
    }

    with _sync_lock:
        sync_snapshot = dict(_sync_state)

    return {
        "status": "ok" if all(models_present.values()) else "degraded",
        "version": app.version,
        "models_present": models_present,
        "feeds": {
            "solarwind_rows": _csv_row_count(RAW_DIR / "live_solarwind.csv"),
            "omni_feature_rows": _csv_row_count(DATA_DIR / "omni_features_live.csv"),
            "kp_observed_rows": _csv_row_count(RAW_DIR / "live_kp_observed.csv"),
            "sdo_layers_ready": sdo_ready,
            "pipeline_complete": complete_flag.exists(),
            "last_pipeline_complete": last_complete_iso,
        },
        "sync_state": sync_snapshot,
    }


@app.get("/api/status")
def get_status():
    complete_flag = DATA_DIR / ".pipeline_complete"
    if _is_syncing or not complete_flag.exists():
        return {"status": "updating"}
    return {"status": "ready"}


@app.get("/api/alerts")
def get_alerts():
    alert_file = DATA_DIR / "kp_storm_alerts_fused.csv"
    if not alert_file.exists():
        return {"latest_alert": None}
    df = pd.read_csv(alert_file)
    if df.empty:
        return {"latest_alert": None}
    return {"latest_alert": _clean_records(df.tail(1))[0]}


@app.get("/api/telemetry")
def get_telemetry():
    feature_file = DATA_DIR / "omni_features_live.csv"
    if not feature_file.exists():
        return {"telemetry": None}
    df = pd.read_csv(feature_file)
    if df.empty:
        return {"telemetry": None}
    return {"telemetry": _clean_records(df.tail(1))[0]}


@app.get("/api/history")
def get_history():
    feature_file = DATA_DIR / "omni_features_live.csv"
    if not feature_file.exists():
        return {"history": []}

    df = pd.read_csv(feature_file)
    if df.empty:
        return {"history": []}
    df_24h = df.tail(24).copy()
    df_24h["time_iso"] = pd.to_datetime(df_24h["time"]).astype(str)

    records = _clean_records(df_24h[["time_iso", "flow_speed", "bz_gse", "p_dyn", "bt"]])
    return {"history": records}


@app.get("/api/forecast")
def get_forecast():
    def get_kp(file_name: str) -> float:
        path = DATA_DIR / file_name
        if not path.exists():
            return 0.0
        df = pd.read_csv(path)
        if not df.empty and "kp_pred" in df.columns:
            return round(_safe_float(df["kp_pred"].iloc[-1], 0.0), 2)
        return 0.0

    return {
        "kp_3h": get_kp("kp_predictions_lead3h.csv"),
        "kp_6h": get_kp("kp_predictions_lead6h.csv"),
    }


@app.get("/api/kp/comparison")
def get_kp_comparison():
    """Returns multi-hour PRISM +3h/+6h TCN predictions alongside aligned NOAA Kp bins."""
    def load_pred_series(filename: str) -> list[dict]:
        path = DATA_DIR / filename
        if not path.exists():
            return []
        df = pd.read_csv(path)
        if df.empty or "time" not in df.columns or "kp_pred" not in df.columns:
            return []
        sub = df.tail(48).copy()
        parsed_time = pd.to_datetime(sub["time"], utc=True, errors="coerce")
        sub = sub[parsed_time.notna()].copy()
        sub["time_iso"] = parsed_time[parsed_time.notna()].astype(str)
        sub["kp_pred"] = pd.to_numeric(sub["kp_pred"], errors="coerce").round(2)
        return _clean_records(sub[["time_iso", "kp_pred"]])

    prism_3h = load_pred_series("kp_predictions_lead3h.csv")
    prism_6h = load_pred_series("kp_predictions_lead6h.csv")

    issue_times = pd.to_datetime(
        [p["time_iso"] for p in (prism_3h + prism_6h) if p.get("time_iso")],
        utc=True,
        errors="coerce",
    ).dropna()

    noaa_rows: list[dict] = []
    noaa_path = RAW_DIR / "live_kp_observed.csv"
    if noaa_path.exists():
        df_noaa = pd.read_csv(noaa_path)
        if not df_noaa.empty and "kp" in df_noaa.columns:
            time_src = "time" if "time" in df_noaa.columns else "time_tag"
            parsed = pd.to_datetime(df_noaa[time_src], utc=True, errors="coerce")
            sub = df_noaa[parsed.notna()].copy()
            sub["_ts"] = parsed[parsed.notna()]
            sub = sub.sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")

            if len(issue_times) > 0:
                min_ts = issue_times.min()
                max_ts = issue_times.max() + pd.Timedelta(hours=6)
                sub = sub[(sub["_ts"] >= min_ts) & (sub["_ts"] <= max_ts)]
            else:
                sub = sub.tail(48)

            # Future unstarted 3h blocks marked "estimated" by SWPC forecast JSON are predictions
            if "observed" in sub.columns:
                now_utc = pd.Timestamp.now(tz="UTC")
                future_est = (sub["_ts"] > now_utc) & (
                    sub["observed"].astype(str).str.lower() == "estimated"
                )
                sub.loc[future_est, "observed"] = "predicted"

            sub["time_iso"] = sub["_ts"].astype(str)
            sub["kp"] = pd.to_numeric(sub["kp"], errors="coerce").round(2)
            cols = [c for c in ["time_iso", "kp", "observed", "noaa_scale"] if c in sub.columns]
            noaa_rows = _clean_records(sub[cols])

    fused_rows: list[dict] = []
    fused_path = DATA_DIR / "kp_storm_alerts_fused.csv"
    if fused_path.exists():
        df_fused = pd.read_csv(fused_path)
        if not df_fused.empty and "time" in df_fused.columns:
            sub = df_fused.tail(48).copy()
            sub["time_iso"] = pd.to_datetime(sub["time"], utc=True, errors="coerce").astype(str)
            cols = [
                c
                for c in ["time_iso", "storm_alert_fused", "alert_lead_category_3h", "lead_category_6h"]
                if c in sub.columns
            ]
            fused_rows = _clean_records(sub[cols])

    return {
        "prism_3h": prism_3h,
        "prism_6h": prism_6h,
        "noaa_kp": noaa_rows,
        "fused_alerts": fused_rows,
    }


@app.get("/api/flare")
def get_flare_forecast():
    path = DATA_DIR / "solar_flare_forecast.csv"
    if not path.exists():
        return {"flare_probability": 0.0, "risk_level": "UNKNOWN"}
    df = pd.read_csv(path)
    if df.empty:
        return {"flare_probability": 0.0, "risk_level": "UNKNOWN"}
    row = df.iloc[-1]
    flare_prob = _safe_float(row.get("flare_probability"), 0.0)
    return {
        "timestamp": str(row.get("timestamp", "")),
        "flare_probability": flare_prob,
        "cnn_vision_probability": _safe_float(row.get("cnn_vision_probability"), flare_prob),
        "risk_level": str(row.get("risk_level", "UNKNOWN")),
        "high_threshold": _safe_float(row.get("high_threshold"), 0.55),
        "mx_flares_24h": _safe_int(row.get("mx_flares_24h"), 0),
        "mx_flares_72h": _safe_int(row.get("mx_flares_72h"), 0),
        "bz_p995": _safe_float(row.get("bz_p995"), 0.0),
        "pil_shear_max": _safe_float(row.get("pil_shear_max"), 0.0),
        "goes_feed_status": str(row.get("goes_feed_status", "UNKNOWN")),
        "model_version": str(row.get("model_version", "v2.5-hybrid-calibrated")),
    }


@app.get("/api/flare/details")
def get_flare_details():
    """Returns rich flare physics scalars, model skill metrics, logit contributions, and GOES M/X event log."""
    details_path = DATA_DIR / "solar_flare_details.json"
    if details_path.exists():
        try:
            return json.loads(details_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    base = get_flare_forecast()
    meta_path = MODELS_DIR / "sdo_flare_meta_v2_5.json"
    holdout = {}
    if meta_path.exists():
        try:
            holdout = json.loads(meta_path.read_text(encoding="utf-8")).get("holdout_metrics", {})
        except Exception:
            holdout = {}

    return {
        **base,
        "holdout_metrics": holdout,
        "physics": {
            "bz_p995": base.get("bz_p995", 0.0),
            "pil_max": base.get("pil_shear_max", 0.0),
        },
        "persistence": {
            "mx_cnt_24h": float(base.get("mx_flares_24h", 0)),
            "mx_cnt_72h": float(base.get("mx_flares_72h", 0)),
        },
        "contributions": {},
        "recent_events": [],
    }


@app.get("/api/sdo/{layer}")
def get_sdo_image(layer: str):
    if layer not in SDO_LAYERS:
        raise HTTPException(status_code=404, detail="Invalid layer. Use: aia_193, hmi_mag, physics_rgb")
    filename, media_type = SDO_LAYERS[layer]
    img_path = SDO_DIR / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not generated yet")
    return FileResponse(img_path, media_type=media_type, headers={"Cache-Control": "no-store"})


def _on_pipeline_progress(step: int, total: int, step_name: str, step_status: str):
    with _sync_lock:
        _sync_state.update({
            "running": True,
            "status": "running",
            "step": step,
            "total_steps": total,
            "current_step": step_name,
            "error": None,
        })


def _run_pipeline_bg():
    global _is_syncing
    try:
        import run_live_pipeline

        flag = DATA_DIR / ".pipeline_complete"
        if flag.exists():
            flag.unlink()
        run_live_pipeline.run_pipeline(progress_callback=_on_pipeline_progress)
        with _sync_lock:
            _sync_state.update({
                "running": False,
                "status": "ready",
                "step": _sync_state.get("total_steps", PIPELINE_TOTAL_STEPS),
                "current_step": "complete",
                "error": None,
                "last_completed_at": datetime.now(timezone.utc).isoformat(),
            })
    except Exception as e:
        print(f"❌ Background pipeline sync failed: {e}")
        with _sync_lock:
            _sync_state.update({
                "running": False,
                "status": "error",
                "error": str(e),
            })
    finally:
        _is_syncing = False


@app.post("/api/sync")
def trigger_sync():
    global _is_syncing
    with _sync_lock:
        if _is_syncing:
            return {"status": "already_running"}
        _is_syncing = True
        _sync_state.update({
            "running": True,
            "status": "running",
            "step": 0,
            "total_steps": PIPELINE_TOTAL_STEPS,
            "current_step": "starting",
            "error": None,
        })
        threading.Thread(target=_run_pipeline_bg, daemon=True).start()
    return {"status": "started"}


@app.get("/api/sync/stream")
async def stream_sync_progress():
    """Server-Sent Events stream reporting real-time pipeline step progress."""
    async def event_generator():
        last_sent = None
        for _ in range(240):
            with _sync_lock:
                snapshot = dict(_sync_state)
            payload = json.dumps(snapshot)
            if payload != last_sent:
                yield f"data: {payload}\n\n"
                last_sent = payload
            if not snapshot["running"]:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
