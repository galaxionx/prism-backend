from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import subprocess
import sys
import threading

app = FastAPI(title="Space Weather Operations API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
SDO_DIR = BASE_DIR / "data" / "raw" / "sdo"

SDO_LAYERS = {
    "aia_193": ("latest_aia_193.jpg", "image/jpeg"),
    "hmi_mag": ("latest_hmi_mag.jpg", "image/jpeg"),
    "physics_rgb": ("latest_physics_rgb.png", "image/png"),
}


def _clean_records(df: pd.DataFrame) -> list[dict]:
    """Converts a DataFrame into JSON-safe Python dicts (replacing NaN/Inf with None)."""
    clean = df.replace([float("inf"), float("-inf")], pd.NA)
    return [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in clean.to_dict(orient="records")
    ]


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
        if "kp_pred" in df.columns:
            return round(float(df["kp_pred"].iloc[-1]), 2)
        return 0.0

    return {
        "kp_3h": get_kp("kp_predictions_lead3h.csv"),
        "kp_6h": get_kp("kp_predictions_lead6h.csv"),
    }


@app.get("/api/flare")
def get_flare_forecast():
    path = DATA_DIR / "solar_flare_forecast.csv"
    if not path.exists():
        return {"flare_probability": 0.0, "risk_level": "UNKNOWN"}
    row = pd.read_csv(path).iloc[-1]
    return {
        "timestamp": str(row["timestamp"]),
        "flare_probability": float(row["flare_probability"]),
        "cnn_vision_probability": float(row.get("cnn_vision_probability", row["flare_probability"])),
        "risk_level": str(row["risk_level"]),
        "high_threshold": float(row.get("high_threshold", 0.55)),
        "mx_flares_24h": int(row.get("mx_flares_24h", 0)),
        "mx_flares_72h": int(row.get("mx_flares_72h", 0)),
        "bz_p995": float(row.get("bz_p995", 0.0)),
        "pil_shear_max": float(row.get("pil_shear_max", 0.0)),
        "goes_feed_status": str(row.get("goes_feed_status", "UNKNOWN")),
        "model_version": str(row.get("model_version", "v2.5-hybrid-calibrated")),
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

_sync_lock = threading.Lock()
_is_syncing = False


def _run_pipeline_bg():
    global _is_syncing
    try:
        flag = DATA_DIR / ".pipeline_complete"
        if flag.exists():
            flag.unlink()
        subprocess.run(
            [sys.executable, str(BASE_DIR / "run_live_pipeline.py")],
            cwd=str(BASE_DIR),
            check=True,
        )
    except Exception as e:
        print(f"❌ Background pipeline sync failed: {e}")
    finally:
        _is_syncing = False


@app.post("/api/sync")
def trigger_sync():
    global _is_syncing
    with _sync_lock:
        if _is_syncing:
            return {"status": "already_running"}
        _is_syncing = True
        threading.Thread(target=_run_pipeline_bg, daemon=True).start()
    return {"status": "started"}