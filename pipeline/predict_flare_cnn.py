"""
Operational Solar Flare Inference Pipeline (v2.5 Hybrid Calibrated)
Combines SDO AIA 193Å + HMI Magnetogram physics tensors, MobileNetV2 vision logits,
and live NOAA SWPC GOES 7-day flare persistence via a zero-dependency JSON meta-learner.
"""

import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageFilter
from pipeline.model_loader import verify_artifact_sha256

# ============================
# Paths & Configuration
# ============================
BASE_DIR = Path(__file__).resolve().parents[1]
SDO_DIR = BASE_DIR / "data" / "raw" / "sdo"
MODELS_DIR = BASE_DIR / "models"

CNN_MODEL_PATH = MODELS_DIR / "sdo_flare_cnn_v2.keras"
META_JSON_PATH = MODELS_DIR / "sdo_flare_meta_v2_5.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "solar_flare_forecast.csv"
DETAILS_FILE = BASE_DIR / "data" / "processed" / "solar_flare_details.json"

AIA_IMG_PATH = SDO_DIR / "latest_aia_193.jpg"
HMI_IMG_PATH = SDO_DIR / "latest_hmi_mag.jpg"
PHYSICS_RGB_PATH = SDO_DIR / "latest_physics_rgb.png"

GOES_FLARES_URL = "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json"

# Precomputed photosphere mask for 512x512 SDO browse imagery
_yy, _xx = np.ogrid[:512, :512]
DISK_MASK = ((_xx - 255.5) ** 2 + (_yy - 255.5) ** 2) <= (202.0 ** 2)

_CACHED_CNN = None
_CACHED_META = None


def load_flare_artifacts():
    """Loads and caches the MobileNetV2 flare CNN and v2.5 meta-learner JSON."""
    global _CACHED_CNN, _CACHED_META
    if _CACHED_META is None:
        if not META_JSON_PATH.exists():
            raise FileNotFoundError(f"❌ Missing v2.5 meta-learner JSON: {META_JSON_PATH}")
        verify_artifact_sha256(META_JSON_PATH)
        with open(META_JSON_PATH, "r", encoding="utf-8") as f:
            _CACHED_META = json.load(f)
    if _CACHED_CNN is None:
        if not CNN_MODEL_PATH.exists():
            raise FileNotFoundError(f"❌ Missing CNN model: {CNN_MODEL_PATH}")
        verify_artifact_sha256(CNN_MODEL_PATH)
        import tensorflow as tf

        _CACHED_CNN = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
    return _CACHED_CNN, _CACHED_META


def build_physics_rgb(aia_path: Path, hmi_path: Path) -> np.ndarray:
    """Builds the 256x256x3 uint8 physics tensor: [AIA 193Å, |Bz|, PIL Shear]."""
    with Image.open(aia_path) as im_a:
        aia = np.array(im_a.convert("L").resize((512, 512)), dtype=np.float32)
    with Image.open(hmi_path) as im_h:
        hmi = np.array(im_h.convert("L").resize((512, 512)), dtype=np.float32)

    # Strip NASA timestamp banner at the bottom
    aia[476:, :] = 0.0

    # Auto-calibrated unsigned magnetic flux |Bz| inside solar disk
    neutral = float(np.median(hmi[DISK_MASK]))
    pos = np.clip((hmi - neutral) * 2.0, 0.0, 255.0) * DISK_MASK
    neg = np.clip((neutral - hmi) * 2.0, 0.0, 255.0) * DISK_MASK
    unsigned_b = np.clip(pos + neg, 0.0, 255.0)

    # Polarity Inversion Line (PIL) delta-spot shear map at native 512x512
    pos_sig = np.where(pos > 35.0, pos, 0.0).astype(np.uint8)
    neg_sig = np.where(neg > 35.0, neg, 0.0).astype(np.uint8)
    pos_dil = np.array(Image.fromarray(pos_sig).filter(ImageFilter.MaxFilter(11)), dtype=np.float32)
    neg_dil = np.array(Image.fromarray(neg_sig).filter(ImageFilter.MaxFilter(11)), dtype=np.float32)
    pil_shear = np.clip(np.sqrt(pos_dil * neg_dil) * 1.5, 0.0, 255.0)

    # Downsample 512 -> 256 (max-preserving on magnetic channels)
    ch0 = aia.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    ch1 = unsigned_b.reshape(256, 2, 256, 2).max(axis=(1, 3))
    ch2 = pil_shear.reshape(256, 2, 256, 2).max(axis=(1, 3))

    return np.stack([ch0, ch1, ch2], axis=-1).astype(np.uint8)


def extract_physics_features(rgb_uint8: np.ndarray) -> dict:
    """Extracts the 10 solar physics scalars matching Colab v2.5 training."""
    ch0 = rgb_uint8[:, :, 0].astype(np.float32)
    ch1 = rgb_uint8[:, :, 1].astype(np.float32)
    ch2 = rgb_uint8[:, :, 2].astype(np.float32)
    n_pix = float(ch0.size)

    return {
        "euv_p99": float(np.percentile(ch0, 99.0)) / 255.0,
        "euv_p995": float(np.percentile(ch0, 99.5)) / 255.0,
        "euv_bright_area": float(np.sum(ch0 > 180.0)) / n_pix,
        "bz_sum_log": float(np.log1p(np.sum(ch1))),
        "bz_p995": float(np.percentile(ch1, 99.5)) / 255.0,
        "bz_strong_area": float(np.sum(ch1 > 90.0)) / n_pix,
        "pil_sum_log": float(np.log1p(np.sum(ch2))),
        "pil_max": float(np.max(ch2)) / 255.0,
        "pil_p998": float(np.percentile(ch2, 99.8)) / 255.0,
        "pil_strong_area": float(np.sum(ch2 > 60.0)) / n_pix,
    }


def parse_flare_score(cls_str: str) -> float:
    s = str(cls_str or "").strip().upper()
    m = re.match(r"^([MX])(\d*\.?\d*)", s)
    if not m:
        return 0.0
    base = 1.0 if m.group(1) == "M" else 2.0
    mag = float(m.group(2)) if m.group(2) else 1.0
    return base + float(np.log10(max(mag, 1.0)))


def fetch_live_goes_flares(retries: int = 3, delay: float = 2.0) -> tuple[pd.DataFrame, str]:
    """Fetches recent 7-day M/X-class flares from NOAA SWPC GOES primary feed."""
    cols = ["beginTime", "classType", "is_x", "score"]
    for attempt in range(retries):
        try:
            r = requests.get(GOES_FLARES_URL, timeout=15)
            if r.status_code == 200 and r.text.strip():
                raw = r.json()
                rows = []
                for ev in raw:
                    cls = str(ev.get("max_class") or ev.get("current_class") or "").strip().upper()
                    t_raw = ev.get("begin_time") or ev.get("max_time") or ev.get("time_tag")
                    if cls.startswith(("M", "X")) and t_raw:
                        ts = pd.to_datetime(t_raw, utc=True, errors="coerce")
                        if pd.notna(ts):
                            rows.append({
                                "beginTime": ts,
                                "classType": cls,
                                "is_x": int(cls.startswith("X")),
                                "score": parse_flare_score(cls),
                            })
                df = pd.DataFrame(rows, columns=cols)
                if len(df) > 0:
                    df = df.sort_values("beginTime").reset_index(drop=True)
                return df, "OK"
        except Exception as e:
            print(f"⚠️ GOES flare feed attempt {attempt + 1}/{retries} failed: {e}")
        time.sleep(delay)

    print("⚠️ Proceeding with zero-persistence fallback (GOES feed unavailable).")
    return pd.DataFrame(columns=cols), "UNAVAILABLE"


def extract_persistence_features(anchor_utc: pd.Timestamp, events_frame: pd.DataFrame) -> dict:
    past_7d = events_frame[
        (events_frame["beginTime"] <= anchor_utc)
        & (events_frame["beginTime"] > anchor_utc - pd.Timedelta(hours=168))
    ]
    past_72h = past_7d[past_7d["beginTime"] > anchor_utc - pd.Timedelta(hours=72)]
    past_24h = past_72h[past_72h["beginTime"] > anchor_utc - pd.Timedelta(hours=24)]

    if len(past_7d) > 0:
        hrs_since = (anchor_utc - past_7d["beginTime"].iloc[-1]).total_seconds() / 3600.0
        decay_recency = float(np.exp(-hrs_since / 36.0))
    else:
        decay_recency = 0.0

    return {
        "mx_cnt_24h": float(len(past_24h)),
        "mx_cnt_72h": float(len(past_72h)),
        "x_cnt_72h": float(past_72h["is_x"].sum()),
        "decay_recency": decay_recency,
        "max_score_24h": float(past_24h["score"].max()) if len(past_24h) > 0 else 0.0,
    }


def prob_to_logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


def classify_flare_risk(prob: float, high_threshold: float) -> str:
    if prob >= high_threshold:
        return "HIGH (M/X-Class Potential)"
    if prob >= 0.25:
        return "ELEVATED (Active Watch)"
    return "QUIET (Nominal Background)"


def _load_meta_only() -> dict:
    """Loads and caches v2.5 flare logistic calibration JSON without importing TensorFlow."""
    global _CACHED_META
    if _CACHED_META is None:
        if not META_JSON_PATH.exists():
            raise FileNotFoundError(f"❌ Missing v2.5 meta-learner JSON: {META_JSON_PATH}")
        verify_artifact_sha256(META_JSON_PATH)
        with open(META_JSON_PATH, "r", encoding="utf-8") as f:
            _CACHED_META = json.load(f)
    return _CACHED_META


def _compute_calibrated_flare_payload(
    cnn_prob: float,
    f_phys: dict,
    now_utc: pd.Timestamp,
    meta: dict,
) -> tuple[dict, dict, str, float]:
    """Evaluates GOES 7-day flare persistence and the zero-TF NumPy v2.5 meta-learner."""
    cnn_logit = prob_to_logit(cnn_prob)
    goes_df, goes_status = fetch_live_goes_flares()
    f_pers = extract_persistence_features(now_utc, goes_df)

    feat_map = {"cnn_logit": cnn_logit, **f_phys, **f_pers}
    x = np.array([feat_map[col] for col in meta["feature_order"]], dtype=np.float64)
    mean = np.array(meta["scaler_mean"], dtype=np.float64)
    scale = np.array(meta["scaler_scale"], dtype=np.float64)
    coef = np.array(meta["coef"], dtype=np.float64)

    x_scaled = (x - mean) / scale
    raw_logit = float(np.dot(x_scaled, coef) + meta["intercept"])
    cal_prob = float(1.0 / (1.0 + np.exp(-(raw_logit + meta["prior_logit_offset"]))))

    high_th = float(meta.get("optimal_calibrated_threshold", 0.55))
    risk_level = classify_flare_risk(cal_prob, high_th)

    row_dict = {
        "timestamp": now_utc.isoformat(),
        "flare_probability": round(cal_prob, 4),
        "cnn_vision_probability": round(cnn_prob, 4),
        "risk_level": risk_level,
        "high_threshold": round(high_th, 3),
        "mx_flares_24h": int(f_pers["mx_cnt_24h"]),
        "mx_flares_72h": int(f_pers["mx_cnt_72h"]),
        "bz_p995": round(float(f_phys.get("bz_p995", 0.0)), 4),
        "pil_shear_max": round(float(f_phys.get("pil_max", 0.0)), 4),
        "goes_feed_status": goes_status,
        "model_version": meta.get("version", "v2.5-hybrid-calibrated"),
    }

    contributions = {
        col: round(float(val), 4)
        for col, val in zip(meta["feature_order"], x_scaled * coef)
    }
    recent_events = []
    if not goes_df.empty:
        for _, ev in goes_df.tail(20).iloc[::-1].iterrows():
            recent_events.append({
                "begin_time": ev["beginTime"].isoformat(),
                "class_type": str(ev["classType"]),
                "is_x": bool(ev["is_x"]),
                "score": round(float(ev["score"]), 3),
            })

    details_payload = {
        "timestamp": now_utc.isoformat(),
        "flare_probability": round(cal_prob, 4),
        "cnn_vision_probability": round(cnn_prob, 4),
        "risk_level": risk_level,
        "high_threshold": round(high_th, 3),
        "goes_feed_status": goes_status,
        "model_version": meta.get("version", "v2.5-hybrid-calibrated"),
        "holdout_metrics": meta.get("holdout_metrics", {}),
        "physics": {k: round(float(v), 5) for k, v in f_phys.items()},
        "persistence": {k: round(float(v), 4) for k, v in f_pers.items()},
        "contributions": contributions,
        "recent_events": recent_events,
    }
    return row_dict, details_payload, risk_level, cal_prob


def _write_flare_outputs(row_dict: dict, details_payload: dict):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUTPUT_FILE.with_suffix(".csv.tmp")
    pd.DataFrame([row_dict]).to_csv(tmp_csv, index=False)
    tmp_csv.replace(OUTPUT_FILE)

    tmp_json = DETAILS_FILE.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(details_payload, indent=2), encoding="utf-8")
    tmp_json.replace(DETAILS_FILE)


def refresh_goes_calibration_from_cache() -> bool:
    """Refreshes GOES M/X persistence & calibrated flare risk using cached CNN logits (zero TF)."""
    if not DETAILS_FILE.exists():
        return False
    try:
        cached = json.loads(DETAILS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return False

    f_phys = cached.get("physics")
    cnn_prob = cached.get("cnn_vision_probability")
    if not isinstance(f_phys, dict) or cnn_prob is None:
        return False

    meta = _load_meta_only()
    required_phys = [c for c in meta["feature_order"] if c in f_phys or c not in ("cnn_logit", "mx_cnt_24h", "mx_cnt_72h", "x_cnt_72h", "decay_recency", "max_score_24h")]
    if any(col not in f_phys for col in required_phys):
        return False

    now_utc = pd.Timestamp.now(tz="UTC")
    row_dict, details_payload, _, _ = _compute_calibrated_flare_payload(
        float(cnn_prob),
        f_phys,
        now_utc,
        meta,
    )
    _write_flare_outputs(row_dict, details_payload)
    return True


def main():
    print("👁️ Running SDO v2.5 Hybrid Calibrated Solar Flare Engine...")

    if not AIA_IMG_PATH.exists() or not HMI_IMG_PATH.exists():
        print("⚠️ Warning: Live SDO images missing. Run live_ingest_sdo.py first.")
        return

    cnn_model, meta = load_flare_artifacts()

    # 1. Build 3-channel physics tensor and save diagnostic PNG atomically
    rgb_arr = build_physics_rgb(AIA_IMG_PATH, HMI_IMG_PATH)
    tmp_png = PHYSICS_RGB_PATH.with_suffix(".png.tmp")
    Image.fromarray(rgb_arr).save(tmp_png, format="PNG")
    tmp_png.replace(PHYSICS_RGB_PATH)

    # 2. Run MobileNetV2 vision backbone
    input_tensor = np.expand_dims(rgb_arr.astype(np.float32) / 255.0, axis=0)
    cnn_prob = float(cnn_model.predict(input_tensor, verbose=0)[0][0])

    # 3. Extract macro-physics + live NOAA GOES flare persistence
    now_utc = pd.Timestamp.now(tz="UTC")
    f_phys = extract_physics_features(rgb_arr)
    row_dict, details_payload, risk_level, cal_prob = _compute_calibrated_flare_payload(
        cnn_prob,
        f_phys,
        now_utc,
        meta,
    )

    print(
        f"☀️ SOLAR FLARE (v2.5) | Calibrated Risk: {cal_prob:.2%} (CNN-only: {cnn_prob:.2%}) "
        f"| GOES 24h/72h M/X: {row_dict['mx_flares_24h']}/{row_dict['mx_flares_72h']} "
        f"| STATUS: {risk_level}"
    )

    _write_flare_outputs(row_dict, details_payload)
    print(f"✅ Flare forecast saved to: {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()