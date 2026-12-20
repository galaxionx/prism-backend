"""Operational CME Earth-Impact, ElEvo-DBM Arrival Time & Peak Kp Forecaster (CME v1.2).

Hybrid physics + ML suite (`cme_v1_2_elevo_dbm_hybrid`):
  - Worker mode (`ml-worker-blend`): loads 5 SHA-256-verified LightGBM boosters alongside
    the calibrated ElEvo-DBM linear/Ridge/Huber equations from `models/cme_meta_v1_2.json`.
  - API-only fast-ingest mode (`api-only-numpy`): evaluates exact ElEvo-DBM + linear/Ridge/
    Logistic equations from `models/cme_meta_v1_2.json` with zero LightGBM/TF/sklearn imports.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline import fetch_donki_cme
from pipeline.model_loader import ensure_artifact, get_cme_model_version

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"

OUTPUT_CSV = DATA_DIR / "cme_forecast.csv"
DETAILS_JSON = DATA_DIR / "cme_details.json"

MODEL_VERSION = "cme_v1_2_elevo_dbm_hybrid"
EARTH_DIRECTED_THRESHOLD = 0.20
TYPE_RANK = {"S": 0.0, "C": 1.0, "O": 2.0, "R": 3.0, "ER": 4.0}
CLS_BASE = {"A": -1.0, "B": 0.0, "C": 1.0, "M": 2.0, "X": 3.0}

CME_CSV_COLS = [
    "cme_id",
    "start_time",
    "speed",
    "half_angle",
    "latitude",
    "longitude",
    "alpha",
    "hit_margin",
    "cme_type",
    "is_halo",
    "impact_probability",
    "eta_mode",
    "eta_tier1_hrs",
    "eta_tier2_hrs",
    "eta_used_hrs",
    "predicted_arrival_utc",
    "arrival_q10_utc",
    "arrival_q90_utc",
    "hours_to_arrival",
    "status",
    "predicted_peak_kp",
    "peak_kp_q10",
    "peak_kp_q90",
    "predicted_g_scale",
    "g1_prob_e2e",
    "g2_prob_e2e",
    "in_flight_cnt",
    "will_overtake",
    "parent_flare_class",
    "earth_directed",
    "in_transit",
    "arrival_window_open",
]

_CME_META: dict | None = None
_CME_META_DIR: Path | None = None
_CME_LGB: dict | None = None
_CME_LGB_DIR: Path | None = None


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    arr = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    return float(arr) if np.ndim(x) == 0 else arr


def kp_to_g_scale(kp: float) -> str:
    if kp >= 9.0:
        return "G5"
    if kp >= 8.0:
        return "G4"
    if kp >= 7.0:
        return "G3"
    if kp >= 6.0:
        return "G2"
    if kp >= 5.0:
        return "G1"
    return "G0"


def classify_cme_posture(
    active_corridor_count: int,
    active_max_impact_probability: float,
    max_g1_prob_72h: float,
    max_g2_prob_72h: float,
    max_predicted_kp_72h: float,
) -> tuple[str, str]:
    """Calibrated corridor posture returning `(alert_level, advisory_label)` strictly from active CMEs."""
    if active_corridor_count <= 0:
        return "LOW", "Corridor Clear"
    if active_max_impact_probability >= 0.50 and (
        max_predicted_kp_72h >= 6.0 or max_g2_prob_72h >= 0.35
    ):
        return "SEVERE", "Severe Impact"
    if active_max_impact_probability >= 0.40 and (
        max_predicted_kp_72h >= 4.5 or max_g1_prob_72h >= 0.25
    ):
        return "WATCH", "Storm Watch"
    return "LOW", "Glancing Window"


def classify_cme_alert(
    max_impact_probability: float,
    max_g1_prob_72h: float,
    max_g2_prob_72h: float,
    max_predicted_kp_72h: float,
    *,
    active_corridor_count: int | None = None,
) -> str:
    eff_active = (
        active_corridor_count
        if active_corridor_count is not None
        else (1 if max_impact_probability >= EARTH_DIRECTED_THRESHOLD else 0)
    )
    level, _ = classify_cme_posture(
        eff_active,
        max_impact_probability,
        max_g1_prob_72h,
        max_g2_prob_72h,
        max_predicted_kp_72h,
    )
    return level


def load_cme_meta(models_dir: Path = MODELS_DIR) -> dict:
    """Loads pure-JSON CME v1.2 parameters & holdout stats (zero ML dependencies)."""
    global _CME_META, _CME_META_DIR
    if _CME_META is not None and _CME_META_DIR == models_dir:
        return _CME_META
    meta_path = ensure_artifact("cme_meta_v1_2.json", models_dir=models_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _CME_META = meta
    _CME_META_DIR = models_dir
    return meta


def load_cme_lgbm(models_dir: Path = MODELS_DIR) -> dict:
    """Lazily downloads/verifies SHA-256 and loads all 5 CME LightGBM boosters."""
    global _CME_LGB, _CME_LGB_DIR
    if _CME_LGB is not None and _CME_LGB_DIR == models_dir:
        return _CME_LGB

    p_imp = ensure_artifact("lgbm_cme_impact_v1_2.txt", models_dir=models_dir)
    p_eta = ensure_artifact("lgbm_cme_eta_v1_2.txt", models_dir=models_dir)
    p_kp = ensure_artifact("lgbm_cme_kp_v1_2.txt", models_dir=models_dir)
    p_g1 = ensure_artifact("lgbm_cme_g1_v1_2.txt", models_dir=models_dir)
    p_g2 = ensure_artifact("lgbm_cme_g2_v1_2.txt", models_dir=models_dir)

    import lightgbm as lgb

    boosters = {
        "impact": lgb.Booster(model_file=str(p_imp)),
        "eta": lgb.Booster(model_file=str(p_eta)),
        "kp": lgb.Booster(model_file=str(p_kp)),
        "g1": lgb.Booster(model_file=str(p_g1)),
        "g2": lgb.Booster(model_file=str(p_g2)),
    }
    _CME_LGB = boosters
    _CME_LGB_DIR = models_dir
    return boosters


def dbm_fast_vec(
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    g_e7_arr: np.ndarray,
    *,
    au_km: float = 149_597_870.7,
    r_sun_km: float = 696_340.0,
    r0_rsun: float = 21.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Newton-Raphson Drag-Based Model solver (Vrsnak et al. 2013) matching Cell 4."""
    d_km = float(au_km) - float(r0_rsun) * float(r_sun_km)
    v = np.clip(np.asarray(v_arr, dtype=np.float64), 120.0, 4000.0)
    w = np.clip(np.asarray(w_arr, dtype=np.float64), 220.0, 900.0)
    g = np.clip(np.asarray(g_e7_arr, dtype=np.float64), 0.02, 2.5) * 1e-7
    dv = v - w
    sgn = np.where(dv >= 0.0, 1.0, -1.0)
    adv = np.abs(dv)

    t = d_km / np.clip(0.5 * (v + w), 150.0, 3500.0)
    for _ in range(12):
        denom = np.maximum(1.0 + g * adv * t, 1e-9)
        f_val = np.where(adv < 1e-3, w * t - d_km, w * t + sgn * np.log(denom) / g - d_km)
        f_der = np.where(adv < 1e-3, w, w + dv / denom)
        t = np.maximum(t - f_val / np.maximum(f_der, 10.0), 3600.0)

    v_1au = w + dv / np.maximum(1.0 + g * adv * t, 1e-9)
    return t / 3600.0, v_1au


def _eval_elevo_dbm(
    speed: np.ndarray,
    half_angle: np.ndarray,
    alpha: np.ndarray,
    w_24h: np.ndarray,
    w_c27: np.ndarray,
    elevo_cfg: dict[str, Any],
    constants: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates parametric ElEvo-DBM anchor (Cell 4 lines 999-1012)."""
    g0 = float(elevo_cfg["g0_e7"])
    pv = float(elevo_cfg["pv"])
    pw = float(elevo_cfg["pw"])
    c_flank = float(elevo_cfg["c_flank"])
    lam_c27 = float(elevo_cfg["lam_c27"])
    bias_scale = float(elevo_cfg["bias_scale"])

    flank_r = np.clip(alpha / np.maximum(half_angle, 20.0), 0.0, 1.5)
    v_eff = speed * np.clip(1.0 - c_flank * (flank_r ** 2), 0.45, 1.0)
    g_eff = g0 * ((np.maximum(speed, 100.0) / 700.0) ** pv) * ((np.maximum(half_angle, 5.0) / 45.0) ** pw)
    w_eff = (1.0 - lam_c27) * w_24h + lam_c27 * w_c27
    t21_raw, v1au = dbm_fast_vec(
        v_eff,
        w_eff,
        g_eff,
        au_km=float(constants.get("au_km", 149_597_870.7)),
        r_sun_km=float(constants.get("r_sun_km", 696_340.0)),
        r0_rsun=float(constants.get("r0_rsun", 21.5)),
    )
    return t21_raw * bias_scale, v1au, w_eff


def _build_flr_index(flr_raw: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    flr_map: dict[str, dict[str, Any]] = {}
    for rec in flr_raw or []:
        if not isinstance(rec, dict):
            continue
        fid = rec.get("flrID")
        ct = str(rec.get("classType") or "").strip().upper()
        b_str = rec.get("beginTime")
        if not fid or len(ct) < 2 or ct[0] not in CLS_BASE or not b_str:
            continue
        try:
            mag = float(ct[1:])
            score = CLS_BASE[ct[0]] + math.log10(max(mag, 0.1))
        except Exception:
            continue
        tb = pd.to_datetime(b_str, utc=True, errors="coerce")
        if pd.isna(tb):
            continue
        tp = pd.to_datetime(rec.get("peakTime") or b_str, utc=True, errors="coerce")
        te = pd.to_datetime(rec.get("endTime") or rec.get("peakTime") or b_str, utc=True, errors="coerce")
        tp = tb if pd.isna(tp) else tp
        te = tp if pd.isna(te) else te
        dur_min = min(
            max((te - tb).total_seconds() / 60.0, (tp - tb).total_seconds() / 60.0, 1.0),
            720.0,
        )
        flr_map[str(fid)] = {
            "begin": tb,
            "class": ct,
            "score": float(score),
            "dur_min": float(dur_min),
        }
    return flr_map


def parse_donki_cmes(
    cme_raw: list[dict[str, Any]],
    flr_raw: list[dict[str, Any]],
) -> pd.DataFrame:
    """Parses DONKI CME & FLR records matching notebook Cells 2 & 4 kinematics and ENLIL tags."""
    flr_map = _build_flr_index(flr_raw)
    rows: list[dict[str, Any]] = []

    for rec in cme_raw or []:
        if not isinstance(rec, dict):
            continue
        cid = rec.get("activityID")
        t_start = pd.to_datetime(rec.get("startTime"), utc=True, errors="coerce")
        analyses = rec.get("cmeAnalyses") or []
        if not cid or pd.isna(t_start) or not analyses:
            continue

        valid_a = [
            a for a in analyses
            if isinstance(a, dict) and a.get("speed") is not None and a.get("halfAngle") is not None
        ]
        if not valid_a:
            continue
        best_a = next((a for a in valid_a if a.get("isMostAccurate")), valid_a[-1])

        lat_raw = best_a.get("latitude")
        lon_raw = best_a.get("longitude")
        if lat_raw is None or lon_raw is None:
            continue
        speed = float(best_a["speed"])
        half_angle = float(best_a["halfAngle"])
        lat = float(lat_raw)
        lon = float(lon_raw)
        cme_type = str(best_a.get("type") or "S").strip().upper()

        t21_str = best_a.get("time21_5")
        t21 = pd.to_datetime(t21_str, utc=True, errors="coerce") if t21_str else pd.NaT
        dt_21_hrs = float((t21 - t_start).total_seconds() / 3600.0) if pd.notna(t21) else float("nan")
        if not math.isfinite(dt_21_hrs) or not (-2.0 <= dt_21_hrs <= 36.0):
            dt_21_hrs = float("nan")
            t21_iso = None
        else:
            t21_iso = pd.Timestamp(t21).tz_convert("UTC").isoformat()

        # Causal linked parent flares (begin <= t_start + 2h)
        causal_flrs = []
        for le in rec.get("linkedEvents") or []:
            lid = (le or {}).get("activityID", "")
            f_info = flr_map.get(lid)
            if f_info is not None and (f_info["begin"] - t_start).total_seconds() <= 7200.0:
                causal_flrs.append(f_info)

        if causal_flrs:
            best_flr = max(causal_flrs, key=lambda x: x["score"])
            parent_flr_score = float(best_flr["score"])
            parent_flr_dur_min = float(max(f["dur_min"] for f in causal_flrs))
            parent_flare_class = str(best_flr["class"])
        else:
            parent_flr_score = 0.0
            parent_flr_dur_min = 0.0
            parent_flare_class = None

        # Optional WSA-ENLIL parameters (strictly for Tier-2 calibration, NEVER a Tier-1 feature)
        enlil_eta_hrs = float("nan")
        enlil_arrival_utc = None
        enlil_is_gb = None
        enlil_kp_max = float("nan")
        for en in best_a.get("enlilList") or []:
            if not isinstance(en, dict):
                continue
            est = en.get("estimatedShockArrivalTime")
            if not est:
                continue
            t_en = pd.to_datetime(est, utc=True, errors="coerce")
            if pd.isna(t_en):
                continue
            dt_e = (t_en - t_start).total_seconds() / 3600.0
            if 10.0 <= dt_e <= 160.0:
                enlil_eta_hrs = float(dt_e)
                enlil_arrival_utc = pd.Timestamp(t_en).tz_convert("UTC").isoformat()
                enlil_is_gb = bool(en.get("isEarthGB"))
                kps_e = [float(en[k]) for k in ("kp_18", "kp_90", "kp_135", "kp_180") if en.get(k) is not None]
                enlil_kp_max = float(max(kps_e)) if kps_e else float("nan")
                break

        cos_a = math.cos(math.radians(lat)) * math.cos(math.radians(lon))
        alpha = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))
        hit_margin = half_angle - alpha

        rows.append(
            {
                "cme_id": str(cid),
                "start_time": pd.Timestamp(t_start).tz_convert("UTC"),
                "time21_5": t21_iso,
                "speed": speed,
                "half_angle": half_angle,
                "lat": lat,
                "lon": lon,
                "alpha": alpha,
                "hit_margin": hit_margin,
                "cme_type": cme_type,
                "dt_21_hrs": dt_21_hrs,
                "parent_flr_score": parent_flr_score,
                "parent_flr_dur_min": parent_flr_dur_min,
                "parent_flare_class": parent_flare_class,
                "enlil_eta_hrs": enlil_eta_hrs,
                "enlil_arrival_utc": enlil_arrival_utc,
                "enlil_is_gb": enlil_is_gb,
                "enlil_kp_max": enlil_kp_max,
            }
        )

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("start_time")
    return df.drop_duplicates(subset=["cme_id"], keep="last").reset_index(drop=True)


def _prepare_omni_hourly(omni_df: pd.DataFrame | None) -> tuple[pd.DataFrame, bool]:
    """Builds a deduplicated UTC hourly OMNI+Kp grid and reports whether >=606h history exists."""
    if omni_df is None or omni_df.empty or "time" not in omni_df.columns:
        return pd.DataFrame(), False

    work = omni_df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work = work.dropna(subset=["time"]).copy()
    if work.empty:
        return pd.DataFrame(), False

    work["time"] = work["time"].dt.floor("1h")
    work = work.set_index("time").sort_index()
    work = work[~work.index.duplicated(keep="last")]
    for col in ("flow_speed", "proton_density", "bt", "bz_gse", "kp"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = np.nan

    span_hours = (work.index.max() - work.index.min()).total_seconds() / 3600.0
    carrington_ready = bool(span_hours >= 606.0)
    return work[["flow_speed", "proton_density", "bt", "bz_gse", "kp"]], carrington_ready


def _lookup_backward(table: pd.DataFrame, target_times: pd.Series, tolerance_hours: int = 6) -> pd.DataFrame:
    """Strictly causal backward-only as-of lookup indexed cleanly to target_times."""
    if table.empty:
        return pd.DataFrame(index=range(len(target_times)), columns=table.columns, dtype=np.float64)

    left = pd.DataFrame({"_t": pd.to_datetime(target_times.values, utc=True), "_pos": range(len(target_times))})
    left_sorted = left.sort_values("_t")
    right = table.copy()
    right.insert(0, "_r_t", pd.to_datetime(table.index, utc=True))
    right = right.reset_index(drop=True).sort_values("_r_t")
    matched = pd.merge_asof(
        left_sorted,
        right,
        left_on="_t",
        right_on="_r_t",
        direction="backward",
        tolerance=pd.Timedelta(hours=tolerance_hours),
    )
    matched = matched.sort_values("_pos").set_index("_pos")
    return matched[list(table.columns)]


def build_cme_features(
    cme_df: pd.DataFrame,
    omni_hourly: pd.DataFrame,
    meta: dict[str, Any],
) -> pd.DataFrame:
    """Constructs the exact 53-column causal CME v1.2 feature DataFrame matching Cell 4."""
    if cme_df.empty:
        return pd.DataFrame(columns=meta["impact_head"]["features"])

    constants = meta.get("constants", {})
    r_sun_km = float(constants.get("r_sun_km", 696_340.0))
    au_km = float(constants.get("au_km", 149_597_870.7))
    r0_rsun = float(constants.get("r0_rsun", 21.5))
    elevo_cfg = meta["elevo_dbm"]

    t_start = pd.to_datetime(cme_df["start_time"], utc=True)
    speed_raw = cme_df["speed"].to_numpy(dtype=np.float64)
    ha_raw = cme_df["half_angle"].to_numpy(dtype=np.float64)
    lat_raw = cme_df["lat"].to_numpy(dtype=np.float64)
    lon_raw = cme_df["lon"].to_numpy(dtype=np.float64)
    al_raw = cme_df["alpha"].to_numpy(dtype=np.float64)
    hm_raw = cme_df["hit_margin"].to_numpy(dtype=np.float64)

    dt21_raw = cme_df["dt_21_hrs"].to_numpy(dtype=np.float64)
    fallback_t21 = 19.5 * r_sun_km / np.maximum(speed_raw, 150.0) / 3600.0
    t_to_21_est = np.where(np.isfinite(dt21_raw), dt21_raw, fallback_t21)
    t_to_21_clean = np.clip(t_to_21_est, 0.5, 36.0)

    # Causal OMNI rolling stats (strictly shifted by 1h!)
    if not omni_hourly.empty:
        reg_idx = pd.date_range(omni_hourly.index.min(), omni_hourly.index.max(), freq="1h", tz="UTC")
        reg = omni_hourly.reindex(reg_idx)

        omni_amb = pd.DataFrame(index=reg.index)
        omni_amb["w_24h"] = reg["flow_speed"].rolling("24h", min_periods=3).mean().shift(1)
        omni_amb["n_24h"] = reg["proton_density"].rolling("24h", min_periods=3).mean().shift(1)
        omni_amb["bt_24h"] = reg["bt"].rolling("24h", min_periods=3).mean().shift(1)
        omni_amb["bz_min24"] = reg["bz_gse"].rolling("24h", min_periods=3).min().shift(1)
        omni_amb["kp_max24"] = reg["kp"].rolling("24h", min_periods=3).max().shift(1)

        omni_bg = pd.DataFrame(index=reg.index)
        omni_bg["v_bg_30d"] = reg["flow_speed"].rolling("720h", min_periods=48).mean().shift(1)
        omni_bg["bt_bg_30d"] = reg["bt"].rolling("720h", min_periods=48).mean().shift(1)
        omni_bg["kp_bg_30d"] = reg["kp"].rolling("720h", min_periods=48).mean().shift(1)

        omni_carr = pd.DataFrame(index=reg.index)
        omni_carr["w_c27_48h"] = reg["flow_speed"].rolling("48h", min_periods=6).mean()
        omni_carr["n_c27_48h"] = reg["proton_density"].rolling("48h", min_periods=6).mean()
        omni_carr["bt_c27_48h"] = reg["bt"].rolling("48h", min_periods=6).mean()

        t_hrs = t_start.dt.floor("1h")
        t_c27 = (t_start - pd.Timedelta(hours=606)).dt.floor("1h")

        amb_matched = _lookup_backward(omni_amb, t_hrs, tolerance_hours=6)
        bg_matched = _lookup_backward(omni_bg, t_hrs, tolerance_hours=6)
        carr_matched = _lookup_backward(omni_carr, t_c27, tolerance_hours=6)

        w_24h_raw = amb_matched["w_24h"].to_numpy(dtype=np.float64)
        n_24h_raw = amb_matched["n_24h"].to_numpy(dtype=np.float64)
        bt_24h_raw = amb_matched["bt_24h"].to_numpy(dtype=np.float64)
        bz_min24_raw = amb_matched["bz_min24"].to_numpy(dtype=np.float64)
        kp_max24_raw = amb_matched["kp_max24"].to_numpy(dtype=np.float64)

        v_bg_raw = bg_matched["v_bg_30d"].to_numpy(dtype=np.float64)
        bt_bg_raw = bg_matched["bt_bg_30d"].to_numpy(dtype=np.float64)
        kp_bg_raw = bg_matched["kp_bg_30d"].to_numpy(dtype=np.float64)

        wc_27_raw = carr_matched["w_c27_48h"].to_numpy(dtype=np.float64)
        nc_27_raw = carr_matched["n_c27_48h"].to_numpy(dtype=np.float64)
        btc_27_raw = carr_matched["bt_c27_48h"].to_numpy(dtype=np.float64)
    else:
        n_rows = len(cme_df)
        w_24h_raw = np.full(n_rows, np.nan)
        n_24h_raw = np.full(n_rows, np.nan)
        bt_24h_raw = np.full(n_rows, np.nan)
        bz_min24_raw = np.full(n_rows, np.nan)
        kp_max24_raw = np.full(n_rows, np.nan)
        v_bg_raw = np.full(n_rows, np.nan)
        bt_bg_raw = np.full(n_rows, np.nan)
        kp_bg_raw = np.full(n_rows, np.nan)
        wc_27_raw = np.full(n_rows, np.nan)
        nc_27_raw = np.full(n_rows, np.nan)
        btc_27_raw = np.full(n_rows, np.nan)

    w0_all = np.where(np.isfinite(w_24h_raw), w_24h_raw, 400.0)
    wc_all = np.where(np.isfinite(wc_27_raw), wc_27_raw, w0_all)
    n24_val = np.clip(np.where(np.isfinite(n_24h_raw), n_24h_raw, 5.0), 0.5, 60.0)
    nc27_src = np.where(np.isfinite(nc_27_raw), nc_27_raw, np.where(np.isfinite(n_24h_raw), n_24h_raw, 5.0))
    nc27_val = np.clip(nc27_src, 0.5, 60.0)
    bt24_val = np.clip(np.where(np.isfinite(bt_24h_raw), bt_24h_raw, 5.0), 1.0, 50.0)
    btc27_src = np.where(np.isfinite(btc_27_raw), btc_27_raw, np.where(np.isfinite(bt_24h_raw), bt_24h_raw, 5.0))
    btc27_val = np.clip(btc27_src, 1.0, 50.0)
    bz_min24_val = np.clip(np.where(np.isfinite(bz_min24_raw), bz_min24_raw, -2.0), -40.0, 10.0)
    kp_max24_val = np.clip(np.where(np.isfinite(kp_max24_raw), kp_max24_raw, 2.0), 0.0, 9.0)

    v_bg_val = np.clip(np.where(np.isfinite(v_bg_raw), v_bg_raw, 400.0), 250.0, 700.0)
    bt_bg_val = np.clip(np.where(np.isfinite(bt_bg_raw), bt_bg_raw, 5.5), 2.0, 20.0)
    kp_bg_val = np.clip(np.where(np.isfinite(kp_bg_raw), kp_bg_raw, 2.0), 0.5, 6.0)

    # Pure physics DBM drag regimes + fitted parametric ElEvo-DBM
    g01_21, _ = dbm_fast_vec(speed_raw, w0_all, np.full_like(speed_raw, 0.1), au_km=au_km, r_sun_km=r_sun_km, r0_rsun=r0_rsun)
    g02_21, _ = dbm_fast_vec(speed_raw, w0_all, np.full_like(speed_raw, 0.2), au_km=au_km, r_sun_km=r_sun_km, r0_rsun=r0_rsun)
    g05_21, _ = dbm_fast_vec(speed_raw, w0_all, np.full_like(speed_raw, 0.5), au_km=au_km, r_sun_km=r_sun_km, r0_rsun=r0_rsun)
    dbm_t_g01 = g01_21 + t_to_21_est
    dbm_t_g02_unclipped = g02_21 + t_to_21_est
    dbm_t_g05 = g05_21 + t_to_21_est

    t21_ele, v1au_ele, w_mix_raw = _eval_elevo_dbm(
        speed_raw, ha_raw, al_raw, w0_all, wc_all, elevo_cfg, constants
    )
    t_ele_start = t21_ele + t_to_21_clean

    # Multi-CME preconditioning & strictly earlier in-flight pile-up loop (Cell 4 lines 1035-1084)
    n_cmes = len(cme_df)
    epoch_utc = pd.Timestamp("1970-01-01T00:00:00Z")
    t_arr = (t_start - epoch_utc).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    eta_ele_t = t_arr + t_ele_start
    ke_arr = ((speed_raw / 1000.0) ** 2) * ((ha_raw / 45.0) ** 2)

    prev_cnt_24h = np.zeros(n_cmes, dtype=np.float64)
    prev_cnt_72h = np.zeros(n_cmes, dtype=np.float64)
    prev_max_spd_48h = np.zeros(n_cmes, dtype=np.float64)
    prev_best_hm_48h = np.full(n_cmes, -60.0, dtype=np.float64)
    hrs_since_earth = np.full(n_cmes, 96.0, dtype=np.float64)
    in_flight_cnt = np.zeros(n_cmes, dtype=np.float64)
    in_flight_ke_sum = np.zeros(n_cmes, dtype=np.float64)
    will_overtake = np.zeros(n_cmes, dtype=np.float64)
    min_eta_gap_h = np.full(n_cmes, 72.0, dtype=np.float64)
    cme_activity_90d = np.zeros(n_cmes, dtype=np.float64)

    for i in range(n_cmes):
        ti = t_arr[i]
        j90 = int(np.searchsorted(t_arr, ti - 90.0 * 24.0, side="left"))
        cme_activity_90d[i] = float(i - j90)

        j96 = int(np.searchsorted(t_arr, ti - 96.0, side="left"))
        if j96 < i:
            dts = ti - t_arr[j96:i]
            m_ef = (dts >= 0.5) & (al_raw[j96:i] < 65.0)
            if np.any(m_ef):
                dts_ef = dts[m_ef]
                spds_ef = speed_raw[j96:i][m_ef]
                hms_ef = hm_raw[j96:i][m_ef]
                etas_ef = eta_ele_t[j96:i][m_ef]
                kes_ef = ke_arr[j96:i][m_ef]

                prev_cnt_24h[i] = float(np.sum(dts_ef <= 24.0))
                prev_cnt_72h[i] = float(np.sum(dts_ef <= 72.0))
                hrs_since_earth[i] = float(np.min(dts_ef))
                m48 = dts_ef <= 48.0
                if np.any(m48):
                    prev_max_spd_48h[i] = float(np.max(spds_ef[m48]))
                    prev_best_hm_48h[i] = float(np.max(hms_ef[m48]))

                m_inf = (etas_ef > ti) & (hms_ef > -20.0)
                if np.any(m_inf):
                    in_flight_cnt[i] = float(np.sum(m_inf))
                    in_flight_ke_sum[i] = float(np.sum(kes_ef[m_inf]))
                    gaps = eta_ele_t[i] - etas_ef[m_inf]
                    min_eta_gap_h[i] = float(np.clip(np.min(gaps), -36.0, 72.0))
                    will_overtake[i] = float(np.any(gaps <= 6.0))

    doy = t_start.dt.dayofyear.to_numpy(dtype=np.float64)
    feat = pd.DataFrame(index=cme_df.index)

    feat["speed"] = np.clip(speed_raw, 100.0, 3500.0)
    feat["log_speed"] = np.log1p(feat["speed"])
    feat["inv_speed"] = 1000.0 / feat["speed"]
    feat["half_angle"] = np.clip(ha_raw, 5.0, 90.0)
    feat["lat"] = np.clip(lat_raw, -90.0, 90.0)
    feat["abs_lat"] = np.clip(np.abs(lat_raw), 0.0, 90.0)
    feat["lon"] = np.clip(lon_raw, -180.0, 180.0)
    feat["abs_lon"] = np.clip(np.abs(lon_raw), 0.0, 180.0)
    feat["west_bias"] = np.clip(lon_raw, -90.0, 90.0) / 90.0
    feat["alpha"] = np.clip(al_raw, 0.0, 180.0)
    feat["cos_alpha"] = np.cos(np.radians(feat["alpha"]))
    feat["hit_margin"] = np.clip(hm_raw, -120.0, 90.0)
    feat["hit_margin_pos"] = np.maximum(0.0, feat["hit_margin"])
    feat["flank_ratio"] = np.clip(al_raw / np.maximum(ha_raw, 5.0), 0.0, 6.0)
    feat["is_halo"] = (ha_raw >= 60.0).astype(np.float64)
    feat["cme_type_rank"] = cme_df["cme_type"].map(TYPE_RANK).fillna(0.0).to_numpy(dtype=np.float64)
    feat["t_to_21_hrs"] = t_to_21_clean
    feat["ke_proxy"] = np.log1p(ke_arr * 1e6)

    feat["dbm_t21_ele"] = np.clip(t21_ele, 8.0, 145.0)
    feat["dbm_t_start_ele"] = np.clip(t_ele_start, 12.0, 155.0)
    feat["dbm_t_g02"] = np.clip(dbm_t_g02_unclipped, 14.0, 150.0)
    feat["dbm_ele_delta"] = feat["dbm_t_start_ele"] - feat["dbm_t_g02"]
    feat["dbm_drag_spread"] = np.clip(dbm_t_g05 - dbm_t_g01, -40.0, 60.0)
    feat["dbm_v1au_ele"] = np.clip(v1au_ele, 200.0, 2500.0)
    feat["log_v1au_ele"] = np.log1p(feat["dbm_v1au_ele"])
    feat["v1au_x_hm"] = (feat["dbm_v1au_ele"] / 1000.0) * np.clip(feat["hit_margin"] / 45.0, -1.0, 2.0)

    feat["w_24h"] = np.clip(w0_all, 220.0, 900.0)
    feat["w_c27_48h"] = np.clip(wc_all, 220.0, 900.0)
    feat["w_mix"] = np.clip(w_mix_raw, 220.0, 900.0)
    feat["dv_launch"] = feat["speed"] - feat["w_mix"]
    feat["log_n_24h"] = np.log1p(n24_val)
    feat["log_n_c27"] = np.log1p(nc27_val)
    feat["bt_24h"] = bt24_val
    feat["bt_c27_48h"] = btc27_val
    feat["bz_min24"] = bz_min24_val
    feat["kp_max24"] = kp_max24_val
    feat["v_bg_30d"] = v_bg_val
    feat["bt_bg_30d"] = bt_bg_val
    feat["kp_bg_30d"] = kp_bg_val
    feat["ram_proxy_1au"] = np.log1p(0.5 * (n24_val + nc27_val) * ((feat["dbm_v1au_ele"] / 400.0) ** 2))

    feat["prev_cnt_24h"] = prev_cnt_24h
    feat["prev_cnt_72h"] = prev_cnt_72h
    feat["prev_max_spd_48h"] = prev_max_spd_48h
    feat["prev_best_hm_48h"] = prev_best_hm_48h
    feat["hrs_since_earth"] = hrs_since_earth
    feat["in_flight_cnt"] = in_flight_cnt
    feat["log_inf_ke"] = np.log1p(in_flight_ke_sum)
    feat["will_overtake"] = will_overtake
    feat["min_eta_gap_h"] = min_eta_gap_h

    feat["parent_flr_score"] = cme_df["parent_flr_score"].fillna(0.0).to_numpy(dtype=np.float64)
    feat["log_flr_dur"] = np.log1p(cme_df["parent_flr_dur_min"].fillna(0.0).to_numpy(dtype=np.float64))
    feat["rm_equinox"] = np.cos(2.0 * math.pi * (doy - 80.0) / 365.25) ** 2
    feat["log_cme_act_90d"] = np.log1p(cme_activity_90d)

    return feat


def score_cme_events(
    cme_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    meta: dict[str, Any],
    *,
    boosters: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluates Head A (Impact), Head B (ETA T1 & T2), and Head C (Kp / G1+ / G2+) matching Cell 6."""
    if cme_df.empty:
        return pd.DataFrame()

    use_lgb = boosters is not None
    au_km = float(meta.get("constants", {}).get("au_km", 149_597_870.7))

    # Head A: Earth Impact Probability
    ha = meta["impact_head"]
    xa = feat_df[ha["features"]].to_numpy(dtype=np.float64)
    za = np.clip((xa - np.array(ha["scaler_mean"])) / np.array(ha["scaler_scale"]), ha["clip"][0], ha["clip"][1])
    p_imp_lr = sigmoid(za @ np.array(ha["lr_coef"]) + float(ha["lr_intercept"]))
    if use_lgb:
        p_imp_lgb = np.asarray(boosters["impact"].predict(xa), dtype=np.float64)
        p_impact = np.clip(float(ha["w_lgb"]) * p_imp_lgb + float(ha["w_lr"]) * p_imp_lr, 0.0, 1.0)
    else:
        p_impact = np.clip(p_imp_lr, 0.0, 1.0)

    # Head B: Arrival Time (Log-Ratio Residual over ElEvo-DBM + Tier-2 ENLIL Consensus)
    hb = meta["eta_head"]
    xb = feat_df[hb["features"]].to_numpy(dtype=np.float64)
    zb = np.clip((xb - np.array(hb["scaler_mean"])) / np.array(hb["scaler_scale"]), hb["clip"][0], hb["clip"][1])
    lo_lr, hi_lr = hb["logres_clip"]
    lo_eta, hi_eta = hb["eta_clip_hrs"]

    lr_lin = np.clip(zb @ np.array(hb["lin_coef"]) + float(hb["lin_intercept"]), lo_lr, hi_lr)
    anc21 = feat_df["dbm_t21_ele"].to_numpy(dtype=np.float64)
    t21 = feat_df["t_to_21_hrs"].to_numpy(dtype=np.float64)
    eta_lin = t21 + anc21 * np.exp(lr_lin)

    if use_lgb:
        lr_lgb = np.clip(np.asarray(boosters["eta"].predict(xb), dtype=np.float64), lo_lr, hi_lr)
        eta_lgb = t21 + anc21 * np.exp(lr_lgb)
        eta_t1 = np.clip(float(hb["w_lgb"]) * eta_lgb + float(hb["w_lin"]) * eta_lin, lo_eta, hi_eta)
    else:
        eta_t1 = np.clip(eta_lin, lo_eta, hi_eta)

    enlil_eta = cme_df["enlil_eta_hrs"].to_numpy(dtype=np.float64)
    has_enlil_eta = np.isfinite(enlil_eta)
    eta_t2 = np.where(
        has_enlil_eta,
        np.clip(float(hb["tier2_w_enlil"]) * enlil_eta + float(hb["tier2_w_prism"]) * eta_t1, lo_eta, hi_eta),
        np.nan,
    )
    eta_used = np.where(has_enlil_eta, eta_t2, eta_t1)

    q10_t1_rel, q90_t1_rel = hb["conformal_t1_rel"]
    q10_t2_rel, q90_t2_rel = hb["conformal_t2_rel"]
    rel_lo = np.where(has_enlil_eta, q10_t2_rel, q10_t1_rel)
    rel_hi = np.where(has_enlil_eta, q90_t2_rel, q90_t1_rel)
    eta_q10 = np.clip(eta_used * (1.0 + rel_lo), 12.0, 144.0)
    eta_q90 = np.clip(eta_used * (1.0 + rel_hi), 14.0, 160.0)

    # Head C: Peak Kp & End-to-End G1+ / G2+ Probabilities (strictly fed with eta_t1!)
    hc = meta["kp_head"]
    kp_feat_df = feat_df.copy()
    kp_feat_df["pred_eta_t1_hrs"] = eta_t1
    kp_feat_df["pred_v_avg_kms"] = au_km / (eta_t1 * 3600.0)
    xc = kp_feat_df[hc["features"]].to_numpy(dtype=np.float64)
    zc = np.clip((xc - np.array(hc["scaler_mean"])) / np.array(hc["scaler_scale"]), hc["clip"][0], hc["clip"][1])

    kp_lin = zc @ np.array(hc["kp_ridge_coef"]) + float(hc["kp_ridge_intercept"])
    if use_lgb:
        kp_lgb = np.asarray(boosters["kp"].predict(xc), dtype=np.float64)
        kp_t1 = np.clip(float(hc["w_kp_lgb"]) * kp_lgb + float(hc["w_kp_lin"]) * kp_lin, 0.0, 9.0)
    else:
        kp_t1 = np.clip(kp_lin, 0.0, 9.0)

    enlil_kp = cme_df["enlil_kp_max"].to_numpy(dtype=np.float64)
    has_enlil_kp = np.isfinite(enlil_kp)
    kp_used = np.where(
        has_enlil_kp,
        np.clip(float(hc["tier2_w_enlil_kp"]) * enlil_kp + float(hc["tier2_w_prism_kp"]) * kp_t1, 0.0, 9.0),
        kp_t1,
    )
    kp_off_lo, kp_off_hi = hc["conformal_kp_offsets"]
    kp_q10 = np.clip(kp_used + float(kp_off_lo), 0.0, 9.0)
    kp_q90 = np.clip(kp_used + float(kp_off_hi), 0.0, 9.0)

    g1_lr = sigmoid(zc @ np.array(hc["g1_lr_coef"]) + float(hc["g1_lr_intercept"]))
    g2_lr = sigmoid(zc @ np.array(hc["g2_lr_coef"]) + float(hc["g2_lr_intercept"]))
    if use_lgb:
        g1_lgb = np.asarray(boosters["g1"].predict(xc), dtype=np.float64)
        g2_lgb = np.asarray(boosters["g2"].predict(xc), dtype=np.float64)
        p_g1_hit = float(hc["w_g1_lgb"]) * g1_lgb + (1.0 - float(hc["w_g1_lgb"])) * g1_lr
        p_g2_hit = float(hc["w_g2_lgb"]) * g2_lgb + (1.0 - float(hc["w_g2_lgb"])) * g2_lr
    else:
        p_g1_hit = g1_lr
        p_g2_hit = g2_lr

    scored = cme_df.copy()
    scored["impact_probability"] = p_impact
    scored["has_enlil_eta"] = has_enlil_eta
    scored["eta_tier1_hrs"] = eta_t1
    scored["eta_tier2_hrs"] = eta_t2
    scored["eta_used_hrs"] = eta_used
    scored["eta_q10_hrs"] = eta_q10
    scored["eta_q90_hrs"] = eta_q90
    scored["predicted_peak_kp"] = kp_used
    scored["peak_kp_q10"] = kp_q10
    scored["peak_kp_q90"] = kp_q90
    scored["g1_prob_e2e"] = np.clip(p_impact * p_g1_hit, 0.0, 1.0)
    scored["g2_prob_e2e"] = np.clip(p_impact * p_g2_hit, 0.0, 1.0)
    scored["in_flight_cnt"] = feat_df["in_flight_cnt"].to_numpy(dtype=np.float64)
    scored["will_overtake"] = feat_df["will_overtake"].to_numpy(dtype=np.float64) > 0.5
    scored["inference_mode"] = "ml-worker-blend" if use_lgb else "api-only-numpy"
    return scored


def _classify_event_lifecycle(
    impact_prob: float,
    now_ts: pd.Timestamp,
    t_arr: pd.Timestamp,
    t_q90: pd.Timestamp,
) -> tuple[str, bool, bool, bool]:
    """Returns `(status, earth_directed, in_transit, arrival_window_open)` via exact UTC bounds."""
    if impact_prob < EARTH_DIRECTED_THRESHOLD:
        return "OFF_TARGET", False, False, False
    if now_ts < t_arr:
        return "IN TRANSIT", True, True, False
    if now_ts <= t_q90:
        return "WINDOW OPEN", True, True, True
    return "PASSED", True, False, False


def _classify_event_status(impact_prob: float, hours_to_arrival: float) -> str:
    """Backward-compatible wrapper when only hours_to_arrival is supplied."""
    now_ts = pd.Timestamp("1970-01-01T00:00:00Z")
    t_arr = now_ts + pd.Timedelta(hours=hours_to_arrival)
    status, _, _, _ = _classify_event_lifecycle(impact_prob, now_ts, t_arr, t_arr)
    return status


def _iso_sec(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").round("1s").isoformat()


def _clean_opt_float(val: Any, digits: int = 2) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def build_cme_details_payload(
    scored_df: pd.DataFrame,
    meta: dict[str, Any],
    *,
    now_utc: pd.Timestamp,
    inference_mode: str,
    donki_feed_status: str,
    carrington_27d_ready: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Shapes operational active CME events + top-level summary schema for `/api/cme`."""
    now_ts = pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    active_7d = 0
    events_out: list[dict[str, Any]] = []

    if not scored_df.empty:
        launch_7d_cut = now_ts - pd.Timedelta(days=7)
        arr_lo = now_ts - pd.Timedelta(hours=12)
        arr_hi = now_ts + pd.Timedelta(hours=144)

        active_7d = int((scored_df["start_time"] >= launch_7d_cut).sum())

        for _, row in scored_df.iterrows():
            t_start = pd.Timestamp(row["start_time"]).tz_convert("UTC")
            eta_hrs = float(row["eta_used_hrs"])
            eta_q10 = float(row["eta_q10_hrs"])
            eta_q90 = float(row["eta_q90_hrs"])
            t_arr = t_start + pd.Timedelta(hours=eta_hrs)
            t_q10 = t_start + pd.Timedelta(hours=eta_q10)
            t_q90 = t_start + pd.Timedelta(hours=eta_q90)
            imp_p = float(row["impact_probability"])
            status, is_earth_dir, is_in_transit, is_win_open = _classify_event_lifecycle(
                imp_p, now_ts, t_arr, t_q90
            )
            if not (t_start >= launch_7d_cut or (arr_lo <= t_arr <= arr_hi) or is_win_open):
                continue

            hrs_to_arr = (t_arr - now_ts).total_seconds() / 3600.0
            kp_pred = float(row["predicted_peak_kp"])

            events_out.append(
                {
                    "cme_id": str(row["cme_id"]),
                    "start_time": _iso_sec(t_start),
                    "time21_5": _iso_sec(pd.Timestamp(row["time21_5"])) if pd.notna(row.get("time21_5")) else None,
                    "speed": round(float(row["speed"]), 1),
                    "half_angle": round(float(row["half_angle"]), 1),
                    "latitude": round(float(row["lat"]), 1),
                    "longitude": round(float(row["lon"]), 1),
                    "alpha": round(float(row["alpha"]), 1),
                    "hit_margin": round(float(row["hit_margin"]), 1),
                    "cme_type": str(row["cme_type"]),
                    "is_halo": bool(float(row["half_angle"]) >= 60.0),
                    "impact_probability": round(imp_p, 4),
                    "earth_directed": is_earth_dir,
                    "in_transit": is_in_transit,
                    "arrival_window_open": is_win_open,
                    "eta_mode": "tier2_enlil_consensus" if bool(row["has_enlil_eta"]) else "tier1_zero_enlil",
                    "eta_tier1_hrs": round(float(row["eta_tier1_hrs"]), 2),
                    "eta_tier2_hrs": _clean_opt_float(row.get("eta_tier2_hrs"), 2),
                    "eta_used_hrs": round(eta_hrs, 2),
                    "eta_q10_hrs": round(eta_q10, 2),
                    "eta_q90_hrs": round(eta_q90, 2),
                    "predicted_arrival_utc": _iso_sec(t_arr),
                    "arrival_q10_utc": _iso_sec(t_q10),
                    "arrival_q90_utc": _iso_sec(t_q90),
                    "hours_to_arrival": round(hrs_to_arr, 2),
                    "status": status,
                    "enlil_eta_hrs": _clean_opt_float(row.get("enlil_eta_hrs"), 2),
                    "enlil_arrival_utc": row["enlil_arrival_utc"] if pd.notna(row.get("enlil_arrival_utc")) else None,
                    "enlil_kp_max": _clean_opt_float(row.get("enlil_kp_max"), 2),
                    "enlil_is_gb": bool(row["enlil_is_gb"]) if row.get("enlil_is_gb") is not None and not pd.isna(row.get("enlil_is_gb")) else None,
                    "predicted_peak_kp": round(kp_pred, 2),
                    "peak_kp_q10": round(float(row["peak_kp_q10"]), 2),
                    "peak_kp_q90": round(float(row["peak_kp_q90"]), 2),
                    "predicted_g_scale": kp_to_g_scale(kp_pred),
                    "g1_prob_e2e": round(float(row["g1_prob_e2e"]), 4),
                    "g2_prob_e2e": round(float(row["g2_prob_e2e"]), 4),
                    "in_flight_cnt": int(round(float(row["in_flight_cnt"]))),
                    "will_overtake": bool(row["will_overtake"]),
                    "parent_flare_class": row["parent_flare_class"] if pd.notna(row.get("parent_flare_class")) else None,
                }
            )

    # Sort operationally: active corridor events (WINDOW OPEN / IN TRANSIT) soonest-first, then historical newest-first
    def _sort_key(ev: dict[str, Any]) -> tuple[int, float]:
        if ev["status"] in {"IN TRANSIT", "WINDOW OPEN"}:
            return (0, ev["hours_to_arrival"])
        start_ts = pd.Timestamp(ev["start_time"]).timestamp()
        return (1, -start_ts)

    events_out.sort(key=_sort_key)

    earth_directed = [e for e in events_out if e["earth_directed"]]
    active_corridor = [e for e in events_out if e["status"] in {"IN TRANSIT", "WINDOW OPEN"}]
    window_open_events = [e for e in active_corridor if e["arrival_window_open"]]
    active_72h = [e for e in active_corridor if e["hours_to_arrival"] <= 72.0]

    max_impact_7d = max((e["impact_probability"] for e in events_out), default=0.0)
    active_max_impact_prob = max((e["impact_probability"] for e in active_corridor), default=0.0)
    max_g1_72h = max((e["g1_prob_e2e"] for e in active_72h), default=0.0)
    max_g2_72h = max((e["g2_prob_e2e"] for e in active_72h), default=0.0)
    max_kp_72h = max((e["predicted_peak_kp"] for e in active_72h), default=0.0)
    max_g_scale = kp_to_g_scale(max_kp_72h)

    next_ev = sorted(active_corridor, key=lambda e: e["hours_to_arrival"])[0] if active_corridor else None

    alert_level, advisory_label = classify_cme_posture(
        len(active_corridor),
        active_max_impact_prob,
        max_g1_72h,
        max_g2_72h,
        max_kp_72h,
    )

    payload = {
        "timestamp": _iso_sec(now_ts),
        "model_version": str(meta.get("model_version", MODEL_VERSION)),
        "inference_mode": inference_mode,
        "donki_feed_status": donki_feed_status,
        "carrington_27d_ready": bool(carrington_27d_ready),
        "active_cme_count_7d": active_7d,
        "earth_directed_count": len(earth_directed),
        "in_transit_count": len(active_corridor),
        "arrival_window_open_count": len(window_open_events),
        "active_max_impact_probability": round(active_max_impact_prob, 4),
        "max_impact_probability": round(active_max_impact_prob, 4),
        "max_impact_probability_7d": round(max_impact_7d, 4),
        "max_g1_prob_72h": round(max_g1_72h, 4),
        "max_g2_prob_72h": round(max_g2_72h, 4),
        "max_predicted_kp_72h": round(max_kp_72h, 2),
        "max_predicted_g_scale": max_g_scale,
        "next_arrival_utc": next_ev["predicted_arrival_utc"] if next_ev else None,
        "next_arrival_hours": next_ev["hours_to_arrival"] if next_ev else None,
        "next_arrival_q10_utc": next_ev["arrival_q10_utc"] if next_ev else None,
        "next_arrival_q90_utc": next_ev["arrival_q90_utc"] if next_ev else None,
        "next_arrival_cme_id": next_ev["cme_id"] if next_ev else None,
        "alert_level": alert_level,
        "advisory_label": advisory_label,
        "holdout_metrics": meta.get("holdout_metrics", {}),
        "events": events_out,
    }
    return payload, events_out


def _load_cached_donki(raw_dir: Path) -> tuple[list[dict], list[dict], str]:
    cme_path = raw_dir / fetch_donki_cme.CME_CACHE_NAME
    flr_path = raw_dir / fetch_donki_cme.FLR_CACHE_NAME
    status_path = raw_dir / fetch_donki_cme.STATUS_FILE_NAME
    cme_list = fetch_donki_cme._load_json_list(cme_path)
    flr_list = fetch_donki_cme._load_json_list(flr_path)
    status = "CACHED" if cme_path.is_file() else "DEGRADED"
    if status_path.is_file():
        try:
            meta = json.loads(status_path.read_text(encoding="utf-8"))
            age = max(0.0, pd.Timestamp.now(tz="UTC").timestamp() - pd.Timestamp(meta["updated_at"]).timestamp())
            rec_st = str(meta.get("donki_feed_status") or "").upper()
            if age <= 1800.0 and rec_st in {"OK", "CACHED", "DEGRADED"}:
                status = rec_st
        except Exception:
            pass
    return cme_list, flr_list, status


def _load_omni_30d_with_fallback(raw_dir: Path, data_dir: Path) -> pd.DataFrame:
    omni_30d_path = raw_dir / fetch_donki_cme.OMNI_30D_NAME
    if omni_30d_path.is_file():
        try:
            df = pd.read_csv(omni_30d_path)
            if not df.empty:
                return df
        except Exception:
            pass
    return fetch_donki_cme.update_omni_30d_buffer(raw_dir=raw_dir, data_dir=data_dir)


def _write_cme_outputs(payload: dict[str, Any], events: list[dict[str, Any]], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "cme_forecast.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp")
    if events:
        df_csv = pd.DataFrame(events)
        cols = [c for c in CME_CSV_COLS if c in df_csv.columns]
        df_csv[cols].to_csv(tmp_csv, index=False)
    else:
        pd.DataFrame(columns=CME_CSV_COLS).to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)

    json_path = data_dir / "cme_details.json"
    tmp_json = json_path.with_name(f".{json_path.name}.tmp")
    text = json.dumps(payload, indent=2, allow_nan=False)
    tmp_json.write_text(text, encoding="utf-8", newline="\n")
    tmp_json.replace(json_path)


def run_cme(
    *,
    use_lgbm: bool = True,
    fetch_donki: bool = False,
    donki_throttle_sec: float = 0.0,
    donki_feed_status_override: str | None = None,
    cme_raw_override: list[dict[str, Any]] | None = None,
    flr_raw_override: list[dict[str, Any]] | None = None,
    omni_df_override: pd.DataFrame | None = None,
    now_utc: pd.Timestamp | None = None,
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any] | None:
    """Runs end-to-end CME v1.2 feature extraction, scoring, and atomic output generation."""
    if get_cme_model_version() == "off":
        print("PRISM_CME_MODEL_VERSION=off; skipping CME v1.2 forecast.")
        return None

    meta = load_cme_meta(models_dir=models_dir)
    boosters = None
    if use_lgbm:
        try:
            boosters = load_cme_lgbm(models_dir=models_dir)
        except Exception as exc:
            print(f"Warning: CME LightGBM boosters unavailable ({exc}); falling back to pure-NumPy linear/DBM.")
            boosters = None

    inference_mode = "ml-worker-blend" if boosters is not None else "api-only-numpy"
    now_ts = now_utc or pd.Timestamp.now(tz="UTC")

    if cme_raw_override is not None:
        cme_raw = cme_raw_override
        flr_raw = flr_raw_override or []
        donki_status = donki_feed_status_override or "OK"
    elif fetch_donki:
        donki = fetch_donki_cme.fetch_donki_catalogs(raw_dir=raw_dir, throttle_sec=donki_throttle_sec)
        cme_raw = donki["cme"]
        flr_raw = donki["flr"]
        donki_status = donki_feed_status_override or str(donki["donki_feed_status"])
    else:
        cme_raw, flr_raw, cached_st = _load_cached_donki(raw_dir)
        donki_status = donki_feed_status_override or cached_st

    if omni_df_override is not None:
        omni_raw_df = omni_df_override
    else:
        omni_raw_df = _load_omni_30d_with_fallback(raw_dir, data_dir)

    omni_hourly, carrington_ready = _prepare_omni_hourly(omni_raw_df)
    parsed_cme = parse_donki_cmes(cme_raw, flr_raw)
    if parsed_cme.empty:
        scored_df = pd.DataFrame()
    else:
        feat_df = build_cme_features(parsed_cme, omni_hourly, meta)
        scored_df = score_cme_events(parsed_cme, feat_df, meta, boosters=boosters)

    payload, events = build_cme_details_payload(
        scored_df,
        meta,
        now_utc=now_ts,
        inference_mode=inference_mode,
        donki_feed_status=donki_status,
        carrington_27d_ready=carrington_ready,
    )
    _write_cme_outputs(payload, events, data_dir=data_dir)
    return payload


def refresh_cme_fast_ingest(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
    throttle_sec: float | None = None,
) -> bool:
    """Zero-TF / Zero-LightGBM Render fast-ingest CME refresh with 15-min DONKI throttle."""
    if get_cme_model_version() == "off":
        return True
    eff_throttle = (
        float(throttle_sec)
        if throttle_sec is not None
        else float(os.getenv("PRISM_DONKI_MIN_INTERVAL_SEC", str(fetch_donki_cme.DEFAULT_FAST_THROTTLE_SEC)))
    )
    fetch_donki_cme.update_omni_30d_buffer(raw_dir=raw_dir, data_dir=data_dir)
    res = run_cme(
        use_lgbm=False,
        fetch_donki=True,
        donki_throttle_sec=eff_throttle,
        data_dir=data_dir,
        raw_dir=raw_dir,
        models_dir=models_dir,
    )
    return res is not None


def main(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any] | None:
    if get_cme_model_version() == "off":
        print("PRISM_CME_MODEL_VERSION=off; skipping CME v1.2 forecast.")
        return None
    fetch_donki_cme.update_omni_30d_buffer(raw_dir=raw_dir, data_dir=data_dir)
    payload = run_cme(
        use_lgbm=True,
        fetch_donki=False,
        data_dir=data_dir,
        raw_dir=raw_dir,
        models_dir=models_dir,
    )
    if payload:
        print(
            f"CME v1.2 ({payload['inference_mode']}, DONKI={payload['donki_feed_status']}) | "
            f"7d={payload['active_cme_count_7d']}, EarthDir={payload['earth_directed_count']}, "
            f"InTransit={payload['in_transit_count']} | MaxImp={payload['max_impact_probability']:.1%}, "
            f"G1+_72h={payload['max_g1_prob_72h']:.1%}, PeakKp72h={payload['max_predicted_kp_72h']:.2f} "
            f"({payload['max_predicted_g_scale']}) | STATUS: {payload['alert_level']}"
        )
    return payload


if __name__ == "__main__":
    main()
