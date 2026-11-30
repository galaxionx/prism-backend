"""
Operational Solar Energetic Particle (Radiation Storm S1+) Forecaster (v1.2 Unified Zero-Keras)
Blends LightGBM boosters with pure-NumPy Logistic/Ridge heads on GitHub Actions ML worker,
and runs the pure-NumPy linear/ridge fallback directly on Render API-only 2-min fast-ingest.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from pipeline.model_loader import ensure_artifact, get_sep_model_version

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"

OUTPUT_CSV = DATA_DIR / "sep_forecast.csv"
DETAILS_JSON = DATA_DIR / "sep_details.json"

_SEP_META: dict | None = None
_SEP_META_DIR: Path | None = None
_SEP_LGB: dict | None = None
_SEP_LGB_DIR: Path | None = None


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    arr = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    return float(arr) if np.ndim(x) == 0 else arr


def prob_to_logit(p: float) -> float:
    p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p_c / (1.0 - p_c)))


def flux_to_s_scale(pfu: float) -> str:
    if pfu >= 100000.0:
        return "S5"
    if pfu >= 10000.0:
        return "S4"
    if pfu >= 1000.0:
        return "S3"
    if pfu >= 100.0:
        return "S2"
    if pfu >= 10.0:
        return "S1"
    return "S0"


def classify_sep_alert(s1_prob_6h: float, s1_prob_24h: float, p10_current_pfu: float) -> str:
    if p10_current_pfu >= 100.0 or s1_prob_6h >= 0.70:
        return "SEVERE"
    if s1_prob_24h >= 0.35 or p10_current_pfu >= 10.0:
        return "WARNING"
    if s1_prob_24h >= 0.12 or s1_prob_6h >= 0.10:
        return "WATCH"
    return "LOW"


def load_sep_meta(models_dir: Path = MODELS_DIR) -> dict:
    """Loads pure-JSON SEP v1.2 metadata (zero heavy ML dependencies)."""
    global _SEP_META, _SEP_META_DIR
    if _SEP_META is not None and _SEP_META_DIR == models_dir:
        return _SEP_META
    meta_path = ensure_artifact("sep_meta_v1_2.json", models_dir=models_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _SEP_META = meta
    _SEP_META_DIR = models_dir
    return meta


def load_sep_lgbm(models_dir: Path = MODELS_DIR) -> dict:
    """Lazily loads SEP LightGBM boosters (only inside ML worker)."""
    global _SEP_LGB, _SEP_LGB_DIR
    if _SEP_LGB is not None and _SEP_LGB_DIR == models_dir:
        return _SEP_LGB

    p_6h = ensure_artifact("lgbm_sep_6h_v1_2.txt", models_dir=models_dir)
    p_24h = ensure_artifact("lgbm_sep_24h_v1_2.txt", models_dir=models_dir)
    p_pk_q = ensure_artifact("lgbm_sep_pk_quiet_v1_2.txt", models_dir=models_dir)
    p_pk_s = ensure_artifact("lgbm_sep_pk_storm_v1_2.txt", models_dir=models_dir)

    import lightgbm as lgb

    boosters = {
        "lgb_6h": lgb.Booster(model_file=str(p_6h)),
        "lgb_24h": lgb.Booster(model_file=str(p_24h)),
        "lgb_pk_q": lgb.Booster(model_file=str(p_pk_q)),
        "lgb_pk_s": lgb.Booster(model_file=str(p_pk_s)),
    }
    _SEP_LGB = boosters
    _SEP_LGB_DIR = models_dir
    return boosters


def _normalize_time_index(df: pd.DataFrame | None, time_col: str = "time") -> pd.DataFrame:
    if df is None or df.empty or time_col not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], utc=True, errors="coerce")
    work = work.dropna(subset=[time_col]).set_index(time_col).sort_index()
    return work[~work.index.duplicated(keep="last")]


def build_sep_v12_features(
    anchor_utc: pd.Timestamp,
    protons_df: pd.DataFrame | None,
    xrs_df: pd.DataFrame | None,
    omni_df: pd.DataFrame | None,
    srs_df: pd.DataFrame | None,
    flares_df: pd.DataFrame | None,
    feature_order: list[str],
) -> tuple[np.ndarray, dict[str, float]]:
    """Constructs the exact 52 causal SEP v1.2 features matching notebook Cell 06."""
    anchor_hr = pd.Timestamp(anchor_utc).tz_convert("UTC").floor("1h")
    # Build trailing 15 days + 1h for causal shift(1) + 336h rolling baseline
    hr_idx = pd.date_range(end=anchor_hr, periods=365, freq="1h", tz="UTC")

    # 1) Unclamped >=10 MeV Proton Flux (0.05 pfu floor, Cell 06 p_u)
    p_idx_df = _normalize_time_index(protons_df, "time")
    if not p_idx_df.empty and "p10" in p_idx_df.columns:
        p10_raw = pd.to_numeric(p_idx_df["p10"], errors="coerce").reindex(hr_idx)
        p10_clean = p10_raw.interpolate(limit=3).ffill().bfill().fillna(0.25)
    else:
        p10_clean = pd.Series(0.25, index=hr_idx, dtype=np.float64)

    p10_current = float(np.clip(p10_clean.iloc[-1], 0.05, 1e6))
    # For live inference at anchor_hr, latest observed bin <= anchor_hr - 1h sits at position -2;
    # fall back cleanly if shift(1) yields NaN on edge.
    lp_u = np.log10(np.clip(p10_clean, 0.05, 1e6)).shift(1).bfill()

    log_p10_now = float(lp_u.iloc[-1])
    log_p10_max_3h = float(lp_u.rolling(3, min_periods=1).max().iloc[-1])
    log_p10_max_6h = float(lp_u.rolling(6, min_periods=1).max().iloc[-1])
    log_p10_max_24h = float(lp_u.rolling(24, min_periods=1).max().iloc[-1])
    log_p10_bg_72h = float(lp_u.rolling(72, min_periods=1).quantile(0.20).iloc[-1])
    p10_excess_72h = float(np.clip(log_p10_now - log_p10_bg_72h, -0.5, 10.0))
    bg_14d = float(lp_u.rolling(336, min_periods=1).quantile(0.20).iloc[-1])
    p10_excess_14d = float(np.clip(log_p10_now - bg_14d, -0.5, 10.0))

    lp_diff = lambda h: float(lp_u.iloc[-1] - lp_u.shift(h).bfill().iloc[-1])
    p10_slope_3h = lp_diff(3)
    p10_slope_6h = lp_diff(6)
    p10_slope_12h = lp_diff(12)
    p10_slope_24h = lp_diff(24)
    prev_slope_3h = float(lp_u.shift(3).bfill().iloc[-1] - lp_u.shift(6).bfill().iloc[-1])
    p10_accel_3h = p10_slope_3h - prev_slope_3h

    # 2) Hourly GOES XRS Fluence & Gradual Proxy
    x_idx_df = _normalize_time_index(xrs_df, "time")
    x_defaults = {
        "xrsb_p10": -7.0,
        "xrsb_med": -6.9,
        "xrsb_max": -6.5,
        "xrsb_std": 0.05,
        "xrsa_max": -7.5,
        "hard_p90": -0.8,
    }
    xh = pd.DataFrame(index=hr_idx)
    for c, dval in x_defaults.items():
        if not x_idx_df.empty and c in x_idx_df.columns:
            s = pd.to_numeric(x_idx_df[c], errors="coerce").reindex(hr_idx)
            xh[c] = s.interpolate(limit=6).ffill().bfill().fillna(dval)
        else:
            xh[c] = dval
    xs = xh.shift(1).bfill()

    lin_b = 10.0 ** (xs["xrsb_med"] + 6.0)
    xrsb_flu_3h = float(np.log1p(lin_b.rolling(3, min_periods=1).sum()).iloc[-1])
    xrsb_flu_6h = float(np.log1p(lin_b.rolling(6, min_periods=1).sum()).iloc[-1])
    xrsb_flu_12h = float(np.log1p(lin_b.rolling(12, min_periods=1).sum()).iloc[-1])
    xrsb_flu_24h = float(np.log1p(lin_b.rolling(24, min_periods=1).sum()).iloc[-1])
    xrsb_flu_72h = float(np.log1p(lin_b.rolling(72, min_periods=1).sum()).iloc[-1])
    xrsb_max_3h = float(xs["xrsb_max"].rolling(3, min_periods=1).max().iloc[-1])
    xrsb_max_12h = float(xs["xrsb_max"].rolling(12, min_periods=1).max().iloc[-1])
    xrsb_max_24h = float(xs["xrsb_max"].rolling(24, min_periods=1).max().iloc[-1])
    xrsb_bg_24h = float(xs["xrsb_p10"].rolling(24, min_periods=1).quantile(0.15).iloc[-1])
    xrsa_max_6h = float(xs["xrsa_max"].rolling(6, min_periods=1).max().iloc[-1])
    hard_p90_6h = float(xs["hard_p90"].rolling(6, min_periods=1).max().iloc[-1])
    hard_p90_24h = float(xs["hard_p90"].rolling(24, min_periods=1).quantile(0.90).iloc[-1])
    xrs_gradual_6h = xrsb_flu_6h - max(0.0, xrsb_max_3h + 6.0)

    # 3) Hourly L1 Solar Wind Shock Drivers
    sw_idx_df = _normalize_time_index(omni_df, "time")
    sw_defaults = {"flow_speed": 400.0, "bt": 5.0, "bz_gse": 0.0, "proton_density": 5.0}
    sw = pd.DataFrame(index=hr_idx)
    for c, dval in sw_defaults.items():
        if not sw_idx_df.empty and c in sw_idx_df.columns:
            s = pd.to_numeric(sw_idx_df[c], errors="coerce").reindex(hr_idx)
            sw[c] = s.interpolate(limit=4).ffill().bfill().fillna(dval)
        else:
            sw[c] = dval
    sws = sw.shift(1).bfill()

    sw_speed = float(sws["flow_speed"].iloc[-1])
    sw_speed_j6h = float(sw_speed - sws["flow_speed"].shift(6).bfill().iloc[-1])
    sw_log_bt_s = np.log1p(sws["bt"].clip(lower=0.0))
    sw_log_bt = float(sw_log_bt_s.iloc[-1])
    sw_bt_j6h = float(sw_log_bt - sw_log_bt_s.shift(6).bfill().iloc[-1])
    p_dyn_sw = 1.6726e-6 * sws["proton_density"] * (sws["flow_speed"] ** 2)
    sw_log_pdyn = float(np.log1p(p_dyn_sw.clip(lower=0.0)).iloc[-1])
    sw_bz_south = float(np.log1p(np.maximum(0.0, -sws["bz_gse"].iloc[-1])))

    # 4) SRS Parker Spiral West-Limb Connectivity
    srs_target_date = (
        (anchor_hr - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if anchor_hr.hour == 0
        else anchor_hr.strftime("%Y-%m-%d")
    )
    srs_area = srs_max_area = srs_max_mc = srs_n_delta = srs_n_bgd = ew_asym = 0.0
    if srs_df is not None and not srs_df.empty and "date" in srs_df.columns:
        sd = srs_df.copy().sort_values("date")
        eligible = sd[sd["date"].astype(str) <= srs_target_date]
        row = eligible.iloc[-1] if not eligible.empty else sd.iloc[-1]
        srs_area = float(max(0.0, float(row.get("srs_total_area") or 0.0)))
        srs_max_area = float(max(0.0, float(row.get("srs_max_area") or 0.0)))
        srs_max_mc = float(row.get("srs_max_mcintosh") or 0.0)
        srs_n_delta = float(row.get("srs_n_delta") or 0.0)
        srs_n_bgd = float(row.get("srs_n_bgd") or 0.0)
        ew_asym = float(row.get("srs_ew_area_asym") or 0.0)

    srs_area_log = float(np.log1p(srs_area))
    srs_max_area_log = float(np.log1p(srs_max_area))
    west_frac = float(np.clip(0.5 * (1.0 - ew_asym), 0.0, 1.0))
    srs_west_conn = float(-ew_asym)
    srs_west_area_log = float(np.log1p(max(0.0, srs_area * west_frac)))

    # 5) B/C/M/X Flare Bursts (< anchor_hr, causal)
    mx_cnt_3h = mx_cnt_12h = mx_cnt_24h = mx_cnt_72h = 0.0
    x_cnt_12h = x_cnt_24h = x_cnt_72h = 0.0
    mx_decay_3h = mx_decay_18h = flr_en_24h = 0.0
    if flares_df is not None and not flares_df.empty and "beginTime" in flares_df.columns:
        fl = flares_df.copy()
        fl["_ts"] = pd.to_datetime(fl["beginTime"], utc=True, errors="coerce")
        fl["score"] = pd.to_numeric(fl["score"], errors="coerce")
        fl = fl.dropna(subset=["_ts", "score"])
        fl = fl[(fl["_ts"] < anchor_hr) & (fl["_ts"] >= anchor_hr - pd.Timedelta(hours=72))]
        if not fl.empty:
            hrs = (anchor_hr - fl["_ts"]).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
            sc = fl["score"].to_numpy(dtype=np.float64)
            imx = sc >= 2.0
            ix = sc >= 3.0
            m3, m12, m24 = hrs <= 3.0, hrs <= 12.0, hrs <= 24.0
            mx_cnt_3h = float(np.log1p((m3 & imx).sum()))
            mx_cnt_12h = float(np.log1p((m12 & imx).sum()))
            mx_cnt_24h = float(np.log1p((m24 & imx).sum()))
            mx_cnt_72h = float(np.log1p(imx.sum()))
            x_cnt_12h = float(np.log1p((m12 & ix).sum()))
            x_cnt_24h = float(np.log1p((m24 & ix).sum()))
            x_cnt_72h = float(np.log1p(ix.sum()))
            if imx.any():
                hm = float(hrs[imx].min())
                mx_decay_3h = float(np.exp(-hm / 3.0))
                mx_decay_18h = float(np.exp(-hm / 18.0))
            if m24.any():
                flr_en_24h = float(np.log1p(np.sum(10.0 ** sc[m24])))

    # 6) Explicit Parker-Spiral West-Limb x Flare Interactions
    west_x_xrs_24h = west_frac * xrsb_flu_24h
    west_x_flr_24h = west_frac * flr_en_24h
    west_x_mx_24h = west_frac * mx_cnt_24h
    west_x_x_24h = west_frac * x_cnt_24h

    feat_map = {
        "log_p10_now": log_p10_now,
        "log_p10_max_3h": log_p10_max_3h,
        "log_p10_max_6h": log_p10_max_6h,
        "log_p10_max_24h": log_p10_max_24h,
        "log_p10_bg_72h": log_p10_bg_72h,
        "p10_excess_72h": p10_excess_72h,
        "p10_excess_14d": p10_excess_14d,
        "p10_slope_3h": p10_slope_3h,
        "p10_slope_6h": p10_slope_6h,
        "p10_slope_12h": p10_slope_12h,
        "p10_slope_24h": p10_slope_24h,
        "p10_accel_3h": p10_accel_3h,
        "xrsb_flu_3h": xrsb_flu_3h,
        "xrsb_flu_6h": xrsb_flu_6h,
        "xrsb_flu_12h": xrsb_flu_12h,
        "xrsb_flu_24h": xrsb_flu_24h,
        "xrsb_flu_72h": xrsb_flu_72h,
        "xrsb_max_3h": xrsb_max_3h,
        "xrsb_max_12h": xrsb_max_12h,
        "xrsb_max_24h": xrsb_max_24h,
        "xrsb_bg_24h": xrsb_bg_24h,
        "xrsa_max_6h": xrsa_max_6h,
        "hard_p90_6h": hard_p90_6h,
        "hard_p90_24h": hard_p90_24h,
        "xrs_gradual_6h": xrs_gradual_6h,
        "sw_speed": sw_speed,
        "sw_speed_j6h": sw_speed_j6h,
        "sw_log_bt": sw_log_bt,
        "sw_bt_j6h": sw_bt_j6h,
        "sw_log_pdyn": sw_log_pdyn,
        "sw_bz_south": sw_bz_south,
        "srs_area_log": srs_area_log,
        "srs_max_area_log": srs_max_area_log,
        "srs_max_mcintosh": srs_max_mc,
        "srs_n_delta": srs_n_delta,
        "srs_n_bgd": srs_n_bgd,
        "srs_west_conn": srs_west_conn,
        "srs_west_area_log": srs_west_area_log,
        "mx_cnt_3h": mx_cnt_3h,
        "mx_cnt_12h": mx_cnt_12h,
        "mx_cnt_24h": mx_cnt_24h,
        "mx_cnt_72h": mx_cnt_72h,
        "x_cnt_12h": x_cnt_12h,
        "x_cnt_24h": x_cnt_24h,
        "x_cnt_72h": x_cnt_72h,
        "mx_decay_3h": mx_decay_3h,
        "mx_decay_18h": mx_decay_18h,
        "flr_en_24h": flr_en_24h,
        "west_x_xrs_24h": west_x_xrs_24h,
        "west_x_flr_24h": west_x_flr_24h,
        "west_x_mx_24h": west_x_mx_24h,
        "west_x_x_24h": west_x_x_24h,
    }

    vec = np.array([feat_map[c] for c in feature_order], dtype=np.float32).reshape(1, -1)
    summary = {
        "p10_current_pfu": p10_current,
        "p10_excess_14d": p10_excess_14d,
        "parker_west_conn": srs_west_conn,
        "xrsb_flu_24h": xrsb_flu_24h,
        "flr_en_24h": flr_en_24h,
    }
    return vec, summary


def score_sep_v12(
    x_raw: np.ndarray,
    meta: dict,
    summary: dict[str, float],
    now_utc: pd.Timestamp,
    boosters: dict | None = None,
) -> dict:
    """Evaluates unified SEP v1.2 (worker LightGBM+LR/Ridge blend OR pure-NumPy API-only mode)."""
    mu = np.array(meta["scaler_mean"], dtype=np.float64)
    sd = np.array(meta["scaler_scale"], dtype=np.float64)
    clip_lo, clip_hi = meta.get("clip_range", [-12.0, 12.0])
    x_z = np.clip((x_raw[0].astype(np.float64) - mu) / sd, clip_lo, clip_hi)

    c6 = np.array(meta["s1_6h"]["lr_coef"], dtype=np.float64)
    i6 = float(meta["s1_6h"]["lr_intercept"])
    c24 = np.array(meta["s1_24h"]["lr_coef"], dtype=np.float64)
    i24 = float(meta["s1_24h"]["lr_intercept"])
    rq_c = np.array(meta["peak_quiet"]["ridge_coef"], dtype=np.float64)
    rq_i = float(meta["peak_quiet"]["ridge_intercept"])
    rs_c = np.array(meta["peak_storm"]["ridge_coef"], dtype=np.float64)
    rs_i = float(meta["peak_storm"]["ridge_intercept"])

    lr_6h_l = float(x_z @ c6 + i6)
    lr_24h_l = float(x_z @ c24 + i24)
    rdg_q = float(x_z @ rq_c + rq_i)
    rdg_s = float(x_z @ rs_c + rs_i)

    if boosters is not None:
        a6 = float(meta["s1_6h"]["alpha_lgb"])
        a24 = float(meta["s1_24h"]["alpha_lgb"])
        lgb_6h_l = prob_to_logit(float(boosters["lgb_6h"].predict(x_raw)[0]))
        lgb_24h_l = prob_to_logit(float(boosters["lgb_24h"].predict(x_raw)[0]))
        s1_prob_6h = float(sigmoid(a6 * lgb_6h_l + (1.0 - a6) * lr_6h_l))
        s1_prob_24h = float(sigmoid(a24 * lgb_24h_l + (1.0 - a24) * lr_24h_l))
        pk_q = 0.5 * float(boosters["lgb_pk_q"].predict(x_raw)[0]) + 0.5 * rdg_q
        pk_s = 0.5 * float(boosters["lgb_pk_s"].predict(x_raw)[0]) + 0.5 * rdg_s
        inference_mode = "ml-worker-blend"
    else:
        s1_prob_6h = float(sigmoid(lr_6h_l))
        s1_prob_24h = float(sigmoid(lr_24h_l))
        pk_q, pk_s = rdg_q, rdg_s
        inference_mode = "api-only-numpy"

    peak_log10_24h = s1_prob_24h * float(np.clip(pk_s, 1.0, 5.0)) + (
        1.0 - s1_prob_24h
    ) * float(np.clip(pk_q, -1.3, 1.0))
    peak_pfu_24h = float(np.clip(10.0 ** peak_log10_24h, 0.05, 100000.0))

    p10_curr = float(summary["p10_current_pfu"])
    alert_level = classify_sep_alert(s1_prob_6h, s1_prob_24h, p10_curr)

    return {
        "timestamp": now_utc.isoformat(),
        "p10_current_pfu": round(p10_curr, 4),
        "current_s_scale": flux_to_s_scale(p10_curr),
        "s1_prob_6h": round(s1_prob_6h, 4),
        "s1_prob_24h": round(s1_prob_24h, 4),
        "predicted_peak_pfu_24h": round(peak_pfu_24h, 3),
        "predicted_s_scale_24h": flux_to_s_scale(peak_pfu_24h),
        "parker_west_conn": round(float(summary["parker_west_conn"]), 4),
        "p10_excess_14d": round(float(summary["p10_excess_14d"]), 4),
        "alert_level": alert_level,
        "inference_mode": inference_mode,
        "model_version": str(meta.get("version", "sep_v1_2_unified_zero_keras")),
        "holdout_metrics": meta.get("holdout_metrics", {}),
    }


def _read_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _write_sep_outputs(payload: dict, data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_row = {k: v for k, v in payload.items() if k != "holdout_metrics"}
    csv_path = data_dir / "sep_forecast.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp")
    pd.DataFrame([csv_row]).to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)

    json_path = data_dir / "sep_details.json"
    tmp_json = json_path.with_name(f".{json_path.name}.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)


def run_sep(
    use_lgbm: bool = True,
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict | None:
    if get_sep_model_version() == "off":
        print("PRISM_SEP_MODEL_VERSION=off; skipping SEP v1.2 forecast.")
        return None

    meta = load_sep_meta(models_dir=models_dir)
    boosters = None
    if use_lgbm:
        try:
            boosters = load_sep_lgbm(models_dir=models_dir)
        except Exception as exc:
            print(f"Warning: SEP LightGBM boosters unavailable ({exc}); using pure-NumPy linear/ridge.")
            boosters = None

    protons_df = _read_optional_csv(raw_dir / "live_protons_15d.csv")
    xrs_df = _read_optional_csv(raw_dir / "live_xrs_hourly_14d.csv")
    omni_df = _read_optional_csv(data_dir / "omni_features_live.csv")
    srs_df = _read_optional_csv(raw_dir / "live_srs_30d.csv")
    flares_df = _read_optional_csv(raw_dir / "live_flares_30d.csv")

    now_utc = pd.Timestamp.now(tz="UTC")
    x_raw, summary = build_sep_v12_features(
        now_utc,
        protons_df=protons_df,
        xrs_df=xrs_df,
        omni_df=omni_df,
        srs_df=srs_df,
        flares_df=flares_df,
        feature_order=meta["feature_order"],
    )
    payload = score_sep_v12(x_raw, meta, summary, now_utc, boosters=boosters)
    _write_sep_outputs(payload, data_dir=data_dir)
    return payload


def refresh_sep_fast_ingest(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> bool:
    """Zero-TF / Zero-LightGBM pure-NumPy SEP refresh for Render fast-ingest (<150 MB RAM)."""
    res = run_sep(use_lgbm=False, data_dir=data_dir, raw_dir=raw_dir, models_dir=models_dir)
    return res is not None


def main(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
):
    payload = run_sep(use_lgbm=True, data_dir=data_dir, raw_dir=raw_dir, models_dir=models_dir)
    if payload:
        print(
            f"SEP v1.2 ({payload['inference_mode']}) | >=10 MeV: {payload['p10_current_pfu']:.2f} pfu ({payload['current_s_scale']}) | "
            f"S1+ +6h: {payload['s1_prob_6h']:.2%}, +24h: {payload['s1_prob_24h']:.2%} | "
            f"Peak24h: {payload['predicted_peak_pfu_24h']:.2f} pfu ({payload['predicted_s_scale_24h']}) | STATUS: {payload['alert_level']}"
        )


if __name__ == "__main__":
    main()
