"""Operational Geomagnetic Storm Engine — Kp v3.2 (`kp_v3_2_sota_sharp_cme_tail_ordinal_crps`).

Dual-mode split-compute inference matching training notebooks:
  - Worker mode (`ml-worker-blend`): loads 3 SHA-256-verified TCN-Attn-CME ordinal models
    and 12 LightGBM boosters (`mean`, `q10`, `q90`, `g1` x `{1h, 3h, 6h}`), computes smooth
    piecewise-linear ordinal quantiles (`exp_y`, `q10`, `q50`, `q75`, `q90`), regime-gated
    stacker (`storm_boost` + `storm_scale`), and independent Val Platt G1+/G2+/G3+ tail
    probabilities with strict monotonic bounds (`1 >= p_g1 >= p_g2 >= p_g3 >= 0` and
    `p10 <= point <= p75 <= p90`).
  - API-only fast mode (`api-only-numpy`): evaluates the pure-NumPy Ridge residual fallback
    (`anchor + dot(X_tab, coef) + intercept`) with conformal bounds and zero ML imports.

Falls back cleanly to `pipeline.predict_kp_v2` when `PRISM_KP_MODEL_VERSION=v2_1` or
v3.2 weights are absent/unverified.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline import predict_kp_tcn, predict_kp_v2
from pipeline.model_loader import ensure_artifact, get_kp_model_version

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"

META_NAME = "kp_v3_2_meta.json"
MODEL_VERSION = "kp_v3_2_sota_sharp_cme_tail_ordinal_crps"
SUMMARY_JSON_NAME = "kp_v3_2_summary.json"
HORIZONS = (1, 3, 6)
MAX_OUTPUT_WINDOWS = 48
FRESH_ML_WORKER_MAX_AGE_SEC = 1500.0

_META_CACHE: dict[str, Any] | None = None
_META_CACHE_DIR: Path | None = None
_ARTIFACTS_V32: dict[str, Any] | None = None
_ARTIFACTS_V32_DIR: Path | None = None


def sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    arr = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return float(arr) if np.ndim(x) == 0 else arr


def safe_logit(p: np.ndarray | float) -> np.ndarray | float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    res = np.log(pc / (1.0 - pc))
    return float(res) if np.ndim(p) == 0 else res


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


def _atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)


def _atomic_write_json(payload: dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(target)


def _is_active_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _normalize_hourly_utc_grid(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.sort_index().copy()
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        df.index = df.index.floor("h")
        df = df[~df.index.duplicated(keep="last")]
        if len(df) > 1:
            grid = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
            if len(grid) != len(df):
                df = df.reindex(grid)
    return df


def load_v3_2_meta(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Loads pure-JSON Kp v3.2 configuration & scalers (zero ML imports)."""
    global _META_CACHE, _META_CACHE_DIR
    if _META_CACHE is not None and _META_CACHE_DIR == models_dir:
        return _META_CACHE
    meta_path = ensure_artifact(META_NAME, models_dir=models_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _META_CACHE = meta
    _META_CACHE_DIR = models_dir
    return meta


def load_v3_2_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Lazily downloads/SHA-verifies and caches all 16 Kp v3.2 artifacts (ML worker only)."""
    global _ARTIFACTS_V32, _ARTIFACTS_V32_DIR
    if _ARTIFACTS_V32 is not None and _ARTIFACTS_V32_DIR == models_dir:
        return _ARTIFACTS_V32

    meta = load_v3_2_meta(models_dir=models_dir)
    paths: dict[str, dict[str, Path]] = {}
    for h in HORIZONS:
        hk = f"{h}h"
        paths[hk] = {
            "nn": ensure_artifact(f"tcn_kp_v3_2_{hk}.keras", models_dir=models_dir),
            "mean": ensure_artifact(f"lgbm_kp_v3_2_mean_{hk}.txt", models_dir=models_dir),
            "q10": ensure_artifact(f"lgbm_kp_v3_2_q10_{hk}.txt", models_dir=models_dir),
            "q90": ensure_artifact(f"lgbm_kp_v3_2_q90_{hk}.txt", models_dir=models_dir),
            "g1": ensure_artifact(f"lgbm_kp_v3_2_g1_{hk}.txt", models_dir=models_dir),
        }

    import lightgbm as lgb
    import tensorflow as tf

    models: dict[str, dict[str, Any]] = {}
    for h in HORIZONS:
        hk = f"{h}h"
        p = paths[hk]
        models[hk] = {
            "nn": tf.keras.models.load_model(p["nn"], compile=False),
            "mean": lgb.Booster(model_file=str(p["mean"])),
            "q10": lgb.Booster(model_file=str(p["q10"])),
            "q90": lgb.Booster(model_file=str(p["q90"])),
            "g1": lgb.Booster(model_file=str(p["g1"])),
        }

    artifacts = {"meta": meta, "models": models}
    _ARTIFACTS_V32 = artifacts
    _ARTIFACTS_V32_DIR = models_dir
    return artifacts


# ------------------------------------------------------------------------------
# Pure-NumPy Space Weather Physics Coupling Functions (GSM frame)
# ------------------------------------------------------------------------------
def compute_newell_coupling(flow_speed: np.ndarray, by_gsm: np.ndarray, bz_gsm: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(flow_speed, dtype=np.float64), 0.0, 3000.0)
    by = np.asarray(by_gsm, dtype=np.float64)
    bz = np.asarray(bz_gsm, dtype=np.float64)
    bt_trans = np.sqrt(by ** 2 + bz ** 2)
    theta_c = np.arctan2(np.abs(by), bz)
    return (v ** (4.0 / 3.0)) * (bt_trans ** (2.0 / 3.0)) * (np.sin(theta_c / 2.0) ** (8.0 / 3.0)) * 1e-4


def compute_akasofu_epsilon(
    flow_speed: np.ndarray,
    bt: np.ndarray,
    by_gsm: np.ndarray,
    bz_gsm: np.ndarray,
) -> np.ndarray:
    v = np.clip(np.asarray(flow_speed, dtype=np.float64), 0.0, 3000.0)
    b = np.clip(np.asarray(bt, dtype=np.float64), 0.0, 200.0)
    by = np.asarray(by_gsm, dtype=np.float64)
    bz = np.asarray(bz_gsm, dtype=np.float64)
    theta_c = np.arctan2(np.abs(by), bz)
    return v * (b ** 2) * (np.sin(theta_c / 2.0) ** 4.0) * 1e-4


def compute_lockwood_p_alpha(
    flow_speed: np.ndarray,
    dens: np.ndarray,
    bt: np.ndarray,
    by_gsm: np.ndarray,
    bz_gsm: np.ndarray,
) -> np.ndarray:
    v = np.clip(np.asarray(flow_speed, dtype=np.float64), 0.0, 3000.0)
    n = np.clip(np.asarray(dens, dtype=np.float64), 0.05, 250.0)
    b = np.clip(np.asarray(bt, dtype=np.float64), 0.0, 200.0)
    by = np.asarray(by_gsm, dtype=np.float64)
    bz = np.asarray(bz_gsm, dtype=np.float64)
    theta_c = np.arctan2(np.abs(by), bz)
    return (b ** 0.88) * (v ** 1.90) * (n ** 0.23) * (np.sin(theta_c / 2.0) ** 4.0) * 1e-6


def compute_borovsky_proxy(
    flow_speed: np.ndarray,
    dens: np.ndarray,
    by_gsm: np.ndarray,
    bz_gsm: np.ndarray,
) -> np.ndarray:
    v = np.clip(np.asarray(flow_speed, dtype=np.float64), 0.0, 3000.0)
    n = np.clip(np.asarray(dens, dtype=np.float64), 0.05, 250.0)
    by = np.asarray(by_gsm, dtype=np.float64)
    bz = np.asarray(bz_gsm, dtype=np.float64)
    theta_c = np.arctan2(np.abs(by), bz)
    return (np.sin(theta_c / 2.0) ** 2.0) * (v ** 2.0) * np.sqrt(n) * 1e-6


def compute_dipole_tilt_sin(idx: pd.DatetimeIndex) -> np.ndarray:
    doy = idx.dayofyear.to_numpy(dtype=np.float64)
    ut_h = idx.hour.to_numpy(dtype=np.float64) + idx.minute.to_numpy(dtype=np.float64) / 60.0
    return np.sin(
        np.deg2rad(23.44) * np.cos(2.0 * np.pi * (doy - 172.0) / 365.25)
        + np.deg2rad(11.2) * np.cos(2.0 * np.pi * (ut_h - 16.8) / 24.0)
    )


def causal_leaky_integrator(x: np.ndarray, tau_hours: float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    a = math.exp(-1.0 / tau_hours)
    one_m_a = 1.0 - a
    state, has_state, gap = 0.0, False, 0
    for i, val in enumerate(arr):
        if np.isfinite(val):
            state = val if (not has_state or gap > 6) else (a * state + one_m_a * val)
            has_state, gap, out[i] = True, 0, state
        else:
            gap += 1
            if has_state and gap <= 2:
                state = a * state
                out[i] = state
    return out


# ------------------------------------------------------------------------------
# Ballistic L1 -> Bow-Shock Shift & 5-Min Burst / 3D IMF DM Aggregation
# ------------------------------------------------------------------------------
def aggregate_5min_to_hourly_all(df_5m: pd.DataFrame) -> pd.DataFrame:
    if df_5m.empty:
        return pd.DataFrame()
    work = df_5m.copy()
    work["bz_south_5m"] = np.maximum(0.0, -work["bz_gsm"].to_numpy(dtype=np.float64))
    work["bz_south_hit"] = (work["bz_gsm"] < -2.0).astype(np.float64)
    work.loc[work["bz_gsm"].isna(), "bz_south_hit"] = np.nan
    work["newell_5m"] = compute_newell_coupling(
        work["flow_speed"].to_numpy(),
        work["by_gsm"].to_numpy(),
        work["bz_gsm"].to_numpy(),
    )
    g = work.groupby(work.index.floor("h"), sort=True)
    out = pd.DataFrame(index=g.size().index)
    out["bz_gsm_min_1h"] = g["bz_gsm"].min()
    out["bz_gsm_p10_1h"] = g["bz_gsm"].quantile(0.10)
    out["bz_south_frac_1h"] = g["bz_south_hit"].mean()
    out["bz_south_int_1h"] = g["bz_south_5m"].mean()
    out["bt_std_1h"] = g["bt"].std(ddof=0).fillna(0.0)
    out.loc[g["bt"].count() == 0, "bt_std_1h"] = np.nan
    out["pdyn_max_1h"] = g["p_dyn"].max()
    out["newell_max_1h"] = g["newell_5m"].max()
    out["bz_range_1h"] = g["bz_gsm"].max() - g["bz_gsm"].min()
    out["by_range_1h"] = g["by_gsm"].max() - g["by_gsm"].min()
    out["bt_range_1h"] = g["bt"].max() - g["bt"].min()
    out["n_5m_valid"] = g["bz_gsm"].count()
    return out.sort_index()


def _resample_5m_preferring_active(
    indexed_df: pd.DataFrame,
    value_cols: list[str],
    active_col: str | None,
) -> pd.DataFrame:
    cols = [c for c in value_cols if c in indexed_df.columns]
    if not cols:
        return pd.DataFrame()
    numeric = indexed_df[cols].apply(pd.to_numeric, errors="coerce")
    all_5m = numeric.resample("5min", label="left", closed="left").median()
    if active_col and active_col in indexed_df.columns:
        mask = _is_active_mask(indexed_df[active_col])
        if mask.any():
            act_5m = numeric.loc[mask].resample("5min", label="left", closed="left").median().reindex(all_5m.index)
            return act_5m.combine_first(all_5m)
    return all_5m


def apply_l1_ballistic_shift_and_aggregate(df_rtsw_1m: pd.DataFrame) -> pd.DataFrame:
    """Applies 5-min median -> ballistic L1->BSN shift -> hourly means + burst/DM stats."""
    if df_rtsw_1m is None or df_rtsw_1m.empty:
        return pd.DataFrame()

    df = df_rtsw_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        t_col = "time" if "time" in df.columns else ("time_tag_plasma" if "time_tag_plasma" in df.columns else None)
        if t_col is None:
            return pd.DataFrame()
        df[t_col] = pd.to_datetime(df[t_col], utc=True, errors="coerce")
        df = df.dropna(subset=[t_col]).set_index(t_col)

    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    rename_map = {"speed": "flow_speed", "density": "proton_density"}
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
        elif src in df.columns and dst in df.columns:
            df[dst] = pd.to_numeric(df[dst], errors="coerce").fillna(pd.to_numeric(df[src], errors="coerce"))

    plasma_5m = _resample_5m_preferring_active(
        df,
        ["flow_speed", "proton_density", "p_dyn"],
        "active_plasma" if "active_plasma" in df.columns else None,
    )
    mag_5m = _resample_5m_preferring_active(
        df,
        ["bt", "by_gsm", "bz_gsm", "bz_gse"],
        "active_mag" if "active_mag" in df.columns else None,
    )
    df_5m = plasma_5m.join(mag_5m, how="outer")
    if df_5m.empty:
        return pd.DataFrame()

    if "bz_gsm" not in df_5m.columns and "bz_gse" in df_5m.columns:
        df_5m["bz_gsm"] = df_5m["bz_gse"]
    elif "bz_gsm" in df_5m.columns and "bz_gse" in df_5m.columns:
        df_5m["bz_gsm"] = df_5m["bz_gsm"].fillna(df_5m["bz_gse"])

    for c in ("bt", "by_gsm", "bz_gsm", "flow_speed", "proton_density"):
        if c not in df_5m.columns:
            df_5m[c] = np.nan

    pdyn_calc = 1.6726e-6 * df_5m["proton_density"] * (df_5m["flow_speed"] ** 2)
    df_5m["p_dyn"] = df_5m["p_dyn"].fillna(pdyn_calc) if "p_dyn" in df_5m.columns else pdyn_calc

    v_eff = df_5m["flow_speed"].ffill(limit=6).fillna(400.0).clip(200.0, 2000.0).to_numpy()
    df_bsn = df_5m[["bt", "by_gsm", "bz_gsm", "flow_speed", "proton_density", "p_dyn"]].copy()
    df_bsn.index = df_5m.index + pd.to_timedelta(np.clip(1.45e6 / v_eff, 1200.0, 7200.0), unit="s")
    df_bsn = df_bsn.sort_index()

    hourly_mean = df_bsn.resample("h", label="left", closed="left").mean()
    bursts = aggregate_5min_to_hourly_all(df_bsn)
    return hourly_mean.join(bursts, how="left").sort_index()


# ------------------------------------------------------------------------------
# Causal Pre-L1 CME v1.2 ElEvo-DBM Arrival-Corridor Engine (8 Sharp Features)
# ------------------------------------------------------------------------------
def solve_elevo_dbm_transit(
    speed_kms: np.ndarray,
    w_mix_kms: np.ndarray,
    alpha_deg: np.ndarray,
    half_angle_deg: np.ndarray,
    dbm_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical constant-drag DBM (21.5 R_sun -> 1 AU) with ElEvo flank slowdown."""
    v0 = np.clip(np.asarray(speed_kms, dtype=np.float64), 100.0, 3800.0)
    w = np.clip(np.asarray(w_mix_kms, dtype=np.float64), 220.0, 1200.0)
    alpha = np.clip(np.asarray(alpha_deg, dtype=np.float64), 0.0, 180.0)
    ha = np.clip(np.asarray(half_angle_deg, dtype=np.float64), 10.0, 90.0)

    r0_km = float(dbm_cfg["r0_rsun"]) * float(dbm_cfg["r_sun_km"])
    d_km = float(dbm_cfg["au_km"]) - r0_km

    g0 = float(dbm_cfg["g0_e7"]) * 1e-7
    gamma = np.clip(g0 * ((v0 / 500.0) ** float(dbm_cfg["pv"])) * ((w / 400.0) ** float(dbm_cfg["pw"])), 1e-9, 2e-6)
    flank_scale = np.clip(1.0 + float(dbm_cfg["c_flank"]) * ((alpha / ha) ** 2.0), 1.0, 3.0)
    d_eff = d_km * flank_scale

    dv = v0 - w
    s = np.where(dv >= 0.0, 1.0, -1.0)
    t_lo = np.full_like(v0, 10.0 * 3600.0)
    t_hi = np.full_like(v0, 220.0 * 3600.0)
    t_sec = np.clip(d_eff / np.maximum(0.5 * (v0 + w), 250.0), t_lo, t_hi)

    for _ in range(12):
        x = gamma * dv * t_sec
        small = np.abs(x) < 1e-4
        arg = np.maximum(s * x, -0.9995)
        dist = np.where(small, v0 * t_sec, w * t_sec + (s / gamma) * np.log1p(arg))
        vel = np.clip(np.where(small, v0, w + dv / (1.0 + s * x)), 150.0, 4000.0)
        err = dist - d_eff
        t_lo = np.where(err < 0.0, t_sec, t_lo)
        t_hi = np.where(err > 0.0, t_sec, t_hi)
        t_new = t_sec - err / vel
        bad = (~np.isfinite(t_new)) | (t_new <= t_lo) | (t_new >= t_hi)
        t_sec = np.where(bad, 0.5 * (t_lo + t_hi), t_new)

    v1au = np.clip((w + dv / np.maximum(1.0 + s * gamma * dv * t_sec, 1e-3)) / np.sqrt(flank_scale), 220.0, 2800.0)
    eta_hrs = np.clip((t_sec / 3600.0) * float(dbm_cfg["bias_scale"]), 14.0, 168.0)
    return eta_hrs, v1au


def parse_donki_cme_json(cme_records: list[Any]) -> pd.DataFrame:
    """Parses cached DONKI CME JSON records with strictly causal avail_ts = max(startTime, time21_5)."""
    rows = []
    for rec in cme_records or []:
        if not isinstance(rec, dict):
            continue
        cid = str(rec.get("activityID", ""))
        st_str = rec.get("startTime")
        if not st_str:
            continue
        analyses = rec.get("cmeAnalyses") or []
        if not isinstance(analyses, list) or not analyses:
            continue
        chosen = next(
            (a for a in analyses if isinstance(a, dict) and a.get("isMostAccurate") is True and a.get("speed") is not None),
            None,
        )
        if chosen is None:
            for a in reversed(analyses):
                if isinstance(a, dict) and a.get("speed") is not None and a.get("halfAngle") is not None:
                    chosen = a
                    break
        if chosen is None:
            continue
        t21_str = chosen.get("time21_5") or st_str
        try:
            start_ts = pd.Timestamp(st_str)
            t21_ts = pd.Timestamp(t21_str)
            start_ts = start_ts.tz_localize("UTC") if start_ts.tz is None else start_ts.tz_convert("UTC")
            t21_ts = t21_ts.tz_localize("UTC") if t21_ts.tz is None else t21_ts.tz_convert("UTC")
            spd = float(chosen.get("speed"))
            ha = float(chosen.get("halfAngle"))
            lat = float(chosen.get("latitude"))
            lon = float(chosen.get("longitude"))
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(spd) and np.isfinite(ha) and np.isfinite(lat) and np.isfinite(lon)):
            continue
        if spd < 100.0 or ha < 5.0:
            continue
        avail_ts = max(start_ts, t21_ts)
        cos_a = float(np.clip(np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lon)), -1.0, 1.0))
        alpha_deg = float(np.rad2deg(np.arccos(cos_a)))
        rows.append((cid, start_ts, t21_ts, avail_ts, spd, ha, lat, lon, alpha_deg, ha - alpha_deg))

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        rows,
        columns=[
            "cme_id", "start_ts", "time21_5", "avail_ts",
            "speed", "half_angle", "lat", "lon", "alpha_deg", "hit_margin",
        ],
    )
    return df.drop_duplicates(subset=["cme_id"]).sort_values("avail_ts").reset_index(drop=True)


def scale_cme_features_zero_preserving(
    cme_raw: np.ndarray,
    cme_cov: np.ndarray,
    meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-preserving [0, 1] scaling + thresholded v3.2 CME gate = cov * clip((prob - 0.30) / 0.45, 0, 1)."""
    scales = np.asarray(meta["cme_physical_scales"], dtype=np.float64)[None, :]
    flt = meta["cme_v32_filter"]
    gate_floor = float(flt.get("gate_prob_floor", 0.30))
    gate_span = max(float(flt.get("gate_prob_span", 0.45)), 1e-6)

    cov = np.asarray(cme_cov, dtype=np.float64).reshape(-1, 1)
    x_sc = np.clip(np.nan_to_num(np.asarray(cme_raw, dtype=np.float64), nan=0.0) / scales, 0.0, 1.0) * cov
    gate = cov * np.clip((x_sc[:, 0:1] - gate_floor) / gate_span, 0.0, 1.0)
    return x_sc.astype(np.float32), gate.astype(np.float32)


def compute_cme_corridor_features(
    issue_index: pd.DatetimeIndex,
    cme_df: pd.DataFrame | None,
    sw_hourly_df: pd.DataFrame | None,
    meta: dict[str, Any],
    horizon_hours: int,
) -> pd.DataFrame:
    """Strictly causal 8-feature sharp pre-L1 CME arrival-corridor matrix evaluated at T = t + h."""
    cme_cols = list(meta["cme_feature_order"])
    dbm_cfg = meta["elevo_dbm"]
    flt = meta["cme_v32_filter"]
    carr_hours = int(meta.get("carrington_hours", 654))
    cov_start = pd.Timestamp(meta.get("cme_coverage_start", "2010-04-01T00:00:00+00:00"))
    cov_start = cov_start.tz_localize("UTC") if cov_start.tz is None else cov_start.tz_convert("UTC")

    idx_utc = pd.DatetimeIndex(issue_index)
    idx_utc = idx_utc.tz_localize("UTC") if idx_utc.tz is None else idx_utc.tz_convert("UTC")
    n_hrs = len(idx_utc)
    out = pd.DataFrame(0.0, index=issue_index, columns=cme_cols + ["cme_has_coverage"], dtype=np.float32)
    cov_mask = (idx_utc >= cov_start).astype(np.float32)
    out["cme_has_coverage"] = cov_mask
    if cme_df is None or cme_df.empty or n_hrs == 0:
        return out

    min_hm = float(flt.get("min_hit_margin_deg", -10.0))
    min_p_imp = float(flt.get("min_p_imp", 0.35))
    stack_p_imp = float(flt.get("stack_p_imp", 0.45))
    sigma_frac = float(flt.get("sigma_frac", 0.16))
    sigma_min_h = float(flt.get("sigma_min_h", 6.0))
    sigma_max_h = float(flt.get("sigma_max_h", 12.0))
    pre_mult = float(flt.get("pre_sigma_mult", 2.0))
    post_mult = float(flt.get("post_sigma_mult", 2.5))

    cand = cme_df.loc[cme_df["hit_margin"] >= min_hm].copy()
    if cand.empty:
        return out

    if sw_hourly_df is not None and not sw_hourly_df.empty and "flow_speed" in sw_hourly_df.columns:
        sw_v = _normalize_hourly_utc_grid(sw_hourly_df[["flow_speed"]])["flow_speed"].astype(np.float64).ffill(limit=6)
    else:
        sw_v = pd.Series(420.0, index=idx_utc, dtype=np.float64)

    v_24h = sw_v.rolling(24, min_periods=1).mean().fillna(420.0)
    v_c27 = sw_v.rolling(48, min_periods=1).mean().shift(carr_hours - 24).fillna(420.0)
    lam = float(dbm_cfg["lam_c27"])
    w_mix_series = lam * v_c27 + (1.0 - lam) * v_24h

    avail_hr = cand["avail_ts"].dt.floor("h").astype(w_mix_series.index.dtype)
    w_at_cme = w_mix_series.reindex(avail_hr, method="ffill").fillna(420.0).to_numpy(dtype=np.float64)

    eta_hrs, v1au = solve_elevo_dbm_transit(
        cand["speed"].to_numpy(dtype=np.float64),
        w_at_cme,
        cand["alpha_deg"].to_numpy(dtype=np.float64),
        cand["half_angle"].to_numpy(dtype=np.float64),
        dbm_cfg,
    )
    cand["eta_hrs"] = eta_hrs
    cand["v1au"] = v1au
    cand["eta_ts"] = cand["avail_ts"] + pd.to_timedelta(eta_hrs, unit="h")

    hm = cand["hit_margin"].to_numpy(dtype=np.float64)
    spd = cand["speed"].to_numpy(dtype=np.float64)
    p_imp = 1.0 / (1.0 + np.exp(-np.clip(0.14 * hm + 0.0020 * (spd - 480.0) - 0.5, -20.0, 20.0)))
    cand["p_imp"] = p_imp
    cand["kp_proxy"] = np.clip(
        1.4 + 0.0046 * v1au + 0.032 * np.maximum(0.0, hm) + 0.018 * cand["half_angle"].to_numpy(dtype=np.float64),
        2.0,
        9.0,
    )
    cand = cand.loc[cand["p_imp"] >= min_p_imp].reset_index(drop=True)
    if cand.empty:
        return out

    issue_hrs = idx_utc.as_unit("s").asi8.astype(np.float64) / 3600.0
    log_miss = np.zeros(n_hrs, dtype=np.float64)
    prox_pk = np.zeros(n_hrs, dtype=np.float64)
    prox_sum = np.zeros(n_hrs, dtype=np.float64)
    exp_kp = np.zeros(n_hrs, dtype=np.float64)
    stk_cnt = np.zeros(n_hrs, dtype=np.float64)
    max_v1 = np.zeros(n_hrs, dtype=np.float64)
    soonest = np.zeros(n_hrs, dtype=np.float64)
    sev_idx = np.zeros(n_hrs, dtype=np.float64)

    for row in cand.itertuples(index=False):
        avail_h = row.avail_ts.timestamp() / 3600.0
        eta_h = row.eta_ts.timestamp() / 3600.0
        sigma_h = float(np.clip(sigma_frac * row.eta_hrs, sigma_min_h, sigma_max_h))
        # Strictly causal lower bound: issue_h >= avail_h (max(startTime, time21_5) <= t)
        win_lo_h = max(avail_h, eta_h - horizon_hours - pre_mult * sigma_h)
        win_hi_h = eta_h - horizon_hours + post_mult * sigma_h
        i_lo = int(np.searchsorted(issue_hrs, win_lo_h, side="left"))
        i_hi = int(np.searchsorted(issue_hrs, win_hi_h, side="right"))
        if i_lo >= i_hi:
            continue
        dt = (issue_hrs[i_lo:i_hi] + horizon_hours) - eta_h
        k_gauss = np.exp(-0.5 * ((dt / sigma_h) ** 2.0))
        sig_asym = np.where(dt < 0.0, sigma_h * 0.85, sigma_h * 1.45)
        k_post = np.exp(-0.5 * ((dt / sig_asym) ** 2.0))
        w_g = row.p_imp * k_gauss
        w_p = row.p_imp * k_post
        log_miss[i_lo:i_hi] += np.log1p(-np.clip(w_p, 0.0, 0.995))
        prox_pk[i_lo:i_hi] = np.maximum(prox_pk[i_lo:i_hi], w_g)
        prox_sum[i_lo:i_hi] += w_p
        exp_kp[i_lo:i_hi] = np.maximum(exp_kp[i_lo:i_hi], w_p * row.kp_proxy)
        max_v1[i_lo:i_hi] = np.maximum(max_v1[i_lo:i_hi], w_p * (row.v1au / 1000.0))
        soonest[i_lo:i_hi] = np.maximum(soonest[i_lo:i_hi], row.p_imp * np.exp(-np.abs(dt) / 18.0))
        row_sev = w_p * float(np.clip((row.kp_proxy - 4.0) / 5.0, 0.0, 1.0))
        sev_idx[i_lo:i_hi] = np.maximum(sev_idx[i_lo:i_hi], row_sev)
        if row.p_imp >= stack_p_imp:
            stk_cnt[i_lo:i_hi] += ((dt >= -24.0) & (dt <= 12.0)).astype(np.float64)

    mf = cov_mask.astype(np.float64)
    out["cme_in_window_prob"] = ((1.0 - np.exp(log_miss)) * mf).astype(np.float32)
    out["cme_eta_prox_peak"] = (prox_pk * mf).astype(np.float32)
    out["cme_eta_prox_sum"] = (np.clip(prox_sum, 0.0, 4.0) * mf).astype(np.float32)
    out["cme_expected_kp_at_T"] = (np.clip(exp_kp, 0.0, 9.0) * mf).astype(np.float32)
    out["cme_stacked_cnt_24h"] = (np.clip(stk_cnt, 0.0, 5.0) * mf).astype(np.float32)
    out["cme_max_v1au_prox"] = (np.clip(max_v1, 0.0, 2.5) * mf).astype(np.float32)
    out["cme_soonest_eta_score"] = (soonest * mf).astype(np.float32)
    out["cme_storm_severity_idx"] = (np.clip(sev_idx, 0.0, 1.0) * mf).astype(np.float32)
    return out


# ------------------------------------------------------------------------------
# 52 L1 Physics Features & 200-Column Compact Tabular Builder
# ------------------------------------------------------------------------------
def build_kp_v3_2_l1_features(
    df_in: pd.DataFrame,
    horizon_hours: int,
    meta: dict[str, Any],
    max_ffill_sw: int = 2,
) -> pd.DataFrame:
    """Builds the exact 52 causal L1 physics/DM/BMR/Hp60 features matching training."""
    if horizon_hours not in HORIZONS:
        raise ValueError(f"Unsupported horizon_hours={horizon_hours}; expected one of {HORIZONS}.")
    l1_order = list(meta["l1_feature_order"])
    carr_hours = int(meta.get("carrington_hours", 654))

    df = _normalize_hourly_utc_grid(df_in)
    for c in ["flow_speed", "bz_gsm", "by_gsm", "bt", "proton_density", "p_dyn"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64).ffill(limit=max_ffill_sw)
    miss_p = df["p_dyn"].isna() & df["proton_density"].notna() & df["flow_speed"].notna()
    df.loc[miss_p, "p_dyn"] = 1.6726e-6 * df.loc[miss_p, "proton_density"] * (df.loc[miss_p, "flow_speed"] ** 2)

    v = df["flow_speed"].clip(150.0, 2500.0)
    bz = df["bz_gsm"].clip(-100.0, 100.0)
    by = df["by_gsm"].clip(-100.0, 100.0)
    bt = df["bt"].clip(0.0, 150.0)
    dens = df["proton_density"].clip(0.0, 200.0)
    pdyn = df["p_dyn"].clip(0.0, 150.0)

    out = pd.DataFrame(index=df.index)
    out["flow_speed"], out["bz_gsm"], out["by_gsm"] = v, bz, by
    out["log_bt"], out["log_density"], out["log_p_dyn"] = np.log1p(bt), np.log1p(dens), np.log1p(pdyn)
    out["ey_gsm"] = (-v * bz) / 1000.0
    bz_south = np.maximum(0.0, -bz)
    out["log_bz_south_gsm"] = np.log1p(bz_south)
    newell = pd.Series(compute_newell_coupling(v.to_numpy(), by.to_numpy(), bz.to_numpy()), index=df.index)
    out["log_newell_gsm"] = np.log1p(np.maximum(0.0, newell))
    out["alfven_mach_proxy"] = np.clip((v * np.sqrt(np.maximum(dens, 0.05))) / (21.8 * np.maximum(bt, 0.5)), 0.5, 40.0)
    out["log_akasofu_eps"] = np.log1p(
        np.maximum(0.0, compute_akasofu_epsilon(v.to_numpy(), bt.to_numpy(), by.to_numpy(), bz.to_numpy()))
    )
    out["log_p_alpha"] = np.log1p(
        np.maximum(0.0, compute_lockwood_p_alpha(v.to_numpy(), dens.to_numpy(), bt.to_numpy(), by.to_numpy(), bz.to_numpy()))
    )
    out["log_borovsky_beta"] = np.log1p(
        np.maximum(0.0, compute_borovsky_proxy(v.to_numpy(), dens.to_numpy(), by.to_numpy(), bz.to_numpy()))
    )

    sigma_bz = pd.Series(1.5, index=df.index)
    sigma_bt = pd.Series(0.5, index=df.index)

    def _opt(name: str, fb: Any) -> pd.Series:
        fs = pd.Series(fb, index=df.index, dtype=np.float64)
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").astype(np.float64).ffill(limit=max_ffill_sw).fillna(fs)
        return fs

    out["bz_gsm_min_1h"] = _opt("bz_gsm_min_1h", (bz - 1.5 * sigma_bz).clip(-120.0, 100.0)).clip(-120.0, 100.0)
    out["bz_gsm_p10_1h"] = _opt("bz_gsm_p10_1h", (bz - 1.0 * sigma_bz).clip(-120.0, 100.0)).clip(-120.0, 100.0)
    out["bz_south_frac_1h"] = _opt(
        "bz_south_frac_1h", np.where(bz.notna(), (bz < -2.0).astype(np.float64), np.nan)
    ).clip(0.0, 1.0)
    out["log_bz_south_int_1h"] = np.log1p(_opt("bz_south_int_1h", bz_south).clip(0.0, 120.0))
    out["bt_std_1h"] = _opt("bt_std_1h", sigma_bt).clip(0.0, 50.0)
    out["log_pdyn_max_1h"] = np.log1p(_opt("pdyn_max_1h", pdyn * 1.25).clip(0.0, 200.0))
    out["log_newell_max_1h"] = np.log1p(_opt("newell_max_1h", newell * 1.35).clip(0.0, 50.0))

    bz_rfb = np.where(bz.notna(), np.maximum(2.0 * np.maximum(0.0, bz - out["bz_gsm_min_1h"]), 3.0 * sigma_bz), np.nan)
    out["bz_range_1h"] = np.log1p(_opt("bz_range_1h", bz_rfb).clip(0.0, 160.0))
    out["by_range_1h"] = np.log1p(_opt("by_range_1h", np.where(by.notna(), 2.5 * sigma_bz, np.nan)).clip(0.0, 160.0))
    out["bt_range_1h"] = np.log1p(_opt("bt_range_1h", np.where(bt.notna(), 3.0 * sigma_bt, np.nan)).clip(0.0, 120.0))

    ln_n = out["log_newell_gsm"].to_numpy(dtype=np.float64)
    out["bmr_newell_tau2h"] = causal_leaky_integrator(ln_n, 2.0)
    out["bmr_newell_tau6h"] = causal_leaky_integrator(ln_n, 6.0)
    out["bmr_newell_tau18h"] = causal_leaky_integrator(ln_n, 18.0)
    out["bmr_ey_tau4h"] = np.log1p(
        causal_leaky_integrator(np.maximum(0.0, out["ey_gsm"].to_numpy(dtype=np.float64)), 4.0)
    )
    out["log_newell_gsm_3h"] = out["log_newell_gsm"].rolling(3, min_periods=1).mean()
    out["log_newell_gsm_12h"] = out["log_newell_gsm"].rolling(12, min_periods=1).mean()
    out["speed_diff_1h"], out["speed_diff_3h"] = v - v.shift(1), v - v.shift(3)
    out["bt_diff_1h"], out["dlog_pdyn_1h"] = bt - bt.shift(1), out["log_p_dyn"] - out["log_p_dyn"].shift(1)

    kp_raw = pd.to_numeric(df["kp"], errors="coerce").astype(np.float64) if "kp" in df.columns else pd.Series(np.nan, index=df.index)
    hp_raw = pd.to_numeric(df["hp60"], errors="coerce").astype(np.float64) if "hp60" in df.columns else pd.Series(np.nan, index=df.index)
    kp_c3 = kp_raw.shift(3).ffill(limit=6)
    kp_c6 = kp_raw.shift(6).ffill(limit=6)
    hp_l1 = hp_raw.shift(1).ffill(limit=2).fillna(kp_c3)
    hp_l2 = hp_raw.shift(2).ffill(limit=2).fillna(kp_c3)
    hp_l3 = hp_raw.shift(3).ffill(limit=2).fillna(kp_c3)
    hp_l6 = hp_raw.shift(6).ffill(limit=2).fillna(kp_c6)
    out["hp60_lag1h"], out["hp60_lag2h"], out["hp60_lag3h"], out["hp60_lag6h"] = hp_l1, hp_l2, hp_l3, hp_l6
    out["hp60_delta_1h"], out["hp60_delta_3h"] = hp_l1 - hp_l2, hp_l1 - hp_l3
    out["hp60_max_24h"] = hp_l1.rolling(24, min_periods=1).max()
    out["kp_lag3h"] = kp_c3.fillna(hp_l3)

    c27 = carr_hours - 3 - horizon_hours
    c54 = (2 * carr_hours) - 3 - horizon_hours
    v_7h = v.rolling(7, min_periods=1).mean()
    out["v_c27_target"] = v_7h.shift(c27).fillna(420.0)
    out["bt_c27_target"] = bt.rolling(7, min_periods=1).mean().shift(c27).fillna(5.5)
    out["hp60_c27_target"] = hp_raw.rolling(7, min_periods=1).mean().shift(c27).fillna(1.7)
    out["v_c54_target"] = v_7h.shift(c54).fillna(420.0)

    hr = df.index.hour.to_numpy(dtype=np.float64)
    doy = df.index.dayofyear.to_numpy(dtype=np.float64)
    out["hour_sin"], out["hour_cos"] = np.sin(2.0 * np.pi * hr / 24.0), np.cos(2.0 * np.pi * hr / 24.0)
    out["doy_sin"], out["doy_cos"] = np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)
    out["dipole_tilt_sin"] = compute_dipole_tilt_sin(df.index)
    bp = (hr % 3.0) / 3.0
    out["bin_phase_3h_sin"], out["bin_phase_3h_cos"] = np.sin(2.0 * np.pi * bp), np.cos(2.0 * np.pi * bp)
    return out[l1_order]


def extract_compact_tabular(x_seq: np.ndarray, x_cme: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    """52 (lag 0) + 3*28 (lags [1,3,6]) + 2*28 (24h mean/max) + 8 (CME) = 200 columns (NO cme_mask)."""
    l1_order = list(meta["l1_feature_order"])
    key_indices = [l1_order.index(c) for c in meta["tabular_key_features"]]
    lags = [int(lag) for lag in meta["tabular_compact_lags"]]

    _, seq_len, _ = x_seq.shape
    parts = [x_seq[:, seq_len - 1, :]]
    k_seq = x_seq[:, :, key_indices]
    for lag in lags:
        parts.append(k_seq[:, seq_len - 1 - lag, :])
    parts.extend([k_seq.mean(axis=1), k_seq.max(axis=1), x_cme])
    return np.concatenate(parts, axis=1).astype(np.float32)


# ------------------------------------------------------------------------------
# Smooth Piecewise-Linear Ordinal Decoding, Regime Stacker & Tail Platt Calibration
# ------------------------------------------------------------------------------
def ordinal_probs_to_stats(
    probs_raw: np.ndarray,
    y_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Converts cumulative P(y >= t_k) into E[y], smooth Q10/Q50/Q75/Q90, and monotonic G1+/G2+/G3+."""
    p = np.minimum.accumulate(np.clip(np.asarray(probs_raw, dtype=np.float64), 0.0, 1.0), axis=1)
    n, _ = p.shape
    exp_y = np.clip(p.sum(axis=1) / 3.0, 0.0, y_cap).astype(np.float32)

    s_pad = np.concatenate([np.ones((n, 1), dtype=np.float64), p, np.zeros((n, 1), dtype=np.float64)], axis=1)
    rows = np.arange(n)

    def _smooth_quant(q: float) -> np.ndarray:
        target = 1.0 - q
        idx = np.sum(p > target, axis=1)
        hi_s = s_pad[rows, idx]
        lo_s = s_pad[rows, idx + 1]
        denom = np.maximum(hi_s - lo_s, 1e-6)
        frac = np.where((hi_s - lo_s) > 1e-6, np.clip((hi_s - target) / denom, 0.0, 1.0), 0.0)
        val = np.where(idx == 0, (frac * 0.5) / 3.0, ((idx - 0.5) + frac) / 3.0)
        return np.clip(val, 0.0, y_cap).astype(np.float32)

    q10 = _smooth_quant(0.10)
    q50 = np.maximum(q10, _smooth_quant(0.50))
    q75 = np.maximum(q50, _smooth_quant(0.75))
    q90 = np.maximum(q75, _smooth_quant(0.90))
    return (
        exp_y,
        q10,
        q50,
        q75,
        q90,
        p[:, 14].astype(np.float32),
        p[:, 17].astype(np.float32),
        p[:, 20].astype(np.float32),
    )


def apply_v3_2_stacker(
    anchor: np.ndarray,
    nn_exp: np.ndarray,
    nn_q10: np.ndarray,
    nn_q75: np.ndarray,
    nn_q90: np.ndarray,
    lgb_dm: np.ndarray,
    lgb_q10: np.ndarray,
    lgb_q90: np.ndarray,
    params: dict[str, Any],
    y_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Applies regime-gated blending with `storm_boost` + `storm_scale` and enforces p10 <= point <= p75 <= p90."""
    lgb_kp = np.clip(anchor + lgb_dm, 0.0, y_cap)
    lg_q10 = np.clip(anchor + lgb_q10, 0.0, y_cap)
    lg_q90 = np.clip(anchor + lgb_q90, 0.0, y_cap)
    prelim = 0.5 * (nn_exp + lgb_kp)
    gate_center = float(params["gate_center"])
    gate = sigmoid_np(float(params["gate_slope"]) * (prelim - gate_center))
    w_lgb = float(params["w_lgb_low"]) * (1.0 - gate) + float(params["w_lgb_high"]) * gate
    base = (1.0 - w_lgb) * nn_exp + w_lgb * lgb_kp

    storm_boost = float(params.get("storm_boost", 0.0))
    storm_scale = float(params.get("storm_scale", 0.0))
    point = np.clip(
        base + gate * (storm_boost + storm_scale * np.maximum(0.0, base - gate_center)),
        0.0,
        y_cap,
    )

    pad = float(params.get("conformal_q_pad", 0.0))
    lo = np.minimum(0.55 * nn_q10 + 0.45 * lg_q10, point)
    hi = np.maximum(0.55 * nn_q90 + 0.45 * lg_q90, point)
    p10 = np.clip(lo - pad, 0.0, point)
    p90 = np.clip(hi + pad, point, y_cap)
    p75 = np.clip(nn_q75, point, p90)
    return point, p10, p75, p90, lgb_kp


def calibrate_tail_probabilities(
    nn_g1: np.ndarray,
    nn_g2: np.ndarray,
    nn_g3: np.ndarray,
    lgb_g1: np.ndarray,
    cal_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent Val Platt calibration enforcing 1 >= p_g1 >= p_g2 >= p_g3 >= 0."""
    alpha_lgb = float(cal_cfg["g1_alpha_lgb"])
    z_g1 = (1.0 - alpha_lgb) * safe_logit(nn_g1) + alpha_lgb * safe_logit(lgb_g1)
    p_g1 = np.clip(sigmoid_np(float(cal_cfg["g1_platt_coef"]) * z_g1 + float(cal_cfg["g1_platt_intercept"])), 0.0, 1.0)
    p_g2_raw = sigmoid_np(float(cal_cfg["g2_platt_coef"]) * safe_logit(nn_g2) + float(cal_cfg["g2_platt_intercept"]))
    p_g3_raw = sigmoid_np(float(cal_cfg["g3_platt_coef"]) * safe_logit(nn_g3) + float(cal_cfg["g3_platt_intercept"]))
    p_g2 = np.clip(np.minimum(p_g1, p_g2_raw), 0.0, 1.0)
    p_g3 = np.clip(np.minimum(p_g2, p_g3_raw), 0.0, 1.0)
    return p_g1, p_g2, p_g3


def _normal_tail_prob(point: np.ndarray, threshold: float, sigma: float) -> np.ndarray:
    denom = max(sigma, 1e-6) * math.sqrt(2.0)
    return np.array([0.5 * math.erfc((threshold - float(mu)) / denom) for mu in point], dtype=np.float64)


def _extract_ord_logits(raw_out: Any, n_thresh: int) -> np.ndarray:
    if isinstance(raw_out, dict):
        return np.asarray(raw_out["ord_logits"], dtype=np.float64)
    if isinstance(raw_out, (list, tuple)):
        for item in raw_out:
            arr = np.asarray(item)
            if arr.ndim == 2 and arr.shape[1] == n_thresh:
                return arr.astype(np.float64)
        return np.asarray(raw_out[-1], dtype=np.float64)
    return np.asarray(raw_out, dtype=np.float64)


def _load_live_inputs(
    raw_dir: Path,
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Builds unified hourly grid from L1 ballistic-shifted RTSW, 30d OMNI, 60d Hp60, and confirmed Kp."""
    pieces: list[pd.DataFrame] = []

    omni_30d_path = raw_dir / "live_omni_30d.csv"
    if omni_30d_path.is_file():
        try:
            o30 = pd.read_csv(omni_30d_path)
            if not o30.empty and "time" in o30.columns:
                o30["time"] = pd.to_datetime(o30["time"], utc=True, errors="coerce")
                o30 = o30.dropna(subset=["time"]).set_index("time").sort_index()
                if "bz_gse" in o30.columns and "bz_gsm" not in o30.columns:
                    o30["bz_gsm"] = pd.to_numeric(o30["bz_gse"], errors="coerce")
                if "by_gsm" not in o30.columns:
                    o30["by_gsm"] = 0.0
                pieces.append(o30[[c for c in ("flow_speed", "proton_density", "bt", "by_gsm", "bz_gsm", "p_dyn") if c in o30.columns]])
        except Exception:
            pass

    omni_live_path = data_dir / "omni_features_live.csv"
    if omni_live_path.is_file():
        try:
            ol = pd.read_csv(omni_live_path)
            if not ol.empty and "time" in ol.columns:
                ol["time"] = pd.to_datetime(ol["time"], utc=True, errors="coerce")
                ol = ol.dropna(subset=["time"]).set_index("time").sort_index()
                if "bz_gse" in ol.columns and "bz_gsm" not in ol.columns:
                    ol["bz_gsm"] = pd.to_numeric(ol["bz_gse"], errors="coerce")
                if "by_gsm" not in ol.columns:
                    ol["by_gsm"] = 0.0
                pieces.append(ol[[c for c in ("flow_speed", "proton_density", "bt", "by_gsm", "bz_gsm", "p_dyn") if c in ol.columns]])
        except Exception:
            pass

    sw_path = raw_dir / "live_solarwind.csv"
    if sw_path.is_file():
        try:
            sw_raw = pd.read_csv(sw_path)
            sw_bsn = apply_l1_ballistic_shift_and_aggregate(sw_raw)
            if not sw_bsn.empty:
                pieces.append(sw_bsn)
        except Exception:
            pass

    base_df = pd.DataFrame()
    for part in pieces:
        p_norm = _normalize_hourly_utc_grid(part)
        for col in p_norm.columns:
            p_norm[col] = pd.to_numeric(p_norm[col], errors="coerce")
        base_df = p_norm.combine_first(base_df) if not base_df.empty else p_norm

    if base_df.empty:
        return pd.DataFrame(), None, "DEGRADED"

    # Trim future-shifted BSN partial edge rows beyond raw wall-clock/latest hour + 1h gracefully
    base_df = _normalize_hourly_utc_grid(base_df)

    # Attach strictly causal confirmed Kp (drop any "predicted" or "estimated" rows)
    kp_path = raw_dir / "live_kp_observed_7d.csv"
    if kp_path.is_file():
        try:
            kd = pd.read_csv(kp_path)
            if not kd.empty and "kp" in kd.columns:
                tc = "time" if "time" in kd.columns else "time_tag"
                if tc in kd.columns:
                    kd["_ts"] = pd.to_datetime(kd[tc], utc=True, errors="coerce")
                    kd["kp"] = pd.to_numeric(kd["kp"], errors="coerce")
                    if "observed" in kd.columns:
                        kd = kd[kd["observed"].astype(str).str.lower() == "observed"]
                    kd = kd.dropna(subset=["_ts", "kp"])
                    kd = kd[kd["_ts"] <= base_df.index.max()]
                    if not kd.empty:
                        ks = (
                            kd.sort_values("_ts")
                            .drop_duplicates(subset=["_ts"], keep="last")
                            .set_index("_ts")["kp"]
                        )
                        ks_1h = _normalize_hourly_utc_grid(ks.to_frame("kp"))["kp"].ffill(limit=2)
                        base_df["kp"] = ks_1h.reindex(base_df.index)
        except Exception:
            pass

    # Attach rolling 60-day GFZ Hp60 (negative values treated as NaN)
    hp60_status = "DEGRADED"
    hp_path = raw_dir / "live_hp60_60d.csv"
    if hp_path.is_file():
        try:
            hd = pd.read_csv(hp_path)
            if not hd.empty and "time" in hd.columns and "hp60" in hd.columns:
                hd["_ts"] = pd.to_datetime(hd["time"], utc=True, errors="coerce")
                hd["hp60"] = pd.to_numeric(hd["hp60"], errors="coerce")
                hd.loc[hd["hp60"] < 0.0, "hp60"] = np.nan
                hd = hd.dropna(subset=["_ts"]).sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last")
                hd = hd[hd["_ts"] <= base_df.index.max()]
                if not hd.empty and hd["hp60"].notna().any():
                    hs = _normalize_hourly_utc_grid(hd.set_index("_ts")[["hp60"]])["hp60"]
                    base_df["hp60"] = hs.reindex(base_df.index)
                    hp60_status = "OK"
        except Exception:
            pass

    # Load existing cached DONKI CME catalog (zero extra DONKI API calls!)
    cme_df: pd.DataFrame | None = None
    cme_path = raw_dir / "live_donki_cme_90d.json"
    if cme_path.is_file():
        try:
            raw_json = json.loads(cme_path.read_text(encoding="utf-8"))
            if isinstance(raw_json, list):
                cme_df = parse_donki_cme_json(raw_json)
        except Exception:
            cme_df = None

    return base_df, cme_df, hp60_status


def compute_peak_6h_summary(horizon_dfs: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """Computes peak_kp_next_6h, peak_horizon_hours, G-scale, and max G1+/G2+/G3+ probabilities."""
    candidates: list[tuple[int, float, float, float, float]] = []
    for h in HORIZONS:
        df = horizon_dfs.get(h)
        if df is not None and not df.empty:
            row = df.iloc[-1]
            kp_val = round(float(row["kp_pred"]), 2)
            g1 = float(row.get("g1_prob", 0.0))
            g2 = float(row.get("g2_prob", 0.0))
            g3 = float(row.get("g3_prob", 0.0))
            candidates.append((h, kp_val, g1, g2, g3))

    if not candidates:
        return {
            "peak_kp_next_6h": 0.0,
            "peak_horizon_hours": 3,
            "peak_window_hours": 6,
            "peak_window_label": "Next 6h",
            "peak_g_scale": "G0",
            "max_g1_prob_6h": 0.0,
            "max_g2_prob_6h": 0.0,
            "max_g3_prob_6h": 0.0,
        }

    # Earliest horizon wins exact ties for proactive alerting
    best_h, best_kp, _, _, _ = max(candidates, key=lambda item: (item[1], -item[0]))
    max_g1 = float(np.clip(max(c[2] for c in candidates), 0.0, 1.0))
    max_g2 = float(np.clip(min(max_g1, max(c[3] for c in candidates)), 0.0, 1.0))
    max_g3 = float(np.clip(min(max_g2, max(c[4] for c in candidates)), 0.0, 1.0))

    return {
        "peak_kp_next_6h": round(best_kp, 2),
        "peak_horizon_hours": int(best_h),
        "peak_window_hours": 6,
        "peak_window_label": "Next 6h",
        "peak_g_scale": kp_to_g_scale(best_kp),
        "max_g1_prob_6h": round(max_g1, 4),
        "max_g2_prob_6h": round(max_g2, 4),
        "max_g3_prob_6h": round(max_g3, 4),
    }


def predict_sliding_windows_v3_2(
    base_df: pd.DataFrame,
    cme_df: pd.DataFrame | None,
    meta: dict[str, Any],
    *,
    models: dict[str, dict[str, Any]] | None = None,
    max_windows: int = MAX_OUTPUT_WINDOWS,
) -> dict[int, pd.DataFrame]:
    """Scores `{1h, 3h, 6h}` in either `ml-worker-blend` (`models` set) or `api-only-numpy` mode."""
    seq_len = int(meta.get("seq_len", 24))
    clip_lo, clip_hi = meta.get("clip_range", [-25.0, 25.0])
    l1_order = list(meta["l1_feature_order"])
    cme_order = list(meta["cme_feature_order"])
    use_ml = models is not None
    mode = "ml-worker-blend" if use_ml else "api-only-numpy"

    norm_df = _normalize_hourly_utc_grid(base_df)
    if len(norm_df) < seq_len:
        raise ValueError(f"Insufficient hourly rows ({len(norm_df)}) for Kp v3.2 sequence (need >= {seq_len}).")

    # Determine a causal fallback anchor from latest valid geomagnetic index if hp60_lag1h is missing
    geomag_fallback = 1.7
    for col in ("hp60", "kp"):
        if col in norm_df.columns:
            s = pd.to_numeric(norm_df[col], errors="coerce").dropna()
            if not s.empty:
                geomag_fallback = float(s.iloc[-1])
                break

    results: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        hk = f"{h}h"
        h_cfg = meta["horizons"][hk]
        y_cap = float(h_cfg["y_cap"])
        n_thresh = int(h_cfg["n_thresh"])

        l1_df = build_kp_v3_2_l1_features(norm_df, horizon_hours=h, meta=meta)
        cme_df_feat = compute_cme_corridor_features(norm_df.index, cme_df, norm_df, meta, horizon_hours=h)

        l1_mat = l1_df[l1_order].to_numpy(dtype=np.float64)
        l1_mean = np.asarray(h_cfg["l1_scaler_mean"], dtype=np.float64)
        l1_scale = np.asarray(h_cfg["l1_scaler_scale"], dtype=np.float64)
        l1_sc = np.clip((l1_mat - l1_mean) / l1_scale, clip_lo, clip_hi)
        l1_sc = np.nan_to_num(l1_sc, nan=0.0).astype(np.float32)

        cme_raw = cme_df_feat[cme_order].to_numpy(dtype=np.float64)
        cme_cov = cme_df_feat["cme_has_coverage"].to_numpy(dtype=np.float32)
        cme_sc, cme_gate = scale_cme_features_zero_preserving(cme_raw, cme_cov, meta)

        anchor_arr = l1_df["hp60_lag1h"].to_numpy(dtype=np.float64)
        anchor_arr = np.where(np.isfinite(anchor_arr), anchor_arr, geomag_fallback)

        n_rows = len(norm_df)
        start_end_idx = max(seq_len, n_rows - max_windows + 1)
        end_indices = list(range(start_end_idx, n_rows + 1))
        idxs = np.array([ei - 1 for ei in end_indices], dtype=np.int64)

        x_seq = np.stack([l1_sc[ei - seq_len : ei] for ei in end_indices], axis=0).astype(np.float32)
        x_cme = np.ascontiguousarray(cme_sc[idxs], dtype=np.float32)
        g_cme = np.ascontiguousarray(cme_gate[idxs], dtype=np.float32)
        x_tab = extract_compact_tabular(x_seq, x_cme, meta)
        anchors = anchor_arr[idxs]
        timestamps = [norm_df.index[i] for i in idxs]

        if use_ml:
            hm = models[hk]
            nn_raw = hm["nn"].predict(
                {"seq_input": x_seq, "cme_input": x_cme, "cme_gate": g_cme},
                verbose=0,
            )
            ord_logits = _extract_ord_logits(nn_raw, n_thresh)
            ord_probs = sigmoid_np(np.clip(ord_logits, -30.0, 30.0))
            nn_exp, nn_q10, _nn_q50, nn_q75, nn_q90, nn_g1, nn_g2, nn_g3 = ordinal_probs_to_stats(ord_probs, y_cap)

            lgb_dm = np.asarray(hm["mean"].predict(x_tab), dtype=np.float64)
            lgb_q10 = np.asarray(hm["q10"].predict(x_tab), dtype=np.float64)
            lgb_q90 = np.asarray(hm["q90"].predict(x_tab), dtype=np.float64)
            lgb_g1 = np.asarray(hm["g1"].predict(x_tab), dtype=np.float64)

            kp_pred, kp_q10, kp_q75, kp_q90, lgb_kp = apply_v3_2_stacker(
                anchors, nn_exp, nn_q10, nn_q75, nn_q90,
                lgb_dm, lgb_q10, lgb_q90,
                h_cfg["regime_stacker"], y_cap,
            )
            p_g1, p_g2, p_g3 = calibrate_tail_probabilities(
                nn_g1, nn_g2, nn_g3, lgb_g1, h_cfg["g_scale_calibration"]
            )
            nn_col = np.round(nn_exp, 4)
            lgb_col = np.round(lgb_kp, 4)
        else:
            r_cfg = h_cfg["ridge_fallback"]
            coef = np.asarray(r_cfg["coef"], dtype=np.float64)
            intercept = float(r_cfg["intercept"])
            kp_pred = np.clip(anchors + x_tab.astype(np.float64) @ coef + intercept, 0.0, y_cap)
            half = max(0.60, float(h_cfg["regime_stacker"]["conformal_q_pad"]) + 0.55)
            kp_q10 = np.clip(kp_pred - half, 0.0, kp_pred)
            kp_q90 = np.clip(kp_pred + half, kp_pred, y_cap)
            kp_q75 = np.clip(kp_pred + 0.5 * half, kp_pred, kp_q90)

            sigma = half / 1.28155
            p_g1 = np.clip(_normal_tail_prob(kp_pred, 5.0, sigma), 0.0, 1.0)
            p_g2 = np.clip(np.minimum(p_g1, _normal_tail_prob(kp_pred, 6.0, sigma)), 0.0, 1.0)
            p_g3 = np.clip(np.minimum(p_g2, _normal_tail_prob(kp_pred, 7.0, sigma)), 0.0, 1.0)
            nn_col = np.round(kp_pred, 4)
            lgb_col = np.round(kp_pred, 4)

        results[h] = pd.DataFrame({
            "time": timestamps,
            "kp_pred": np.round(kp_pred, 4),
            "kp_q10": np.round(kp_q10, 4),
            "kp_q75": np.round(kp_q75, 4),
            "kp_q90": np.round(kp_q90, 4),
            "g1_prob": np.round(p_g1, 4),
            "g2_prob": np.round(p_g2, 4),
            "g3_prob": np.round(p_g3, 4),
            "kp_neural": nn_col,
            "kp_lgbm": lgb_col,
            "cme_gate": np.round(g_cme.reshape(-1), 4),
            "cme_in_window_prob": np.round(x_cme[:, 0], 4),
            "inference_mode": mode,
            "model_version": MODEL_VERSION,
        })

    return results


def _write_v3_2_outputs(
    horizon_dfs: dict[int, pd.DataFrame],
    meta: dict[str, Any],
    *,
    data_dir: Path,
    inference_mode: str,
    hp60_feed_status: str,
) -> dict[str, Any]:
    for h in HORIZONS:
        _atomic_write_csv(horizon_dfs[h], data_dir / f"kp_predictions_lead{h}h.csv")

    peak = compute_peak_6h_summary(horizon_dfs)
    horizons_summary: dict[str, dict[str, Any]] = {}
    for h in HORIZONS:
        row = horizon_dfs[h].iloc[-1]
        horizons_summary[f"{h}h"] = {
            "issue_time": str(row["time"]),
            "kp_pred": round(float(row["kp_pred"]), 2),
            "kp_q10": round(float(row["kp_q10"]), 2),
            "kp_q75": round(float(row["kp_q75"]), 2),
            "kp_q90": round(float(row["kp_q90"]), 2),
            "g_scale": kp_to_g_scale(float(row["kp_pred"])),
            "g1_prob": round(float(row["g1_prob"]), 4),
            "g2_prob": round(float(row["g2_prob"]), 4),
            "g3_prob": round(float(row["g3_prob"]), 4),
            "cme_gate": round(float(row["cme_gate"]), 4),
            "cme_in_window_prob": round(float(row["cme_in_window_prob"]), 4),
        }

    row_3h = horizon_dfs[3].iloc[-1]
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "short_version": "v3_2",
        "inference_mode": inference_mode,
        "hp60_feed_status": hp60_feed_status,
        "cme_gate_active": bool(float(row_3h["cme_gate"]) > 0.0),
        "cme_in_window_prob": round(float(row_3h["cme_in_window_prob"]), 4),
        **peak,
        "horizons": horizons_summary,
        "holdout_metrics_2024_2026": {
            hk: meta["horizons"][hk].get("holdout_metrics_2024_2026", {})
            for hk in ("1h", "3h", "6h")
        },
    }
    _atomic_write_json(summary, data_dir / SUMMARY_JSON_NAME)
    return summary


def refresh_kp_fast_ingest(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
    *,
    force_ridge: bool = False,
) -> dict[str, Any] | None:
    """Pure-NumPy Ridge residual fallback for Render fast-ingest (zero ML imports).

    Avoids overwriting fresh (<25 min) `ml-worker-blend` forecasts unless `force_ridge=True`.
    """
    summary_path = data_dir / SUMMARY_JSON_NAME
    if not force_ridge and summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("inference_mode") == "ml-worker-blend":
                gen_ts = pd.to_datetime(existing.get("generated_at"), utc=True, errors="coerce")
                if pd.notna(gen_ts):
                    age_s = (datetime.now(timezone.utc) - gen_ts.to_pydatetime()).total_seconds()
                    if age_s <= FRESH_ML_WORKER_MAX_AGE_SEC:
                        print(
                            f"KP v3.2 fast-ingest: retaining fresh ml-worker-blend output (age={age_s:.0f}s)."
                        )
                        return existing
        except Exception:
            pass

    meta = load_v3_2_meta(models_dir=models_dir)
    base_df, cme_df, hp60_status = _load_live_inputs(raw_dir=raw_dir, data_dir=data_dir)
    seq_len = int(meta.get("seq_len", 24))
    if len(base_df) < seq_len:
        print(f"KP v3.2 fast-ingest: insufficient hourly rows ({len(base_df)} < {seq_len}); skipping.")
        return None

    horizon_dfs = predict_sliding_windows_v3_2(base_df, cme_df, meta, models=None)
    summary = _write_v3_2_outputs(
        horizon_dfs,
        meta,
        data_dir=data_dir,
        inference_mode="api-only-numpy",
        hp60_feed_status=hp60_status,
    )
    print(
        f"KP v3.2 api-only-numpy ({len(horizon_dfs[3])} windows, Hp60={hp60_status}) | "
        f"+1h: {summary['horizons']['1h']['kp_pred']:.2f} | "
        f"+3h: {summary['horizons']['3h']['kp_pred']:.2f} | "
        f"+6h: {summary['horizons']['6h']['kp_pred']:.2f} | "
        f"Peak 6h: {summary['peak_kp_next_6h']:.2f} (+{summary['peak_horizon_hours']}h {summary['peak_g_scale']})"
    )
    return summary


def main(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any] | None:
    version = get_kp_model_version()
    if version == "v1":
        print("PRISM_KP_MODEL_VERSION=v1; running legacy TCN v1 forecaster.")
        predict_kp_tcn.main(data_dir=data_dir, models_dir=models_dir)
        return None
    if version == "v2_1":
        print("PRISM_KP_MODEL_VERSION=v2_1; running Kp v2.1 forecaster.")
        predict_kp_v2.main(data_dir=data_dir, raw_dir=raw_dir, models_dir=models_dir)
        return None

    try:
        artifacts = load_v3_2_artifacts(models_dir=models_dir)
    except Exception as exc:
        print(f"Warning: Could not load Kp v3.2 artifacts ({exc}); falling back to Kp v2.1.")
        predict_kp_v2.main(data_dir=data_dir, raw_dir=raw_dir, models_dir=models_dir)
        return None

    meta = artifacts["meta"]
    base_df, cme_df, hp60_status = _load_live_inputs(raw_dir=raw_dir, data_dir=data_dir)
    seq_len = int(meta.get("seq_len", 24))
    if len(base_df) < seq_len:
        print(f"Insufficient hourly rows ({len(base_df)}) for Kp v3.2 sequence; falling back to Kp v2.1.")
        predict_kp_v2.main(data_dir=data_dir, raw_dir=raw_dir, models_dir=models_dir)
        return None

    horizon_dfs = predict_sliding_windows_v3_2(
        base_df, cme_df, meta, models=artifacts["models"]
    )
    summary = _write_v3_2_outputs(
        horizon_dfs,
        meta,
        data_dir=data_dir,
        inference_mode="ml-worker-blend",
        hp60_feed_status=hp60_status,
    )
    print(
        f"KP v3.2 ml-worker-blend ({len(horizon_dfs[3])} windows, Hp60={hp60_status}) | "
        f"+1h: {summary['horizons']['1h']['kp_pred']:.2f} [{summary['horizons']['1h']['kp_q10']:.2f}..{summary['horizons']['1h']['kp_q90']:.2f}] | "
        f"+3h: {summary['horizons']['3h']['kp_pred']:.2f} [{summary['horizons']['3h']['kp_q10']:.2f}..{summary['horizons']['3h']['kp_q90']:.2f}] | "
        f"+6h: {summary['horizons']['6h']['kp_pred']:.2f} [{summary['horizons']['6h']['kp_q10']:.2f}..{summary['horizons']['6h']['kp_q90']:.2f}] | "
        f"Peak 6h: {summary['peak_kp_next_6h']:.2f} (+{summary['peak_horizon_hours']}h {summary['peak_g_scale']})"
    )
    return summary


if __name__ == "__main__":
    main()
