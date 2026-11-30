"""
Operational Geomagnetic Kp Inference (v2.1 Regime-Stacked + Split-Conformal Uncertainty)
Fuses TCN-BiGRU quantile neural predictions with LightGBM mean & quantile boosters.
Falls back cleanly to legacy v1 TCN when PRISM_KP_MODEL_VERSION=v1 or v2.1 artifacts are absent.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from pipeline import predict_kp_tcn
from pipeline.model_loader import ensure_artifact, get_kp_model_version

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"

MAX_OUTPUT_WINDOWS = 48
_ARTIFACTS_V2: dict | None = None
_ARTIFACTS_V2_DIR: Path | None = None


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_v2_artifacts(models_dir: Path = MODELS_DIR) -> dict:
    """Lazily loads and SHA-verified caches all 10 Kp v2.1 artifacts (only inside ML worker)."""
    global _ARTIFACTS_V2, _ARTIFACTS_V2_DIR
    if _ARTIFACTS_V2 is not None and _ARTIFACTS_V2_DIR == models_dir:
        return _ARTIFACTS_V2

    scaler_path = ensure_artifact("omni_scaler_v2_1.json", models_dir=models_dir)
    meta_6h_path = ensure_artifact("kp_6h_v2_1_meta.json", models_dir=models_dir)

    nn_3h_path = ensure_artifact("tcn_kp_forecast_3h_v2_1.keras", models_dir=models_dir)
    lgb_3h_m_path = ensure_artifact("lgbm_kp_forecast_3h_v2_1.txt", models_dir=models_dir)
    lgb_3h_q10_path = ensure_artifact("lgbm_kp_q10_3h_v2_1.txt", models_dir=models_dir)
    lgb_3h_q90_path = ensure_artifact("lgbm_kp_q90_3h_v2_1.txt", models_dir=models_dir)

    nn_6h_path = ensure_artifact("tcn_kp_forecast_6h_v2_1.keras", models_dir=models_dir)
    lgb_6h_m_path = ensure_artifact("lgbm_kp_forecast_6h_v2_1.txt", models_dir=models_dir)
    lgb_6h_q10_path = ensure_artifact("lgbm_kp_q10_6h_v2_1.txt", models_dir=models_dir)
    lgb_6h_q90_path = ensure_artifact("lgbm_kp_q90_6h_v2_1.txt", models_dir=models_dir)

    scaler_cfg = json.loads(scaler_path.read_text(encoding="utf-8"))
    meta_6h = json.loads(meta_6h_path.read_text(encoding="utf-8"))

    import lightgbm as lgb
    import tensorflow as tf

    artifacts = {
        "scaler_cfg": scaler_cfg,
        "meta_6h": meta_6h,
        "nn_3h": tf.keras.models.load_model(nn_3h_path, compile=False),
        "lgb_3h_mean": lgb.Booster(model_file=str(lgb_3h_m_path)),
        "lgb_3h_q10": lgb.Booster(model_file=str(lgb_3h_q10_path)),
        "lgb_3h_q90": lgb.Booster(model_file=str(lgb_3h_q90_path)),
        "nn_6h": tf.keras.models.load_model(nn_6h_path, compile=False),
        "lgb_6h_mean": lgb.Booster(model_file=str(lgb_6h_m_path)),
        "lgb_6h_q10": lgb.Booster(model_file=str(lgb_6h_q10_path)),
        "lgb_6h_q90": lgb.Booster(model_file=str(lgb_6h_q90_path)),
    }
    _ARTIFACTS_V2 = artifacts
    _ARTIFACTS_V2_DIR = models_dir
    return artifacts


def prepare_kp_v2_features(
    omni_df: pd.DataFrame,
    kp_obs_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Builds the exact 26 causal physical/Kp/cyclical features matching training notebooks."""
    work = omni_df.copy()
    if "time" in work.columns:
        work["time"] = pd.to_datetime(work["time"], utc=True)
        work = work.set_index("time")
    else:
        work.index = pd.to_datetime(work.index, utc=True)
    work = work.sort_index()
    work = work[~work.index.duplicated(keep="last")]

    full_idx = pd.date_range(work.index.min(), work.index.max(), freq="1h", tz="UTC")
    df = work.reindex(full_idx)

    defaults = {
        "flow_speed": 400.0,
        "bz_gse": 0.0,
        "by_gsm": 0.0,
        "bt": 5.0,
        "proton_density": 5.0,
    }
    for col, fallback in defaults.items():
        if col not in df.columns:
            df[col] = fallback
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].interpolate(method="linear", limit=2).ffill().bfill().fillna(fallback)

    # Strict anti-leakage causal Kp expansion: drop predicted/future rows, then ffill(limit=2) before shifting
    kp_series = pd.Series(2.0, index=full_idx, dtype=np.float64)
    if kp_obs_df is not None and not kp_obs_df.empty and "kp" in kp_obs_df.columns:
        kd = kp_obs_df.copy()
        t_col = "time" if "time" in kd.columns else "time_tag"
        if t_col in kd.columns:
            kd["_ts"] = pd.to_datetime(kd[t_col], utc=True, errors="coerce")
            kd["kp"] = pd.to_numeric(kd["kp"], errors="coerce")
            if "observed" in kd.columns:
                kd = kd[kd["observed"].astype(str).str.lower() != "predicted"]
            max_sw_ts = full_idx[-1]
            kd = kd.dropna(subset=["_ts", "kp"])
            kd = kd[kd["_ts"] <= max_sw_ts]
            if not kd.empty:
                ks = (
                    kd.sort_values("_ts")
                    .drop_duplicates(subset=["_ts"], keep="last")
                    .set_index("_ts")["kp"]
                )
                ks_1h = ks.resample("1h").ffill(limit=2)
                aligned = ks_1h.reindex(full_idx).ffill(limit=12).bfill().fillna(2.0)
                kp_series = aligned

    df["kp"] = kp_series

    # Core Newell & solar-wind coupling drivers
    p_dyn_raw = 1.6726e-6 * df["proton_density"] * (df["flow_speed"] ** 2)
    bz_south_raw = np.maximum(0.0, -df["bz_gse"])
    b_trans = np.sqrt((df["by_gsm"] ** 2) + (df["bz_gse"] ** 2))
    clock_angle = np.arctan2(np.abs(df["by_gsm"]), df["bz_gse"])
    newell_raw = (
        (df["flow_speed"].clip(lower=0.0) ** (4.0 / 3.0))
        * (b_trans.clip(lower=0.0) ** (2.0 / 3.0))
        * (np.sin(clock_angle / 2.0) ** (8.0 / 3.0))
    ) / 10000.0

    df["p_dyn"] = p_dyn_raw
    df["electric_field"] = -(df["flow_speed"] * df["bz_gse"]) / 1000.0
    df["log_bt"] = np.log1p(df["bt"].clip(lower=0.0))
    df["log_density"] = np.log1p(df["proton_density"].clip(lower=0.0))
    df["log_p_dyn"] = np.log1p(p_dyn_raw.clip(lower=0.0))
    df["log_bz_south"] = np.log1p(bz_south_raw)
    df["log_newell"] = np.log1p(newell_raw.clip(lower=0.0))

    df["log_newell_3h"] = np.log1p(newell_raw.rolling(3, min_periods=1).mean().clip(lower=0.0))
    df["log_newell_6h"] = np.log1p(newell_raw.rolling(6, min_periods=1).mean().clip(lower=0.0))
    df["log_newell_12h"] = np.log1p(newell_raw.rolling(12, min_periods=1).mean().clip(lower=0.0))
    df["log_bz_south_3h"] = np.log1p(bz_south_raw.rolling(3, min_periods=1).mean().clip(lower=0.0))
    df["log_bz_south_6h"] = np.log1p(bz_south_raw.rolling(6, min_periods=1).mean().clip(lower=0.0))

    df["speed_diff_3h"] = df["flow_speed"].diff(3).fillna(0.0)
    df["bt_diff_3h"] = df["bt"].diff(3).fillna(0.0)
    df["dlog_pdyn_1h"] = df["log_p_dyn"].diff(1).fillna(0.0)

    df["kp_lag3h"] = df["kp"].shift(3).bfill().fillna(2.0)
    df["kp_lag6h"] = df["kp"].shift(6).bfill().fillna(2.0)
    df["kp_lag9h"] = df["kp"].shift(9).bfill().fillna(2.0)
    df["kp_delta_3h"] = df["kp_lag3h"] - df["kp_lag6h"]
    df["kp_max_24h"] = df["kp_lag3h"].rolling(24, min_periods=1).max()

    df["hour_sin"] = np.sin(2.0 * np.pi * df.index.hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df.index.hour / 24.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * df.index.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df.index.dayofyear / 365.25)
    return df


def seq_to_tabular(x_seq: np.ndarray) -> np.ndarray:
    """Converts (N, 24, 26) scaled windows into the exact (N, 182) LightGBM tabular layout."""
    return np.hstack([
        x_seq[:, -1, :],
        x_seq[:, -2, :],
        x_seq[:, -4, :],
        x_seq[:, -7, :],
        x_seq.mean(axis=1),
        x_seq.max(axis=1),
        x_seq.std(axis=1),
    ]).astype(np.float32)


def apply_regime_stacker(
    stacker_cfg: dict,
    nn_m: np.ndarray,
    lgb_m: np.ndarray,
    lgb_q90: np.ndarray,
) -> np.ndarray:
    """Applies smooth logistic regime gating + upward active-regime quantile skew correction."""
    w_low = float(stacker_cfg["w_lgb_low"])
    w_high = float(stacker_cfg["w_lgb_high"])
    center = float(stacker_cfg["gate_center"])
    slope = float(stacker_cfg["gate_slope"])
    c_skew = float(stacker_cfg["skew_boost"])

    z = 0.5 * (nn_m + lgb_m)
    gate = _sigmoid(slope * (z - center))
    w_lgb = w_low + (w_high - w_low) * gate
    base = (1.0 - w_lgb) * nn_m + w_lgb * lgb_m
    skew_up = np.maximum(0.0, lgb_q90 - lgb_m)
    return np.clip(base + c_skew * gate * skew_up, 0.0, 9.0)


def _score_horizon(
    x_seq: np.ndarray,
    x_tab: np.ndarray,
    nn_model,
    lgb_mean,
    lgb_q10,
    lgb_q90,
    horizon_cfg: dict,
    timestamps: list[pd.Timestamp],
) -> pd.DataFrame:
    nn_raw = nn_model.predict(x_seq, verbose=0)
    nn_m = np.clip(nn_raw[:, 0], 0.0, 9.0)
    nn_q10 = np.clip(nn_raw[:, 1], 0.0, 9.0)
    nn_q90 = np.clip(nn_raw[:, 3], 0.0, 9.0)

    lgb_m = np.clip(lgb_mean.predict(x_tab), 0.0, 9.0)
    lgb_10 = np.clip(lgb_q10.predict(x_tab), 0.0, 9.0)
    lgb_90 = np.clip(lgb_q90.predict(x_tab), 0.0, 9.0)

    kp_pred = apply_regime_stacker(horizon_cfg["regime_stacker"], nn_m, lgb_m, lgb_90)
    pad = float(horizon_cfg["conformal_q_pad"])

    q10_ens = 0.5 * nn_q10 + 0.5 * lgb_10
    q90_ens = 0.5 * nn_q90 + 0.5 * lgb_90
    q10_cal = np.clip(np.minimum(kp_pred, q10_ens - pad), 0.0, 9.0)
    q90_cal = np.clip(np.maximum(kp_pred, q90_ens + pad), 0.0, 9.0)

    # Strictly enforce monotonic ordering: 0 <= q10 <= kp_pred <= q90 <= 9
    q10_cal = np.minimum(q10_cal, kp_pred)
    q90_cal = np.maximum(q90_cal, kp_pred)

    return pd.DataFrame({
        "time": timestamps,
        "kp_pred": np.round(kp_pred, 4),
        "kp_q10": np.round(q10_cal, 4),
        "kp_q90": np.round(q90_cal, 4),
        "kp_neural": np.round(nn_m, 4),
        "kp_lgbm": np.round(lgb_m, 4),
        "model_version": str(horizon_cfg["version"]),
    })


def predict_sliding_windows_v2(
    omni_df: pd.DataFrame,
    kp_obs_df: pd.DataFrame | None,
    artifacts: dict,
    max_windows: int = MAX_OUTPUT_WINDOWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single-pass 26-feature + 182-tabular scoring for both +3h and +6h v2.1 ensembles."""
    scaler_cfg = artifacts["scaler_cfg"]
    meta_6h = artifacts["meta_6h"]
    features = scaler_cfg["feature_order"]
    seq_len = int(scaler_cfg.get("seq_len", 24))

    work = prepare_kp_v2_features(omni_df, kp_obs_df=kp_obs_df)
    n_rows = len(work)
    if n_rows < seq_len:
        raise ValueError(
            f"Insufficient data for Kp v2.1 sequence. Need at least {seq_len} rows, got {n_rows}."
        )

    feat_mat = work[features].to_numpy(dtype=np.float32)
    mean = np.array(scaler_cfg["mean"], dtype=np.float32)
    scale = np.array(scaler_cfg["scale"], dtype=np.float32)
    clip_lo, clip_hi = scaler_cfg["clip_range"]
    scaled = np.clip(
        (np.nan_to_num(feat_mat, nan=0.0) - mean) / scale,
        clip_lo,
        clip_hi,
    ).astype(np.float32)

    start_end_idx = max(seq_len, n_rows - max_windows + 1)
    end_indices = range(start_end_idx, n_rows + 1)

    x_seq = np.stack(
        [scaled[end_i - seq_len : end_i] for end_i in end_indices],
        axis=0,
    ).astype(np.float32)
    x_tab = seq_to_tabular(x_seq)
    timestamps = [work.index[end_i - 1] for end_i in end_indices]

    df_3h = _score_horizon(
        x_seq,
        x_tab,
        artifacts["nn_3h"],
        artifacts["lgb_3h_mean"],
        artifacts["lgb_3h_q10"],
        artifacts["lgb_3h_q90"],
        scaler_cfg,
        timestamps,
    )
    df_6h = _score_horizon(
        x_seq,
        x_tab,
        artifacts["nn_6h"],
        artifacts["lgb_6h_mean"],
        artifacts["lgb_6h_q10"],
        artifacts["lgb_6h_q90"],
        meta_6h,
        timestamps,
    )
    return df_3h, df_6h


def _load_causal_kp(raw_dir: Path) -> pd.DataFrame | None:
    p7 = raw_dir / "live_kp_observed_7d.csv"
    if p7.exists():
        try:
            return pd.read_csv(p7)
        except Exception:
            pass
    p_obs = raw_dir / "live_kp_observed.csv"
    if p_obs.exists():
        try:
            return pd.read_csv(p_obs)
        except Exception:
            pass
    return None


def main(
    data_dir: Path = DATA_DIR,
    raw_dir: Path = RAW_DIR,
    models_dir: Path = MODELS_DIR,
):
    if get_kp_model_version() == "v1":
        print("PRISM_KP_MODEL_VERSION=v1; running legacy TCN v1 forecaster.")
        predict_kp_tcn.main(data_dir=data_dir, models_dir=models_dir)
        return

    features_path = data_dir / "omni_features_live.csv"
    if not features_path.exists():
        print(f"Missing {features_path.name}; skipping Kp forecast.")
        return
    omni_df = pd.read_csv(features_path)
    if len(omni_df) < 24:
        print(f"Insufficient rows ({len(omni_df)}) for Kp v2.1 sequence.")
        return

    try:
        artifacts = load_v2_artifacts(models_dir=models_dir)
    except Exception as exc:
        print(f"Warning: Could not load Kp v2.1 artifacts ({exc}); falling back to legacy v1 TCN.")
        predict_kp_tcn.main(data_dir=data_dir, models_dir=models_dir)
        return

    kp_obs_df = _load_causal_kp(raw_dir)
    df_3h, df_6h = predict_sliding_windows_v2(omni_df, kp_obs_df, artifacts)

    out_3h = data_dir / "kp_predictions_lead3h.csv"
    out_6h = data_dir / "kp_predictions_lead6h.csv"
    tmp3 = out_3h.with_name(f".{out_3h.name}.tmp")
    tmp6 = out_6h.with_name(f".{out_6h.name}.tmp")
    df_3h.to_csv(tmp3, index=False)
    df_6h.to_csv(tmp6, index=False)
    tmp3.replace(out_3h)
    tmp6.replace(out_6h)

    print(
        f"KP v2.1 ({len(df_3h)} windows) | "
        f"+3h: {df_3h['kp_pred'].iloc[-1]:.2f} [{df_3h['kp_q10'].iloc[-1]:.2f}..{df_3h['kp_q90'].iloc[-1]:.2f}] | "
        f"+6h: {df_6h['kp_pred'].iloc[-1]:.2f} [{df_6h['kp_q10'].iloc[-1]:.2f}..{df_6h['kp_q90'].iloc[-1]:.2f}]"
    )


if __name__ == "__main__":
    main()
